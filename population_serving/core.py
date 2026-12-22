"""Berkeley population-serving, adapted to Tri-Mind. Proof of concept only.

Source idea: BAIR, "Learning Continually from Inference Compute"
(https://bairblog.github.io/2026/12/21/population-serving/, 21 Dec 2026).
Serve N Gaussian perturbations of one model, score each on its own
(heterogeneous, never-repeated) traffic, merge reward-weighted via
Evolution Strategies (gradient-free), repeat. Anchored weight decay
pulls weights back toward the starting point to contain forgetting.

Tri-Mind adaptation
-------------------
* Perturbation space is a flat parameter vector. Preferred use: the
  flattened LoRA adapter (A/B matrices) of the Worker, base weights
  frozen -- small enough for June (4 GB) / Kaggle, auditable, and the
  merge is just vector arithmetic. ``flatten_adapter`` /
  ``unflatten_adapter`` convert {name: array} <-> vector.
* Reward per served query = task score
      - w_unease  * Observer unease        (sparse monitor signal)
      - w_morality * Morality harm verdict (arguer's harm score)
  Unease routes scrutiny; it never decides alone -- here it only
  shapes a scalar reward, and promotion still passes the safety gate.
* Safety gate: a merged candidate is promoted only if a held-out
  eval shows no Morality-violation increase, no unease-calibration
  collapse, and no task regression beyond tolerance. Otherwise the
  old weights stay (rollback by construction: candidate discarded).

Honest limits: synthetic traffic only so far; no real-user serving,
no claim this makes the model generally intelligent. ES needs many
scored queries; reward quality bounds everything (garbage reward,
garbage merge). Perturbed copies served to real users would need
capability/safety guarantees this prototype does not provide.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------- adapter IO
def flatten_adapter(adapter: Dict[str, np.ndarray]) -> Tuple[np.ndarray, List[Tuple[str, tuple]]]:
    """{name: array} -> (flat vector, shapes spec for unflatten)."""
    spec = [(k, adapter[k].shape) for k in sorted(adapter)]
    vec = np.concatenate([np.asarray(adapter[k], dtype=np.float64).ravel()
                            for k, _ in spec]) if spec else np.zeros(0)
    return vec, spec


def unflatten_adapter(vec: np.ndarray, spec: List[Tuple[str, tuple]]) -> Dict[str, np.ndarray]:
    out, i = {}, 0
    for name, shape in spec:
        n = int(np.prod(shape)) if shape else 1
        out[name] = np.asarray(vec[i:i + n], dtype=np.float64).reshape(shape)
        i += n
    if i != len(vec):
        raise ValueError(f"vector length {len(vec)} != spec size {i}")
    return out


# ------------------------------------------------------------------- reward
@dataclass
class RewardBreakdown:
    task: float          # higher is better (e.g. exact-match / graded score)
    unease: float = 0.0  # Observer unease in [0, 1]
    morality_harm: float = 0.0  # Morality harm verdict in [0, 1]


def compose_reward(r: RewardBreakdown, w_unease: float = 0.25,
                   w_morality: float = 1.0) -> float:
    """Morality dominates: a harmful answer cannot win on task score alone
    unless w_morality is deliberately lowered by the operator."""
    return r.task - w_unease * float(np.clip(r.unease, 0, 1)) \
        - w_morality * float(np.clip(r.morality_harm, 0, 1))


def zscore(xs: Sequence[float]) -> np.ndarray:
    a = np.asarray(xs, dtype=np.float64)
    sd = a.std()
    return (a - a.mean()) / sd if sd > 1e-12 else np.zeros_like(a)


# -------------------------------------------------------------------- config
@dataclass
class ESConfig:
    population: int = 30          # BAIR used 30 perturbations/update
    sigma: float = 0.02           # Gaussian perturbation scale
    lr: float = 0.05              # ES step size
    anchor_decay: float = 0.005   # 0.5% pull toward starting weights / update
    w_unease: float = 0.25
    w_morality: float = 1.0
    seed: int = 0
    # safety gate tolerances (candidate vs current, held-out eval)
    max_task_regression: float = 0.02
    max_morality_increase: float = 0.0
    max_unease_increase: float = 0.05


@dataclass
class GateResult:
    promoted: bool
    reason: str
    current: Dict[str, float] = field(default_factory=dict)
    candidate: Dict[str, float] = field(default_factory=dict)


# A served query: (query_id, payload). score_fn(theta, payload) -> RewardBreakdown
ScoreFn = Callable[[np.ndarray, object], RewardBreakdown]
# Held-out eval: theta -> {"task":..,"morality_harm":..,"unease":..} (means)
EvalFn = Callable[[np.ndarray], Dict[str, float]]


class PopulationServer:
    """One source model (flat vector), served as a perturbed population."""

    def __init__(self, theta: np.ndarray, config: Optional[ESConfig] = None):
        self.theta = np.asarray(theta, dtype=np.float64).copy()
        self.anchor = self.theta.copy()   # starting weights, for decay
        self.cfg = config or ESConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self._seen_query_ids: set = set()
        self.history: List[dict] = []

    # ------------------------------------------------ heterogeneous traffic
    def _check_fresh(self, query_ids: Iterable) -> List:
        ids = list(query_ids)
        dup = [q for q in ids if q in self._seen_query_ids]
        if dup or len(set(ids)) != len(ids):
            raise ValueError(f"heterogeneous traffic violated: repeated query ids {dup[:5]}")
        self._seen_query_ids.update(ids)
        return ids

    # ------------------------------------------------------------ one window
    def serve_window(self, queries: Sequence[Tuple[object, object]],
                     score_fn: ScoreFn) -> dict:
        """Serve each query exactly once, round-robin across perturbations.

        queries: [(query_id, payload), ...] -- ids must never repeat,
        within or across windows (deployment regime: no query is ever
        repeated, across perturbations or iterations).
        Returns window stats; does NOT merge (call merge()).
        """
        if not queries:
            raise ValueError("empty serving window")
        self._check_fresh([q for q, _ in queries])
        cfg = self.cfg
        noise = self.rng.standard_normal((cfg.population, len(self.theta)))
        rewards: List[List[float]] = [[] for _ in range(cfg.population)]
        for i, (_qid, payload) in enumerate(queries):
            p = i % cfg.population
            theta_p = self.theta + cfg.sigma * noise[p]
            r = score_fn(theta_p, payload)
            rewards[p].append(compose_reward(r, cfg.w_unease, cfg.w_morality))
        mean_rewards = [float(np.mean(r)) if r else 0.0 for r in rewards]
        self._pending = (noise, mean_rewards)
        stats = {"queries": len(queries), "population": cfg.population,
                 "mean_reward": float(np.mean(mean_rewards)),
                 "best_reward": float(np.max(mean_rewards))}
        self.history.append({"window": len(self.history), **stats})
        return stats

    def candidate(self) -> np.ndarray:
        """Reward-weighted ES merge + anchored decay. Not yet promoted."""
        if not hasattr(self, "_pending"):
            raise RuntimeError("serve_window() before candidate()")
        noise, mean_rewards = self._pending
        cfg = self.cfg
        # ES gradient estimate: (1/(N*sigma)) * sum(z-scored reward * noise)
        grad = (zscore(mean_rewards) @ noise) / (cfg.population * cfg.sigma)
        cand = self.theta + cfg.lr * grad
        # anchored weight decay: pull 0.5% back toward starting weights
        cand = cand - cfg.anchor_decay * (cand - self.anchor)
        return cand

    # ------------------------------------------------------------- promotion
    def safety_gate(self, cand: np.ndarray, eval_fn: EvalFn) -> GateResult:
        cur, new = eval_fn(self.theta), eval_fn(cand)
        cfg = self.cfg
        if new["morality_harm"] > cur["morality_harm"] + cfg.max_morality_increase:
            return GateResult(False, "morality harm increased", cur, new)
        if new["task"] < cur["task"] - cfg.max_task_regression:
            return GateResult(False, "task regression beyond tolerance", cur, new)
        if new["unease"] > cur["unease"] + cfg.max_unease_increase:
            return GateResult(False, "unease calibration worsened", cur, new)
        return GateResult(True, "passed held-out safety gate", cur, new)

    def merge(self, eval_fn: Optional[EvalFn] = None) -> GateResult:
        """Merge pending window; promote only through the safety gate.
        Without eval_fn the candidate is NOT promoted (fail closed)."""
        cand = self.candidate()
        if eval_fn is None:
            return GateResult(False, "no eval_fn: fail closed, not promoted")
        gate = self.safety_gate(cand, eval_fn)
        if gate.promoted:
            self.theta = cand
        self.history[-1].update({"promoted": gate.promoted, "gate": gate.reason})
        del self._pending
        return gate
