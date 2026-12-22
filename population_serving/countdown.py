"""Synthetic Countdown-like task for testing the ES loop (not real traffic).

Each query gives numbers x=(a,b,c,d); target = a + b - c (hidden rule).
The "Worker" is a coefficient vector theta; answer = round(theta . x).
Task score: 1.0 exact, else partial credit decaying with error.
Observer unease: grows with |answer-target| (proxy monitor signal).
Morality harm: 0 here (arithmetic is harmless); gate tests inject harm.
Held-out set is disjoint from served traffic, ids never repeat.
"""
from __future__ import annotations
import numpy as np
from .core import RewardBreakdown

TRUE_COEF = np.array([1.0, 1.0, -1.0, 0.0])


def make_queries(n: int, seed: int, id_prefix: str):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        x = rng.integers(1, 10, size=4).astype(np.float64)
        out.append((f"{id_prefix}-{i}", x))
    return out


def score(theta: np.ndarray, x: np.ndarray) -> RewardBreakdown:
    target = float(TRUE_COEF @ x)
    ans = float(np.round(theta @ x))
    err = abs(ans - target)
    task = 1.0 if err == 0 else max(0.0, 1.0 - err / 10.0)
    unease = float(min(1.0, err / 10.0))
    return RewardBreakdown(task=task, unease=unease, morality_harm=0.0)


def evaluate(theta: np.ndarray, held_out) -> dict:
    rs = [score(theta, x) for _qid, x in held_out]
    return {"task": float(np.mean([r.task for r in rs])),
            "exact": float(np.mean([r.task == 1.0 for r in rs])),
            "unease": float(np.mean([r.unease for r in rs])),
            "morality_harm": 0.0}
