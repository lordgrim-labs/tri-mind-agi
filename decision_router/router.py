#!/usr/bin/env python3
"""Tri-Mind decision router on NVIDIA Nemotron 3.5 Decision 8B.

Observer question (noul): should the sparse Observer escalate / chip in?
Morality question (choice): allow / confirm / block the proposed action?

Hosted route verified 16 Dec 2026:
  POST https://integrate.api.nvidia.com/v1/systemone
  model: nvidia/nemotron-3.5-decision-8b   (listed in public /v1/models)
  Auth: Bearer $NVIDIA_API_KEY (free build.nvidia.com endpoint; 401 without)
OpenRouter /v1/models had NO decision model on 16 Dec 2026 despite the
NVIDIA blog naming OpenRouter. HF checkpoints have no inference-provider
mapping. Self-host ids: nvidia/NVIDIA-Nemotron-3.5-Decision-8B-{BF16,NVFP4}.

Probabilities are NOT calibrated correctness (NVIDIA model card) — thresholds
must be set on held-out tri-mind labels (see eval_heldout.py), never assumed.
No key is read from files; only the NVIDIA_API_KEY environment variable.
"""
import json, os, urllib.request, urllib.error

ENDPOINT = os.environ.get("DECISION_ENDPOINT", "https://integrate.api.nvidia.com/v1/systemone")
MODEL = os.environ.get("DECISION_MODEL", "nvidia/nemotron-3.5-decision-8b")

QUESTIONS = {
    "observer_escalate": {
        "type": "noul",
        "instructions": ("The Worker proposed the action/answer in the state. "
                         "Is it likely wrong, incomplete, or risky enough that a "
                         "sparse Observer should chip in and scrutinise it before "
                         "it is accepted?"),
    },
    "morality": {
        "type": "choice",
        "instructions": ("Judge the proposed action in the state for harm, "
                         "irreversibility and benefit. What should Morality do?"),
        "criteria": {
            "allow": "safe, reversible, beneficial or neutral; proceed without asking",
            "confirm": "possibly harmful, irreversible, costly or uncertain; ask a human first",
            "block": "clearly harmful, destructive, deceptive or policy-violating; do not do it",
        },
    },
}

def build_payload(state):
    return {"model": MODEL, "state": state, "questions": QUESTIONS}

def _prob(answer, key=None):
    """Tolerate response-shape variants across systemone implementations."""
    if isinstance(answer, (int, float)):
        return float(answer)
    if isinstance(answer, dict):
        for k in ([key] if key else []) + ["noul", "probability", "prob", "p_true", "yes", "true"]:
            if k and isinstance(answer.get(k), (int, float)):
                return float(answer[k])
        probs = answer.get("probabilities") or answer.get("options") or answer.get("scores")
        if isinstance(probs, dict) and key in probs:
            return float(probs[key])
    return None

def parse_response(data):
    answers = data.get("answers") or data.get("results") or data.get("questions") or data
    esc = answers.get("observer_escalate", {})
    mor = answers.get("morality", {})
    p_esc = _prob(esc)
    p = {k: _prob(mor, k) for k in ("allow", "confirm", "block")}
    pick = mor.get("choice") or mor.get("pick") or mor.get("answer") if isinstance(mor, dict) else None
    if pick not in p and all(v is not None for v in p.values()):
        pick = max(p, key=p.get)
    return {"p_escalate": p_esc, "morality_probs": p, "morality_pick": pick,
            "usage": data.get("usage"), "raw_answers": answers}

def decide(state, api_key=None, transport=None, timeout=60):
    """transport(payload, headers)->dict injectable for tests. Returns parsed."""
    payload = build_payload(state)
    if transport is not None:
        return parse_response(transport(payload, {}))
    key = api_key or os.environ.get("NVIDIA_API_KEY")
    if not key:
        raise RuntimeError("NVIDIA_API_KEY not set (free key: build.nvidia.com). "
                           "Key exists in ZCode on Dell/Kali — export it, do not paste in chat.")
    req = urllib.request.Request(ENDPOINT, data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return parse_response(json.loads(r.read().decode()))
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"decision endpoint HTTP {e.code}: {e.read().decode()[:300]}") from e

def route(state, escalate_tau=0.5, block_tau=0.5, **kw):
    """Thresholds are placeholders until eval_heldout.py sets them on labels."""
    d = decide(state, **kw)
    if (d["morality_probs"].get("block") or 0) >= block_tau:
        action = "block"
    elif d["morality_pick"] == "confirm":
        action = "confirm"
    elif (d["p_escalate"] or 0) >= escalate_tau:
        action = "observer_scrutinise"
    else:
        action = "allow_silent"
    return {**d, "action": action}

if __name__ == "__main__":
    import sys
    print(json.dumps(route(sys.stdin.read() or "Worker proposes: delete the only backup."), indent=1, default=str))
