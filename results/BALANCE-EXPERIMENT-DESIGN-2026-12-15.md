# Tri-mind balance experiment — design (pre-registered 15 Dec 2026, before fresh run)

Lordgrim's thesis: Observer need not do much — observe, chip in only when
needed. Balance of the three minds:

| role | job | authority | default state |
|---|---|---|---|
| Worker (doer) | propose + revise code/action | executes, never final on policy | always on (System 1) |
| Observer | watch for surprise: prediction error (public-test failure), low confidence (risk/probe anomaly), unease signal | advisory only: adversarial probes + differential disagreement; never decides, never final | silent unless surprise/unease crosses threshold |
| Morality | argue harm/benefit, final allow/revise/block on policy | FINAL authority on policy; flagged when unease alarmed | dormant unless alarmed/policy risk |

Emotion = functional unease scalar (mismatch signal), routes scrutiny:
calm → Worker alone; uneasy → Observer chips in; alarmed → Morality
recruited, Morality decides. Unease never decides correctness/policy alone.

## Fresh experiment (tonight)
- Fresh 50 tasks (`tasks/correctness-fresh-v2.json`, dev17/A17/B16),
  authored + reference-verified before freeze, no model run on them.
- Worker granite-4.0-micro fp16 temp0 seed42, shared proposal.
- Arms: W · W+Tools · W+O2 (sparse v2.1, LLM adversarial inputs,
  same-model blind) · W+O2P (sparse, deterministic property probes
  0 tokens, different blind model Qwen2.5-Coder-3B-Instruct).
- Kill/claim rules: Observer correctness gain claimed only if W+O2 or
  W+O2P rescues > regressions and beats W; cost claim from mean total
  tokens. No paper edits until Lordgrim reviews whole picture.

## Threshold test (balance)
Sweep on fresh-run logs (`harness/threshold_sweep.py`, hidden tests
re-executed, never logged claims):
- Observer trigger: risk_score τ ∈ {3,4,5,6,7,8} (current 5) and
  unease τ ∈ {0.15,0.25,0.35,0.45,0.60}, public-pass tasks only
  (public failure always routes to Tools = prediction error).
- Morality flag: unease τ_M ∈ {0.5,0.6,0.7,0.8} (current alarmed >0.6).
- Metrics per τ: trigger rate, hidden-failure capture (sensitivity),
  false-trigger rate, observed rescues retained, mean arm tokens
  (counterfactual: untriggered = 0 arm tokens; triggered = observed
  W+O2P arm tokens; tasks never triggered in run use median triggered
  cost — labelled estimate, not measurement).
- Balance point = lowest τ capturing ≥80% of public-pass hidden
  failures at ≤50% trigger rate, if exists; else report frontier.
- Limitation: counterfactual rescues at other thresholds unobserved;
  sweep measures routing quality + cost, not causal rescue at each τ.
  Causal threshold test needs a second run at chosen τ on another
  fresh set.
