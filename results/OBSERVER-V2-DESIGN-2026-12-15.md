# Observer v2 — human-like sparse monitoring (15 Dec 2026)

Lordgrim's thesis: Observer need not do much — observe, chip in only when
needed. V1 failed because it judged every task, echoed public tests
(41/41 public-pass = "ok", never flagged the 10 hidden failures), 3.8x tokens.

## How the human version works → replication
- Fast default process (System 1 / Worker) runs unmonitored most of the time.
- Conflict/prediction-error monitor (ACC-like): surprise = large error signal
  → broadcast/intervene. Here: public-test failure → Tools feedback directly,
  no Observer LLM (ground truth beats a same-model critic).
- Metacognitive confidence: intervene when confidence is low, stay silent
  when high. Here deterministic zero-token signals: risk words in spec
  (empty/boundary/duplicate/negative/unicode/mutation/alias/raise/…),
  code smells, mutation/aliasing probes on public inputs.
  Public pass + risk score >=3 or probe anomaly → Observer chips in.
  Public pass + low risk → silence, zero arm tokens.
- Curiosity/adversarial search, not verdict: Observer generates candidate
  inputs only (<=8, <=128 tok, schema-validated arity, stringified-structure
  rejection, one retry). No verdict/patch/confidence theatre.
- Reality check by execution: blind independent implementation (spec only,
  decorrelated) must pass public tests to be a credible oracle (confidence
  gate); differential disagreement on Observer inputs is the only trigger
  to revise. Coordinator best-of by public tests (never accept worse).

## Arms rerun (same 75 burned tasks — dev rerun, NOT held-out evidence)
W · W+Tools · W+O2, shared proposal, granite-4.0-micro, temp 0, seed 42,
Kaggle preinstalled stack. Success = W+O2 >= W+Tools solves at lower mean
total tokens than W+O v1 (1,133) and ideally <= W+Tools (797); route
distribution + disagreement precision reported either way. Paper untouched.
