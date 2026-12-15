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
  Public pass + risk score >=5 (v2.1; v2 used >=3) or probe anomaly → Observer chips in.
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

## Emotion as functional signal (Lordgrim, 15 Dec evening)
Unease = 0.5*public-failure-fraction + 0.3*min(risk,6)/6 + 0.2*probe-anomaly,
floored at 0.8 on differential disagreement. Bands calm/uneasy/alarmed;
alarmed flags Morality (recruit deliberation before action, human insula/ACC
analogue). Unease routes scrutiny, never decides alone. Test tonight:
does unease predict hidden failure in the v2 run (calibration/AUC by band)?
Note: Kaggle v4 was pushed before this logging field; unease is recomputed
post-hoc from its logged signals with this identical formula.
