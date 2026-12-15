# Observer v2 result — 15 Dec 2026 (Kaggle v4, 16:35–17:28 UTC)

Same 75 burned tasks, granite-4.0-micro, temp 0, seed 42, shared proposal.
Independently re-scored locally (hidden tests re-executed): matches Kaggle.

| arm | pass/75 | rescues | regressions | mean total tok |
|---|---|---|---|---|
| W | 33 | — | 0 | 295 |
| W+Tools | 36 | 3 | 0 | 797 |
| W+O2 | 34 | 1 | 0 | 974 |
| (W+O v1, earlier) | 34 | 1 | 0 | 1,133 |

Per split W+O2: dev 9/25, A 9/25, B 16/25 (W+Tools 11/9/16).

Routes: tools_prediction_error 34, observer_adversarial 34, silent 7.
Adversarial outcomes: invalid inputs 26/34, no disagreement 7, blind not
credible 1, disagreement revision 0. Root cause: 128-token cap truncated
long JSON input lists (49/63 observer_v2 generations unparseable) — an
implementation bug, not a thesis verdict. Trigger also not sparse enough:
34/41 public-pass tasks triggered (risk>=3 too low; probe anomaly never fired).

Emotion/unease (recomputed from logged signals, identical formula):
AUC 0.876 predicting proposal hidden failure; mean unease 0.457 (hidden
fail) vs 0.193 (pass). Bands: calm 32 tasks 9 hidden-fail, uneasy 33/23,
alarmed 10/10. Unease is a strong functional mismatch signal; alarmed
flagging Morality is justified. Caveat: unease includes public-failure
fraction, which alone predicts much of this.

Fix for v2.1 rerun tonight: <=4 short inputs, 192-token cap, sparse
trigger risk>=5 (adversarial ~9/41 public-pass). Paper untouched.

## V2.1 sparse rerun (Kaggle v5, 17:34–18:13 UTC, independently re-scored)
W 33/75 (295 tok) · W+Tools 36/75 (797) · W+O2.1 34/75 (662 tok, 1 rescue,
0 regressions). Routes: tools 34, silent 32, adversarial 9 (invalid 3,
no disagreement 6, disagreement revision 0).
Sparse human-like monitoring works on cost: 662 < Tools 797 < v2 974 <
v1 1,133, same 34 solves. But adversarial Observer still rescues nothing:
blind differential found no credible disagreement on triggered tasks.
Honest thesis read: Observer-as-monitor + unease signal (AUC 0.876,
alarmed 10/10 hidden-fail) is real and cheap; Observer-as-fixer via
same-model adversarial inputs is not yet earning solves. Morality remains
the proven lane. Next: fresh task set, stronger/different blind model or
deterministic property probes; do not claim Observer correctness gain.
