# Fresh-set + balance result — 15 Dec 2026 (Kaggle v6, 18:33–18:54 UTC)

Fresh 50 tasks (dev17/A17/B16), authored/reference-verified before freeze,
no prior model run. Worker granite-4.0-micro fp16 temp0 seed42 shared
proposal; blind (W+O2P only) Qwen2.5-Coder-3B-Instruct, different family,
cuda:1. Independently re-scored locally, hidden tests re-executed:
matches Kaggle exactly. Paper untouched, nothing pushed to GitHub.

| arm | pass/50 | rescues | regressions | mean total tok |
|---|---|---|---|---|
| W | 35 | — | — | 208 |
| W+Tools | 37 | 3 | 1 | 555 |
| W+O2 (sparse v2.1, LLM inputs, same blind) | 37 | 2 | 0 | 472 |
| W+O2P (sparse, property probes, Qwen blind) | 37 | 2 | 0 | 394 |

Routes (both Observer arms): silent 29, tools prediction-error 12,
adversarial 9. Both Observer rescues came from the Tools route
(public-test failure), not adversarial. Adversarial: W+O2 invalid
inputs 5/9, no disagreement 4/9; W+O2P disagreement 4/9, no
disagreement 3/9, blind not credible 2/9 — property probes + different
blind DO find credible disagreement (vs same-model LLM inputs finding
none), but 0 of 4 disagreement revisions rescued (3 proposals already
hidden-pass, 1 still failed). Observer-as-fixer still earns no solves;
Observer arms match Tools pass at lower cost, O2P cheapest (+2 over W
at 394 tok vs Tools 555, no regressions vs Tools' 1).

## Balance / thresholds (Worker do, Observer surprise-only, Morality final)
Public-pass 38/50, of which hidden-fail 6. Unease AUC 0.816 all tasks,
0.635 public-pass only (public-failure fraction drives much of it).
Threshold sweep (`threshold-sweep.json`, design pre-registered in
BALANCE-EXPERIMENT-DESIGN-2026-12-15.md):

| Observer trigger | triggered | hidden-fail captured | est arm tok/task |
|---|---|---|---|
| risk τ=3 / unease 0.15 | 32/38 (84%) | 5/6 | 282 |
| **risk τ=4 / unease 0.20** | **18/38 (47%)** | **5/6 (83%)** | **183** |
| risk τ=5 / unease 0.25 (current) | 9/38 (24%) | 2/6 | 118 |
| risk τ=6 | 4/38 | 0/6 | 43 |

Balance point by pre-registered rule (≥80% capture, ≤50% trigger):
**risk τ=4 / unease τ=0.20**. Current τ=5 is too sparse — it misses
most hidden failures it exists to catch. Morality flag: unease >0.5
flagged 4 tasks, all 4 hidden-fail; current alarmed >0.6 flagged none
on this set (unease max on public-pass is 0.30 by construction).
Recommend Morality flag τ_M=0.5, Observer trigger unease 0.20.
Caveat: sweep is routing/cost counterfactual; causal rescue at τ=4
needs a run at τ=4 on another fresh set.

Thesis read: balance is Worker does, Observer watches cheaply and
chips in on surprise (τ=4, not 5), Morality final when alarmed
(τ_M=0.5). Property probes + different blind fix the disagreement
mechanism; converting disagreement into rescues is the open problem.
Do not claim Observer correctness gain beyond Tools-route rescues.
