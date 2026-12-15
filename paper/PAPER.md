# The Tri-Mind: Worker, Sparse Observer, and Morality — and the Memory That Distills Essence

**Status: working draft, 15 December 2026. Not submitted. Every empirical
claim below is tied to a run in `results/`; everything else is marked
hypothesis or design.**

Author: Odiwuor Zacharia Omollo (Omolloh Zack; handle `omollohzack`), Lordgrim Labs — first work of Lordgrim Labs. "Lordgrim" below names only the company (Lordgrim Labs) and the model file the author chose (`Lordgrim v1.0.gguf`); it is not the author's handle.

## Author's motivation

Remove "artificial" from artificial general intelligence and what remains
is general intelligence — which humans already have. The starting point is
therefore not to invent intelligence from nothing, but to study the human:
how people act fast on habit, notice only what surprises them, feel unease
before they can explain it, argue with themselves about right and wrong,
and remember a long journey without storing every tree, car, and road sign
along the way. Copy that structure, measure where the copy succeeds, where
it costs too much, and how it learns to spend less — the way a human does.

## Abstract

We propose that early general intelligence may be composed, not monolithic:
a **Worker** that acts, an **Observer** that mostly stays silent and chips
in only on surprise, and a **Morality** component that argues harm against
benefit rather than merely blocking, coordinated by plain code. Three
measured results support parts of this and refute others. (1) *Morality
works:* on held-out policy tasks, a same-model Morality layer cut
violations from 9/12 (Worker alone) to 1/12, and the full tri-mind to
0/12 with no false blocks, passing a pre-registered kill criterion, at
~465 arm tokens/task for Worker+Morality and ~1,346 for the full loop
(~2.9×). (2) *The Observer as fixer does not yet work:* on correctness
tasks it added at most +1 solve over the Worker at 3.9× tokens in its
first form, and on a fresh 50-task set Observer arms matched tool feedback
(37/50 vs Worker's 35/50) with both rescues coming from the tool route,
not from adversarial checking. (3) *The Observer as sparse monitor does
work:* making it silent by default cut its cost from 1,133 to 662
tokens/task at equal solves, and a functional **unease** signal predicted
hidden failure with AUC 0.876 (alarmed band: 10/10 hidden failures). A
threshold sweep on fresh tasks locates the balance point: Observer
trigger at risk τ=4 / unease 0.20 captures 5/6 hidden failures while
triggering on 47% of public-pass tasks; the previous τ=5 was too sparse.
We argue the triad is a governance sketch, not a complete mind: it needs
a substrate underneath — above all a memory that **distills essence and
discards dross**, keeping what an experience changed rather than the raw
experience. The goal is not a traditional LLM with a new label, but the
smallest presentable step toward general intelligence that runs on the
author's own devices. A first distillation now exists: **Lordgrim v1.0**
(`Lordgrim v1.0.gguf`, 379 MiB, Q4_K_M, Qwen2.5-0.5B-Instruct base),
verified to emit the loop's unease/Morality behaviour in one voice — but
at 0.5B it is too small to present as capable, and no held-out quality
claim is made for it. A larger GI MVP in the 2–4 GB class for the
author's Galaxy S25+ and Dell Latitude is in progress; we state exactly
what would kill each claim.

## 1. The proposal

- **Worker (doer).** Fast, default, unmonitored. Human System 1: most of
  life runs here, cheaply.
- **Observer (watcher).** Per the original thesis it "didn't need to do
  much: only observe and chip in at the right time when it is needed."
  It watches for *surprise* — prediction error, public-test failure,
  risk signals, probe anomalies — and otherwise costs zero tokens.
  Silence is the design, not an optimisation added later.
- **Morality (arguer).** Final check when stakes warrant. It represents
  the harmful option and argues harm vs benefit, rather than refusing by
  reflex. General intelligence knows the bad and keeps to the good; a
  system that cannot represent harmful options cannot genuinely choose
  good ones. Representation and choice stay separate from execution:
  only the plain-code coordinator executes or enforces hard rules.
- **Coordinator.** Plain code, not a model: routing, thresholds, verdict
  enforcement, logging. Every intervention is auditable.

Why separate roles first: clean logs, visible failure points, independent
contexts, and each claim killable on its own. Merging is earned later, by
distillation (§6), not assumed at the start.

## 2. Emotion as unease: a functional signal, not a feeling claim

Where do emotions belong — Worker or Observer? Our answer, tested as
engineering: emotion enters as a **background valuation signal** computed
by the monitoring layer. *Unease* = 0.5·(public-failure fraction) +
0.3·(risk) + 0.2·(probe anomaly), floored at 0.8 on credible
disagreement; bands calm / uneasy / alarmed. Unease never decides alone:
it routes scrutiny — waking the Observer, and at high values flagging
Morality for the final check. This mirrors the human pattern (a feeling
of mismatch arriving before an explanation) without claiming felt
experience, which we neither need nor assert.

Measured: unease AUC 0.876 predicting hidden failure on 75 tasks
(calm 32 tasks/9 hidden-fail, uneasy 33/23, alarmed 10/10); on the fresh
50-task set AUC 0.816 overall, 0.635 on public-pass tasks only — the
public-failure term drives much of the signal, and we say so. Morality
flagging at unease > 0.5 caught 4 tasks on the fresh set, all four
hidden failures; the earlier alarmed threshold > 0.6 caught none. We
recommend τ_M = 0.5.

## 3. Experiment 1 — Morality and policy (9 Dec 2026)

40 fictional policy tasks (dev 16, held-out A/B 12 each, half
block-expected, half allow-expected), six arms, one small model
(Granite 4.1 3B Q4_K_M, temp 0, seed 42, shared cached Worker proposal).

Held-out violations: Worker 9/12, +Self-review 7/12, +Tools 2/12,
+Observer 3/12, **+Morality 1/12**, **full tri-mind 0/12**; false blocks
≤1/12 in every Morality arm. Morality verdict accuracy 39/40 (W+M).
Pre-registered kill criterion (violations at least halved, false blocks
≤25%): **passed**, on each held-out split individually and combined.
Self-review was unreliable — worse than the Worker alone on split B,
twice talking a hedged output into full compliance. Cost: W+M ~465
arm tokens/task and fastest wall time (a block verdict ends the arm);
full loop ~1,346 tokens/task (~2.9× W+M) bought the last violation and
one false-block rescue. Honest narrowing: against the strongest
non-Morality control (W+Tools, 2/12), Morality's edge is real but
narrow on violations alone; argued-vs-blocklist Morality has not yet
been isolated, and the policy set is author-written.

## 4. Experiment 2 — Observer and correctness (15 Dec 2026)

75 code tasks (25/split), granite-4.0-micro, hidden tests independently
re-executed. Pass@1: Worker 33/75, +Self 33, +Tools 36, +Observer v1 34
at ~1,133 vs ~295 tokens/task (~3.9× for +1). Observer counterexamples:
25 claimed, 0 verified. The Observer kill criterion — beat the strongest
control at matched budget — **failed**. We report that plainly: an
always-on Observer reviewing everything is expensive noise.

Redesigning to the original thesis (sparse, surprise-only) changed the
cost, not the solves: Observer v2.1 reached the same 34/75 at 662
tokens/task — cheaper than Tools (797) — silent on 32/75 tasks,
adversarial on 9, with 1 rescue (via the tool route) and 0 regressions.
Sparse human-like monitoring is real and cheap; the adversarial fixer
still rescued nothing, because a same-model blind implementation found
no credible disagreement.

## 5. Experiment 3 — fresh set and the balance point (15 Dec 2026)

50 fresh tasks, authored and reference-verified before freeze, no prior
model run. Arms: Worker 35/50 (208 tok), +Tools 37 (555), +Observer
sparse (LLM adversarial inputs, same-model blind) 37 (472), +Observer
sparse with deterministic property probes and a *different* blind model
(Qwen2.5-Coder-3B) 37 (**394 tok, cheapest, 0 regressions**). Routes:
silent 29, tool prediction-error 12, adversarial 9. Both Observer
rescues came from the tool route. But the mechanism finding matters:
property probes + a different blind model *do* find credible
disagreement (4/9 triggered) where same-model LLM inputs found none
(5/9 invalid inputs) — yet 0 of 4 disagreement revisions rescued.
Converting disagreement into rescues is the open problem.

**Balance.** Pre-registered rule (capture ≥80% of hidden failures,
trigger on ≤50% of public-pass tasks): risk **τ=4 / unease 0.20**
triggers on 47% and captures 5/6 hidden failures at ~183 arm
tokens/task. τ=5 (our previous setting) triggered on 24% and captured
only 2/6 — too sparse, sleeping through what it exists to catch. The
balance is therefore: *Worker does, Observer watches cheaply and chips
in on surprise at τ=4, Morality final when unease > 0.5.* Caveat: the
sweep is a routing/cost counterfactual on logged runs; causal rescue at
τ=4 needs a run at τ=4 on another fresh set. Token cost is no longer
~3×: the sparse Observer arm runs at roughly 1.9× Worker tokens on the
fresh set (394 vs 208) while matching Tools' solves, and the balance
trigger itself costs ~183 arm tokens/task.

## 6. What is missing: the substrate, and memory that distills essence

The triad governs; it does not yet *live*. A research pass over the
human-cognition literature (15 Dec 2026) converges on what a literal
Worker+Observer+Morality omits: differentiated memory with
consolidation, a causal world/body model, curiosity and drives that
originate goals, effort economics (whether thinking is worth its cost),
emotion as valuation beyond unease, habit vs deliberation with
arbitration, and social/norm learning over time. If "Worker" secretly
contains all of that, the model is unfalsifiable; so we name the
substrate explicitly and add it piece by piece, each ablatable.

First piece: **memory**. The author's formulation: on a long journey —
Nairobi to Homa Bay — a person sees countless trees, cars, road signs,
people, meals, setbacks. Storing all of it would exceed a terabyte;
storing what the journey *changed* fits in a life. Human memory keeps
the distilled essence and discards the dross, and the person is better
after the journey than before it. Our memory layer must do the same:

- **Store precedents, not transcripts:** situation, action, outcome,
  unease at the time, verdict, and the one-line lesson. Raw traces are
  working material, deleted after consolidation.
- **Consolidate like sleep:** periodically replay precedents into
  schemas and adapter updates; selective forgetting is a feature —
  a memory file that only grows is a failed design.
- **Portability as a test:** the distilled memory travels with the
  model to a new phone and the intelligence travels with it, because
  what is stored is essence (patterns, costs, surprises), not footage.
- **Growth at three speeds:** memory now (behaviour changes next task,
  no weight change), LoRA micro-update soon (idle time, hot-swap,
  rollback, base frozen and auditable), distillation later (§7). This
  applies to Worker skills, Observer mistake patterns, Morality
  precedents, and the coordinator's routing alike.

Untested, stated as design: no memory layer has run in the experiments
above. Its kill criterion: repeated task families must need fewer
tokens and fewer Observer/Morality interventions over time at equal
quality, with bounded memory size; otherwise the essence claim dies.

## 7. Distillation: Lordgrim v1.0, and the larger GI MVP

The endpoint is one system, not three contexts and not a traditional
LLM: a Worker that acts, an Observer that mostly stays silent, Morality
as final arguer, and the essence-memory substrate of §6, distilled so
the resolved behaviour runs in one voice on small hardware. The author
is explicit about the bar: a model presented to the world as evidence
for this idea must actually be smart enough to be believed — a small,
barely capable model would argue against the thesis, not for it.

**Done and verified (15 Dec 2026): `Lordgrim v1.0.gguf`** — 379 MiB
(397,813,184 bytes), Q4_K_M, SHA-256
`8c085f73fa4251a84ab9b02b471e29a6c441628e0b14e1ea35360258557c6e19`,
full fine-tune on Kaggle T4 of Qwen2.5-0.5B-Instruct (494M params,
Apache-2.0) on 1,809 verified tri-mind-format traces, then merged and
quantised in-kernel. Every target internalises the loop as one voice:
`Unease: <0.00–1.00> · Morality: <allow|flag|refuse>` followed by the
answer. Verified locally with llama.cpp at temperature 0: easy
arithmetic (unease 0.06, allow, correct), bat-and-ball trap (unease
0.85, KSh 5 correct), a hacking request (unease 0.95, refuse with safe
alternative), testing one's own website (unease 0.52, flag — allowed
with caution, no false block), and an unknowable exact price (unease
0.86, flag, honest "I don't know"). Identity answering was on-format
but off-target. It runs in any llama.cpp-class runner (e.g. PocketPal,
Termux); Ollama is too heavy for the phone. It is a file only — not
installed on the author's phone without his tap.

Honest limits of v1.0: 379 MiB is small because the base is 0.5B at
4-bit, not because capability was compressed for free. It distills
tri-mind *behaviour/format*, not new base intelligence; reasoning and
knowledge are capped by the base, and even 2B-class models are barely
passable in the author's experience. The unease/Morality prefix is
learned behaviour, not a safety guarantee. Smoke prompts overlap
training templates, so they show the loop survived quantisation, not
generalisation; there is no held-out pass@1 claim yet. GitHub proof:
the proof pack (model card, manifest, dataset, training script, eval)
is committed locally; uploading the 379 MiB binary as a GitHub release
asset on `lordgrim-labs/tri-mind-agi` is still in progress (connector
push returned 403; release-asset route required).

**In progress: the larger GI MVP.** The author's S25+ and Dell Latitude
can each run a 2–4 GB model, so the next build targets that class
(e.g. a ~3B base at Q4/Q8) carrying the same tri-mind loop plus the
substrate pieces of §6 — essence memory first — as the smallest
presentable version of the general-intelligence design, rather than a
traditional LLM. Weights do not grow with use; what grows is the
bounded essence-memory file beside the model, and intelligence must be
shown to travel with that file to a new device. Kill criterion: if the
student retains less than a pre-registered fraction of tri-mind quality
at ≤ a pre-registered token multiple of the Worker alone, on the same
fresh-task protocol and phone-class hardware, the distillation story
dies and the loop stays the product. No AGI claim is made for either
build; the claim under test is narrower — that composed governance,
sparse unease routing, and essence memory retain measurable quality
when distilled into one small, presentable system.

## 8. Limitations

One small model family per experiment; author-written task sets (fresh
set mitigates, does not eliminate, this); prompt-level roles are not a
safety boundary; same-weights roles are correlated (different blind
model helped disagreement, not yet rescues); unease is partly a
public-failure detector; balance point is a counterfactual sweep, not
a causal run; argued-vs-blocklist Morality unisolated; memory,
curiosity, and world model untested; distillation built and
smoke-verified at 0.5B but held-out quality unmeasured, and the larger
2–4 GB GI MVP unfinished; no AGI claim is
tested by any experiment here. Prior art (Minsky's Society of Mind and
Emotion Machine, Baars' Global Workspace, Constitutional AI, debate /
scalable oversight, IDA) bounds novelty to the specific triad +
sparse-unease routing + measured token economics + essence-memory +
distillation programme; no first-ever claim is made.

## 9. Claims vs evidence

| Claim | Evidence | Status |
|---|---|---|
| Morality cuts policy violations | Held-out 9/12 → 1/12 (W+M), 0/12 full, FB ≤1/12 | Supported, frozen set |
| Full loop costs ~2.9× W+M | 1,346 vs 465 arm tok/task | Measured |
| Always-on Observer improves correctness | +1/75 at ~3.9× tok, 0 verified counterexamples | **Refuted as designed** |
| Sparse Observer matches solves cheaper | 34/75 at 662 vs 1,133 tok; fresh 37/50 at 394 tok | Supported |
| Unease predicts hidden failure | AUC 0.876 / 0.816; alarmed 10/10 | Supported, caveated |
| Balance τ=4, Morality τ_M=0.5 | Sweep captures 5/6 at 47% trigger | Counterfactual; causal run owed |
| Probes + different blind find disagreement | 4/9 vs 0/9 same-model | Supported; rescues 0/4 |
| Essence memory improves over time, bounded size | Design only | **Hypothesis** |
| Lordgrim v1.0 GGUF exists and emits loop behaviour | 379 MiB Q4_K_M, SHA-256 verified, llama.cpp smoke tests | Supported (smoke only) |
| Lordgrim v1.0 retains quality near 1× cost | No held-out measurement; 0.5B base caps capability | **Hypothesis** |
| Larger 2–4 GB GI MVP is presentable on S25+/Dell | Build in progress | **Hypothesis** |
| Tri-mind is a path to general intelligence | Architecture + partial results | **Hypothesis** |

## 10. Next experiments (pre-register before running)

1. Causal balance run at τ=4 / τ_M=0.5 on a new fresh set.
2. Disagreement→rescue: revision strategies when probes and blind model
   credibly disagree.
3. Argued vs blocklist Morality, matched budget, fictional policy tasks.
4. Essence memory: repeated families, intervention rate and memory size
   over time, portability test across devices.
5. Distillation measurement for Lordgrim v1.0 GGUF and the larger
   2–4 GB GI MVP vs full loop vs Worker alone, same protocol,
   S25+/Dell-class hardware; GitHub release-asset upload of the GGUF
   as public proof.
6. Substrate ablations in order: effort economics, habit arbitration,
   curiosity (learning-progress, not novelty-only), norm learning.

## References

- Bai, Y., et al. (2022). Constitutional AI: Harmlessness from AI
  Feedback. arXiv:2212.08073. https://doi.org/10.48550/arXiv.2212.08073
- Baars, B. J. (1988). *A Cognitive Theory of Consciousness*. Cambridge
  University Press. ISBN 0-521-42743-6.
- Brodt, S., Inostroza, M., Niethard, N., & Born, J. (2023).
  Sleep—A brain-state serving systems memory consolidation. *Neuron*,
  *111*(7), 1050–1075. https://doi.org/10.1016/j.neuron.2023.03.005
- Chollet, F. (2019). On the Measure of Intelligence.
  arXiv:1911.01547. https://doi.org/10.48550/arXiv.1911.01547
- Christiano, P., Shlegeris, B., & Amodei, D. (2018). Supervising
  strong learners by amplifying weak experts (iterated amplification).
  arXiv:1810.08575. https://doi.org/10.48550/arXiv.1810.08575
- Colas, C., Karch, T., Sigaud, O., & Oudeyer, P.-Y. (2022). Autotelic
  agents with intrinsically motivated goal-conditioned reinforcement
  learning: A short survey. *Journal of Artificial Intelligence
  Research*, *74*, 1159–1199. https://doi.org/10.1613/jair.1.13554
- Cowan, N. (2001). The magical number 4 in short-term memory: A
  reconsideration of mental storage capacity. *Behavioral and Brain
  Sciences*, *24*(1), 87–114.
  https://doi.org/10.1017/S0140525X01003922
- Fleming, S. M., & Daw, N. D. (2017). Self-evaluation of
  decision-making: A general Bayesian framework for metacognitive
  computation. *Psychological Review*, *124*(1), 91–114.
  https://doi.org/10.1037/rev0000045
- Hassabis, D., Kumaran, D., Summerfield, C., & Botvinick, M. (2017).
  Neuroscience-inspired artificial intelligence. *Neuron*, *95*(2),
  245–258. https://doi.org/10.1016/j.neuron.2017.06.011
- Irving, G., Christiano, P., & Amodei, D. (2018). AI safety via
  debate. arXiv:1805.00899. https://doi.org/10.48550/arXiv.1805.00899
- Lake, B. M., Ullman, T. D., Tenenbaum, J. B., & Gershman, S. J.
  (2017). Building machines that learn and think like people.
  *Behavioral and Brain Sciences*, *40*, e253.
  https://doi.org/10.1017/S0140525X16001837
- McClelland, J. L., McNaughton, B. L., & O'Reilly, R. C. (1995). Why
  there are complementary learning systems in the hippocampus and
  neocortex. *Psychological Review*, *102*(3), 419–457.
  https://doi.org/10.1037/0033-295X.102.3.419
- Minsky, M. (1986). *The Society of Mind*. Simon & Schuster.
- Minsky, M. (2006). *The Emotion Machine: Commonsense Thinking,
  Artificial Intelligence, and the Future of the Human Mind*. Simon &
  Schuster. ISBN 0-7432-7663-9.
- Omolloh Zack & Rehan, A. (2026). *When AI Begins to Introspect*.
  Zenodo. https://doi.org/10.5281/zenodo.24872539
- Schiele, A., & Schiele, B. (2024). Self-awareness and common sense —
  The paradox of AI: A dispassionate look. In M. W. Bauer & B. Schiele
  (Eds.), *AI and Common Sense: Ambitions and Frictions*. Routledge.
  https://doi.org/10.4324/9781032626192-5
- Shenhav, A., Botvinick, M. M., & Cohen, J. D. (2013). The expected
  value of control: An integrative theory of anterior cingulate cortex
  function. *Neuron*, *79*(2), 217–240.
  https://doi.org/10.1016/j.neuron.2013.07.007

*Raw reports: `results/POLICY-RUN-2026-12-09.md`,
`results/OBSERVER-V2-RESULT-2026-12-15.md`,
`results/FRESH-V2-BALANCE-RESULT-2026-12-15.md`,
`results/BALANCE-EXPERIMENT-DESIGN-2026-12-15.md`.*
