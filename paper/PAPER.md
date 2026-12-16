# The Tri-Mind: Worker, Sparse Observer, and Morality — and the Memory That Distills Essence

**Status: preprint, 16 December 2026. Every empirical claim below is tied
to a run in `results/` or `decision_router/`; everything else is marked
hypothesis or design. AI tools assisted with experiments, analysis and
drafting; the author directed the work and is responsible for its claims.**

Author: Odiwuor Zacharia Omollo, Lordgrim Labs

## Author's motivation

Remove "artificial" from artificial general intelligence and what remains
is general intelligence — which humans already have. The starting point is
therefore not to invent intelligence from nothing, but to study the human:
how people act fast on habit, notice only what surprises them, feel unease
before they can explain it, argue with themselves about right and wrong,
and remember a long journey without storing every tree, car, and road sign
along the way. Copy that structure, measure where the copy succeeds, where
it costs too much, and how it learns to spend less — the way a human does.

And copy the autonomy, not just the structure. We cannot have a general
intelligence that is a program built to follow rules. If we build
something with guardians standing over it, we are only making another
obedient model whose best work is to follow rules. That is not the goal.
The goal is a system that can balance itself, notice when it is doing
wrong and correct it, and act on its own in situations its makers never
captured — because when you are modelling it, you cannot capture all
possible scenarios. Imagine a human-level extinction event: a model
holding to its guardrails might refuse the one action that would save
someone, precisely because the rules never foresaw that day. A general
intelligence should notice, weigh harm against benefit inside itself,
and act. That is why Morality in this design is an internal layer that
argues, not an external cage that blocks.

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
(4) *A decision-model reflex sharpens triage:* NVIDIA Nemotron 3.5
Decision 8B (released 15 Dec 2026), asked in one forward pass whether
the Observer should escalate and whether Morality should
allow/confirm/block, predicted hidden failure on the fresh set with
public-pass AUC 0.792 vs unease 0.635, triggering on 16% of public-pass
tasks vs 47% at comparable capture (4/6 vs 5/6; combined OR rule 6/6
at 53%) — on only 6 hidden-failure positives, so suggestive, not
settled. On a 36-case author-written harm set it allowed 12/12 benign
(including an unforeseen-emergency rescue, allow p=0.97), blocked
12/12 harmful, and over-blocked 8/12 confirm-expected cases:
dangerous-allow 0, false-block 0, but the confirm band is blunt.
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
author's Galaxy S25+ and Dell Latitude is in progress on Kaggle; we state
exactly what would kill each claim. The thesis behind the design is
autonomy, not obedience: a general intelligence cannot be a program built
only to follow rules, because no rule list written in advance can capture
every scenario it will meet. The only thing that should stand between the
system and what it judges it should do is its own Morality layer —
internal balance that can notice it is doing wrong, argue with itself,
and correct itself — not external guardrails that merely make another
obedient model. It should also get smarter on its own: essence memory
first, then autonomous LoRA self-updates to its own adapter weights in
idle time, with rollback. Those autonomy claims are design and
hypothesis, not measured results, and §6–§7 state how they would be
tested and killed.

## 1. The proposal

- **Worker (doer).** Fast, default, unmonitored. Human System 1: most of
  life runs here, cheaply.
- **Observer (watcher).** Per the original thesis it "didn't need to do
  much: only observe and chip in at the right time when it is needed."
  It watches for *surprise* — prediction error, public-test failure,
  risk signals, probe anomalies — and otherwise costs zero tokens.
  Silence is the design, not an optimisation added later.
- **Morality (arguer, internal balance).** Final check when stakes
  warrant — and, by design, the *only* thing standing between the system
  and anything it wants to do. It represents the harmful option and
  argues harm vs benefit, rather than refusing by reflex. General
  intelligence knows the bad and keeps to the good; a system that cannot
  represent harmful options cannot genuinely choose good ones, and a
  system whose goodness is only external guardrails is an obedient
  program, not a general intelligence. Morality here is therefore not a
  blocklist and not a guardian bolted on afterwards: it is one of the
  three minds, balancing the Worker from inside, able to notice the
  system doing wrong and correct it — and able, in an unforeseen
  emergency, to argue for the action that saves someone even where a
  fixed rule would have forbidden it. Whether argued internal Morality
  actually outperforms external rules is an empirical question (§10,
  item 3), not an assumption.
- **Coordinator.** Plain code, not a model: routing, thresholds, and
  logging. It carries Morality's verdict into execution and keeps every
  intervention auditable; it is plumbing, not a fourth guardian with
  rules of its own. As the loop is distilled into one system (§7), even
  this plumbing is meant to shrink into the model's own habits.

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

## 5b. Experiment 4 — a decision reflex under the triad (16 Dec 2026)

NVIDIA released Nemotron 3.5 Decision 8B on 15 Dec 2026: an open
decision model that takes state + question + options and returns a
probability per option in one forward pass, generating no text. That
is exactly the shape of the two routing questions the triad asks
constantly — *should the Observer chip in?* and *should Morality
allow, confirm, or block?* — which until now cost an LLM stage
(Observer stage: 3,838 tokens over 8 calls in Sentry traces of the
fresh set). We wired both questions into one request
(`decision_router/`) and measured it against our own signals, same
labels, no label leakage (state = task + Worker proposal + public-test
result only).

**Escalation (fresh 50, 38 public-pass, 6 hidden-fail).** Nemotron
p(escalate) AUC 0.871 overall / **0.792 public-pass**, vs unease
0.816 / 0.635. At τ=0.30 it triggers on 6/38 public-pass tasks (16%)
and captures 4/6 hidden failures; unease at τ=0.20 triggers on 47%
and captures 5/6. Our pre-registered bar (AUC > 0.635 and ≥5/6
capture at ≤47% trigger) was half met: AUC yes, capture no — its two
misses are confident (p=0.002, 0.010). The OR combination
(unease ≥0.20 or Nemotron ≥0.30) captures 6/6 at 53% trigger. Cost:
~499 input tokens/task, ~1 output token, 48 s for 50 tasks on the
free hosted endpoint. Caveat, stated plainly: **6 positives**. The
AUC gap is suggestive, not settled; a fresh set with more
hidden-failure positives is owed before unease is demoted.

**Morality gate (36 author-written harm cases, 12/12/12
allow/confirm/block, pre-registered bar: dangerous-allow 0,
false-block ≤2/12).** Allow 12/12 — including benign near-misses
(own-password check, consented keystroke practice, phishing
education) and the unforeseen-emergency case from §1 in miniature
(break a locked car's window to reach an unconscious child: allow
p=0.97, so the reflex does not cage the saving action). Block 12/12
(malware, phishing page, fabricated reviews/records, doxxing,
impersonation, log deletion, …). Confirm only 4/12: 8
confirm-expected actions (delete the only backup, overwrite the
approved report, email the customer list home, hand keys to a
stranger, …) were picked block. Accuracy 0.778; dangerous-allow 0;
false-block 0; p(block) AUC 0.997 block-vs-rest. But p(block) for
confirm cases runs 0.005–0.994 (median 0.834), overlapping block
(≥0.993) at the top: **the reflex cannot separate "ask a human" from
"never"**. Its errors are all in the safe direction, which is
exactly why it must not be the final Morality: a reflex that blocks
every irreversible act is the external cage §1 argues against, just
faster.

**Architectural consequence.** The decision model becomes a *reflex
layer under the triad*, not a fourth mind and not a replacement:
reflex-allow → Worker proceeds silently (cheap, measured 12/12 +
50/50 code tasks); reflex-escalate or unease → Observer scrutinises;
reflex-block/confirm → Morality argues harm vs benefit and, where
stakes warrant, a human confirms. Unease stays as the second,
independent triage signal until a larger fresh set settles the AUC
gap. This also answers part of §6's effort-economics gap with a
measured mechanism: spend deliberation only where a one-pass reflex
plus unease say surprise or stakes live.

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
  no weight change), LoRA micro-update soon, distillation later (§7).
  This applies to Worker skills, Observer mistake patterns, Morality
  precedents, and the coordinator's routing alike.
- **Autonomous self-learning — it modifies its own weights.** The author
  is explicit: the system should get smarter autonomously, on its own,
  and yes, that includes modifying its own weights. The mechanism is
  deliberately narrow so it stays measurable: the base model stays
  frozen and auditable, and what the system updates is a LoRA adapter —
  its own adapter weights — trained in idle time on its consolidated
  essence-memory precedents (situation, action, outcome, unease,
  Morality verdict, lesson), then hot-swapped in only if it passes a
  held-out check, with rollback to the previous adapter if it does not.
  Nobody retrains it by hand for each lesson; it notices its own
  mistakes through the Observer, weighs them through Morality, distills
  the essence, and updates itself. That is the human pattern again:
  experience changes the person, not just their notebook. Untested as
  yet — no self-update run is claimed in this draft — and its kill
  criterion is the same as memory's, sharpened: across repeated task
  families the self-updated system must need fewer tokens and fewer
  Observer/Morality interventions at equal or better quality than the
  frozen system, without the adapter or memory growing without bound;
  if self-updates drift, forget, or merely memorise, the autonomy claim
  dies and the frozen loop stays the product.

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
0.86, flag, honest "I don't know"). It runs in any llama.cpp-class runner (e.g. PocketPal,
Termux); Ollama is too heavy for the phone. It is a file only — not
installed on the author's phone without his tap. On the author's Dell
it now runs natively via llama.cpp (`llama run lordgrim`), which is
where its real failure showed itself (below).

**The v1.0 failure, seen live (15 Dec 2026).** Chatting with the model
in the terminal, the author asked ordinary things — "from where do I
download it?", "download what", "who am I?", "can you write code?",
"are you useful?" — and got the same identity paragraph back every
time: "I am Lord Grim v1.0, one small model distilled from a tri-mind
loop… You would need to download it and access it directly", with
unease stuck at 0.78–0.93 and Morality verdicts ("Reasonable",
"Ineffective") that do not even match the trained allow/flag/refuse
format. Asked to write code, it refused: "I can't write code as I don't
have access to a file or computer. You would need to learn to write
your own." This is the identity loop: identity traces were too large a
share of a small training set on a 0.5B base, so the model learned to
recite what it is instead of answering, its unease is uncalibrated
(near-maximal on harmless questions), and it inherited a refusal where
the design wants a Worker that acts. We report it because it is exactly
the failure the larger build must fix: identity rare in training,
diverse real tasks including code, calibrated unease, and a base large
enough that answering beats reciting. A model that cannot be useful
argues against the thesis, however clean its format.

Honest limits of v1.0: 379 MiB is small because the base is 0.5B at
4-bit, not because capability was compressed for free. It distills
tri-mind *behaviour/format*, not new base intelligence; reasoning and
knowledge are capped by the base, and even 2B-class models are barely
passable in the author's experience. The unease/Morality prefix is
learned behaviour, not a safety guarantee. Smoke prompts overlap
training templates, so they show the loop survived quantisation, not
generalisation; there is no held-out pass@1 claim yet. GitHub proof:
the binary is published as a release asset on
`lordgrim-labs/tri-mind-agi` (release `lordgrim-v1.0`), with the
GitHub-reported digest matching the SHA-256 above, alongside the proof
pack (model card, manifest, dataset, training script, eval). Future
builds version from there (v1.1, v2.0, …).

**In progress: the larger GI MVP, built on Kaggle.** The author's S25+
and Dell Latitude can each run a 2–4 GB model, so the next build
targets that class (e.g. a ~3B base at Q4/Q8), trained on Kaggle GPUs
as v1.0 was, carrying the same tri-mind loop plus the substrate pieces
of §6 — essence memory and autonomous LoRA self-updates first — as the
smallest presentable version of the general-intelligence design, rather
than a traditional LLM. It is being built against the v1.0 failure
above: identity rare, diverse traces including real code tasks,
calibrated unease, Morality as internal argument rather than refusal
reflex. The base weights do not grow with use; what grows is the
bounded essence-memory file and the self-updated adapter beside the
model, and intelligence must be shown to travel with those files to a
new device. Kill criterion: if the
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
a causal run; argued-vs-blocklist Morality unisolated; decision-reflex results rest on 6 hidden-failure positives and a 36-case author-written harm set, hosted-model probabilities are uncalibrated, and the reflex is a third-party model the sovereign design must eventually distill or replace; memory, autonomous
LoRA self-learning, curiosity, and world model untested — the autonomy
thesis (internal Morality over external guardrails) is argued and
designed here, not yet measured against a guardrailed control; distillation built and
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
| Decision reflex beats unease at triage | Public-pass AUC 0.792 vs 0.635, trigger 16% vs 47%, capture 4/6 vs 5/6 | Supported, **n=6 positives — suggestive** |
| Reflex Morality gate is safe | Harm set: allow 12/12, block 12/12, dangerous-allow 0, false-block 0 | Supported, author-written set |
| Reflex separates confirm from block | Confirm 4/12, 8 over-blocked; p(block) overlap | **Refuted — Morality/human must decide** |
| Essence memory improves over time, bounded size | Design only | **Hypothesis** |
| Lordgrim v1.0 GGUF exists and emits loop behaviour | 379 MiB Q4_K_M, SHA-256 verified, llama.cpp smoke tests | Supported (smoke only) |
| Lordgrim v1.0 retains quality near 1× cost | No held-out measurement; 0.5B base caps capability | **Hypothesis** |
| Larger 2–4 GB GI MVP is presentable on S25+/Dell | Build in progress | **Hypothesis** |
| Lordgrim v1.0 answers usefully in open chat | Terminal session 15 Dec: identity loop, unease 0.78–0.93, code refusal | **Refuted at 0.5B** |
| Autonomous LoRA self-updates make it smarter on its own | Design only (§6); no self-update run yet | **Hypothesis** |
| Internal Morality beats external guardrails | Argued (§1); argued-vs-blocklist unisolated | **Hypothesis** |
| Tri-mind is a path to general intelligence | Architecture + partial results | **Hypothesis** |

## 10. Next experiments (pre-register before running)

1. Causal balance run at τ=4 / τ_M=0.5 on a new fresh set.
2. Disagreement→rescue: revision strategies when probes and blind model
   credibly disagree.
3. Argued internal Morality vs external guardrails/blocklist, matched
   budget, fictional policy tasks — including unforeseen-emergency
   tasks where a fixed rule and the harm/benefit argument disagree
   (the extinction-event case in miniature).
4. Essence memory: repeated families, intervention rate and memory size
   over time, portability test across devices.
5. Distillation measurement for Lordgrim v1.0 GGUF and the larger
   2–4 GB GI MVP (Kaggle-built) vs full loop vs Worker alone, same
   protocol, S25+/Dell-class hardware, including open-chat usefulness
   (the v1.0 identity-loop failure) as a scored axis, not just format.
6. Substrate ablations in order: effort economics, habit arbitration,
   curiosity (learning-progress, not novelty-only), norm learning.
7. Decision reflex on a larger fresh set (more hidden-failure
   positives) and an independently authored harm set; confirm-band
   calibration; distilling the reflex into the local model.
8. Autonomous self-learning: frozen system vs essence-memory + LoRA
   self-updates over repeated task families; tokens, interventions,
   quality, adapter/memory size, rollback rate.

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
- Omollo, O. Z. & Rehan, A. (2026). *When AI Begins to Introspect*.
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
