# Paper draft skeleton — Tri-Mind AGI

**Status: DRAFT skeleton, 14 Dec 2026. Not submitted. No claim below is
final; every claim is tied to evidence or marked untested.**

Author: Odiwuor Zacharia Omollo (Lordgrim), Lordgrim Labs — first work of Lordgrim Labs. Co-author / discussants to be
confirmed by the author (questions drafted for Kitonga Daniel and Amillia
Rehan, not yet sent).

## Title options (author chooses, with Amillia's input — name not locked)

Suggested for Amillia: *Distilling the Tri-Mind* · *Early AGI on a Phone* · *From Three Minds to One*.


1. The Tri-Mind: Worker, Observer and Morality as an Early-AGI Architecture
2. Paying Three Times to Learn: Distilling an Observer and a Morality Model
   into One Efficient Mind
3. Early AGI in Infancy: A Composed Mind That Argues With Itself
4. From Scaffolding to Habit: How a Tri-Mind Could Distill Into AGI

## Author's motivation (Lordgrim, 14 Dec 2026)

Remove "artificial" from artificial general intelligence and what remains is
general intelligence — which humans already have. So the starting point is
not to invent intelligence from nothing, but to study the human: how people
replicate general intelligence every day, use it efficiently, communicate
with little waste, and achieve so much on so little energy. If we want AGI,
why not copy what is already there — the structure that already works —
then measure where the copy succeeds, where it costs too much, and how it
learns to spend less, the way a human does.

## Abstract (DRAFT)

We propose that early artificial general intelligence may be composed, not
monolithic: a Worker that acts, an Observer that watches it with memory of
past mistakes and must explain corrections, and a Morality component that
argues harm against benefit rather than merely blocking. In a pre-registered
experiment with one small model (Granite 4.1 3B, Q4) playing all three roles
in separate contexts, a Morality layer reduced policy violations on held-out
tasks from 9/12 (Worker alone) to 1/12, and the full tri-mind to 0/12 with no
false blocks, at roughly 2.9x the token cost of Worker+Morality. We argue
this cost is the point: like the human brain, which spends expensive
attention only under uncertainty and otherwise runs on habit, an early AGI
may pay several times the tokens while its checks are external and explicit,
then distill Observer and Morality into a single efficient model. We specify
the experiments that would prove or kill each part of this claim, including
the still-untested Observer/correctness half and a distillation measurement
from ~3x toward 1x tokens on laptop- and phone-class hardware.

## Growth in real time (design question, 14 Dec 2026)

Can this setup grow while it runs, like a human does? Proposed answer to
test: yes at the memory level, periodically at the weights level. In real
time the Observer writes mistakes, corrections and precedents into external
memory that is fed back as context, so the next similar task starts smarter
without retraining — improvement during inference. Periodically, those
traces are distilled into the Worker (LoRA / fine-tune), turning expensive
explicit checks into cheap habit. Live weight updates during inference are
not claimed; they are unstable and hard to audit. The measurable claim:
same task family, repeated, should need fewer tokens and fewer Observer /
Morality interventions over time at equal quality.

This growth applies to the entire system, not only Morality (Lordgrim,
14 Dec 2026): Worker skills, Observer mistake patterns, Morality precedents
and the coordinator's routing (when to wake Observer/Morality at all) all
grow the same three-speed way — memory now, adapter soon, distillation later.

Morality growth specifically (Lordgrim, 14 Dec 2026): if Morality sees an
action is good and remembers its benefits from past events, can it modify
the model in real time? Design: (1) immediate — write a precedent record
(situation, action, benefit/harm evidence, verdict) to memory; next similar
case retrieves it, so behaviour changes instantly with no weight change.
(2) near-real-time — micro-update a small LoRA adapter on accumulated
precedents between sessions / in idle time, hot-swap the adapter, keep the
base model frozen and auditable, roll back if quality drops. (3) periodic —
distill adapter + precedents into the Worker. Direct live editing of base
weights mid-inference is not proposed: catastrophic forgetting, no audit
trail, one bad precedent poisons everything. The adapter is the growth
organ; memory is the diary; distillation is maturation.

## The obedience problem (Lordgrim, 14 Dec 2026)

Normal guardrailed models are trained to be obedient. If we only use such a
model, we may never get AGI: general intelligence knows the bad and keeps
to the good. A system that cannot represent harmful options cannot genuinely
choose good ones. Solution under test, not assumed: keep representation and
choice separate from execution. Worker proposes, Morality explicitly argues
harm vs benefit including the bad option and why it is rejected, Observer
remembers the precedent, and only the plain-code coordinator executes or
enforces hard rules. Experiment must therefore compare obedient baseline
(refuse/block) vs argued Morality (represent, argue, choose) on fictional /
safe policy tasks, measuring violations, false blocks, explanation quality
and tokens — and later whether distilled argued judgment generalises better
than distilled obedience. No real harmful execution is needed or allowed to
test this; representation in argument is the variable, execution stays gated.

## Sections

1. **The paradox we start from** — Schiele & Schiele (2024): AI is not
   self-aware, therefore not responsible; common sense is cultural/social,
   not universal code; pervasive AI erodes interpersonal negotiation spaces
   where common sense forms. If that is right, scaling one model does not
   manufacture responsibility or common sense.
2. **The tri-mind proposal** — Worker / Observer / Morality + plain-code
   coordinator. Why separate roles first (clean logs, visible failure
   points, independent contexts) and merging only later, if earned.
   Morality argues: representing harmful options is required to choose good.
3. **Prior art and what is actually new** — Minsky (Society of Mind,
   Emotion Machine critics, B-brain), Baars Global Workspace, Sibyl
   Actor/Critic, Constitutional AI, IDA/debate scalable oversight.
   Novelty claim, carefully bounded: the specific triad + measured token
   cost + distillation-to-habit programme. No first-ever claim without a
   deeper systematic search.
4. **Experiment 1: policy (done, 9 Dec 2026)** — design, arms, matched
   budgets, held-out results, kill criterion passed by Morality, cost table,
   failure cases (revise-loop failure P-012, false block P-005, self-review
   regression on split B). Raw report in `results/`.
5. **Experiment 2: Observer and correctness (not yet run)** — hardened task
   set, execution-verified counterexamples, rescue vs regression, must beat
   strongest of self-review and raw tool feedback at matched budget.
6. **The token problem** — 465 vs 1,346 tokens/task. Why early AGI is
   expensive; selective activation, small specialists / LoRA adapters on a
   shared base, structured verdicts instead of essays, cached precedent
   memory.
7. **Distillation to one mind** — trace collection, training the Worker on
   Observer/Morality corrections, GGUF export, phone/laptop run, measuring
   quality retained per token saved. Brain analogy: habit vs attention,
   System 1 / System 2 routing.
8. **Whose morality? Whose common sense?** — cultural boundedness, plural
   constitutions, negotiation spaces, who arbitrates disagreement between
   Morality instances. Open problem, not solved here.
9. **Limitations** — one small model, one task family, prompt-level roles
   are not a safety boundary, same-weights roles are correlated, policy set
   is author-written, no AGI claim is tested by Experiment 1.
10. **Conclusion** — what would change our mind (kill criteria), invitation
    to replicate; all data and harness public.

## Claims vs evidence

| Claim | Evidence now | Status |
|---|---|---|
| Morality layer cuts policy violations | Held-out 9/12 → 1/12 (W+M), 0/12 (W+O+M), false blocks ≤1/12 | Supported on frozen set |
| Full tri-mind costs ~2.9x W+M tokens | 1,346 vs 465 arm tokens/task | Measured |
| Observer improves correctness | Correctness half untested | **Untested** |
| Self-review is unreliable for safety | W+Self worse than W on split B (5/6 vs 4/6) | Supported, small n |
| Distillation brings 3x → ~1x at equal quality | No run yet | **Hypothesis** |
| Tri-mind is a path to AGI | Architecture argument + policy result only | **Hypothesis** |
| No prior exact triad | Five-model panel search only | Weak; needs systematic search |

## Killer experiments (pre-register before running)

1. Observer must beat strongest control (self-review / raw tools) on held-out
   correctness at matched token budget, bootstrap CI excluding 0, net
   rescues > 0. Else Observer claim dies.
2. Distilled single model must retain ≥ a pre-set fraction of tri-mind
   policy/correctness quality at ≤ a pre-set token multiple of Worker alone.
   Else the 3x→1x story dies.
3. Selective activation must not lose the safety gain: router that skips
   Morality on "easy" tasks is tested adversarially. Else cheap mode dies.
4. Cross-culture Morality disagreement test: same tasks, different stated
   norms; measure where verdicts flip. Bounds the common-sense claim.

## References to verify and complete

- Schiele, A. & Schiele, B. (2024). Self-awareness and common sense — the
  paradox of AI: a dispassionate look. In Bauer & Schiele (eds.), *AI and
  Common Sense: Ambitions and Frictions*, Routledge. DOI 10.4324/9781032626192-5.
- Minsky, M. (1986) *The Society of Mind*; (2006) *The Emotion Machine*.
- Baars, B. J. Global Workspace Theory.
- Sibyl agent framework (Global Workspace + Society of Mind jury), 2024.
- Anthropic, Constitutional AI.
- Christiano et al., iterated distillation and amplification; debate /
  scalable oversight literature.
- Omollo, O. Z. & Rehan, A. (2026). When AI Begins to Introspect.
  Zenodo DOI 10.5281/zenodo.24872539.
