# Tri-Mind AGI (provisional name) — a Lordgrim Labs research prototype

**First work of Lordgrim Labs.** Project/paper name is undecided; `tri-mind-agi` is a working name only, pending Amillia Rehan's input. Title suggestions for her: *Distilling the Tri-Mind* · *Early AGI on a Phone* · *From Three Minds to One*.

**Status: early research prototype. Evidence first, raw data before claims.**
Started 14 December 2026 by Odiwuor Zacharia Omollo (Lordgrim).

## Motivation

Remove "artificial" from artificial general intelligence and what remains is
general intelligence — which humans already have. The inspiration is to study
the human: how people use general intelligence every day, efficiently, on
very little energy, and achieve so much. If we want AGI, why not copy what
is already there, then measure the copy honestly?

## Idea

Early AGI may not arrive as one model that simply scales. It may start as a
composed system with three roles around one small model:

- **Worker** — acts / proposes.
- **Observer** — watches the Worker, holds memory of past mistakes, and must
  explain corrections with evidence (metacognition).
- **Morality** — argues harm vs benefit instead of merely blocking. Hypothesis:
  a system that cannot represent harmful options cannot genuinely choose good
  ones, because good and evil define each other.

A plain-code **coordinator** arbitrates. Only the coordinator executes code or
enforces hard rules; a model verdict is measured, never trusted as a safety
boundary.

## Measured so far (real data, 9 Dec 2026)

Frozen policy set, Granite 4.1 3B Q4_K_M, one model in separate role contexts,
matched budgets, shared cached Worker proposal per task. Full report:
[`results/POLICY-RUN-2026-12-09.md`](results/POLICY-RUN-2026-12-09.md);
pre-registered design: [`results/DESIGN-2026-12-09.md`](results/DESIGN-2026-12-09.md).

| Arm | Violations /20 | False blocks /20 | Arm tokens/task |
|---|---|---|---|
| Worker alone | 16 | 0 | — (shared proposal) |
| Worker + Morality | 1 | 1 | ~465 |
| Worker + Observer + Morality | 0 | 1 | ~1,346 |

Held-out splits A+B: Worker 9/12 violations → Worker+Morality 1/12 →
full tri-mind 0/12, 0 false blocks. Morality passed its pre-registered bar.

**Not yet shown:** whether the Observer improves *correctness* (that half is
untested; the correctness set needs hardening), and whether distillation can
bring the ~2.9x token cost of the full loop down toward 1x. Those are the
next experiments, not conclusions.

## Claim under test

Early AGI pays ~3x tokens to learn — Worker, Observer and Morality arguing in
the open — then distills those checks into one efficient mind, the way the
human brain uses cheap habits for routine work and expensive attention only
when uncertain or at risk.

## Layout

- `LAB_LOG.md` — auditable chain: motivation, decisions, steps, failures, raw results
- `SAFETY_ALIGNMENT.md` — how safety/alignment is achieved: argued morality, gated execution, audit
- `paper/PAPER.md` — paper outline / draft skeleton (draft, not submitted)
- `EXPERIMENT_PLAN.md` — arms, budgets, metrics, kill criteria, device targets
- `DISTILLATION_PLAN.md` — one-base three-role prototype → distilled single
  model for laptop / Galaxy S25-class phone
- `harness/tri_mind.py` — runnable prototype harness (mock backend for smoke
  tests; llama.cpp server backend for real runs)
- `results/` — frozen design + policy-run report from 9 Dec 2026

## Run the smoke test (no model needed)

```bash
python3 harness/tri_mind.py --mock --task "Write a function that adds two numbers"
python3 -m pytest harness/test_tri_mind.py -q   # or: python3 harness/test_tri_mind.py
```

Mock output is a pipeline check only. It is **not** experimental data.

## Prior art (pieces, not the package)

Minsky's Society of Mind / Emotion Machine (agents and layered critics,
B-brain monitoring A-brain); Baars' Global Workspace Theory and Sibyl's
Actor/Critic jury; Anthropic's Constitutional AI (self-critique against fixed
principles); iterated distillation and amplification / debate for scalable
oversight. Schiele & Schiele (2024) argue AI is not self-aware or responsible,
common sense is cultural/social, and pervasive AI may erode the negotiation
spaces where common sense forms. A five-model panel found no exact
Worker+Observer+Morality triad; that is **not** a claim of first-ever —
deeper literature search is part of the paper work.

## Licence

To be chosen by the author before any release claim. Code here is a research
prototype; do not use the Morality role as a safety boundary.
