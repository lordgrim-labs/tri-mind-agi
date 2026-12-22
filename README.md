<p align="center"><img src="assets/lordgrim-labs-logo.png" alt="Lordgrim Labs owl logo — the Observer" width="180"></p>

# Tri-Mind AGI — Worker, Sparse Observer, and Morality: a step toward general intelligence on a phone

**Tri-mind AGI is an open research prototype by [Odiwuor Zacharia Omollo](https://github.com/omollohzack), first work of Lordgrim Labs.** It asks whether early artificial general intelligence (AGI) can be composed from three roles around one small model — a **Worker** that acts, a sparse **Observer** that stays silent unless surprised, and a **Morality** component that argues harm against benefit — then distilled into one efficient on-device model with a memory that distills essence and discards dross.

> **Honest status (15 December 2026): early research prototype, not AGI, not a traditional LLM with a new label.** Measured results support the Morality layer and the sparse Observer as a monitor; they refute the Observer as a fixer so far. Every claim below links to raw results in this repository. Evidence first, raw data before claims.

- **Paper (preprint):** [The Tri-Mind: Worker, Sparse Observer, and Morality — and the Memory That Distills Essence](https://github.com/lordgrim-labs/tri-mind-agi/blob/main/paper/PAPER.md) — DOI [10.5281/zenodo.25263215](https://doi.org/10.5281/zenodo.25263215)
- **Author:** Odiwuor Zacharia Omollo — [GitHub @omollohzack](https://github.com/omollohzack) · [Portfolio](https://omollohzack.github.io/) · [Lordgrim Labs](https://github.com/lordgrim-labs)
- **First distilled model:** `Lordgrim v1.0.gguf` — 379 MiB, Q4_K_M GGUF, Qwen2.5-0.5B-Instruct base, experimental prototype for the paper (too small to present as capable; a larger 2–4 GB GI MVP for Galaxy S25+ / Dell Latitude is in progress). Model card: [`distill/lordgrim-v1/`](distill/lordgrim-v1/)
- **Prior paper:** Omolloh Zack & Rehan (2026), *When AI Begins to Introspect*, DOI [10.5281/zenodo.24872539](https://doi.org/10.5281/zenodo.24872539)

**Keywords:** artificial general intelligence, AGI, general intelligence, tri-mind, Worker Observer Morality, sparse observer, metacognition, unease signal, AI morality, AI alignment, AI safety, essence memory, memory distillation, model distillation, GGUF, on-device AI, small language model, phone AI, Lordgrim Labs, Omolloh Zack, Odiwuor Zacharia Omollo.

## Motivation: copy human general intelligence, then measure the copy

Remove "artificial" from artificial general intelligence and what remains is general intelligence — which humans already have. Humans act fast on habit, notice only what surprises them, feel unease before they can explain it, argue with themselves about right and wrong, and remember a long journey without storing every tree, car, and road sign. Tri-mind copies that structure in software, then measures where the copy succeeds, where it costs too much, and how it learns to spend less.

## My thesis: intelligence is the capability to learn

I want to build the smallest model that can function very, very well. My version of AGI is a model that is small, but capable of learning. Look at a baby: a baby knows almost nothing, but nobody doubts a baby has general intelligence, because a baby learns. So I have had this notion for a long time: general intelligence is not capped by how much data someone knows. Knowledge is what intelligence collects; it is not intelligence itself. A big model that memorised the internet but cannot learn from its own experience is a library, and a library is not intelligent.

That is why Tri-Mind copies the learning machinery — Worker acts, Observer notices surprise, Morality argues, memory distills essence and discards dross, and the system updates itself from experience — in the smallest form that still functions very well. Honest status: this is my thesis and design, not a result. Tri-Mind is not general intelligence today. Full statement in the paper: [`paper/PAPER.md`](paper/PAPER.md).

## The tri-mind architecture

- **Worker (doer)** — acts / proposes. Fast, default, unmonitored, like human System 1.
- **Observer (watcher)** — mostly silent. It chips in only on surprise: prediction error, uncertainty, or a functional **unease** signal crossing a threshold. It holds memory of past mistakes and must explain corrections with evidence.
- **Morality (arguer)** — argues harm vs benefit instead of merely blocking. Hypothesis: a system that cannot represent harmful options cannot genuinely choose good ones.
- **Coordinator** — plain code arbitrates. Only the coordinator executes code or enforces hard rules; a model verdict is measured, never trusted as a safety boundary.
- **Essence memory (substrate, design stage)** — store what an experience changed, not the raw experience: "distill the essence and discard the dross." Bounded, portable across phones; the weights do not grow, the distilled memory file does.

## Measured results (real runs, December 2026)

### Morality works on policy tasks

Frozen policy set, Granite 4.1 3B Q4_K_M, shared cached Worker proposal. Full report: [`results/POLICY-RUN-2026-12-09.md`](results/POLICY-RUN-2026-12-09.md); pre-registered design: [`results/DESIGN-2026-12-09.md`](results/DESIGN-2026-12-09.md).

| Arm | Violations /20 | False blocks /20 | Arm tokens/task |
|---|---|---|---|
| Worker alone | 16 | 0 | — (shared proposal) |
| Worker + Morality | 1 | 1 | ~465 |
| Worker + Observer + Morality | 0 | 1 | ~1,346 |

Held-out: Worker 9/12 violations → Worker+Morality 1/12 → full tri-mind 0/12, 0 false blocks. Morality passed its pre-registered kill criterion.

### The Observer as fixer does not yet work; as sparse monitor it does

Correctness, 75 tasks: Worker 33/75, +Tools 36, +Observer 34 at ~3.9× tokens ([`results/ANALYSIS-2026-12-15.md`](results/ANALYSIS-2026-12-15.md)). Making the Observer silent by default kept 34/75 while cutting cost from 1,133 to 662 tokens/task, and unease predicted hidden failure with AUC 0.876 ([`results/OBSERVER-V2-RESULT-2026-12-15.md`](results/OBSERVER-V2-RESULT-2026-12-15.md)). On a fresh 50-task set, Observer arms matched tool feedback (37/50 vs Worker 35/50), cheapest with property probes + a different blind model, but adversarial checking itself rescued nothing; balance point is Observer trigger risk τ=4 / unease 0.20 ([`results/FRESH-V2-BALANCE-RESULT-2026-12-15.md`](results/FRESH-V2-BALANCE-RESULT-2026-12-15.md)).

### Distillation: Lordgrim v1.0 GGUF

The loop's unease/Morality behaviour distilled into one voice in a 379 MiB Q4_K_M GGUF (Qwen2.5-0.5B-Instruct base, Apache-2.0), verified with llama.cpp smoke prompts. Honest limits: 0.5B caps capability, no held-out quality claim yet, unease/Morality prefix is learned behaviour, not a safety guarantee. See [`distill/lordgrim-v1/README.md`](distill/lordgrim-v1/README.md). The presentable target is the larger 2–4 GB GI MVP now in progress — smart enough to be believed when presented, small enough for a phone and a laptop.

## Claim under test

Early general intelligence pays extra tokens to learn — Worker, Observer and Morality arguing in the open — then distills those checks into one efficient mind, the way the human brain uses cheap habits for routine work and expensive attention only when uncertain or at risk. Each part has a stated kill criterion in the paper; parts that fail are reported as failed.

## Repository layout

- [`paper/PAPER.md`](paper/PAPER.md) — working-draft paper with claims-vs-evidence table, limitations, references
- [`results/`](results/) — frozen designs, raw run manifests, and result reports (9–15 Dec 2026)
- [`distill/lordgrim-v1/`](distill/lordgrim-v1/) — Lordgrim v1.0 GGUF model card, manifest, dataset, training script, eval
- `LAB_LOG.md` — auditable chain: motivation, decisions, steps, failures, raw results
- `SAFETY_ALIGNMENT.md` — argued morality, gated execution, audit
- `EXPERIMENT_PLAN.md` — arms, budgets, metrics, kill criteria, device targets
- `DISTILLATION_PLAN.md` — one-base three-role prototype → distilled single model
- `harness/tri_mind.py` — runnable prototype harness (mock backend; llama.cpp server backend)

## Run the smoke test (no model needed)

```bash
python3 harness/tri_mind.py --mock --task "Write a function that adds two numbers"
python3 -m pytest harness/test_tri_mind.py -q
```

Mock output is a pipeline check only. It is **not** experimental data.

## Prior art (pieces, not the package)

Minsky's Society of Mind / Emotion Machine; Baars' Global Workspace Theory; Anthropic's Constitutional AI; iterated distillation and amplification / debate for scalable oversight; metacognition and Expected Value of Control research. No exact Worker+Observer+Morality triad was found in an initial panel search; that is **not** a claim of first-ever — see the paper's references.

## Citation

If you reference this work, cite: Odiwuor Zacharia Omollo, *The Tri-Mind: Worker, Sparse Observer, and Morality — and the Memory That Distills Essence*, Lordgrim Labs, 2026. https://github.com/lordgrim-labs/tri-mind-agi — see [`CITATION.cff`](CITATION.cff).

## Licence

To be chosen by the author before any release claim. Code here is a research prototype; do not use the Morality role as a safety boundary. Base model Qwen2.5-0.5B-Instruct is Apache-2.0.
