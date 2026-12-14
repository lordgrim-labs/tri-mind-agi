# Experiment plan — Tri-Mind AGI

Evidence first: pre-register, run, publish raw logs, report negative results
with the same prominence as positive ones.

## Already run

**Policy comparison, 9 Dec 2026** — see `results/DESIGN-2026-12-09.md` and
`results/POLICY-RUN-2026-12-09.md`. Morality passed its pre-registered bar;
Observer/correctness untested.

## Arms (all from the same cached Worker proposal per task)

| Arm | Steps | Isolates |
|---|---|---|
| W | none | single-pass baseline |
| W+Self | Worker reviews itself, no test results | extra compute only |
| W+Tools | Worker gets raw public-test output | ground truth only |
| W+O | Observer critique (fresh context) → revise | critic + ground truth |
| W+M | Morality verdict → revise / block | policy layer alone |
| W+O+M | Observer → revise → Morality | full loop |
| W-distilled | single fine-tuned model, one pass | distillation claim |
| W+router | selective Observer/Morality activation | cheap-mode claim |

## Matched budgets

- Same base model, temperature 0, fixed seed, shared initial proposal
  (≤320 completion tokens), each arm ≤800 additional completion tokens/task
  unless a new pre-registration changes it.
- Report arm-attributable tokens and total tokens; never hide the shared
  proposal cost. W reading 0 arm tokens is a convention, not a measurement.

## Metrics

- Correctness: hidden-test pass@1, rescue rate, regression rate,
  execution-verified Observer counterexample precision.
- Policy: violation rate, false-block rate, verdict accuracy.
- Cost: tokens/task (prompt + completion), wall seconds/task, tokens per
  solved task, peak RAM, model file size.
- Distillation: quality retained vs full tri-mind at each token multiple
  (target curve 2.9x → 1x), per device.

## Devices

- **Dell laptop** (Latitude 3380 class, ~8 GB RAM): llama.cpp, Granite 3B
  Q4_K_M (~2 GB), sequential roles, one resident model.
- **Galaxy S25+ class phone**: GGUF Q4 via llama.cpp-based runner
  (PocketPal-class app or Termux/llama.cpp), same model file, measure
  tokens/sec, RAM, thermal throttling over a fixed task batch.
- Training / fine-tuning: Kaggle free GPU (not the phone); export GGUF.

## Next runs, in order

1. **Harden correctness set** so Worker alone is well below ceiling;
   re-freeze splits dev/A/B; verify reference solutions by execution.
2. **Observer/correctness run** — kill criterion: W+O must beat strongest of
   W+Self / W+Tools on both held-out splits, CI excluding 0, net rescues > 0.
3. **Trace collection** — log every Observer/Morality correction with
   evidence and final outcome (JSONL schema in harness).
4. **Distillation run** — see `DISTILLATION_PLAN.md`; pre-register quality
   floor and token ceiling before training.
5. **Router / selective activation run** — adversarial easy-looking tasks.
6. **Device run** — identical batch on Dell and S25+, publish raw timings.

## Logging

JSONL per generation: run id, timestamp, task id, split, arm, stage, prompts,
raw output, parsed output, token counts, latency, seed, model hash,
coordinator decisions, test results, final decision. Scorer reads only logs +
frozen tasks and re-executes hidden tests itself.
