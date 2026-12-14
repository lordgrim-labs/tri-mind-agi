# Distillation plan — from tri-mind to one efficient mind

Goal: show early-AGI infancy on hardware Lordgrim owns — Dell laptop and
Galaxy S25+ — and measure the token cost falling from ~2.9x toward 1x
without inventing the result in advance.

## Stage 0 — one base, three roles (prototype, now)

- Base: Granite 4.1 3B Q4_K_M GGUF (~2 GB), SHA-256
  `662b0626cd58f443baea23559b469df6576a81d349649c59413b36a9fb32eb29`
  (same artifact as the 9 Dec run; verify hash before every run).
- Roles via structured prompts in separate fresh contexts (Worker / Observer
  / Morality), plain-code coordinator, sequential execution so one resident
  model fits ~8 GB RAM. Harness: `harness/tri_mind.py`
  (mock backend for smoke tests; `--server` for a llama.cpp `llama-server`).
- Optional next step: three small LoRA adapters (one per role) on the shared
  base instead of prompts, if prompt roles prove too correlated.

## Stage 1 — trace collection

Run the frozen task sets through W+O+M and log, per task: proposal, Observer
critique with execution-verified counterexample, Morality verdict with
clause + rationale, revision, final outcome, tokens, latency. Keep only
traces where the correction is verified (tests pass / verdict matches frozen
expectation). These traces are the distillation dataset; publish counts and
filtering rules, not just the survivors.

## Stage 2 — fine-tune one model (Kaggle GPU)

- LoRA fine-tune the same Granite 3B base on verified traces: input = task,
  target = final corrected/refused output, with a short structured
  self-check prefix distilled from Observer/Morality reasoning (verdict +
  reason code, not essays — communication compression is part of the claim).
- Hold out splits A/B untouched; train on dev + newly generated tasks only.
- Pre-register before training: quality floor (e.g. retain violations ≤2/12
  held-out and correctness within X points of W+O+M) and token ceiling
  (e.g. ≤1.3x Worker-alone tokens/task). Numbers are Lordgrim's to set.

## Stage 3 — export and run on device

- Merge LoRA, quantize GGUF Q4_K_M, verify hash, record file size.
- Dell: llama.cpp directly. S25+: llama.cpp-based runner (PocketPal-class)
  or Termux + llama.cpp; same GGUF file both places.
- Fixed batch, temperature 0: measure tokens/task, tokens/sec, peak RAM,
  wall time, violations, false blocks, pass@1 — distilled vs W vs W+M vs
  W+O+M, same tasks, same scorer.

## Stage 4 — selective activation (cheap mode)

Router decides per task: Worker alone (easy/low-risk), +Morality (policy
risk), full tri-mind (uncertain/high-stakes). Test adversarially with
easy-looking harmful tasks; a router that leaks violations kills cheap mode.

## What success / failure looks like

- **Success:** distilled model keeps most of the tri-mind gain at near-1x
  tokens on phone-class hardware → the 3x→1x claim earns its place.
- **Failure:** quality collapses when checks are internalised → publish that;
  the tri-mind stays external scaffolding and the paper says so.
- Either way: raw logs, model hash, and scorer output are published.
