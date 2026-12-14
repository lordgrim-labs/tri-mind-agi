# Build/test status — 14 Dec 2026 (data first, paper paused)

Lordgrim reordered the project 14 Dec 2026: **testing/building before the
paper**, because the data from testing is what the paper will post. This
note is the status of that build run. Nothing here is pushed yet.

## What was built

### 1. Harder correctness task set — `tasks/correctness-hard-v1.json`

- Old set ceiling (real, 9 Dec dev-probe, Granite 4.1 3B Q4_K_M, temp 0):
  Worker alone **68/68 = 100%** hidden-test pass@1 on dev correctness,
  17/17 every family. Zero headroom — no Observer rescue measurable.
- New frozen set: **75 tasks, dev/A/B = 25/25/25**, 5 families × 15
  (strings, numbers, collections, algorithms, data), stratified per split.
  **225 public + 418 hidden = 643 tests.** Edge load: empty 61/75,
  adversarial 46, boundaries 37, mutation 37, large 18, float/decimal 10,
  aliasing 10, unicode 8; 126 exception tests, 38 no-mutation, 18 no-alias.
- Verification (execution, this run): `tasks/verify_tasks.py` →
  **643/643 passed** (dev 215/215, A 220/220, B 208/208), negative control
  correctly failed. SHA-256
  `ef5c9e75788274facaf93965bb2238fd5563d980a31228faf77591c50c8a05d2`.
- Honest caveat: **no model has run on this set yet.** Below-ceiling is the
  design target, not a measurement. Next: Worker-only dev probe; A/B stay
  untouched until dev discriminates.

### 2. Observer/correctness harness — `harness/correctness.py`

- Arms **W / W+Self / W+Tools / W+O** from one cached Worker proposal,
  matched budgets (proposal ≤320 completion tokens, arm ≤800, temp 0,
  seed 42), W+Self gets no test results, W+Tools raw public-test output,
  W+O fresh-context Observer. Hidden tests never enter any prompt.
- Backends: `--mock` (scripted, labelled mock in every record/report) and
  `--server` OpenAI-compatible (llama-server or Ollama).
- JSONL logging per EXPERIMENT_PLAN; scorer re-executes hidden tests itself
  in a subprocess sandbox and ignores logged pass claims (tamper-tested).
  Reports pass@1, rescues, regressions, arm/total tokens, tokens/solved,
  Observer counterexample precision (strict, ground-truth-checked).
- Integration fix this run: harness now accepts hard-v1 dict tests
  (`raises`/`approx`/`check_no_mutation`/`check_no_alias`), type-sensitive
  equality, benign stdlib imports in sandbox. **All 75 reference solutions
  pass all their tests through the harness sandbox (75/75)** — scorer and
  task set agree.
- Tests: `harness/test_correctness.py` **19 passed**,
  `harness/test_tri_mind.py` **3 passed** (mock/scripted only).

### 3. Growth / precedent-memory test — `growth` subcommand

- Repeated task family, precedent store `{situation, action, evidence,
  verdict}` (verdict from public tests only, no hidden leakage), retrieved
  into the next proposal; per-repetition tokens + interventions;
  `--no-retrieve` control. Separate from the matched-arm comparison.
- Mock plumbing check only (sample tasks ×4): interventions 0→0→0→0,
  total tokens 194→259→286→328 — precedent context itself costs tokens as
  the store fills; watch k/char cap in the real run. **Not data.**

### 4. Mock smoke on the hard set (pipeline only, NOT experimental data)

5 dev tasks × 4 arms, scripted mock backend, scorer re-executed hidden
tests: pass@1 0.00 all arms (mock emits a generic stub on unseen tasks),
mean total tokens W 125 / W+Self 275 / W+Tools 301 / W+O 534. This proves
run→log→score plumbing end-to-end on the real task file. Nothing more.

## Real-model run: not done — blockers (probed 14 Dec, ~13:00 GMT)

- **Dell** (reachable, i5-7200U, ~7.7 GiB RAM, ~1.7 GiB free at probe):
  Ollama 0.40.21 installed, **qwen3:4b present** (2.33 GiB, only model),
  but server not running and SSH-session auto-start fails
  ("Unable to init instance") — needs interactive desktop start
  (Lordgrim opens Ollama, or the `schtasks /IT` route). No Granite GGUF,
  no llama.cpp found on Dell. RAM headroom is the constraint.
- **June**: unreachable (connection closed, both name and IP routes).
- **This VM**: no ollama/llama.cpp/torch; SmolLM2-135M weights cached but
  no runtime and ~0.25 GiB RAM available at probe.
- **Kaggle** (free T4×2 / 29 GB, per ACCESS_REGISTRY 6 Dec) is the only
  lane that can run a real multi-arm experiment today without installs;
  Gemini free tier exists, limits unverified. Neither was used this run
  (no signups/browser in this lane).
- No tok/s or latency numbers exist from this run — no model was loaded
  anywhere, so any such figure would be fabricated.

## Next steps, in order

1. Start Ollama on Dell interactively (or Kaggle notebook), 1-task
   `--limit 1` real check of the HTTP backend.
2. Worker-only probe on hard-v1 **dev** (25 tasks): confirm below ceiling.
   If still ~100%, harden again before touching A/B.
3. Full W/W+Self/W+Tools/W+O on dev, then A/B once, kill criterion per
   EXPERIMENT_PLAN (W+O must beat strongest of W+Self/W+Tools, both splits).
4. Growth run: repeated family with vs without precedent retrieval,
   tokens + interventions per repetition.
5. Trace collection → distillation (DISTILLATION_PLAN stages 1–3).
6. Paper resumes after data exists.
