# Population serving for Tri-Mind (proof of concept)

Berkeley AI Research, *Learning Continually from Inference Compute*
(21 Dec 2026, https://bairblog.github.io/2026/12/21/population-serving/):
serve a population of Gaussian-perturbed copies of one model, score each
copy on its own traffic, merge reward-weighted with Evolution Strategies
(gradient-free), repeat. Their Llama-3.1-8B Countdown held-out score rose
0.10 → 0.58 under deployment conditions (heterogeneous traffic, sampled
decoding, noisy verifiers); anchored weight decay contained forgetting.
First-party, synthetic, not independently reproduced — and neither is this.

## What we picked for Tri-Mind

1. **Perturbation space = LoRA adapter vector.** Base Worker weights stay
   frozen and auditable; only the flattened adapter (`flatten_adapter`)
   is perturbed/merged. Small enough for June (4 GB) and Kaggle.
2. **Reward = task score − 0.25·Observer unease − 1.0·Morality harm.**
   Unease shapes reward; it never decides alone. Morality harm dominates,
   so a harmful answer cannot win on task score alone.
3. **Heterogeneous traffic enforced:** query ids may never repeat, within
   or across windows (`ValueError` if they do) — the deployment regime.
4. **Z-scored reward-weighted ES merge**, no backpropagation.
5. **Anchored weight decay:** 0.5% pull toward starting weights per merge.
6. **Safety gate before promotion:** candidate must pass held-out eval
   (no Morality-harm increase, bounded task regression / unease worsening)
   or it is discarded — rollback by construction. No eval = fail closed.

## Honest status

Prototype + synthetic tests only. No real-user traffic, no serving of
perturbed copies to anyone, no AGI claim. Reward quality bounds
everything; ES needs many scored queries per window. Next step if pursued:
wire `score_fn` to the real Worker/Observer/Morality harness on Kaggle
with a verifiable task family, pre-register kill criteria, measure
forgetting on held-out probes before any promotion.

## Run

```bash
python3 -m pytest population_serving/ -q -s   # needs numpy + pytest
```

Synthetic Countdown-like test (hidden rule `a+b−c`, disjoint held-out set):
held-out exact 0.046 → 0.206, task score 0.497 → 0.858 over 120 windows
(30 perturbations × 600 never-repeated queries/window, 32/120 merges
passed the safety gate). Numbers from the test run, 22 Dec 2026.
