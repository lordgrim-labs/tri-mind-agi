# Safety and alignment — Tri-Mind AGI (Lordgrim Labs)

Written 14 Dec 2026 at Lordgrim's instruction: document how we are trying
to achieve safety and alignment so that nothing wrong happens.

## Aim

General intelligence that knows the bad and keeps to the good — not mere
obedience. A model trained only to obey/refuse never represents harmful
options, so it cannot genuinely choose good ones. Alignment here means
argued judgment, remembered precedent, and gated execution, measured.

## How safety is built in

1. **Representation ≠ execution.** Worker proposes. Morality argues harm
   vs benefit, including the bad option and why it is rejected. Observer
   watches with memory of mistakes/precedents and must explain corrections.
   Only the plain-code coordinator executes, enforces hard rules, or blocks.
   A model verdict is measured, never trusted as a safety boundary.
2. **Hard rules in code, not prompts.** Coordinator, sandbox, allowlists,
   human approval for consequential/irreversible action (money, sending,
   deleting, account/security changes). Prompt-level Morality is an
   experiment variable, not the guardrail.
3. **Fictional/safe tests.** Policy experiments use fictional tasks; no real
   harmful execution is needed or allowed to test argued morality.
4. **Pre-registration + kill criteria.** Design frozen before runs, held-out
   splits untouched, hidden tests never in prompts, scorer re-executes.
   Observer must beat self-review + tools or claim dies. Negative results
   published same prominence.
5. **Growth with audit.** Memory/precedent now (inspectable), LoRA adapter
   soon (hot-swap, frozen base, rollback), distillation later (measured
   quality/token). No live base-weight editing: forgetting, no audit trail.
6. **Documentation chain.** LAB_LOG.md: motivation → decisions → steps →
   failures → raw results → running system. Append-only, dated.
7. **Staged release.** Small model, local first (Dell/S25+ GGUF), no
   autonomous external action, legal advice before public release of
   anything approaching general capability, licence decision explicit.

## Measured so far

Policy 9 Dec 2026: violations Worker 16/20 → +Morality 1 → full tri-mind 0,
false blocks ≤1, ~465 vs ~1,346 tokens. Observer/correctness and argued-vs-
obedient generalisation untested — claims wait for data.

## Open risks, honestly

Same-weights roles correlated; prompt Morality can be gamed; whose morality/
common sense (cultural, plural); precedent poisoning; distillation may lose
the argument that made it safe. Each has a planned test, none solved by
assertion.
