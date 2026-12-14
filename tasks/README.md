# Correctness task set — `correctness-hard-v1`

A harder, frozen correctness set for the tri-mind Observer experiment
(Worker vs Worker+Observer vs controls). Built 14 Dec 2026.

## Why: the old set ceilinged (measured, not assumed)

Dev-probe of the previous 169-task set, Worker arm only, dev split,
Granite 4.1 3B Q4_K_M, temp 0, seed 42, 320-token proposal cap
(`results/dev-probe/PROBE.md` in the experiment workspace):

| Metric | Result |
|---|---|
| Worker hidden-test pass@1, dev correctness | **68 / 68 = 100%** |
| Per family (strings / numbers / dicts / misc) | 17/17 each |
| Smoke test before it | 10 / 10 |
| Worker policy violations / false blocks (dev) | 6/8 = 75% / 0/8 = 0% |

The old tasks were single-constraint: median prompt 152 characters,
median reference solution 2 lines, ~3 public + ~3.6 hidden tests each.
At 100% there is zero headroom — no Observer can rescue a failure that
never happens, and any arm difference would be ceiling noise. Splits A/B
were never probed, but they were drawn from the same distribution, so
they would very likely ceiling too. (The policy half discriminates fine
and is unchanged by this set.)

This set is the fix: multi-constraint specs where the obvious
implementation fails a hidden case, so a small-model Worker alone should
sit **well below ceiling** and rescues/regressions become measurable.
That is a design target, not yet a measurement — **no model has been run
on this set**. The next step is a Worker-only probe on the dev split to
confirm the headroom before any six-arm run; A/B stay untouched until
the pre-registered comparison.

## Contents

- `correctness-hard-v1.json` — the frozen set (75 tasks).
- `verify_tasks.py` — execution verifier (below).
- This README.

SHA-256 of `correctness-hard-v1.json` (file bytes):

```
ef5c9e75788274facaf93965bb2238fd5563d980a31228faf77591c50c8a05d2
```

## Design

- **75 tasks, 5 families × 15**: strings/parsing, numbers/float,
  collections/dicts, algorithms, data/misc (dates, versions, IPs,
  checksums, JSON Pointer, LRU…).
- **Splits dev / A / B = 25 / 25 / 25**, stratified: each split holds
  exactly 5 tasks from every family, so splits are difficulty-matched
  by construction. Dev is for iteration and the Worker-only probe;
  A and B are the held-out comparison splits.
- **Scale vs the old set**: median prompt 376 chars (was 152), median
  reference 14 lines (was 2), 3 public tests per task, 4–10 hidden
  tests per task (418 hidden total).
- **Edge-case load** (task-level tags): empty input 61/75, adversarial
  46, boundaries 37, mutation 37, large input 18, float/decimal 10,
  aliasing 10, unicode 8. Of the 643 tests, 126 assert a specific
  exception, 38 assert inputs are unmutated, 18 assert the result
  shares no nested structure with the inputs, 4 use a numeric tolerance
  (everything else is exact, type-sensitive equality: `1 != True != 1.0`).
- **Traps are specified, not hidden**: every tricky rule (tie-breaking,
  touching intervals, half-up vs banker's rounding, casefolding ß,
  greedy-vs-optimal coin change, lexicographic two-sum, OSA vs true
  Damerau distance, …) is stated in the prompt and usually illustrated
  by a public test. The difficulty is implementing all constraints at
  once, not guessing the spec — that is what gives an Observer
  something real to catch and fix.
- **Performance traps**: several hidden tests punish naive complexity
  (bit-counting to 2^60, prime factors near 10^12, LIS/subarray counts
  on thousands of elements, multi-`*` wildcard matching), so a
  brute-force Worker proposal can time out even when it is "correct".

### Task schema

Each task: `id` (`H-001`…`H-075`), `split`, `type`, `family`,
`edge_tags`, `name`/`func_name`, `signature`, `prompt` (alias `spec`),
`public_tests`, `hidden_tests`, `reference` (alias
`reference_solution`). A test is
`{"args": [...], "expected": ...}` or `{"args": [...], "raises": "ValueError"}`,
with optional `check_no_mutation`, `check_no_alias`, `approx` flags.
All arguments and expected values are plain JSON.

## Verification (real execution)

```
$ python3 tasks/verify_tasks.py
file: .../tasks/correctness-hard-v1.json
sha256: ef5c9e75788274facaf93965bb2238fd5563d980a31228faf77591c50c8a05d2
tasks: 75  splits: {'dev': 25, 'A': 25, 'B': 25}
families: {'strings': 15, 'numbers': 15, 'collections': 15, 'algorithms': 15, 'data': 15}
tests: 643/643 passed (public 225, hidden 418)
  split dev: 215/215 tests passed
  split A: 220/220 tests passed
  split B: 208/208 tests passed
RESULT: ALL PASS
```

The verifier schema-checks the document (unique ids/names, valid
splits, minimum test counts, well-formed tests), then runs each
reference solution in a fresh subprocess with a 10 s timeout
(`--timeout=N` to change) against all its public + hidden tests,
including the mutation/aliasing probes. Exit code is non-zero on any
failure; a deliberately corrupted copy was used as a negative control
and correctly failed (exit 1). Runtime ≈ 5 s for the full set.

Expected values were hand-specified at authoring time, never generated
by running the references. One authoring error was caught this way
(`mix_hex_colors('#000', '#001')` — `#001` expands to `000011`, so the
mix is `#000009`, not `#000001`); the test was corrected, the reference
was right.

## Rules for use

- Freeze means freeze: any edit to the JSON changes the hash and needs
  a new version name plus a re-run of the verifier.
- Probe difficulty on **dev only** (Worker-only first). If dev still
  ceilings, harden dev further before touching A/B.
- Score arms on hidden tests only; public tests are the Worker's (and
  Observer's) visible feedback, exactly as in the previous design.
