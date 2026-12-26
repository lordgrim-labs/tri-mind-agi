# Bitemporal fact ledger + abstention gate for Tri-Mind (proof of concept)

Patterns reimplemented, not copied, after evaluating
[hymem](https://github.com/codewithveek/hymem) on 26 Dec 2026 (clean
static scan; its own suites 118/118; mock smoke test 8/8). hymem is
declared Apache-2.0 but its LICENSE file is a placeholder, so **no
hymem code is used here** — credit to codewithveek/hymem for the
architectural ideas; this is an independent, stdlib-only implementation
in Tri-Mind's idiom.

## What we picked for Tri-Mind

1. **Abstention-before-model → Morality / unease gate.** Recall counts
   supporting facts in plain code. Below `abstain_threshold`,
   `FactLedger.answer()` abstains and escalates *without calling the
   model* — no supporting facts, no Worker confabulation. Thin support
   is a structural unease signal decided by the coordinator, never by
   a model verdict. A test proves the model callable is not invoked.
2. **Bitemporal supersession → Observer memory.** Facts are
   `(subject, attribute, value)` triples with validity intervals. A
   contradicting later fact supersedes the old one — closed with
   `valid_to`, linked both ways, never deleted — so current,
   point-in-time and full-history recall all answer truthfully.
   Restating an old value re-activates it with a new interval.
   Idempotent hash ids (`hash(namespace, speaker, subject, attribute,
   value)`) make replay / self-replay safe to re-run, which serves the
   anchor/forgetting work: correction history is training signal, not
   noise to erase.
3. **Provenance / inspectability.** Every fact carries
   `source_session` + `observed_at`, and is individually listable,
   exportable and deletable — a Morality audit trail for Worker claims
   and an erasure path for the person the facts are about. Deletion is
   erasure: no predecessor silently revives, the gap stays visible.
4. **Namespace + speaker discipline.** Namespace is required with no
   default (an accidentally shared namespace is a data leak).
   `speaker` is an opaque stable id supplied by the caller, never
   invented by a model, so in a shared namespace one person's facts
   cannot supersede another's.

## Honest status

Prototype + synthetic tests only; no real Tri-Mind traffic, no AGI
claim. Exact `(subject, attribute)` lookup only — no semantic recall,
and no extraction: turning transcripts into triples is still a model's
job, and its quality bounds everything here. Linear scan and
single-process JSON persistence (atomic rewrite, no locking) are
prototype scale. Out-of-order writes are rejected rather than merged,
so a bad clock or bad extraction fails loudly instead of corrupting
the timeline.

Kill criterion (pre-registered): when this is wired to real
Worker/Observer traffic, **kill the gate lane if abstention fires on
more than half of questions the ledger actually supports** (labelled
queries) — a gate that mostly refuses supported questions is a block,
not unease. Kill the ledger lane if labelled point-in-time/history
recall precision falls below the episodic log's exact search on the
same questions.

## Run

```bash
python3 -m pytest fact_ledger/ -q        # stdlib + pytest only
python3 -m fact_ledger.test_fact_ledger  # same tests, no pytest needed
```

Next step if pursued: extract facts from harness episodes into the
ledger, route Worker factual claims through `answer()`, and label
abstention outcomes against the kill criterion above.
