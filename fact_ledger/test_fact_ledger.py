"""Tests for the bitemporal fact ledger + abstention gate. Synthetic only.

Runnable under pytest or plain python3 (no pytest import):
    python3 -m pytest fact_ledger/ -q
"""
import tempfile
from pathlib import Path

from .core import ABSTAIN_ANSWER, FactLedger, FactStore


def make_ledger(**kwargs):
    ledger = FactLedger("lordgrim", **kwargs)
    ledger.remember("zack", "city", "Atlanta", source_session="s1",
                    valid_from=100.0, sentence="Zack moved to Atlanta.")
    return ledger


def assert_raises(exc, fn):
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"expected {exc.__name__}")


# ------------------------------------------------------------- supersession
def test_supersession_closes_old_fact_not_deletes_it():
    ledger = make_ledger()
    denver = ledger.remember("zack", "city", "Denver", source_session="s2",
                             valid_from=200.0)
    current = ledger.recall("zack", "city")
    assert [f.value for f in current.facts] == ["Denver"]
    history = ledger.recall("zack", "city", mode="history")
    assert [f.value for f in history.facts] == ["Atlanta", "Denver"]
    atlanta = history.facts[0]
    assert atlanta.status == "superseded"
    assert atlanta.valid_from == 100.0 and atlanta.valid_to == 200.0
    assert atlanta.superseded_by == denver.id
    assert denver.supersedes == atlanta.id
    assert "superseded" in history.context_block


def test_point_in_time_recall():
    ledger = make_ledger()
    ledger.remember("zack", "city", "Denver", source_session="s2",
                    valid_from=200.0)
    before = ledger.recall("zack", "city", mode="point_in_time", at=150.0)
    after = ledger.recall("zack", "city", mode="point_in_time", at=250.0)
    assert [f.value for f in before.facts] == ["Atlanta"]
    assert [f.value for f in after.facts] == ["Denver"]


def test_restating_old_value_reactivates_with_new_interval():
    ledger = make_ledger()
    ledger.remember("zack", "city", "Denver", source_session="s2",
                    valid_from=200.0)
    back = ledger.remember("zack", "city", "Atlanta", source_session="s3",
                           valid_from=300.0)
    assert back.status == "active"
    assert back.intervals == ((100.0, 200.0), (300.0, None))
    assert [f.value for f in ledger.recall("zack", "city").facts] == ["Atlanta"]
    history = ledger.recall("zack", "city", mode="history")
    assert len(history.facts) == 2  # re-activated, not a third fact
    denver = next(f for f in history.facts if f.value == "Denver")
    assert denver.status == "superseded" and denver.valid_to == 300.0
    mid = ledger.recall("zack", "city", mode="point_in_time", at=250.0)
    assert [f.value for f in mid.facts] == ["Denver"]


def test_idempotent_reingest_changes_nothing():
    ledger = make_ledger()
    again = ledger.remember("zack", "city", "Atlanta", source_session="s1",
                            valid_from=100.0)
    assert len(ledger) == 1
    assert again.intervals == ((100.0, None),)
    ledger.remember(" Zack ", "City", " atlanta", source_session="s9",
                    valid_from=999.0)  # case/space-insensitive identity
    assert len(ledger) == 1
    assert ledger.recall("zack", "city").facts[0].valid_from == 100.0


def test_out_of_order_write_rejected():
    ledger = make_ledger()
    ledger.remember("zack", "city", "Denver", source_session="s2",
                    valid_from=200.0)
    assert_raises(ValueError, lambda: ledger.remember(
        "zack", "city", "Nairobi", source_session="s3", valid_from=150.0))
    assert [f.value for f in ledger.recall("zack", "city").facts] == ["Denver"]


# --------------------------------------------------------------- abstention
def test_abstention_gate_never_calls_the_model():
    ledger = make_ledger()
    calls = []

    def model(context):
        calls.append(context)
        return "model answer"

    result = ledger.answer("zack", "shoe_size", model)
    assert result.abstained and result.escalate
    assert result.answer == ABSTAIN_ANSWER
    assert result.model_called is False
    assert calls == []  # provably not called


def test_gate_answers_on_sufficient_support():
    ledger = make_ledger()
    seen = []
    result = ledger.answer("zack", "city",
                           lambda ctx: seen.append(ctx) or "Atlanta")
    assert not result.abstained and not result.escalate
    assert result.model_called and result.answer == "Atlanta"
    assert "Atlanta" in seen[0] and "session s1" in seen[0]


def test_threshold_above_support_abstains():
    ledger = make_ledger(abstain_threshold=2)
    recall = ledger.recall("zack", "city")
    assert recall.support == 1 and recall.abstained
    ledger.remember("zack", "employer", "Tisho", source_session="s2",
                    valid_from=110.0)
    assert not ledger.recall("zack").abstained  # 2 facts about zack


# ---------------------------------------------------- namespace / speaker
def test_namespace_isolation_on_shared_store():
    store = FactStore()
    mine = FactLedger("lordgrim", store=store)
    other = FactLedger("someone-else", store=store)
    mine.remember("zack", "city", "Denver", source_session="s1",
                  valid_from=100.0)
    assert other.recall("zack", "city").abstained
    other.remember("zack", "city", "Nairobi", source_session="s1",
                   valid_from=100.0)
    assert [f.value for f in mine.recall("zack", "city").facts] == ["Denver"]
    assert len(store) == 2


def test_speaker_isolation_in_shared_namespace():
    store = FactStore()
    alice = FactLedger("labs", speaker="usr_alice", store=store)
    bob = FactLedger("labs", speaker="usr_bob", store=store)
    alice.remember("user", "city", "Atlanta", source_session="s1",
                   valid_from=100.0)
    bob.remember("user", "city", "Denver", source_session="s1",
                 valid_from=200.0)
    # Bob's move must not supersede Alice's fact.
    assert [f.value for f in alice.recall("user", "city").facts] == ["Atlanta"]
    assert alice.recall("user", "city").facts[0].status == "active"


def test_namespace_required_no_default():
    assert_raises(ValueError, lambda: FactLedger(""))
    assert_raises(ValueError, lambda: FactLedger("x", abstain_threshold=0))


# --------------------------------------------------------------- provenance
def test_provenance_list_filter_export_delete():
    ledger = make_ledger()
    denver = ledger.remember("zack", "city", "Denver", source_session="s2",
                             valid_from=200.0)
    assert [f.source_session for f in ledger.list_facts()] == ["s1", "s2"]
    assert [f.value for f in
            ledger.list_facts(source_session="s1")] == ["Atlanta"]
    assert [f.value for f in
            ledger.list_facts(status="superseded")] == ["Atlanta"]
    exported = ledger.export()
    assert exported[0]["source_session"] == "s1"
    assert exported[0]["intervals"] == [[100.0, 200.0]]

    assert ledger.delete(denver.id) is True
    assert ledger.delete(denver.id) is False  # already gone
    assert ledger.get(denver.id) is None
    # Erasure leaves a gap: Atlanta does not silently revive.
    assert ledger.recall("zack", "city").abstained
    atlanta = ledger.list_facts()[0]
    assert atlanta.superseded_by is None


def test_delete_cannot_cross_namespace():
    store = FactStore()
    mine = FactLedger("lordgrim", store=store)
    other = FactLedger("someone-else", store=store)
    fact = mine.remember("zack", "city", "Denver", source_session="s1",
                         valid_from=100.0)
    assert other.delete(fact.id) is False
    assert mine.get(fact.id) is not None


def test_persistence_roundtrip(tmp_path=None):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "facts.json"
        ledger = FactLedger("lordgrim", store=FactStore(path))
        ledger.remember("zack", "city", "Atlanta", source_session="s1",
                        valid_from=100.0)
        ledger.remember("zack", "city", "Denver", source_session="s2",
                        valid_from=200.0)
        reopened = FactLedger("lordgrim", store=FactStore(path))
        history = reopened.recall("zack", "city", mode="history")
        assert [f.value for f in history.facts] == ["Atlanta", "Denver"]
        assert history.facts[0].valid_to == 200.0


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print(f"ok {name}")
    print(f"{len(tests)} passed")
