"""Bitemporal fact ledger + abstention gate for Tri-Mind. Proof of concept.

Patterns reimplemented, not copied, after evaluating hymem
(github.com/codewithveek/hymem, evaluated 26 Dec 2026: clean static
scan, 118/118 checks, mock smoke test 8/8; declared Apache-2.0 but its
LICENSE file is a placeholder, so no hymem code is used here -- credit
for the architectural ideas, this is an independent stdlib-only
implementation in Tri-Mind's idiom).

Where it plugs into Tri-Mind
-----------------------------
* Observer memory: facts are (subject, attribute, value) triples with
  validity intervals. A contradicting later fact *supersedes* the old
  one -- closed with ``valid_to``, never deleted -- so "what do we
  believe now?", "what did we believe before the correction?" and
  "what changed, when?" all have real answers. That correction history
  is training signal for distillation / the anchor work, and idempotent
  hash ids make replay and self-replay safe to re-run.
* Morality / unease gate: recall counts supporting facts in plain
  code. Below ``abstain_threshold`` the gate abstains and escalates
  *before any model is called* -- no supporting facts, no Worker
  confabulation, the model is provably never asked. Thin support is a
  structural unease signal, decided by the coordinator, not the model.
* Provenance: every fact carries the ``source_session`` that produced
  it and when it was observed; facts are individually listable,
  exportable and deletable, so any Worker claim can be audited against
  the ledger (Morality audit trail) and a person can erase their facts.

Design rules
------------
* Namespace is required, no default: an accidentally shared namespace
  is a data leak, so it has to be a decision. ``speaker`` is an opaque
  stable id supplied by the caller, never invented by a model; in a
  shared namespace it keeps one person's facts from superseding
  another's. One person per namespace needs no speaker.
* Identity is ``hash(namespace, speaker, subject, attribute, value)``
  over case-folded, stripped fields: re-stating a fact is idempotent,
  re-ingesting a whole history changes nothing.
* Restating a superseded value *re-activates* it (a new validity
  interval opens on the same fact; the old interval stays queryable).
* Out-of-order writes are rejected, not silently merged: a fact whose
  ``valid_from`` precedes the active fact's start would corrupt the
  timeline, so the caller must fix its clock or its extraction.

Honest limits: exact (subject, attribute) lookup only -- no semantic
recall, no extraction (turning transcripts into triples is still a
model's job, and its quality bounds everything here); linear scan;
single-process JSON persistence, no locking. Prototype + synthetic
tests only; no real Tri-Mind traffic yet, no AGI claim.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union

__all__ = [
    "Fact", "FactStore", "FactLedger", "RecallResult", "GateResult",
    "ABSTAIN_ANSWER", "fact_id",
]

ABSTAIN_ANSWER = "I don't know based on the recorded facts."


def _norm(value: str) -> str:
    return " ".join(value.split()).casefold()


def _require_text(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value.strip()


def _require_time(name: str, value: Any) -> float:
    if (not isinstance(value, (int, float)) or isinstance(value, bool)
            or not math.isfinite(value)):
        raise ValueError(f"{name} must be finite epoch seconds, got {value!r}")
    return float(value)


def fact_id(namespace: str, speaker: Optional[str], subject: str,
            attribute: str, value: str) -> str:
    """Deterministic id: re-stating the same fact yields the same id."""
    parts = [_norm(namespace), _norm(speaker or ""), _norm(subject),
             _norm(attribute), _norm(value)]
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:32]


# ---------------------------------------------------------------------- fact
@dataclass(frozen=True)
class Fact:
    """One (subject, attribute, value) fact with its validity intervals.

    ``intervals`` is the bitemporal record: each (valid_from, valid_to)
    pair is a span where this value was the believed one; ``valid_to``
    is None while the fact is active. A re-activated fact has several
    intervals. ``observed_at`` / ``source_session`` are provenance:
    when and where the system learned it, which may differ from when
    it became true.
    """

    id: str
    namespace: str
    speaker: Optional[str]
    subject: str
    attribute: str
    value: str
    sentence: str                      # human-readable rendering, may be ""
    intervals: Tuple[Tuple[float, Optional[float]], ...]
    observed_at: float
    source_session: str
    supersedes: Optional[str] = None       # fact id this one replaced
    superseded_by: Optional[str] = None    # fact id that replaced this one

    @property
    def status(self) -> str:
        return "active" if self.intervals and self.intervals[-1][1] is None \
            else "superseded"

    @property
    def valid_from(self) -> float:
        return self.intervals[-1][0]

    @property
    def valid_to(self) -> Optional[float]:
        return self.intervals[-1][1]

    def covers(self, at: float) -> bool:
        return any(start <= at and (end is None or at < end)
                   for start, end in self.intervals)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id, "namespace": self.namespace,
            "speaker": self.speaker, "subject": self.subject,
            "attribute": self.attribute, "value": self.value,
            "sentence": self.sentence,
            "intervals": [[s, e] for s, e in self.intervals],
            "observed_at": self.observed_at,
            "source_session": self.source_session,
            "supersedes": self.supersedes,
            "superseded_by": self.superseded_by,
        }

    @classmethod
    def from_dict(cls, obj: Any) -> "Fact":
        if not isinstance(obj, dict):
            raise ValueError(f"fact is not a JSON object: {obj!r}")
        try:
            intervals = tuple(
                (_require_time("valid_from", s),
                 None if e is None else _require_time("valid_to", e))
                for s, e in obj["intervals"])
            if not intervals:
                raise ValueError("fact has no validity intervals")
            return cls(
                id=_require_text("id", obj["id"]),
                namespace=_require_text("namespace", obj["namespace"]),
                speaker=obj.get("speaker"),
                subject=_require_text("subject", obj["subject"]),
                attribute=_require_text("attribute", obj["attribute"]),
                value=_require_text("value", obj["value"]),
                sentence=obj.get("sentence", ""),
                intervals=intervals,
                observed_at=_require_time("observed_at", obj["observed_at"]),
                source_session=_require_text("source_session",
                                             obj["source_session"]),
                supersedes=obj.get("supersedes"),
                superseded_by=obj.get("superseded_by"),
            )
        except (KeyError, TypeError) as exc:
            raise ValueError(f"corrupt fact record: {exc}") from exc


# --------------------------------------------------------------------- store
class FactStore:
    """Shared fact storage; several ledgers (tenants) can sit on one store.

    ``path=None`` keeps facts in memory only. With a path, state is a
    single JSON document rewritten atomically (tmp file + replace) on
    every mutation -- prototype scale, no locking, one process.
    """

    def __init__(self, path: Optional[Union[str, os.PathLike]] = None) -> None:
        self.path = Path(path) if path is not None else None
        self._facts: Dict[str, Fact] = {}
        if self.path is not None and self.path.exists():
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            for record in raw.get("facts", []):
                fact = Fact.from_dict(record)
                self._facts[fact.id] = fact

    def _save(self) -> None:
        if self.path is None:
            return
        payload = json.dumps(
            {"facts": [f.to_dict() for f in self._facts.values()]},
            ensure_ascii=False, indent=1)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, self.path)

    def put(self, fact: Fact) -> None:
        self._facts[fact.id] = fact
        self._save()

    def remove(self, fact_id_: str) -> bool:
        if fact_id_ not in self._facts:
            return False
        del self._facts[fact_id_]
        self._save()
        return True

    def get(self, fact_id_: str) -> Optional[Fact]:
        return self._facts.get(fact_id_)

    def all(self) -> Tuple[Fact, ...]:
        return tuple(self._facts.values())

    def __len__(self) -> int:
        return len(self._facts)


# -------------------------------------------------------------------- recall
@dataclass(frozen=True)
class RecallResult:
    facts: Tuple[Fact, ...]     # chronological by first valid_from
    abstained: bool             # support below threshold: do not answer
    support: int
    threshold: int

    @property
    def context_block(self) -> str:
        """Prompt-ready rendering; superseded values stay visible."""
        lines = []
        for fact in self.facts:
            line = fact.sentence or (
                f"{fact.subject} / {fact.attribute} = {fact.value}")
            span = f"valid from {fact.valid_from:g}"
            if fact.valid_to is not None:
                span += f" to {fact.valid_to:g} (superseded)"
            lines.append(f"- [{span} · session {fact.source_session}] {line}")
        return "\n".join(lines)


@dataclass(frozen=True)
class GateResult:
    answer: str
    abstained: bool
    escalate: bool              # route to Morality scrutiny, in code
    model_called: bool
    recall: RecallResult


# -------------------------------------------------------------------- ledger
class FactLedger:
    """One tenant's view of a FactStore: Observer memory + Morality gate."""

    def __init__(self, namespace: str, *, speaker: Optional[str] = None,
                 store: Optional[FactStore] = None,
                 abstain_threshold: int = 1) -> None:
        self.namespace = _require_text("namespace", namespace)
        self.speaker = _require_text("speaker", speaker) \
            if speaker is not None else None
        if (not isinstance(abstain_threshold, int)
                or isinstance(abstain_threshold, bool)
                or abstain_threshold < 1):
            raise ValueError("abstain_threshold must be a positive int")
        self.abstain_threshold = abstain_threshold
        self.store = store if store is not None else FactStore()

    # -- scoping ---------------------------------------------------------
    def _mine(self, fact: Fact) -> bool:
        return (_norm(fact.namespace) == _norm(self.namespace)
                and _norm(fact.speaker or "") == _norm(self.speaker or ""))

    def _slot(self, subject: str, attribute: str) -> List[Fact]:
        return [f for f in self.store.all() if self._mine(f)
                and _norm(f.subject) == _norm(subject)
                and _norm(f.attribute) == _norm(attribute)]

    # -- writing -----------------------------------------------------------
    def remember(self, subject: str, attribute: str, value: str, *,
                 source_session: str, valid_from: Optional[float] = None,
                 observed_at: Optional[float] = None,
                 sentence: str = "") -> Fact:
        """Record a fact, superseding any active different value.

        Idempotent: re-stating the active value returns it unchanged.
        Restating a superseded value re-activates that fact with a new
        validity interval. Returns the (now active) fact.
        """
        subject = _require_text("subject", subject)
        attribute = _require_text("attribute", attribute)
        value = _require_text("value", value)
        source_session = _require_text("source_session", source_session)
        start = _require_time("valid_from",
                              time.time() if valid_from is None else valid_from)
        observed = _require_time(
            "observed_at", start if observed_at is None else observed_at)
        fid = fact_id(self.namespace, self.speaker, subject, attribute, value)
        existing = self.store.get(fid)
        if existing is not None and existing.status == "active":
            return existing  # idempotent re-ingest: nothing changes

        slot = self._slot(subject, attribute)
        active = next((f for f in slot if f.status == "active"), None)
        if active is not None and start < active.valid_from:
            raise ValueError(
                f"out-of-order fact: valid_from {start:g} precedes active "
                f"fact's {active.valid_from:g} for "
                f"({subject}, {attribute}); timeline would corrupt")
        if active is not None:
            closed = replace(
                active,
                intervals=active.intervals[:-1]
                + ((active.valid_from, start),),
                superseded_by=fid)
            self.store.put(closed)

        if existing is not None:  # re-activation of a superseded value
            revived = replace(
                existing,
                intervals=existing.intervals + ((start, None),),
                observed_at=observed, source_session=source_session,
                sentence=sentence or existing.sentence,
                supersedes=active.id if active else existing.supersedes,
                superseded_by=None)
            self.store.put(revived)
            return revived

        fact = Fact(
            id=fid, namespace=self.namespace, speaker=self.speaker,
            subject=subject, attribute=attribute, value=value,
            sentence=sentence, intervals=((start, None),),
            observed_at=observed, source_session=source_session,
            supersedes=active.id if active else None)
        self.store.put(fact)
        return fact

    def remember_many(self, facts: Iterable[Dict[str, Any]]) -> List[Fact]:
        return [self.remember(**fact) for fact in facts]

    # -- reading -----------------------------------------------------------
    def recall(self, subject: str, attribute: Optional[str] = None, *,
               mode: str = "current",
               at: Optional[float] = None) -> RecallResult:
        """Look up facts. Modes: current | history | point_in_time.

        ``abstained`` is True when support is below the threshold --
        the caller (coordinator) must not let a model answer then.
        """
        if mode not in ("current", "history", "point_in_time"):
            raise ValueError(f"unknown recall mode {mode!r}")
        if mode == "point_in_time":
            if at is None:
                raise ValueError("point_in_time recall needs at=<epoch>")
            at = _require_time("at", at)
        subject = _require_text("subject", subject)
        facts = [f for f in self.store.all() if self._mine(f)
                 and _norm(f.subject) == _norm(subject)
                 and (attribute is None
                      or _norm(f.attribute) == _norm(attribute))]
        if mode == "current":
            facts = [f for f in facts if f.status == "active"]
        elif mode == "point_in_time":
            facts = [f for f in facts if f.covers(at)]  # type: ignore[arg-type]
        facts.sort(key=lambda f: (f.intervals[0][0], f.attribute, f.value))
        support = len(facts)
        return RecallResult(tuple(facts),
                            abstained=support < self.abstain_threshold,
                            support=support,
                            threshold=self.abstain_threshold)

    def answer(self, subject: str, attribute: str,
               model: Callable[[str], str], *,
               mode: str = "current") -> GateResult:
        """Morality/unease gate: answer only on sufficient support.

        Below threshold this abstains and escalates *without calling
        ``model``* -- the refusal is plain code, not a model verdict.
        ``model`` receives the recall context block and returns text.
        """
        recall = self.recall(subject, attribute, mode=mode)
        if recall.abstained:
            return GateResult(answer=ABSTAIN_ANSWER, abstained=True,
                              escalate=True, model_called=False,
                              recall=recall)
        return GateResult(answer=model(recall.context_block),
                          abstained=False, escalate=False,
                          model_called=True, recall=recall)

    # -- provenance ----------------------------------------------------------
    def list_facts(self, *, source_session: Optional[str] = None,
                   status: Optional[str] = None) -> Tuple[Fact, ...]:
        """Every fact in this namespace/speaker, optionally filtered."""
        if status not in (None, "active", "superseded"):
            raise ValueError(f"unknown status filter {status!r}")
        facts = [f for f in self.store.all() if self._mine(f)
                 and (source_session is None
                      or f.source_session == source_session)
                 and (status is None or f.status == status)]
        facts.sort(key=lambda f: (f.intervals[0][0], f.subject, f.attribute))
        return tuple(facts)

    def get(self, fact_id_: str) -> Optional[Fact]:
        fact = self.store.get(fact_id_)
        return fact if fact is not None and self._mine(fact) else None

    def delete(self, fact_id_: str) -> bool:
        """Erase one fact (provenance/privacy). No predecessor revives:
        deletion is erasure, the gap stays visible in history."""
        fact = self.get(fact_id_)
        if fact is None:
            return False
        for other in self.store.all():
            if other.superseded_by == fact_id_:
                self.store.put(replace(other, superseded_by=None))
            if other.supersedes == fact_id_:
                self.store.put(replace(other, supersedes=None))
        return self.store.remove(fact_id_)

    def export(self) -> List[Dict[str, Any]]:
        return [f.to_dict() for f in self.list_facts()]

    def __len__(self) -> int:
        return len(self.list_facts())
