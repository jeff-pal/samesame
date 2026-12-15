"""The course data set, loaded once and cached: every view reads it through CourseData."""

from __future__ import annotations

import importlib.util
import threading
from dataclasses import dataclass, field
from functools import cache, cached_property
from pathlib import Path
from typing import Any

from ..generator import load_truth, read_jsonl
from ..blocking import BlockIndex
from ..features import compare
from ..models import Candidate, Decision, Record, Truth

_MISSING = object()


def splink_missing() -> str | None:
    """Why Splink can't run here, or None when it can."""
    if importlib.util.find_spec("splink") is None or importlib.util.find_spec("duckdb") is None:
        return "Splink is not installed. Install the extra: pip install -e '.[splink]' (samesame[splink])"
    return None


@dataclass
class Fitted:
    """One matcher fitted on one batch, scored once. Thresholds are applied later, per request."""

    matcher: Any
    id_decisions: list[Decision]      # rows the ID pass linked (thresholds never touch them)
    rest: list[Record]                # rows that still need matching
    ranked: dict[str, list[Candidate]] = field(default_factory=dict)   # before any guard
    pairs: dict[str, list[tuple[Record, dict]]] = field(default_factory=dict)   # fuzzy: compared pairs


class CourseData:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        # functools.cache on bound methods would keep self alive forever; per-instance caches instead
        self.registry = cache(self._registry)
        self.incoming = cache(self._incoming)
        self.truth = cache(self._truth)
        self._fits: dict[tuple, Any] = {}   # (kind, matcher, batch) -> fitted model or metrics
        self._lock = threading.Lock()

    def batches(self) -> list[int]:
        return sorted(int(p.stem.split("_")[1]) for p in self.data_dir.glob("batch_*.jsonl"))

    def _registry(self) -> list[Record]:
        return read_jsonl(self.data_dir / "registry.jsonl")

    def _incoming(self, batch: int) -> list[Record]:
        path = self.data_dir / f"batch_{batch:02d}.jsonl"
        if not path.exists():
            raise KeyError(f"batch {batch} not found")
        return read_jsonl(path)

    def _truth(self) -> dict[str, Truth]:
        return load_truth(self.data_dir)

    @cached_property
    def _registry_by_person(self) -> dict[str, str]:
        t = self.truth()
        return {t[m.record_id].person_id: m.record_id for m in self.registry()}

    @cached_property
    def _registry_by_id(self) -> dict[str, Record]:
        return {m.record_id: m for m in self.registry()}

    def true_registry_id(self, record_id: str) -> str | None:
        """The registry record of the same real person, or None for a new person. Answer key only."""
        return self._registry_by_person.get(self.truth()[record_id].person_id)

    def registry_record(self, record_id: str) -> Record:
        return self._registry_by_id[record_id]

    @cached_property
    def block_index(self) -> BlockIndex:
        return BlockIndex(self.registry())

    def find(self, record_id: str) -> Record | None:
        """Any record by id: a registry id (r-0001) or a batch id (b2-0001)."""
        if record_id in self._registry_by_id:
            return self._registry_by_id[record_id]
        head, _, _ = record_id.partition("-")
        if head.startswith("b") and head[1:].isdigit():
            try:
                return next((x for x in self.incoming(int(head[1:])) if x.record_id == record_id), None)
            except KeyError:
                return None
        return None

    def answer_key(self, record_id: str) -> dict:
        """What the row really is. The matcher can't see this; the app shows it labeled."""
        rid = self.true_registry_id(record_id)
        return {"registry_id": rid,
                "registry": self.registry_record(rid).model_dump(mode="json") if rid else None,
                "damage": self.truth()[record_id].damage}

    def row(self, r: Record) -> dict:
        return {"record": r.model_dump(mode="json"), "answer_key": self.answer_key(r.record_id)}

    def blocking_hit(self, r: Record) -> bool | None:
        """Did blocking propose the true registry record? None when the row is a new person."""
        rid = self.true_registry_id(r.record_id)
        if rid is None:
            return None
        return any(m.record_id == rid for m in self.block_index.candidates(r))

    def lookalike(self, r: Record) -> Record | None:
        """The registry candidate (not the true match) that looks most like this row.

        Name similarity plus one point for each agreeing birth date, phone and ZIP, so a twin
        (other first name, same household) beats a stranger who merely shares the first name.
        Measured against the row's true registry record when it has one: the row itself may have
        lost its birth date or moved, but its true record still shares the household with the twin.
        """
        true = self.true_registry_id(r.record_id)
        others = [m for m in self.block_index.candidates(r) if m.record_id != true]
        base = self.registry_record(true) if true else r

        def alike(m: Record) -> float:
            f = compare(base, m)
            return f["name_sim"] + (f["dob"] == "exact") + (f["phone"] == "eq") + (f["postal"] == "eq")
        return max(others, key=alike, default=None)

    def pair_examples(self, rows: list[Record]) -> list[dict]:
        """One real pair per teaching case, picked by damage tag. A label with no row is skipped.

        - "same" cases pair the row with its true registry record.
        - "different" cases (twins, namesakes, parent/child) pair it with its closest look-alike.
        """
        truth = self.truth()
        cases = [  # label, tag, needs, why
            ("nickname", "nickname", "same", "Same person, different first name: Bill vs William."),
            ("swapped names", "names_swapped", "same", "Same person, first and last name entered the wrong way round."),
            ("twins", "twin", "different", "Two people. Same last name, birth date, phone and ZIP. Only the first name differs."),
            ("legacy program code", "program_code", "same", "Same person. One system sends a code (GR-MBA-FT), the other a title."),
            ("bait namesake", "namesake", "different", "Two people with the same full name. Birth date and ZIP differ."),
            ("parent/child", "parent_child", "different", "Parent and child share a name and a household. Birth years are a generation apart."),
            ("moved", "moved", "same", "Same person at a new address: ZIP and phone changed."),
        ]
        out = []
        for label, tag, kind, why in cases:
            for x in rows:
                if tag not in truth[x.record_id].damage:
                    continue
                rid = self.true_registry_id(x.record_id)
                other = self.registry_record(rid) if kind == "same" and rid else \
                    self.lookalike(x) if kind == "different" else None
                if other is not None:
                    out.append({"label": label, "why": why, "a": x.model_dump(mode="json"),
                                "b": other.model_dump(mode="json")})
                    break
        return out

    # --- fitted matchers, cached per (matcher, batch) for the life of the process -----------------
    def _cached(self, key: tuple, build):
        value = self._fits.get(key, _MISSING)   # .get: a sandbox write may drop old llm+rag entries meanwhile
        if value is _MISSING:
            with self._lock:   # two cold requests fit once
                value = self._fits.get(key, _MISSING)
                if value is _MISSING:
                    value = self._fits[key] = build()
        return value

    def fitted(self, name: str, batch: int) -> Fitted:
        """fs, splink or fuzzy on one batch. fs and splink train here (slow the first time)."""
        from ..matchers.base import id_pass

        def build() -> Fitted:
            done, rest = id_pass(self.registry(), self.incoming(batch))
            if name == "fuzzy":
                from ..matchers.fuzzy_rules import FuzzyRulesMatcher
                pairs = {r.record_id: [(m, compare(r, m)) for m in self.block_index.candidates(r)] for r in rest}
                return Fitted(FuzzyRulesMatcher(), done, rest, pairs=pairs)
            if name == "fs":
                from ..matchers.fellegi_sunter import FellegiSunterMatcher
                m = FellegiSunterMatcher()
            elif name == "splink":
                from ..matchers.splink_matcher import SplinkMatcher
                m = SplinkMatcher()
            else:
                raise ValueError(f"no fitted model for {name!r}")
            return Fitted(m, done, rest, ranked=m.score_all(self.registry(), rest) if rest else {})

        self.incoming(batch)   # KeyError for an unknown batch, before anything is cached
        return self._cached(("fit", name, batch), build)

    def fs_decisions(self, batch: int) -> list[Decision]:
        """fs's own decisions on one batch (default thresholds), from the cached fit: no second EM run."""
        from ..matchers.base import FS_LOWER, FS_MARGIN_BITS, FS_UPPER, redecide

        fit = self.fitted("fs", batch)   # outside _cached: its lock is not reentrant

        def build() -> list[Decision]:
            return fit.id_decisions + [redecide(x, fit.ranked[x.record_id], FS_UPPER, FS_LOWER, FS_MARGIN_BITS,
                                                stage="fs", gap_key="match_weight") for x in fit.rest]

        return self._cached(("decisions", "fs", batch), build)

    def rings(self, batch: int, keys: tuple[str, ...], min_people: int):
        """Ring report for one batch and options (checked keys, see rings.check_options). People come from fs."""
        from ..rings import find_rings
        decisions = self.fs_decisions(batch)
        return self._cached(("rings", keys, min_people, batch),
                            lambda: find_rings(self.registry(), self.incoming(batch), keys, min_people, decisions))

    def eval_metrics(self, name: str, batch: int) -> dict:
        """The `ss eval` row for one matcher on one batch (llm uses the simulated judge)."""
        from ..evaluate import run
        from ..matchers import make_matcher

        if name == "llm+rag":
            return self.rag_run(batch)[0]

        def build() -> dict:
            matcher = make_matcher(name, self.data_dir)
            return run(matcher, self.registry(), self.incoming(batch), self.truth())[0].as_dict()

        self.incoming(batch)
        return self._cached(("eval", name, batch), build)

    # --- precedents: the course ships the store `ss generate` leaves (empty until someone reviews) ----
    @property
    def default_precedents(self) -> Path:
        return self.data_dir / "precedents.jsonl"     # where make_matcher and ss review look

    def rules(self) -> list[str]:
        from ..rag.precedents import load_rules
        return load_rules(self.data_dir / "admissions_rules.md")   # the file make_matcher reads

    def precedent_store(self):
        """(store, "default", 0). The site keeps a reader's own reviews in the browser, not here."""
        from ..rag.precedents import PrecedentStore
        if not hasattr(self, "_store"):
            self._store = PrecedentStore(self.default_precedents)
        return self._store, "default", 0

    def store_note(self) -> str | None:
        return None

    def rag_run(self, batch: int) -> tuple[dict, list[Decision], str, int]:
        """llm+rag (simulated judge) on one batch: (ss eval row, decisions, store kind, store size)."""
        store, kind, _ = self.precedent_store()
        self.incoming(batch)
        metrics, decisions = self._cached(("rag", "llm+rag", batch), lambda: self._rag(batch, store))
        return metrics, decisions, kind, len(store)

    def rag_baseline(self, batch: int) -> list[Decision]:
        """llm+rag decisions with the shipped store: the gray zone `ss review` would show."""
        return self.rag_run(batch)[1]

    def _rag(self, batch: int, store) -> tuple[dict, list[Decision]]:
        from ..evaluate import run
        from ..llm.judge import SimulatedJudge
        from ..matchers.llm_judge import LLMJudgeMatcher
        matcher = LLMJudgeMatcher(SimulatedJudge(), store=store, rules=self.rules())
        metrics, decisions, _ = run(matcher, self.registry(), self.incoming(batch), self.truth())
        return metrics.as_dict(), decisions
