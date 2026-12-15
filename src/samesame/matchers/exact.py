"""Baseline 1: exact matching. What a system that trusts IDs does.

1. Known (source_system, source_id) in the registry -> link.
2. Same normalized first name, last name and birth date (exactly one registry row) -> link.
3. Otherwise -> new record: no ID match, new record.

It never sends anything to review, so every miss is a duplicate. It is the floor
every other matcher must beat.
"""

from __future__ import annotations

from collections import defaultdict

from ..models import Action, Decision, Record
from ..normalize import clean
from .base import id_pass


class ExactMatcher:
    name = "exact"

    def match(self, master: list[Record], incoming: list[Record]) -> list[Decision]:
        decisions, rest = id_pass(master, incoming)
        index: dict[tuple, list[Record]] = defaultdict(list)
        for m in master:
            index[(clean(m.first_name), clean(m.last_name), m.birth_date)].append(m)
        for r in rest:
            hits = index.get((clean(r.first_name), clean(r.last_name), r.birth_date), [])
            if len(hits) == 1 and r.birth_date is not None:
                decisions.append(Decision(record_id=r.record_id, action=Action.LINK,
                                          master_id=hits[0].record_id, score=1.0,
                                          candidates=[hits[0].record_id],
                                          reason="same name and birth date", stage="exact"))
            else:
                decisions.append(Decision(record_id=r.record_id, action=Action.NEW, score=0.0,
                                          reason="no exact match", stage="exact"))
        return decisions
