"""Stage 6: people close the loop.

Each review decision is saved twice:
- as a precedent  -> RAG retrieves it the next time a similar row shows up
- as a golden label -> the eval set grows with real, hard cases

Two reviewers are provided:
- interactive: you, in the terminal (`ss review --batch 2`)
- oracle: reads the ground truth, to simulate a perfect reviewer (`--oracle`)
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from .evaluate import true_master_map
from .llm.schema import Precedent
from .models import Action, Decision, Record, Truth
from .rag.precedents import PrecedentStore


@dataclass
class Case:
    decision: Decision
    incoming: Record
    candidates: list[Record]


# A reviewer looks at a case and returns the master record_id it matches, None for a
# new person, or "skip".
Reviewer = Callable[[Case], str | None]


def gray_zone_cases(decisions: list[Decision], incoming: list[Record], master: list[Record]) -> list[Case]:
    inc = {r.record_id: r for r in incoming}
    mas = {m.record_id: m for m in master}
    return [Case(d, inc[d.record_id], [mas[c] for c in d.candidates[:3] if c in mas])
            for d in decisions if d.action == Action.REVIEW]


def oracle_reviewer(master: list[Record], truth: dict[str, Truth]) -> Reviewer:
    by_person = true_master_map(master, truth)

    def review(case: Case) -> str | None:
        return by_person.get(truth[case.incoming.record_id].person_id)

    return review


def record_review(case: Case, answer: str | None, store: PrecedentStore, labels_path: Path,
                  reviewer: str, batch: int) -> None:
    shown = {c.record_id: c for c in case.candidates}
    if answer and answer in shown:
        p = Precedent(precedent_id=f"p-{len(store) + 1:05d}", incoming=case.incoming,
                      candidate=shown[answer], verdict="same", reviewer=reviewer, decided_on=date.today())
        store.add(p)
    if case.candidates and answer != case.candidates[0].record_id:
        # The top candidate was wrong: that is a useful negative example too.
        store.add(Precedent(precedent_id=f"p-{len(store) + 1:05d}", incoming=case.incoming,
                            candidate=case.candidates[0], verdict="different", reviewer=reviewer,
                            decided_on=date.today()))
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    with labels_path.open("a") as f:
        f.write(json.dumps({"record_id": case.incoming.record_id, "batch": batch, "master_id": answer,
                            "reviewer": reviewer}) + "\n")


def run_review(cases: list[Case], reviewer: Reviewer, store: PrecedentStore, labels_path: Path,
               reviewer_name: str, batch: int) -> dict:
    stats = {"reviewed": 0, "skipped": 0, "same": 0, "new": 0}
    for case in cases:
        answer = reviewer(case)
        if answer == "skip":
            stats["skipped"] += 1
            continue
        if answer == "quit":
            break
        record_review(case, answer, store, labels_path, reviewer_name, batch)
        stats["reviewed"] += 1
        stats["same" if answer else "new"] += 1
    return stats
