"""The eval harness: run any matcher on the same data and turn decisions into numbers.

Outcome of one incoming row, given the ground truth:

    link to the right registry record          -> TP  (true match found)
    link to a wrong record, or to anyone when
      the person is really new              -> FP  (FALSE MERGE: the dangerous error)
    new person, but a registry record exists  -> FN  (duplicate: history stays behind)
    new person, and really new              -> TN
    review                                   -> sent to a person (costs time, not safety)

    precision        = TP / (TP + FP)        of the links we made, how many were right
    recall           = TP / (rows that have a registry record)   how many matches we found on our own
    false-merge rate = FP / rows
    review rate      = review / rows

Recall counts only automatic links. A row in review is not wrong, but a person
still has to do the work, so a matcher can't buy recall by reviewing everything.
"""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field

from .blocking import BlockIndex
from .models import Action, Decision, Record, Truth


@dataclass
class Metrics:
    matcher: str
    rows: int
    tp: int
    fp: int
    fn: int
    tn: int
    review: int
    precision: float
    recall: float
    false_merge_rate: float
    duplicate_rate: float
    review_rate: float
    seconds: float
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    cost_per_1000_rows: float = 0.0
    p95_judge_ms: float = 0.0
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


def true_master_map(master: list[Record], truth: dict[str, Truth]) -> dict[str, str]:
    """person_id -> registry record_id."""
    return {truth[m.record_id].person_id: m.record_id for m in master}


def outcome(d: Decision, true_master: str | None) -> str:
    if d.action == Action.REVIEW:
        return "review"
    if d.action == Action.LINK:
        return "tp" if d.master_id == true_master else "fp"
    return "fn" if true_master else "tn"


def score(name: str, decisions: list[Decision], master: list[Record], truth: dict[str, Truth],
          seconds: float = 0.0, usage: dict | None = None) -> tuple[Metrics, dict[str, str]]:
    by_person = true_master_map(master, truth)
    outcomes: dict[str, str] = {}
    for d in decisions:
        outcomes[d.record_id] = outcome(d, by_person.get(truth[d.record_id].person_id))
    c = Counter(outcomes.values())
    n = len(decisions)
    has_master = sum(1 for d in decisions if truth[d.record_id].person_id in by_person)
    usage = usage or {}
    cost = usage.get("cost_usd", 0.0)
    m = Metrics(
        matcher=name, rows=n, tp=c["tp"], fp=c["fp"], fn=c["fn"], tn=c["tn"], review=c["review"],
        precision=c["tp"] / max(1, c["tp"] + c["fp"]),
        recall=c["tp"] / max(1, has_master),
        false_merge_rate=c["fp"] / max(1, n),
        duplicate_rate=c["fn"] / max(1, n),
        review_rate=c["review"] / max(1, n),
        seconds=seconds,
        llm_calls=usage.get("calls", 0),
        input_tokens=usage.get("input_tokens", 0),
        output_tokens=usage.get("output_tokens", 0),
        cost_usd=cost,
        cost_per_1000_rows=1000 * cost / max(1, n),
        p95_judge_ms=usage.get("p95_ms", 0.0),
    )
    return m, outcomes


def run(matcher, master: list[Record], incoming: list[Record], truth: dict[str, Truth]):
    t0 = time.perf_counter()
    decisions = matcher.match(master, incoming)
    seconds = time.perf_counter() - t0
    usage = matcher.usage() if hasattr(matcher, "usage") else None
    metrics, outcomes = score(matcher.name, decisions, master, truth, seconds, usage)
    return metrics, decisions, outcomes


def blocking_recall(master: list[Record], incoming: list[Record], truth: dict[str, Truth]) -> float:
    """Share of rows with a true registry record where blocking proposes that record (or the ID matches).

    An ID hit counts only when (system, id) points at the true record: the same number in
    another system can belong to someone else (a reused ID), and that is not a hit.
    """
    by_person = true_master_map(master, truth)
    by_key = {(s, i): m.record_id for m in master for s, i in m.known_ids.items() if i}
    index = BlockIndex(master)
    hit = total = 0
    for r in incoming:
        tm = by_person.get(truth[r.record_id].person_id)
        if not tm:
            continue
        total += 1
        if by_key.get((r.source_system, r.source_id)) == tm or any(m.record_id == tm for m in index.candidates(r)):
            hit += 1
    return hit / max(1, total)


def errors_by_damage(outcomes: dict[str, str], truth: dict[str, Truth]) -> list[dict]:
    """For each kind of damage: how many rows had it and how each matcher handled them.

    This is the 'improve the pipeline' loop: the tags with the most FP / FN / review
    tell you which rule, feature or prompt to work on next.
    """
    table: dict[str, Counter] = defaultdict(Counter)
    for rid, out in outcomes.items():
        tags = truth[rid].damage or ["clean"]
        for t in tags:
            table[t]["rows"] += 1
            table[t][out] += 1
    rows = []
    for tag, c in table.items():
        rows.append({"damage": tag, "rows": c["rows"], "false_merge": c["fp"], "duplicate": c["fn"],
                     "review": c["review"], "correct": c["tp"] + c["tn"]})
    return sorted(rows, key=lambda r: (r["false_merge"], r["duplicate"], r["review"]), reverse=True)


def gate(metrics: list[Metrics], max_false_merge_rate: float, min_precision: float) -> list[str]:
    """CI gate: a list of failures (empty = pass). Prompt and model changes are tested like code."""
    fails = []
    for m in metrics:
        if m.false_merge_rate > max_false_merge_rate:
            fails.append(f"{m.matcher}: false-merge rate {m.false_merge_rate:.2%} > {max_false_merge_rate:.2%}")
        if m.precision < min_precision:
            fails.append(f"{m.matcher}: precision {m.precision:.3f} < {min_precision:.3f}")
    return fails
