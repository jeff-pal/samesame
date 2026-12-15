"""Baseline 2: hand-written fuzzy rules.

Standardize -> block -> compare -> a weighted score you write by hand -> two thresholds.

The weights below are the kind an engineer picks after looking at some data. They
work, but every weight is a guess, and the rules don't know that Bob is Robert or
that a legacy code like GR-MBA-FT means "MBA (Full-Time)". Fellegi-Sunter (next
matcher) learns the weights from the data instead.

Each field gives a score from 0 to 1; the total is the weighted sum:
- name    0.40  Jaro-Winkler of first + last (phonetic match on both counts as 0.92)
- dob     0.20  exact 1, day/month swapped 0.7, different 0
- email   0.15  same address 1, same local part on another domain 0.7, different 0
- phone   0.10  same number 1, different 0
- postal  0.05  same ZIP 1, different 0
- program 0.05  same 1, same degree+field in another format 0.6, same level 0.2
- level   0.025 undergraduate/graduate agree
- term    0.025 entry terms agree (weak: a reapplicant changes term)
A missing value scores 0.5: no evidence either way.

Two hard rules on top, shared with fs and splink. base.guard_unanchored: no automatic link
when only name, program and term agree. base.guard_generations: records a
generation apart are never linked. A parent and child can share name, phone, email
and ZIP; only the birth date (or, without one, the decades between entry terms)
tells them apart, and the weighted sum alone can't see that.

Thresholds: link at >= 0.85, new below 0.70. With no birth date the best possible
score is 0.90, so the link bar must sit below that or no undated row ever links.

The weights are a parameter (`weights=`), so you can try your own: the teaching app's
sliders pass them in. Leave it out and you get WEIGHTS.
"""

from __future__ import annotations

from ..blocking import BlockIndex
from ..features import compare
from ..models import Candidate, Decision, Record
from .base import apply_guards, decide_with_thresholds, id_pass

DOB_SCORE = {"exact": 1.0, "day_month_swapped": 0.7, "missing": 0.5, "diff": 0.0}
EMAIL_SCORE = {"eq": 1.0, "same_local": 0.7, "name_only": 0.5, "missing": 0.5, "diff": 0.0}
EQ_SCORE = {"eq": 1.0, "missing": 0.5, "diff": 0.0}
PROGRAM_SCORE = {"same": 1.0, "same_field": 0.6, "same_level": 0.2, "unreadable_code": 0.5, "diff": 0.0}

WEIGHTS = {"name": 0.40, "dob": 0.20, "email": 0.15, "phone": 0.10,
           "postal": 0.05, "program": 0.05, "level": 0.025, "term": 0.025}


def rule_score(f: dict, weights: dict[str, float] = WEIGHTS) -> float:
    name = f["name_sim"]
    if f["first_phonetic"] and f["last_phonetic"]:
        name = max(name, 0.92)   # Mathew / Matheu
    parts = {
        "name": name,
        "dob": DOB_SCORE[f["dob"]],
        "email": EMAIL_SCORE[f["email"]],
        "phone": EQ_SCORE[f["phone"]],
        "postal": EQ_SCORE[f["postal"]],
        "program": PROGRAM_SCORE[f["program"]],
        "level": f["level_eq"],
        "term": f["term_eq"],
    }
    return round(sum(weights[k] * v for k, v in parts.items()), 4)


def rank_features(r: Record, pairs: list[tuple[Record, dict]], weights: dict[str, float],
                  upper: float, lower: float) -> list[Candidate]:
    """Score already compared pairs [(registry record, features)], best first, guards applied."""
    cands = [Candidate(master=m, score=rule_score(f, weights), features=dict(f)) for m, f in pairs]
    cands.sort(key=lambda c: c.score, reverse=True)
    return apply_guards(r, cands, upper, lower)


class FuzzyRulesMatcher:
    name = "fuzzy"

    def __init__(self, upper: float = 0.85, lower: float = 0.70, margin: float = 0.05,
                 weights: dict[str, float] | None = None) -> None:
        self.upper, self.lower, self.margin = upper, lower, margin
        self.weights = WEIGHTS if weights is None else weights

    def rank(self, index: BlockIndex, r: Record) -> list[Candidate]:
        pairs = [(m, compare(r, m)) for m in index.candidates(r)]
        return rank_features(r, pairs, self.weights, self.upper, self.lower)

    def match(self, master: list[Record], incoming: list[Record]) -> list[Decision]:
        decisions, rest = id_pass(master, incoming)
        index = BlockIndex(master)
        for r in rest:
            decisions.append(decide_with_thresholds(r, self.rank(index, r), self.upper, self.lower,
                                                    self.margin, stage="rules"))
        return decisions
