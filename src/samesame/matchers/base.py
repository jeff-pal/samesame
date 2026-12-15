"""The one interface every matcher implements, plus the steps they share.

Every matcher takes the registry and one batch of incoming rows and returns one
Decision per incoming row. The eval harness only knows this interface, so a new
matcher (a different model, a different prompt) is scored the same way.
"""

from __future__ import annotations

import re
from typing import Protocol, runtime_checkable

from ..models import Action, Candidate, Decision, Record


# One gray zone for fs, splink and llm, so their review queues compare like for like.
FS_UPPER = 0.995        # link at or above (a false merge costs more than a duplicate)
FS_LOWER = 0.20         # new below
FS_MARGIN_BITS = 5.0    # and the best candidate must lead the runner-up by 5 bits (32x)


@runtime_checkable
class Matcher(Protocol):
    name: str

    def match(self, master: list[Record], incoming: list[Record]) -> list[Decision]: ...


def id_pass(master: list[Record], incoming: list[Record]) -> tuple[list[Decision], list[Record]]:
    """Stable IDs first. A (system, id) pair we already know is the strongest evidence there is.

    The key includes the system: the same number in two systems can be two people.
    Returns (decisions for rows linked by ID, rows that still need matching).
    """
    by_key = {(system, sid): m for m in master for system, sid in m.known_ids.items() if sid}
    done, rest = [], []
    for r in incoming:
        m = by_key.get((r.source_system, r.source_id)) if r.source_id else None
        if m is not None:
            done.append(Decision(record_id=r.record_id, action=Action.LINK, master_id=m.record_id,
                                 score=1.0, candidates=[m.record_id],
                                 reason=f"known {r.source_system} id", stage="id"))
        else:
            rest.append(r)
    return done, rest


GENERATION_YEARS = 15   # this far apart, two records are a parent and a child, not one applicant


def term_year(term: str | None) -> int | None:
    m = re.search(r"(19|20)\d\d", term or "")
    return int(m.group()) if m else None


def generation_gap(a: Record, b: Record) -> str | None:
    """Are these two records a generation apart? A parent and child can share name, phone,
    home email and ZIP; a weighted score adds those up and says "same person".

    - both birth dates known, years >= 15 apart -> "birth_date" (a different person: new)
    - a birth date missing, entry terms >= 15 years apart -> "entry_term" (can't tell: review)
    """
    if a.birth_date and b.birth_date:
        return "birth_date" if abs(a.birth_date.year - b.birth_date.year) >= GENERATION_YEARS else None
    ya, yb = term_year(a.entry_term), term_year(b.entry_term)
    if ya and yb and abs(ya - yb) >= GENERATION_YEARS:
        return "entry_term"
    return None


def guard_generations(record: Record, ranked: list[Candidate], upper: float, lower: float) -> list[Candidate]:
    """A hard rule after any score: never auto-link records a generation apart.

    Birth dates far apart cap the score below `lower` (new); entry terms far apart with no
    birth date to check cap it below `upper` (review). Re-sorts, so another candidate may lead.
    """
    hit = False
    for c in ranked:
        if why := generation_gap(record, c.master):
            cap = lower / 2 if why == "birth_date" else (lower + upper) / 2
            c.score = min(c.score, round(cap, 5))
            c.features["generation_gap"] = why
            hit = True
    if hit:
        ranked.sort(key=lambda c: (c.score, c.features.get("match_weight", 0.0)), reverse=True)
    return ranked


def anchored(a: Record, b: Record) -> bool:
    """Does anything beyond name, program and term tie these two records together?
    A birth date (exact or day/month swapped), the same email (or the same non-name handle), the
    same phone or the same ZIP code."""
    from ..features import email_level, dob_level   # features imports nothing from matchers
    from ..normalize import clean, norm_phone
    return (dob_level(a, b) in ("exact", "day_month_swapped")
            or email_level(a, b) in ("eq", "same_local")
            or bool(norm_phone(a.phone)) and norm_phone(a.phone) == norm_phone(b.phone)
            or bool(clean(a.postal_code)) and clean(a.postal_code) == clean(b.postal_code))


def guard_unanchored(record: Record, ranked: list[Candidate], upper: float, lower: float) -> list[Candidate]:
    """A hard rule after any score: no automatic link on name, program and term alone.

    With no birth date and new contact details (moved), "Liam Kowalski, BA Psychology, Fall 2026" fits
    the registry's Liam Kowalski and any new applicant with that name equally well. Weighted
    scores add up the agreeing fields and can still pass the link bar; this caps such a
    candidate in the gray zone so a person (or the judge) looks. It never makes a "new".

    A shared ZIP counts as an anchor here, but not for the SimulatedJudge (it wants a birth
    date, email or phone). On purpose: this guard only stops automatic links, so it can be
    lenient; the judge is what links a gray-zone row, so it asks for stronger evidence.
    """
    hit = False
    for c in ranked:
        if c.score >= upper and not anchored(record, c.master):
            c.score = round(min(c.score, (lower + upper) / 2), 5)
            c.features["unanchored"] = 1
            hit = True
    if hit:
        ranked.sort(key=lambda c: (c.score, c.features.get("match_weight", 0.0)), reverse=True)
    return ranked


def guard_note(record: Record, c: Candidate) -> str:
    """' (generation guard: birth years 36 apart)' when the guard capped this candidate, else ''."""
    why = c.features.get("generation_gap")
    if why == "birth_date" and record.birth_date and c.master.birth_date:
        return f" (generation guard: birth years {abs(record.birth_date.year - c.master.birth_date.year)} apart)"
    if why == "entry_term":
        ya, yb = term_year(record.entry_term), term_year(c.master.entry_term)
        years = f"{abs(ya - yb)} years" if ya and yb else "far"
        return f" (generation guard: entry terms {years} apart, no birth date to check)"
    if why:
        return f" (generation guard: {why})"
    return " (no birth date, email, phone or ZIP confirms it)" if c.features.get("unanchored") else ""


def gap(ranked: list[Candidate], key: str) -> float:
    """How far the best candidate is ahead of the runner-up, by score or by match weight (bits)."""
    if len(ranked) < 2:
        return float("inf")
    val = (lambda c: c.score) if key == "score" else (lambda c: float(c.features.get(key, c.score)))
    return val(ranked[0]) - val(ranked[1])


def _too_close(ranked: list[Candidate], second: float, margin: float, gap_key: str) -> str:
    """Why a high score still goes to review: the runner-up is too close. Bits matchers say it in bits,
    because probabilities near 1.0 all look alike. Only called with two or more candidates."""
    best = ranked[0]
    if gap_key == "score" or len(ranked) < 2:
        return f"best {best.score:.3f} too close to runner-up {second:.3f} (gap {gap(ranked, gap_key):.2f})"
    b, s = (float(c.features.get(gap_key, c.score)) for c in ranked[:2])
    return (f"best {b:+.2f} bits too close to runner-up {s:+.2f} bits "
            f"(gap {gap(ranked, gap_key):.2f} bits, needs {margin:g})")


def decide_with_thresholds(record: Record, ranked: list[Candidate], upper: float, lower: float,
                           margin: float, stage: str, gap_key: str = "score") -> Decision:
    """Two thresholds and a gray zone.

    best >= upper and clearly ahead of the runner-up -> link
    best <  lower                                     -> new
    anything else                                     -> review (the gray zone)

    "Clearly ahead" matters for twins: both twins can score 0.999. Probabilistic
    matchers compare match weights (bits) instead, which don't saturate at 1.0.
    """
    ids = [c.master.record_id for c in ranked[:5]]
    if not ranked:
        return Decision(record_id=record.record_id, action=Action.NEW, score=0.0,
                        reason="no candidates in any block", stage=stage)
    best = ranked[0]
    second = ranked[1].score if len(ranked) > 1 else 0.0
    note = guard_note(record, best)
    if best.score >= upper and gap(ranked, gap_key) >= margin:
        return Decision(record_id=record.record_id, action=Action.LINK, master_id=best.master.record_id,
                        score=best.score, candidates=ids, reason=f"score {best.score:.3f} >= {upper}",
                        stage=stage)
    if best.score < lower:
        return Decision(record_id=record.record_id, action=Action.NEW, score=best.score, candidates=ids,
                        reason=f"best score {best.score:.3f} < {lower}{note}", stage=stage)
    why = (_too_close(ranked, second, margin, gap_key)
           if best.score >= upper
           else f"score {best.score:.3f} between {lower} and {upper}") + note
    return Decision(record_id=record.record_id, action=Action.REVIEW, score=best.score, candidates=ids,
                    reason=why, stage=stage)


def apply_guards(record: Record, ranked: list[Candidate], upper: float, lower: float) -> list[Candidate]:
    """Both hard rules, in the order every matcher uses: generations first, then unanchored. In place."""
    return guard_unanchored(record, guard_generations(record, ranked, upper, lower), upper, lower)


def guarded_copy(record: Record, ranked: list[Candidate], upper: float, lower: float) -> list[Candidate]:
    """The guards on copies: the candidates passed in (scored once, before any guard) stay as they were.
    The guards cap scores relative to `upper` and `lower`, so other thresholds need a fresh run."""
    return apply_guards(record, [c.model_copy(update={"features": dict(c.features)}) for c in ranked], upper, lower)


def redecide(record: Record, ranked: list[Candidate], upper: float, lower: float, margin: float,
             stage: str, gap_key: str = "score") -> Decision:
    """Decide again with other thresholds, from candidates scored once (before any guard).
    Used by the teaching app's sliders; at the default thresholds it gives the matcher's own decision."""
    return decide_with_thresholds(record, guarded_copy(record, ranked, upper, lower), upper, lower,
                                  margin, stage, gap_key)
