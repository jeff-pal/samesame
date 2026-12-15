"""Stage 3: compare.

For each candidate pair, compute cheap similarity features. Every matcher after
this reads the same features, so the comparison between matchers is fair.

Names are compared in both orientations (first-first/last-last and swapped, which
also covers family-name-first) and the better one is kept, flagged as `swapped`.
Other keys: dob (exact / day_month_swapped / diff / missing) and dob_gap_years,
email (eq / same_local / name_only / diff / missing), phone and postal (eq / diff / missing),
program (same / same_field / same_level / diff / unreadable_code), program_sim,
level_eq and term_eq.
"""

from __future__ import annotations

from rapidfuzz.distance import JaroWinkler, Levenshtein
from rapidfuzz.fuzz import token_set_ratio

from .models import Record
from .normalize import clean, email_local, name_words, norm_email, norm_phone, parse_program, phonetic


def jw(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return JaroWinkler.similarity(a, b)


def last_name_sim(a: str, b: str) -> float:
    """Compound surnames: 'garcia' vs 'garcia lopez' counts as a strong match."""
    best = jw(a, b)
    for pa in a.split():
        for pb in b.split():
            if pa == pb and len(pa) > 2:
                best = max(best, 0.95)
    return best


def dob_level(a: Record, b: Record) -> str:
    if a.birth_date is None or b.birth_date is None:
        return "missing"
    if a.birth_date == b.birth_date:
        return "exact"
    x, y = a.birth_date, b.birth_date
    if x.year == y.year and x.month == y.day and x.day == y.month:
        return "day_month_swapped"
    return "diff"


UNDERGRAD = {"bs", "ba"}
GRADUATE = {"ms", "mba", "mpp"}


def _family(degree: str | None) -> str | None:
    return "ug" if degree in UNDERGRAD else "gr" if degree in GRADUATE else None


def program_level(a: Record, b: Record) -> str:
    pa, pb = parse_program(a.program), parse_program(b.program)
    if pa.is_code or pb.is_code:
        return "unreadable_code"
    if pa.degree == pb.degree and pa.field == pb.field:
        return "same" if pa.format == pb.format else "same_field"
    if _family(pa.degree) and _family(pa.degree) == _family(pb.degree) and pa.field != pb.field:
        return "same_level"
    return "diff"


def name_parts(r: Record) -> set[str]:
    """The cleaned first and last name (spaces dropped), as they would appear in an email handle."""
    return {p for p in (clean(r.first_name).replace(" ", ""), clean(r.last_name).replace(" ", "")) if len(p) >= 3}


def is_name_handle(local: str, *records: Record) -> bool:
    """Is this email local part built from a name on these records (michaelsmith, msmith, smithm)?

    Such a handle is shared by namesakes, and by a family: a twin's household address
    nicholas.johnsonlee matches Chloe Johnson-Lee's row as well as Nicholas's.
    """
    return any(part in local for r in records for part in name_parts(r))


def email_level(a: Record, b: Record) -> str:
    """eq / same_local / name_only / diff / missing.

    name_only: the same local part on two domains, but that local part is built from the name
    (ethan.haddad44 vs ethan_haddad07). Two people called Ethan Haddad write that too, so it
    adds nothing the name comparison hasn't already counted.
    """
    ea, eb = norm_email(a.email), norm_email(b.email)
    if not ea or not eb:
        return "missing"
    if ea == eb:
        return "eq"
    la, lb = email_local(a.email), email_local(b.email)
    if la == lb and len(la) >= 3:
        return "name_only" if is_name_handle(la, a, b) else "same_local"
    return "diff"


def _level(x: str, y: str) -> str:
    return "missing" if not x or not y else "eq" if x == y else "diff"


def compare(a: Record, b: Record) -> dict:
    """a = incoming row, b = master row."""
    # clean() drops hyphens ("smithrichards"); name_words keeps them as spaces.
    af, al = " ".join(name_words(a.first_name)), " ".join(name_words(a.last_name))
    bf, bl = " ".join(name_words(b.first_name)), " ".join(name_words(b.last_name))
    straight = (jw(af, bf), last_name_sim(al, bl))
    crossed = (jw(af, bl), last_name_sim(al, bf))
    # "Liam Nguyen" vs "Nguyen Liam": both crossed parts must look alike, not just one.
    swapped = min(crossed) >= 0.80 and sum(crossed) > sum(straight) + 0.1
    if swapped:
        af, al = al, af
        first_sim, last_sim = crossed[1], crossed[0]   # incoming last vs master first, and the reverse
    else:
        first_sim, last_sim = straight

    email = email_level(a, b)
    dob_gap = (abs(a.birth_date.year - b.birth_date.year)
               if a.birth_date and b.birth_date else None)
    return {
        "first_sim": round(first_sim, 3),
        "last_sim": round(last_sim, 3),
        "name_sim": round((first_sim + last_sim) / 2, 3),
        "first_exact": int(af == bf),
        "last_exact": int(al == bl),
        "first_phonetic": int(bool(af) and phonetic(af) == phonetic(bf)),
        "last_phonetic": int(bool(al) and phonetic(al) == phonetic(bl)),
        "first_edits": Levenshtein.distance(af, bf),
        "swapped": int(swapped),
        "dob": dob_level(a, b),
        "email": email,
        "phone": _level(norm_phone(a.phone), norm_phone(b.phone)),
        "postal": _level(clean(a.postal_code), clean(b.postal_code)),
        "program": program_level(a, b),
        "program_sim": round(token_set_ratio(clean(a.program), clean(b.program)) / 100, 3),
        "level_eq": int(a.level == b.level),
        "term_eq": int(a.entry_term == b.entry_term),
        "dob_gap_years": dob_gap,
    }
