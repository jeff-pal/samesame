"""Stage 1: standardize.

Lowercase, trim, strip accents and punctuation, and parse program names into parts
(degree, field, format), plus email and phone cleanup. Matching works on these normalized values, never raw text.

Rules handle the variation we can predict (Comp Sci -> computer science, FT -> full time).
What they can't parse, such as legacy SIS program codes (GR-MBA-FT), stays opaque
here on purpose: that is where the LLM judge plus retrieved precedents earn their place.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

import jellyfish

DEGREES = {"bs", "ba", "ms", "mba", "mpp"}
DEGREE_PHRASES = {
    "master of business administration": "mba", "bachelor of science": "bs",
    "bachelor of arts": "ba", "master of science": "ms", "master of public policy": "mpp",
}
# Abbreviations the generator (and real applicants) produce in the field part.
FIELD_ABBREVIATIONS = {
    "comp": "computer", "cs": "computer science", "sci": "science", "econ": "economics",
    "bio": "biology", "eng": "english", "engr": "engineering", "mech": "mechanical",
    "psych": "psychology", "psy": "psychology", "fin": "finance", "stats": "statistics",
    "pol": "policy", "admin": "administration", "bus": "business", "ds": "data science",
}
# "Eng" is ambiguous: after "mech"/"mechanical" it means engineering, otherwise English.
ENGINEERING_AFTER = {"mechanical"}
# Filler words that carry no meaning in a field name ("Bachelor of Science in Biology").
FIELD_FILLER = {"in", "of"}
# Legacy SIS program codes such as GR-MBA-FT: we cannot read them by rule.
LEGACY_CODE = re.compile(r"^(UG|GR)-[A-Z]{2,4}-[A-Z]{2}$")


@lru_cache(maxsize=100_000)
def clean(text: str | None) -> str:
    """'  José O'Brien ' -> 'jose obrien'."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[^a-z0-9 ]", "", text.lower())
    return re.sub(r"\s+", " ", text).strip()


@lru_cache(maxsize=100_000)
def phonetic(text: str | None) -> str:
    """Metaphone code: Mathew and Matheu both become 'M0'."""
    t = clean(text).replace(" ", "")
    return jellyfish.metaphone(t) if t else ""


@dataclass(frozen=True)
class ParsedProgram:
    degree: str | None
    field: str | None
    format: str | None      # "full time" | "part time" | None
    raw: str
    is_code: bool = False   # legacy code we can't read

    def key(self) -> str:
        return f"{self.degree}|{self.field}|{self.format}"


@lru_cache(maxsize=100_000)
def parse_program(text: str) -> ParsedProgram:
    """'MBA (Full-Time)' -> ParsedProgram('mba', 'business administration', 'full time')."""
    if LEGACY_CODE.match(text.strip()):
        return ParsedProgram(None, None, None, text, is_code=True)
    t = text.lower().replace(".", "")
    t = re.sub(r"[-_/(),]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    for phrase, deg in DEGREE_PHRASES.items():
        t = t.replace(phrase, deg)
    fmt = None
    if re.search(r"\bfull time\b|\bft\b", t):
        fmt = "full time"
    elif re.search(r"\bpart time\b|\bpt\b", t):
        fmt = "part time"
    t = re.sub(r"\bfull time\b|\bpart time\b|\bft\b|\bpt\b", " ", t)
    tokens = clean(t).split()
    degree = None
    if tokens and tokens[0] in DEGREES:
        degree = tokens.pop(0)
    words: list[str] = []
    for tok in tokens:
        if tok in FIELD_FILLER:
            continue
        if tok in ("eng", "engr") and words and words[-1] in ENGINEERING_AFTER:
            words.append("engineering")
            continue
        words.extend(FIELD_ABBREVIATIONS.get(tok, tok).split())
    field = " ".join(words) or None
    if degree == "mba" and field is None:
        field = "business administration"
    if degree == "mpp" and field is None:
        field = "public policy"
    return ParsedProgram(degree, field, fmt, text)


def norm_email(e: str | None) -> str:
    """' Maria.Lopez+apps@Gmail.com ' -> 'maria.lopez@gmail.com'."""
    if not e or "@" not in e:
        return (e or "").strip().lower()
    local, _, domain = e.strip().lower().rpartition("@")
    return f"{local.split('+', 1)[0]}@{domain}"


def email_local(e: str | None) -> str:
    """'maria.lopez98@gmail.com' -> 'marialopez'."""
    local = norm_email(e).split("@", 1)[0]
    return re.sub(r"[._\d]", "", local)


def norm_phone(p: str | None) -> str:
    """'+1 (617) 555-0142' -> '6175550142'."""
    return re.sub(r"\D", "", p or "")[-10:]


def name_parts(first: str, last: str) -> tuple[str, str]:
    return clean(first), clean(last)


def name_words(text: str | None) -> list[str]:
    """Hyphen and space are the same separator: 'Smith-Richards' -> ['smith', 'richards']."""
    return clean((text or "").replace("-", " ")).split()
