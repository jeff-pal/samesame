"""The gray-zone judge.

Two implementations of one interface:

LLMJudge        a real model behind a provider. Adds what production needs:
                - a disk cache (same prompt -> no second call, no second bill)
                - retries with exponential backoff for API errors
                - validation retries: a bad JSON answer is sent back with the error
                - a semaphore so at most N calls run at once
                - a usage meter: calls, tokens, cost, latency

SimulatedJudge  runs offline with no API key, so you can run the whole pipeline
                today. It imitates the two things an LLM adds over rules:
                world knowledge (Bob = Robert, Matheu sounds like Mathew, twins
                share a birth date, a parent is born decades before a child) and
                reading the context it is given (admissions office rules that
                explain legacy program codes, precedents).
                It is NOT a language model: it is a stand-in that reads the same
                JudgeRequest. Swap in --llm anthropic|openai|ollama for the real thing.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import re
import time
from pathlib import Path
from typing import Protocol

from pydantic import ValidationError

from ..generator import NICKNAMES, ROMANIZATION
from ..features import email_level, jw, last_name_sim, program_level
from ..normalize import (FIELD_ABBREVIATIONS, ParsedProgram, clean, name_words, norm_phone,
                         parse_program, phonetic)
from ..matchers.base import GENERATION_YEARS, term_year, generation_gap
from .prompt import SYSTEM, render
from .providers import LLMProvider
from .schema import JudgeAnswer, JudgeRequest


class UsageMeter:
    def __init__(self, price_in: float = 0.0, price_out: float = 0.0) -> None:
        self.price_in, self.price_out = price_in, price_out   # USD per million tokens
        self.calls = self.cache_hits = self.retries = 0
        self.input_tokens = self.output_tokens = 0
        self.latencies_ms: list[float] = []

    def add(self, input_tokens: int, output_tokens: int, ms: float) -> None:
        self.calls += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.latencies_ms.append(ms)

    def as_dict(self) -> dict:
        lat = sorted(self.latencies_ms)
        p95 = lat[min(len(lat) - 1, int(0.95 * len(lat)))] if lat else 0.0
        return {
            "calls": self.calls, "cache_hits": self.cache_hits, "retries": self.retries,
            "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
            "cost_usd": (self.input_tokens * self.price_in + self.output_tokens * self.price_out) / 1e6,
            "p95_ms": round(p95, 1),
        }


class Judge(Protocol):
    name: str
    meter: UsageMeter

    async def judge(self, request: JudgeRequest) -> JudgeAnswer: ...


def parse_answer(text: str, request: JudgeRequest) -> JudgeAnswer:
    """Pull the JSON object out of the reply and validate it."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object in the reply")
    answer = JudgeAnswer.model_validate(json.loads(m.group(0)))
    answer.check_against(request)
    return answer


def answer_errors(e: Exception) -> list[str]:
    """Why a reply was rejected, one line per problem."""
    if isinstance(e, ValidationError):
        return [f"{'.'.join(map(str, x['loc'])) or 'answer'}: {x['msg']}" for x in e.errors()]
    return [str(e)[:300]]


class LLMJudge:
    def __init__(self, provider: LLMProvider, cache_dir: Path | None = Path(".cache/llm"),
                 concurrency: int = 4, max_retries: int = 3,
                 price_in: float = 0.0, price_out: float = 0.0) -> None:
        self.provider = provider
        self.name = f"{provider.name}:{provider.model}"
        self.cache_dir = cache_dir
        self.semaphore = asyncio.Semaphore(concurrency)
        self.max_retries = max_retries
        self.meter = UsageMeter(price_in, price_out)

    def _cache_path(self, prompt: str) -> Path | None:
        if not self.cache_dir:
            return None
        key = hashlib.sha256(f"{self.name}\n{SYSTEM}\n{prompt}".encode()).hexdigest()[:24]
        return self.cache_dir / f"{key}.json"

    async def judge(self, request: JudgeRequest, attempts: list[dict] | None = None) -> JudgeAnswer:
        """`attempts`, if given, collects one {raw, valid, errors} per provider call (the teaching app shows them)."""
        prompt = render(request)
        path = self._cache_path(prompt)
        if path and path.exists():
            self.meter.cache_hits += 1
            return JudgeAnswer.model_validate_json(path.read_text())

        log = attempts if attempts is not None else []
        last_error = ""
        for attempt in range(self.max_retries + 1):
            text = prompt if not last_error else (
                f"{prompt}\n\nYour previous reply was rejected: {last_error}\nReply with valid JSON only.")
            try:
                async with self.semaphore:
                    t0 = time.perf_counter()
                    resp = await self.provider.complete(SYSTEM, text)
                    self.meter.add(resp.input_tokens, resp.output_tokens, 1000 * (time.perf_counter() - t0))
            except Exception as e:                              # API error: back off and retry
                # Only the type: a provider's message can quote a key, so it never reaches a log or prompt.
                log.append({"raw": None, "valid": False, "errors": [f"provider error: {type(e).__name__}"]})
                last_error = ""
                if attempt == self.max_retries:
                    raise
                await asyncio.sleep(min(30, 2 ** attempt + random.random()))
                self.meter.retries += 1
                continue
            try:                                                # a reply came back: is it a valid answer?
                answer = parse_answer(resp.text, request)
                log.append({"raw": resp.text, "valid": True, "errors": []})
                break
            except (ValidationError, ValueError, TypeError) as e:   # JSONDecodeError is a ValueError
                last_error = str(e)[:300]                       # bad answer: tell the model why
                log.append({"raw": resp.text, "valid": False, "errors": answer_errors(e)})
            self.meter.retries += 1
        else:
            # Never save an invalid answer. Unsure is the safe default: a person decides.
            return JudgeAnswer(decision="unsure", confidence=0.0,
                               evidence=[f"no valid answer after retries: {last_error}"])

        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(answer.model_dump_json())
        return answer


# --- the offline stand-in ------------------------------------------------------------------

def _knows_nickname(a: str, b: str) -> bool:
    for full, nicks in NICKNAMES.items():
        group = {clean(full), *map(clean, nicks)}
        if a in group and b in group:
            return True
    return False


# What an LLM would know, or read off rule 1, about legacy codes such as GR-MBA-FT.
_CODE_FIELDS = {"MBA": "business administration", "CS": "computer science", "FIN": "finance",
                "DS": "data science", "PP": "public policy", "ME": "mechanical engineering"}
_CODE_DEGREES = {"MBA": "mba", "PP": "mpp"}


def _decode_program_code(code: str) -> ParsedProgram | None:
    """GR-MBA-FT -> (mba, business administration, full time). Only once a rule or precedent explains codes."""
    m = re.match(r"^(UG|GR)-([A-Z]{2,4})-([A-Z]{2})$", code.strip())
    if not m:
        return None
    _, prog, tail = m.groups()
    field = _CODE_FIELDS.get(prog) or FIELD_ABBREVIATIONS.get(prog.lower())
    if not field:
        return None
    fmt = {"FT": "full time", "PT": "part time"}.get(tail)
    degree = _CODE_DEGREES.get(prog) or (tail.lower() if tail in ("BS", "BA", "MS") else None)
    return ParsedProgram(degree, field, fmt, code)


def _code_level(code: str) -> str | None:
    return {"UG": "undergraduate", "GR": "graduate"}.get(code[:2])


def _alum_returning(inc, cand) -> bool:
    """An undergraduate record from years back and a graduate application now: an alum back for grad
    school. A new level and program are expected then, not evidence of another person."""
    if (inc.level, cand.level) != ("graduate", "undergraduate"):
        return False
    yi, yc = term_year(inc.entry_term), term_year(cand.entry_term)
    return bool(yi and yc and 3 <= yi - yc < GENERATION_YEARS)


def _last(name: str) -> str:
    """Hyphen and space are the same separator, so 'Smith-Richards' keeps two parts."""
    return " ".join(name_words(name))


class SimulatedJudge:
    """A rule-based stand-in for an LLM. Read the class docstring of this module first."""

    name = "simulated"

    def __init__(self, latency_ms: float = 0.0) -> None:
        self.meter = UsageMeter()
        self.latency_ms = latency_ms

    # name evidence: what an LLM knows about names that string distance doesn't
    def _names(self, inc, cand, aliases: set[frozenset]) -> tuple[float, str, bool]:
        """Returns (points, evidence, first names clearly differ)."""
        af, al, bf, bl = clean(inc.first_name), _last(inc.last_name), clean(cand.first_name), _last(cand.last_name)
        if jw(af, bl) + last_name_sim(al, bf) > jw(af, bf) + last_name_sim(al, bl) + 0.3:
            af, al = clean(al), _last(af)
            swapped = " (family name written first)"
        else:
            swapped = ""

        def first_same(x, y):
            if x == y:
                return 3, "same first name"
            if _knows_nickname(x, y):
                return 2.5, f"'{x}' is a common nickname of '{y}'"
            if frozenset((x, y)) in aliases:
                return 2.5, f"a precedent says '{x}' and '{y}' are the same person"
            if phonetic(x) == phonetic(y):
                return 2, f"'{x}' sounds like '{y}'"
            if jw(x, y) >= 0.88:
                return 1.5, f"'{x}' looks like a typo of '{y}'"
            return -4, f"different first names ('{x}' vs '{y}')"

        def last_same(x, y):
            if x.replace(" ", "") == y.replace(" ", ""):
                return 2, "same last name" if x == y else "same last name, hyphen added or dropped"
            if (" " in x or " " in y) and last_name_sim(x, y) >= 0.95:
                return 1.5, "compound surname cut short"
            if any(clean(v) == y for v in ROMANIZATION.get(x.title(), [])):
                return 1.5, f"'{x}' and '{y}' are two romanizations of one family name"
            if phonetic(x) == phonetic(y) or jw(x, y) >= 0.9:
                return 1, f"'{x}' is a spelling variant of '{y}'"
            return -4, f"different last names ('{x}' vs '{y}')"

        f, fe = first_same(af, bf)
        l, le = last_same(al, bl)
        return f + l, f"{fe}; {le}{swapped}", f < 0

    def _program(self, inc, cand, can_read_codes: bool) -> tuple[float, str]:
        level = program_level(inc, cand)
        if level == "same":
            return 1.5, "same program"
        if level == "same_field":
            return 1.0, "same program, other format"
        if level != "unreadable_code":
            return -1.0, f"different program ('{inc.program}' vs '{cand.program}')"
        code, other = (inc, cand) if parse_program(inc.program).is_code else (cand, inc)
        dec = _decode_program_code(code.program) if can_read_codes else None
        if not dec:
            return 0.0, f"program '{code.program}' is a code I can't read"
        po = parse_program(other.program)
        if po.is_code:
            other_dec = _decode_program_code(other.program) if can_read_codes else None
            same = other_dec is not None and other_dec.field == dec.field
        else:
            same = po.field == dec.field and _code_level(code.program) == other.level
        if same:
            return 1.5, f"program code '{code.program}' decodes to '{other.program}'"
        return -1.0, f"program code '{code.program}' is a different program than '{other.program}'"

    def _contact(self, inc, cand) -> tuple[float, list[str], bool]:
        """Returns (points, evidence, an email or phone agrees)."""
        pts, ev = 0.0, []
        # Same levels as the model's email feature: a handle built from the name (michael.smith@)
        # on another domain is not an anchor; two people called Michael Smith write that too.
        level = email_level(inc, cand)
        if level == "eq":
            pts += 2; ev.append("same email")  # noqa: E702
        elif level == "same_local":
            pts += 1; ev.append("same email name, other domain")  # noqa: E702
        if norm_phone(inc.phone) and norm_phone(inc.phone) == norm_phone(cand.phone):
            pts += 1; ev.append("same phone")  # noqa: E702
        anchored = bool(ev)
        if inc.postal_code and inc.postal_code == cand.postal_code:
            pts += 0.5
        return pts, ev, anchored

    async def judge(self, request: JudgeRequest) -> JudgeAnswer:
        if self.latency_ms:
            await asyncio.sleep(self.latency_ms / 1000)
        prompt = render(request)
        self.meter.add(len(SYSTEM + prompt) // 4, 60, self.latency_ms)   # rough token count

        inc = request.incoming
        can_read_codes = any("program code" in r.lower() for r in request.rules) or any(
            parse_program(p.incoming.program).is_code or parse_program(p.candidate.program).is_code
            for p in request.precedents)
        aliases = {frozenset((clean(p.incoming.first_name), clean(p.candidate.first_name)))
                   for p in request.precedents if p.verdict == "same"}

        scored = []
        for c in request.candidates:
            m = c.record
            pts, ev_name, first_differs = self._names(inc, m, aliases)
            evidence = [ev_name]
            can_link = not first_differs          # twins rule: a different first name is a different person
            anchored = False                      # something beyond name and program must agree
            if inc.birth_date and m.birth_date:
                years = abs(inc.birth_date.year - m.birth_date.year)
                if inc.birth_date == m.birth_date:
                    pts += 3; anchored = True; evidence.append("same birth date")  # noqa: E702
                    if first_differs:
                        evidence.append("same family and birth date, other first name: likely twins")
                elif (inc.birth_date.month, inc.birth_date.day) == (m.birth_date.day, m.birth_date.month):
                    pts += 1.5; anchored = True; evidence.append("birth day and month swapped")  # noqa: E702
                else:
                    pts -= 4; evidence.append("different birth date")  # noqa: E702
                if years >= GENERATION_YEARS:
                    pts -= 8; can_link = False  # noqa: E702
                    evidence.append(f"born {years} years apart: a parent and child, not one person")
            else:
                evidence.append("birth date missing")
                if generation_gap(inc, m) == "entry_term":
                    pts -= 3; can_link = False  # noqa: E702
                    evidence.append(f"entry terms {inc.entry_term} vs {m.entry_term}: maybe a parent and child")
            alum = _alum_returning(inc, m)
            prog, ev_prog = self._program(inc, m, can_read_codes)
            if alum and prog < 0:
                prog, ev_prog = 0.0, (f"undergraduate in {m.entry_term}, now applying to a graduate program: "
                                      "an alum back for grad school")
            pts += prog
            evidence.append(ev_prog)
            contact, ev_contact, contact_agrees = self._contact(inc, m)
            pts += contact
            evidence += ev_contact
            if not (anchored or contact_agrees):
                # namesakes: a common name plus a popular program is not enough to merge two files
                can_link = False
                evidence.append("only name and program agree: no birth date, email or phone confirms it")
            if inc.level != m.level and not alum:
                pts -= 1; evidence.append(f"different level ({inc.level} vs {m.level})")  # noqa: E702
            scored.append((pts, can_link, c, evidence))

        scored.sort(key=lambda s: s[0], reverse=True)
        best_pts, can_link, best, ev = scored[0]
        second = scored[1][0] if len(scored) > 1 else -99
        if can_link and best_pts >= 6 and best_pts - second >= 2:
            return JudgeAnswer(decision="match", candidate_id=best.record.record_id,
                               confidence=round(min(0.99, 0.55 + 0.05 * best_pts), 2),
                               evidence=[f"candidate {best.label}: " + "; ".join(ev)])
        if best_pts <= 0:
            # nothing points to any candidate: as sure as a person would be (>= 0.8)
            return JudgeAnswer(decision="new", confidence=round(min(0.95, 0.8 - 0.03 * best_pts), 2),
                               evidence=[f"best candidate {best.label}: " + "; ".join(ev)])
        why = ("evidence against linking" if not can_link
               else "two candidates look alike" if best_pts - second < 2
               else "evidence is not strong enough")
        return JudgeAnswer(decision="unsure", candidate_id=best.record.record_id, confidence=0.5,
                           evidence=[why, f"candidate {best.label}: " + "; ".join(ev)])
