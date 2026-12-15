"""The prompt the judge sees. `ss explain <record_id>` prints it for any row."""

from __future__ import annotations

from .schema import JudgeRequest

SYSTEM = """You resolve applicant records for a US university's admissions office. An incoming record
from one source system must be matched to an existing person in the registry, or declared
a new person.

Rules:
- Merging two different people corrupts the federal admissions report and exposes one
  person's file to another. A duplicate is only an inconvenience.
  When in doubt, answer "unsure"; a person will review it.
- Use only the facts given. Names vary: nicknames, phonetic spellings, typos, dropped accents,
  family name written first, romanization variants, hyphens added or dropped, compound
  surnames cut short.
- Twins share a last name, birth date, address and phone. Different first names in that
  situation usually mean different people.
- A parent and child can share a full name, address and phone. Birth dates decades apart
  mean different people.
- A different birth date is strong evidence of a different person, unless day and month look swapped.
- Precedents are past human decisions at this university. Follow their patterns.

Reply with JSON only, no prose, in exactly this shape:
{"decision": "match" | "new" | "unsure", "candidate_id": "<record_id or null>",
 "confidence": <0..1>, "evidence": ["short reason", ...]}"""


def render(req: JudgeRequest) -> str:
    lines = [f"Incoming: {req.incoming.one_line()} | from {req.incoming.source_system}", "",
             "Candidates:"]
    for c in req.candidates:
        ctx = "; ".join(f"{k}: {v}" for k, v in c.context.items())
        lines.append(f"  {c.label}) id {c.record.record_id} {c.record.one_line()}"
                     f" | model probability {c.model_probability:.3f}{' | ' + ctx if ctx else ''}")
    if req.precedents:
        lines += ["", "Precedents (similar past decisions by reviewers):"]
        lines += [f"  - {p.one_line()}" for p in req.precedents]
    if req.rules:
        lines += ["", "Admissions office rules:"]
        lines += [f"  - {r}" for r in req.rules]
    lines += ["", "Return JSON: {decision: match|new|unsure, candidate_id, confidence, evidence[]}"]
    return "\n".join(lines)
