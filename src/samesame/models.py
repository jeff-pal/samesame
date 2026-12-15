"""The data every stage passes around.

A *record* is one applicant row from one source system (CRM, Common App, ...).
The *registry* is what the university already knows (clean, with IDs).
Each source system sends a *batch* of incoming records. For every incoming record a
matcher outputs a *decision*: link it to a registry record, create a new person,
or send it to review (the gray zone).

Ground truth (which real person a row is) lives in a separate file, so matchers
can never peek at it. Only the eval harness and the simulated reviewer read it.
"""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


SOURCE_SYSTEMS: tuple[str, ...] = ("crm", "common_app", "test_scores", "legacy_sis", "events")


class Record(BaseModel):
    """One applicant row from one source system. Everything a matcher is allowed to see."""

    record_id: str = Field(description="Row id inside its file, e.g. 'r-0042' or 'b3-0107'")
    source_system: str = Field(description="Which system sent it; one of SOURCE_SYSTEMS")
    source_id: str | None = Field(None, description="That system's own id; missing or regenerated in bad uploads")
    known_ids: dict[str, str] = Field(default_factory=dict, description="Registry rows only: system -> id")
    first_name: str
    last_name: str
    birth_date: date | None = None
    email: str | None = None
    phone: str | None = None
    postal_code: str | None = None
    level: Literal["undergraduate", "graduate"]
    entry_term: str
    program: str

    def full_name(self) -> str:
        return f"{self.first_name} {self.last_name}"

    def one_line(self) -> str:
        dob = self.birth_date.strftime("%m/%d/%Y") if self.birth_date else "?"
        return (
            f'"{self.first_name} {self.last_name}" | {self.level} "{self.program}" ({self.entry_term}) | '
            f"born {dob} | email {self.email or '-'} | phone {self.phone or '-'} | zip {self.postal_code or '-'} | "
            f"{self.source_system} id {self.source_id or '-'}"
        )


class Truth(BaseModel):
    """Ground truth for one row. Hidden from matchers."""

    person_id: str = Field(description="The real-world person this row describes")
    damage: list[str] = Field(default_factory=list, description="What the simulator did to this row")
    ring_id: str | None = Field(None, description="Set when the row belongs to a planted fraud ring")


class Action(StrEnum):
    LINK = "link"      # same person as master_id
    NEW = "new"        # a person we have never seen
    REVIEW = "review"  # gray zone: a person (or the LLM judge) must decide


class Decision(BaseModel):
    record_id: str
    action: Action
    master_id: str | None = None          # set when action == LINK
    score: float | None = None            # matcher-specific score of the best candidate
    candidates: list[str] = Field(default_factory=list, description="registry ids considered, best first")
    reason: str = ""
    stage: str = ""                       # which stage made the call: id, rules, fs, splink, llm, ...
    judge: dict | None = None             # the LLM answer, if the judge saw this record


class Candidate(BaseModel):
    """A registry record proposed for an incoming record, with its score and features."""

    master: Record
    score: float
    features: dict[str, float | int | str | None] = Field(default_factory=dict)
