"""What goes into the judge and what must come out.

The answer is validated with Pydantic. An answer that doesn't parse, or names a
candidate we didn't offer, is rejected and retried, never saved.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from ..models import Record


class CandidateView(BaseModel):
    label: str                      # "A", "B", ... as shown in the prompt
    record: Record
    model_probability: float        # what the cheap model (Fellegi-Sunter) thought
    context: dict = Field(default_factory=dict)   # extra facts from "database joins"


class Precedent(BaseModel):
    """A past human decision. RAG retrieves similar ones as few-shot examples."""

    precedent_id: str
    incoming: Record
    candidate: Record
    verdict: Literal["same", "different"]
    note: str = ""
    reviewer: str = "reviewer"
    decided_on: date = Field(default_factory=date.today)

    def text(self) -> str:
        """What gets embedded and searched."""
        return (f"{self.incoming.first_name} {self.incoming.last_name} | {self.incoming.program} || "
                f"{self.candidate.first_name} {self.candidate.last_name} | {self.candidate.program}")

    def one_line(self) -> str:
        return (f'"{self.incoming.first_name} {self.incoming.last_name}" for "{self.incoming.program}" vs '
                f'"{self.candidate.first_name} {self.candidate.last_name}" for "{self.candidate.program}": '
                f"{'SAME person' if self.verdict == 'same' else 'DIFFERENT people'}"
                f"{' (' + self.note + ')' if self.note else ''} ({self.reviewer}, {self.decided_on.isoformat()})")


class JudgeRequest(BaseModel):
    incoming: Record
    candidates: list[CandidateView]
    precedents: list[Precedent] = Field(default_factory=list)
    rules: list[str] = Field(default_factory=list)


class JudgeAnswer(BaseModel):
    decision: Literal["match", "new", "unsure"]
    candidate_id: str | None = Field(None, description="record_id of the matched candidate")
    confidence: float = Field(ge=0.0, le=1.0, strict=True)   # strict: true or "0.9" is invalid, not 1.0 or 0.9
    evidence: list[str] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def _match_needs_candidate(self) -> "JudgeAnswer":
        if self.decision == "match" and not self.candidate_id:
            raise ValueError("decision 'match' requires candidate_id")
        return self

    def check_against(self, request: JudgeRequest) -> None:
        """Reject answers that point at a record we didn't offer."""
        ids = {c.record.record_id for c in request.candidates}
        labels = {c.label: c.record.record_id for c in request.candidates}
        if self.candidate_id in labels:            # model answered "A" instead of the id
            self.candidate_id = labels[self.candidate_id]
        if self.decision == "match" and self.candidate_id not in ids:
            raise ValueError(f"candidate_id {self.candidate_id!r} is not one of {sorted(ids)}")
