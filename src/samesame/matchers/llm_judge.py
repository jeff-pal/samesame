"""LLM judge for the gray zone, with or without RAG.

    Fellegi-Sunter scores every candidate pair (cheap)
      p >= upper            -> link   (no LLM call)
      p <  lower            -> new    (no LLM call)
      in between            -> the judge sees the row and its top candidates
          match, confident  -> link
          new, confident    -> new
          unsure / not confident enough -> review by a person, with the judge's evidence

With RAG (store is set), each request also carries:
- the k most similar past human decisions (precedents), found by embedding search
- the admissions office rules (local knowledge, e.g. how legacy program codes are written)
- per-candidate context from "joins": earlier spellings reviewers accepted for that person

Every request also says which systems already know each candidate, and flags a
candidate the generation guard capped (a parent and child can look like one applicant).

The judge never has the last word on a merge it isn't confident about: the
min_confidence bar and the 'unsure' answer keep people in the loop.
"""

from __future__ import annotations

import asyncio

from ..llm.judge import Judge
from ..llm.schema import CandidateView, JudgeAnswer, JudgeRequest
from ..models import Action, Candidate, Decision, Record
from ..rag.precedents import PrecedentStore, query_text
from .base import FS_LOWER, FS_MARGIN_BITS, FS_UPPER, gap, guard_note, id_pass
from .fellegi_sunter import FellegiSunterMatcher


class LLMJudgeMatcher:
    def __init__(self, judge: Judge, store: PrecedentStore | None = None, rules: list[str] | None = None,
                 upper: float = FS_UPPER, lower: float = FS_LOWER, min_confidence: float = 0.8,
                 max_candidates: int = 3, k_precedents: int = 4, margin_bits: float = FS_MARGIN_BITS) -> None:
        self.judge = judge
        self.store = store
        self.rules = rules or []
        # Same thresholds as fs: the judge sees exactly fs's gray zone, so every row it
        # resolves is one less for a person, and it never adds reviews fs didn't have.
        self.upper, self.lower, self.margin_bits = upper, lower, margin_bits
        self.min_confidence = min_confidence
        self.max_candidates = max_candidates
        self.k = k_precedents
        self.name = "llm+rag" if store is not None else "llm"
        self.base = FellegiSunterMatcher(upper=upper, lower=lower, margin_bits=margin_bits)
        self.requests: dict[str, JudgeRequest] = {}

    def usage(self) -> dict:
        return self.judge.meter.as_dict()

    # --- building the request (the retrieval part) --------------------------------------
    def build_request(self, r: Record, ranked: list[Candidate]) -> JudgeRequest:
        views = []
        for label, c in zip("ABCDEFG", ranked[: self.max_candidates]):
            ctx: dict = {"last seen": "registry"}
            if c.master.known_ids:
                ctx["known to"] = ", ".join(sorted(c.master.known_ids))
            if note := guard_note(r, c):
                ctx["warning"] = note.strip(" ()")
            if self.store is not None:
                spellings = sorted({f"{p.incoming.first_name} {p.incoming.last_name}"
                                    for p in self.store.items
                                    if p.verdict == "same" and p.candidate.record_id == c.master.record_id})
                if spellings:
                    ctx["earlier spellings accepted by reviewers"] = ", ".join(spellings)
            views.append(CandidateView(label=label, record=c.master, model_probability=c.score, context=ctx))
        precedents = []
        if self.store is not None:
            q = query_text(r, ranked[0].master if ranked else None)
            precedents = [p for _, p in self.store.search(q, k=self.k)]
        return JudgeRequest(incoming=r, candidates=views, precedents=precedents,
                            rules=self.rules if self.store is not None else [])

    # --- matching ------------------------------------------------------------------------
    def _base_decision(self, r: Record, ranked: list[Candidate]) -> Decision | None:
        ids = [c.master.record_id for c in ranked[:5]]
        if not ranked or ranked[0].score < self.lower:
            note = guard_note(r, ranked[0]) if ranked else ""
            return Decision(record_id=r.record_id, action=Action.NEW, score=ranked[0].score if ranked else 0.0,
                            candidates=ids, reason=f"model probability < {self.lower}{note}", stage="fs")
        if ranked[0].score >= self.upper and gap(ranked, "match_weight") >= self.margin_bits:
            return Decision(record_id=r.record_id, action=Action.LINK, master_id=ranked[0].master.record_id,
                            score=ranked[0].score, candidates=ids,
                            reason=f"model probability >= {self.upper}", stage="fs")
        return None   # gray zone

    @staticmethod
    def _guard_overrules(r: Record, ranked: list[Candidate], candidate_id: str | None) -> tuple[Action, str] | None:
        """The hard guards outrank the judge. A 'match' on a candidate the guards capped is not a link:
        birth dates a generation apart -> new; entry terms a generation apart, or nothing but name,
        program and term in common -> review by a person."""
        chosen = next((c for c in ranked if c.master.record_id == candidate_id), None)
        if chosen is None:
            return Action.REVIEW, " (judge picked a record that is not a candidate)"
        why = chosen.features.get("generation_gap")
        if why == "birth_date":
            return Action.NEW, guard_note(r, chosen)
        if why or chosen.features.get("unanchored"):
            return Action.REVIEW, guard_note(r, chosen)
        return None

    def decide_answer(self, r: Record, ranked: list[Candidate],
                      ans: JudgeAnswer) -> tuple[Decision, tuple[Action, str] | None]:
        """The judge's answer -> a decision. Returns it with the guard's override, if the guard overruled."""
        ids = [c.master.record_id for c in ranked[:5]]
        base = dict(record_id=r.record_id, score=ranked[0].score, candidates=ids,
                    judge=ans.model_dump(), stage=self.name)
        reason = "; ".join(ans.evidence)
        if ans.decision == "match" and ans.confidence >= self.min_confidence:
            if overruled := self._guard_overrules(r, ranked, ans.candidate_id):
                action, why = overruled
                return Decision(action=action, reason=f"judge said match ({ans.confidence:.2f}), "
                                                      f"overruled{why}: {reason}", **base), overruled
            return Decision(action=Action.LINK, master_id=ans.candidate_id,
                            reason=f"judge: match ({ans.confidence:.2f}) {reason}", **base), None
        if ans.decision == "new" and ans.confidence >= self.min_confidence:
            return Decision(action=Action.NEW, reason=f"judge: new ({ans.confidence:.2f}) {reason}", **base), None
        return Decision(action=Action.REVIEW,
                        reason=f"judge: {ans.decision} ({ans.confidence:.2f}) {reason}", **base), None

    async def _judge_all(self, gray: list[tuple[Record, list[Candidate]]]) -> list[Decision]:
        async def one(r: Record, ranked: list[Candidate]) -> Decision:
            req = self.build_request(r, ranked)
            self.requests[r.record_id] = req
            ans = await self.judge.judge(req)
            return self.decide_answer(r, ranked, ans)[0]

        return await asyncio.gather(*(one(r, ranked) for r, ranked in gray))

    def match(self, master: list[Record], incoming: list[Record]) -> list[Decision]:
        decisions, rest = id_pass(master, incoming)
        return decisions + self.decide_ranked(rest, self.base.rank_all(master, rest))

    def decide_ranked(self, rest: list[Record], ranked_all: dict[str, list[Candidate]]) -> list[Decision]:
        """Decide rows whose candidates fs already scored and guarded: easy ones by threshold,
        the gray zone by the judge. The teaching app calls this with other thresholds."""
        decisions: list[Decision] = []
        gray = []
        for r in rest:
            ranked = ranked_all[r.record_id]
            d = self._base_decision(r, ranked)
            if d is None:
                gray.append((r, ranked))
            else:
                decisions.append(d)
        decisions.extend(asyncio.run(self._judge_all(gray)))
        return decisions
