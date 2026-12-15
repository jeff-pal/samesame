"""The course views: every number the jeffpalheta.com identity resolution course shows.

Each view is a pure function of the course data (a seeded `ss generate` set) and its
arguments, and returns plain JSON-ready dicts. Nothing here serves requests: `ss export-site`
calls the views once and writes their answers as static JSON (see export.py).

Matchers never see ground truth. These views may, because they teach and evaluate, but they
always put it under an `answer_key` field.
"""

from __future__ import annotations

import asyncio
import math
from collections import Counter
from dataclasses import asdict
from datetime import date
from types import SimpleNamespace
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from ..blocking import block_keys
from ..evaluate import blocking_recall, score
from ..features import compare
from ..matchers import ALL
from ..matchers.base import (FS_LOWER, FS_MARGIN_BITS, FS_UPPER, decide_with_thresholds, guarded_copy, id_pass,
                              redecide)
from ..matchers.fuzzy_rules import WEIGHTS, FuzzyRulesMatcher, rank_features, rule_score
from ..models import Action, Decision, Record
from ..normalize import clean, email_local, name_words, norm_email, norm_phone, parse_program, phonetic
from . import data as learn_data
from .data import CourseData
from .source import get_source


class NotFound(LookupError):
    """A batch, record or symbol the course data doesn't have."""


class BadRequest(ValueError):
    """Arguments a view can't answer: an unknown matcher, a registry row where a batch row is needed."""


class RecordLike(BaseModel):
    """A pair-explorer record the reader edited: every field optional, unknown fields ignored."""

    first_name: str | None = None
    last_name: str | None = None
    birth_date: date | None = None
    email: str | None = None
    phone: str | None = None
    postal_code: str | None = None
    level: str | None = None
    entry_term: str | None = None
    program: str | None = None
    source_system: str | None = None
    source_id: str | None = None

    def to_record(self, record_id: str) -> Record:
        d = self.model_dump()
        d["level"] = d["level"] if d["level"] in ("undergraduate", "graduate") else "undergraduate"
        for k in ("first_name", "last_name", "entry_term", "program", "source_system"):
            d[k] = d[k] or ""
        return Record(record_id=record_id, **d)


class PairBody(BaseModel):
    a: RecordLike = RecordLike()
    b: RecordLike = RecordLike()


_FUZZY = FuzzyRulesMatcher()
DEFAULTS = {   # (upper, lower, margin) per matcher: the values the matchers use when you don't say
    "fuzzy": (_FUZZY.upper, _FUZZY.lower, _FUZZY.margin),
    "fs": (FS_UPPER, FS_LOWER, FS_MARGIN_BITS),
    "splink": (FS_UPPER, FS_LOWER, FS_MARGIN_BITS),
    "llm": (FS_UPPER, FS_LOWER, FS_MARGIN_BITS),
}


# Splink's column names -> the fs comparison they mirror, so the two can be lined up row by row.
SPLINK_TO_FS = {"dob": "birth_date", "phone7": "phone", "program_key": "program"}


class ThresholdBody(BaseModel):
    """Slider values. Left out -> the matcher's own default. Impossible values -> 422."""

    matcher: Literal["fs", "splink", "fuzzy", "llm"] = "fs"
    batch: int = 2
    upper: float | None = Field(None, allow_inf_nan=False, ge=0.0, le=1.0, description="link at or above")
    lower: float | None = Field(None, allow_inf_nan=False, ge=0.0, le=1.0, description="new below")
    margin: float | None = Field(None, allow_inf_nan=False, ge=0.0, description="lead over the runner-up (bits; fuzzy: score)")

    @model_validator(mode="after")
    def _defaults_and_order(self):
        up, low, margin = DEFAULTS[self.matcher]
        self.upper = up if self.upper is None else self.upper
        self.lower = low if self.lower is None else self.lower
        self.margin = margin if self.margin is None else self.margin
        if self.upper < self.lower:
            raise ValueError(f"upper ({self.upper}) must be at least lower ({self.lower}): "
                             "the link bar can't sit below the new bar")
        return self


class FuzzyEvalBody(ThresholdBody):
    matcher: Literal["fuzzy"] = "fuzzy"
    weights: dict[str, float] = Field(default_factory=dict, description="any of " + ", ".join(WEIGHTS))

    @field_validator("weights")
    @classmethod
    def _known_and_not_negative(cls, w: dict[str, float]) -> dict[str, float]:
        if unknown := sorted(set(w) - set(WEIGHTS)):
            raise ValueError(f"unknown weight {', '.join(unknown)}; choose from {', '.join(WEIGHTS)}")
        if bad := sorted(k for k, v in w.items() if v < 0 or not math.isfinite(v)):
            raise ValueError(f"weights must be a finite number ≥ 0: {', '.join(bad)}")
        return w


SIMULATED_MODEL = "rule-based stand-in (not a language model)"


def _words(text: str) -> dict:
    return {"clean": clean(text), "words": [{"word": w, "phonetic": phonetic(w)} for w in name_words(text)]}


def make_views(data: CourseData) -> SimpleNamespace:
    """Every course view, bound to one data set. Names match the static files export.py writes."""

    def incoming(batch: int):
        try:
            return data.incoming(batch)
        except KeyError:
            raise NotFound(f"batch {batch} not found") from None

    def overview() -> dict:
        registry, truth = data.registry(), data.truth()
        batches = []
        for n in data.batches():
            rows = incoming(n)
            linked, _ = id_pass(registry, rows)
            damage = Counter(tag for x in rows for tag in truth[x.record_id].damage)
            batches.append({
                "batch": n,
                "source_system": rows[0].source_system if rows else "",
                "rows": len(rows),
                "has_source_id": sum(1 for x in rows if x.source_id),
                "linked_by_id": len(linked),
                "truly_new": sum(1 for x in rows if data.true_registry_id(x.record_id) is None),
                "damage": dict(damage.most_common()),
            })
        return {"registry_rows": len(registry), "batches": batches}

    def examples(batch: int | None = None, day: int | None = None, damage: str | None = None,
                 limit: int = 5) -> dict:
        n = batch if batch is not None else day if day is not None else 2   # `day` is the old name
        truth, out = data.truth(), []
        for x in incoming(n):
            tags = truth[x.record_id].damage
            if damage and damage not in tags:
                continue
            out.append(data.row(x))
            if len(out) >= limit:
                break
        return {"batch": n, "rows": out}

    def record(record_id: str) -> Record:
        rec = data.find(record_id)
        if rec is None:
            raise NotFound(f"record {record_id} not found")
        return rec

    def rows(batch: int = 2, damage: str = "", q: str = "", offset: int = 0,
             limit: int = 20) -> dict:
        all_rows, truth = incoming(batch), data.truth()
        tags = Counter(t for x in all_rows for t in truth[x.record_id].damage)
        needle = q.strip().lower()
        hits = [x for x in all_rows
                if (not damage or damage in truth[x.record_id].damage)
                and (not needle or needle in f"{x.first_name} {x.last_name} {x.email or ''} {x.program}".lower())]
        return {"batch": batch, "total": len(hits), "rows": [data.row(x) for x in hits[offset:offset + limit]],
                "damage_tags": dict(tags.most_common())}

    def idpass(batch: int = 2) -> dict:
        rows_ = incoming(batch)
        linked, _ = id_pass(data.registry(), rows_)
        hit = {d.record_id: d.master_id for d in linked}
        known = {}   # any system's id value -> first registry record holding it
        for m in data.registry():
            for sid in m.known_ids.values():
                known.setdefault(sid, m.record_id)
        reasons = ("linked", "id_missing", "id_changed", "id_collision_blocked", "unknown_id")
        by_reason, examples = dict.fromkeys(reasons, 0), {k: [] for k in reasons}
        blind = blind_wrong = linked_correct = 0
        for x in rows_:
            true = data.true_registry_id(x.record_id)
            if x.source_id and x.source_id in known:
                blind += 1
                blind_wrong += known[x.source_id] != true
            if x.record_id in hit:
                reason, linked_correct = "linked", linked_correct + (hit[x.record_id] == true)
            elif not x.source_id:
                reason = "id_missing"
            elif x.source_id in known:
                reason = "id_collision_blocked"
            else:
                reason = "id_changed" if true else "unknown_id"
            by_reason[reason] += 1
            if len(examples[reason]) < 3:
                examples[reason].append({**data.row(x), "crosswalk_hit": hit.get(x.record_id)})
        return {"batch": batch, "rows": len(rows_), "has_source_id": sum(1 for x in rows_ if x.source_id),
                "linked": len(linked), "linked_correct": linked_correct, "blind_linked": blind,
                "blind_wrong": blind_wrong, "by_reason": by_reason, "examples": examples}

    def normalize(first: str = "", last: str = "", program: str = "", email: str = "", phone: str = "") -> dict:
        p = parse_program(program)
        return {"first": _words(first), "last": _words(last),
                "program": {**asdict(p), "key": p.key()},
                "email": {"norm": norm_email(email), "local": email_local(email)},
                "phone": {"norm": norm_phone(phone)}}

    def blocking_one(record_id: str) -> dict:
        x = record(record_id)
        index, true = data.block_index, data.true_registry_id(record_id)
        keys = [{"key": k, "kind": k.split("|", 1)[0], "bucket_size": len(index.by_key.get(k, ())),
                 "true_in_bucket": any(m.record_id == true for m in index.by_key.get(k, ()))}
                for k in sorted(block_keys(x))]
        return {"record": x.model_dump(mode="json"), "keys": keys, "candidates": len(index.candidates(x)),
                "found": data.blocking_hit(x), "answer_key": data.answer_key(record_id)}

    def blocking_batch(batch: int = 2) -> dict:
        rows_, registry = incoming(batch), data.registry()
        counts = [len(data.block_index.candidates(x)) for x in rows_]
        all_pairs, blocked = len(registry) * len(rows_), sum(counts)
        by_key = {(s, i): m.record_id for m in registry for s, i in m.known_ids.items() if i}
        missed = [x.record_id for x in rows_
                  if data.blocking_hit(x) is False
                  and by_key.get((x.source_system, x.source_id)) != data.true_registry_id(x.record_id)]
        return {"batch": batch, "rows": len(rows_), "pairs_all": all_pairs, "pairs_blocked": blocked,
                "reduction": round(1 - blocked / max(1, all_pairs), 4),
                "recall": round(blocking_recall(registry, rows_, data.truth()), 4),
                "avg_candidates": round(blocked / max(1, len(rows_)), 2), "missed_examples": missed[:10]}

    def pair_get(a: str, b: str) -> dict:
        ra, rb = record(a), record(b)
        truth = data.truth()
        return {"a": ra.model_dump(mode="json"), "b": rb.model_dump(mode="json"), "features": compare(ra, rb),
                "answer_key": {"same_person": truth[a].person_id == truth[b].person_id,
                               "a_damage": truth[a].damage, "b_damage": truth[b].damage}}

    def pair_post(body: PairBody) -> dict:
        return {"features": compare(body.a.to_record("edit-a"), body.b.to_record("edit-b"))}

    def pair_examples(batch: int = 2) -> dict:
        return {"pairs": data.pair_examples(incoming(batch))}

    def source(symbol: str) -> dict:
        try:
            return get_source(symbol)
        except ValueError as e:
            raise BadRequest(str(e)) from None
        except LookupError as e:
            raise NotFound(str(e)) from None

    # --- Phase 3: fuzzy rules, Fellegi-Sunter, Splink, thresholds, eval ----------------------------
    def metrics(decisions: list[Decision]) -> dict:
        """The same numbers `ss eval` computes (evaluate.score), named for the sliders."""
        m, _ = score("", decisions, data.registry(), data.truth())
        return {"rows": m.rows, "precision": m.precision, "recall": m.recall, "false_merges": m.fp,
                "duplicates": m.fn, "review": m.review, "linked": m.tp + m.fp}

    def counts(decisions: list[Decision]) -> dict:
        c = Counter(d.action.value for d in decisions)
        return {a.value: c[a.value] for a in (Action.LINK, Action.REVIEW, Action.NEW)}

    def unavailable() -> dict | None:
        reason = learn_data.splink_missing()
        return {"available": False, "reason": reason} if reason else None

    def fitted(name: str, batch: int):
        incoming(batch)   # 404 first
        return data.fitted(name, batch)

    def fuzzy_decisions(batch: int, weights: dict, upper: float, lower: float, margin: float) -> list[Decision]:
        fit = fitted("fuzzy", batch)
        return fit.id_decisions + [
            decide_with_thresholds(x, rank_features(x, fit.pairs[x.record_id], weights, upper, lower),
                                   upper, lower, margin, stage="rules") for x in fit.rest]

    def fuzzy_eval(body: FuzzyEvalBody) -> dict:
        weights = {**WEIGHTS, **body.weights}
        decisions = fuzzy_decisions(body.batch, weights, body.upper, body.lower, body.margin)
        return {"batch": body.batch, "metrics": metrics(decisions), "counts": counts(decisions),
                "weights_used": weights, "upper": body.upper, "lower": body.lower, "margin": body.margin}

    def grouped(rows: list[dict]) -> list[dict]:
        out: list[dict] = []
        for p in rows:
            if not out or out[-1]["name"] != p["comparison"]:
                out.append({"name": p["comparison"], "levels": []})
            out[-1]["levels"].append({"label": p["level"], "m": p["m"], "u": p["u"], "weight_bits": p["weight_bits"]})
        return out

    def fs_params(batch: int = 2) -> dict:
        model = fitted("fs", batch).matcher.model
        return {"batch": batch, "comparisons": grouped(model.parameters()), "prior": model.prior,
                "prior_bits": math.log2(model.prior / (1 - model.prior))}

    def fs_em(batch: int = 2) -> dict:
        model = fitted("fs", batch).matcher.model
        return {"batch": batch, "passes": model.passes, "trace": model.trace}

    def fs_pair(a: str, b: str, batch: int | None = None) -> dict:
        ra, rb = record(a), record(b)
        if batch is None:   # the batch the incoming row came from; two registry rows -> batch 2
            heads = [x.partition("-")[0] for x in (a, b)]
            batch = next((int(h[1:]) for h in heads if h.startswith("b") and h[1:].isdigit()), 2)
        model = fitted("fs", batch).matcher.model
        f = compare(ra, rb)
        evidence = [{"comparison": c, "level": lv, "bits": bits} for c, lv, bits in model.explain_pair(f)]
        truth = data.truth()
        return {"batch": batch, "a": ra.model_dump(mode="json"), "b": rb.model_dump(mode="json"), "features": f,
                "evidence": evidence, "total_bits": model.match_weight(f),
                "probability": model.match_probability(f),
                "answer_key": {"same_person": truth[a].person_id == truth[b].person_id}}

    def splink_params(batch: int = 2) -> dict:
        if missing := unavailable():
            return missing
        linker = fitted("splink", batch).matcher.linker
        if linker is None:
            return {"available": True, "batch": batch, "comparisons": [], "prior": None}
        model = linker.misc.save_model_to_json()

        def label(lv: dict) -> str:   # Splink's chart labels, in fs's words
            text = lv.get("label_for_charts", "")
            return "different" if lv.get("sql_condition") == "ELSE" else \
                "same" if text.startswith("Exact match on") else text
        comps = []
        for comp in model["comparisons"]:
            levels = [lv for lv in comp["comparison_levels"] if not lv.get("is_null_level")]
            name = comp["output_column_name"]
            comps.append({"name": name, "fs_name": SPLINK_TO_FS.get(name, name), "levels": [   # weakest first, like fs
                {"label": label(lv), "m": lv["m_probability"], "u": lv["u_probability"],
                 "weight_bits": math.log2(lv["m_probability"] / lv["u_probability"])} for lv in reversed(levels)]})
        prior = model["probability_two_random_records_match"]
        return {"available": True, "batch": batch, "comparisons": comps, "prior": prior,
                "prior_bits": math.log2(prior / (1 - prior))}

    twin_rows: dict[tuple[str, int], str | None] = {}

    def hardest_twin(matcher: str, batch: int) -> str | None:
        """The twin row whose twin is hardest to tell apart: among twin rows the thresholds decide,
        the one where the twin is a top-two candidate and the lead over the runner-up is smallest
        (bits for fs, splink and llm; score for fuzzy). Picked from the scores alone, so the same
        row comes back whatever the sliders say."""
        key = (matcher, batch)
        if key not in twin_rows:
            truth, best = data.truth(), (math.inf, None)
            fit = fitted("fs" if matcher == "llm" else matcher, batch)
            for x in fit.rest:
                if "twin" not in truth[x.record_id].damage or not data.true_registry_id(x.record_id):
                    continue
                if matcher == "fuzzy":
                    top = sorted(((rule_score(f), m.record_id) for m, f in fit.pairs[x.record_id]), reverse=True)
                else:
                    top = [(c.features["match_weight"], c.master.record_id) for c in fit.ranked[x.record_id]]
                twin = data.lookalike(x)
                if len(top) >= 2 and twin and twin.record_id in (top[0][1], top[1][1]):
                    best = min(best, (top[0][0] - top[1][0], x.record_id))
            twin_rows[key] = best[1]
        return twin_rows[key]

    def twins_example(matcher: str, batch: int, decisions: list[Decision]) -> dict:
        """What the thresholds did to the hardest twin row (see hardest_twin)."""
        rid = hardest_twin(matcher, batch)
        if rid is None:
            return {"twins_record_id": None, "twins": None}
        d, twin = next(d for d in decisions if d.record_id == rid), data.lookalike(record(rid))
        true = data.true_registry_id(rid)
        return {"twins_record_id": rid,
                "twins": {"record_id": rid, "action": d.action.value, "master_id": d.master_id,
                          "score": d.score, "reason": d.reason, "candidates": d.candidates,
                          "answer_key": {"registry_id": true, "twin_id": twin.record_id if twin else None,
                                         "correct": (d.master_id == true) if d.action == Action.LINK else None}}}

    def thresholds(body: ThresholdBody) -> dict:
        up, low, margin, n = body.upper, body.lower, body.margin, body.batch
        if body.matcher == "splink" and (missing := unavailable()):
            return missing
        if body.matcher == "fuzzy":
            decisions = fuzzy_decisions(n, WEIGHTS, up, low, margin)
        elif body.matcher == "llm":
            from ..matchers.llm_judge import LLMJudgeMatcher
            from ..llm.judge import SimulatedJudge
            fit = fitted("fs", n)
            judge = LLMJudgeMatcher(SimulatedJudge(), upper=up, lower=low, margin_bits=margin)
            guarded = {x.record_id: guarded_copy(x, fit.ranked[x.record_id], up, low) for x in fit.rest}
            decisions = fit.id_decisions + judge.decide_ranked(fit.rest, guarded)
        else:
            fit = fitted(body.matcher, n)
            decisions = fit.id_decisions + [redecide(x, fit.ranked[x.record_id], up, low, margin,
                                                     stage=body.matcher, gap_key="match_weight") for x in fit.rest]
        return {"available": True, "matcher": body.matcher, "batch": n, "upper": up, "lower": low,
                "margin": margin, "margin_unit": "score" if body.matcher == "fuzzy" else "bits",
                "counts": counts(decisions), "metrics": metrics(decisions), "examples": twins_example(body.matcher, n, decisions)}

    def eval_(batch: int = 2, matchers: str = ",".join(ALL)) -> dict:
        names = [m.strip() for m in matchers.split(",") if m.strip()]
        if unknown := [m for m in names if m not in ALL]:
            raise BadRequest(f"unknown matcher {', '.join(unknown)}; choose from {', '.join(ALL)}")
        rows_ = incoming(batch)
        out, skipped = [], []
        for name in names:
            if name == "splink" and (missing := unavailable()):
                skipped.append({"matcher": name, "reason": missing["reason"]})
                continue
            try:
                out.append(data.eval_metrics(name, batch))
            except ImportError as e:
                skipped.append({"matcher": name, "reason": f"{e}. Install the extras: pip install -e '.[all]'"})
        body = {"batch": batch, "rows_in_batch": len(rows_), "judge": "simulated", "rows": out,
                "unavailable": skipped,
                "blocking_recall": blocking_recall(data.registry(), rows_, data.truth())}
        if "llm+rag" in names:   # which precedents the llm+rag row used (cached: no second run)
            _, _, kind, size = data.rag_run(batch)
            body["precedents"] = {"store": kind, "size": size, "note": data.store_note()}
        return body

    # --- Phase 4: LLM judge, RAG, human review ----------------------------------------------------
    def batch_row(record_id: str) -> tuple[Record, int]:
        x = record(record_id)
        head = record_id.partition("-")[0]
        if not (head.startswith("b") and head[1:].isdigit()):
            raise BadRequest(f"{record_id} is a registry record; the judge sees incoming batch rows (b2-…)")
        return x, int(head[1:])

    def judge_matcher(rag: bool):
        from ..llm.judge import SimulatedJudge
        from ..matchers.llm_judge import LLMJudgeMatcher
        if not rag:
            return LLMJudgeMatcher(SimulatedJudge()), None
        store, kind, _ = data.precedent_store()
        return LLMJudgeMatcher(SimulatedJudge(), store=store, rules=data.rules()), kind

    def judge_setup(record_id: str, rag: bool) -> dict:
        """What the judge would get for this row, or why it gets nothing. Same path as LLMJudgeMatcher."""
        x, batch = batch_row(record_id)
        fit = fitted("fs", batch)
        out: dict = {"record_id": record_id, "batch": batch, "rag": rag}
        by_id = next((d for d in fit.id_decisions if d.record_id == record_id), None)
        if by_id is not None:
            return {**out, "sent_to_judge": False, "decided_by": "id", "action": by_id.action.value,
                    "master_id": by_id.master_id,
                    "reason": f"not sent to the judge: linked by its {x.source_system} id before matching"}
        ranked = guarded_copy(x, fit.ranked.get(record_id, []), FS_UPPER, FS_LOWER)
        matcher, kind = judge_matcher(rag)
        if not ranked:
            return {**out, "sent_to_judge": False, "decided_by": "fs", "action": "new", "master_id": None,
                    "reason": "not sent to the judge: no candidates (blocking found no registry record "
                              "to compare), so it is a new applicant"}
        if (d := matcher._base_decision(x, ranked)) is not None:
            return {**out, "sent_to_judge": False, "decided_by": "fs", "action": d.action.value,
                    "master_id": d.master_id,
                    "reason": f"not sent to the judge: Fellegi-Sunter decided it ({d.action.value}, {d.reason})"}
        return {**out, "sent_to_judge": True, "_x": x, "_ranked": ranked, "_matcher": matcher, "store": kind,
                "_request": matcher.build_request(x, ranked)}

    def public(ctx: dict) -> dict:
        return {k: v for k, v in ctx.items() if not k.startswith("_")}

    def judge_prompt(record_id: str, rag: bool = False) -> dict:
        from ..llm.prompt import SYSTEM, render
        ctx = judge_setup(record_id, rag)
        if not ctx["sent_to_judge"]:
            return {**public(ctx), "request": None, "prompt": None, "system": SYSTEM}
        req = ctx["_request"]
        out = {**public(ctx), "request": req.model_dump(mode="json"), "prompt": render(req), "system": SYSTEM}
        if rag:
            out |= {"precedents": [p.model_dump(mode="json") for p in req.precedents], "rules": req.rules}
        return out

    def judge_run(record_id: str, rag: bool = False) -> dict:
        """The simulated judge on one row: the answer, and what the guard and the thresholds make of it.
        Real models (Claude, OpenAI, Ollama) run from the CLI: `ss eval --llm anthropic`."""
        from ..llm.judge import SimulatedJudge
        ctx = judge_setup(record_id, rag)
        out = {"available": True, "provider": "simulated", "model": SIMULATED_MODEL, "simulated": True,
               **public(ctx)}
        if not ctx["sent_to_judge"]:
            return {**out, "attempts": [], "answer": None, "final_action": ctx["action"], "guard_override": None,
                    "cached": False, "usage": None}
        req, matcher = ctx["_request"], ctx["_matcher"]
        judge = SimulatedJudge()
        answer = asyncio.run(judge.judge(req))
        attempts = [{"raw": answer.model_dump_json(), "valid": True, "errors": []}]   # no raw text: built directly
        decision, overruled = matcher.decide_answer(ctx["_x"], ctx["_ranked"], answer)
        meter = judge.meter.as_dict()
        return {**out, "attempts": attempts, "answer": answer.model_dump(mode="json"),
                "final_action": decision.action.value, "master_id": decision.master_id, "reason": decision.reason,
                "guard_override": {"action": overruled[0].value, "reason": overruled[1].strip(" ()")} if overruled else None,
                "cached": False, "max_retries": None,
                "usage": {"input_tokens": meter["input_tokens"], "output_tokens": meter["output_tokens"],
                          "ms": None, "calls": meter["calls"], "retries": meter["retries"],
                          "cost_usd": meter["cost_usd"]}}

    def rag_precedents(record_id: str, k: int = 4) -> dict:
        from ..rag.precedents import query_text
        x, batch = batch_row(record_id)
        ranked = guarded_copy(x, fitted("fs", batch).ranked.get(record_id, []), FS_UPPER, FS_LOWER)
        store, kind, _ = data.precedent_store()
        q = query_text(x, ranked[0].master if ranked else None)   # what build_request searches with
        qgrams = Counter(store.embedder.grams(q))
        hits = []
        for sim, p in store.search(q, k=k):
            shared = Counter(store.embedder.grams(p.text())) & qgrams
            top = sorted(shared, key=lambda g: (-qgrams[g] * shared[g], -len(g.strip()), g))[:10]
            hits.append({"similarity": round(sim, 4), "precedent": p.model_dump(mode="json"), "text": p.text(),
                         "shared_ngrams": top})
        return {"record_id": record_id, "query_text": q, "k": k, "hits": hits, "store": kind,
                "store_size": len(store), "store_note": data.store_note()}

    def rag_embed(text: str = "") -> dict:
        import numpy as np
        from ..rag.embeddings import HashingEmbedder
        e = HashingEmbedder()
        grams = Counter(e.grams(text))
        vec = e.embed([text])[0]
        nz = np.flatnonzero(vec)
        return {"text": text, "dim": e.dim, "nonzero": int(nz.size),
                "ngrams": [{"gram": g, "bucket": e._bucket(g), "count": n} for g, n in grams.items()],
                "vector": [{"bucket": int(i), "value": round(float(vec[i]), 4)} for i in nz]}

    def review_cases_for(batch: int) -> dict:
        from ..review import gray_zone_cases
        incoming(batch)
        return {c.incoming.record_id: c for c in
                gray_zone_cases(data.rag_baseline(batch), data.incoming(batch), data.registry())}

    def review_cases(batch: int = 2) -> dict:
        cases = review_cases_for(batch)
        fit = fitted("fs", batch)
        _, current, kind, size = data.rag_run(batch)
        now = {d.record_id: d for d in current}
        store, _, _ = data.precedent_store()
        reviewed = {p.incoming.record_id for p in store.items} if kind == "sandbox" else set()
        out = []
        for rid, case in cases.items():
            ranked = {c.master.record_id: c for c in fit.ranked.get(rid, [])}
            fs = redecide(case.incoming, fit.ranked[rid], FS_UPPER, FS_LOWER, FS_MARGIN_BITS, stage="fs",
                          gap_key="match_weight")
            d = now[rid]
            out.append({"record": case.incoming.model_dump(mode="json"),
                        "candidates": [{"record": m.model_dump(mode="json"),
                                        "probability": ranked[m.record_id].score if m.record_id in ranked else None,
                                        "match_weight": ranked[m.record_id].features.get("match_weight")
                                        if m.record_id in ranked else None} for m in case.candidates],
                        "reason": case.decision.reason, "fs_reason": fs.reason, "judge": case.decision.judge,
                        "reviewed": rid in reviewed,
                        "current": {"action": d.action.value, "master_id": d.master_id, "reason": d.reason},
                        "answer_key": data.answer_key(rid)})
        return {"batch": batch, "cases": out, "store": kind, "store_size": size, "store_note": data.store_note()}

    # --- Phase 5: ghost rings (rings.py). People come from fs's cached decisions. -----------------
    def rings(batch: int = 5, keys: str = "phone", min_people: int = 5,
              limit: int = 12) -> dict:
        from ..rings import check_options, contact_keys, ring_metrics, show_key
        try:
            key_list = check_options((k.strip() for k in keys.split(",") if k.strip()), min_people)
        except ValueError as e:
            raise BadRequest(str(e)) from None
        rows_ = incoming(batch)   # 404 before fs runs
        report = data.rings(batch, key_list, min_people)
        decided = {d.record_id: d for d in data.fs_decisions(batch)}
        truth = data.truth()
        by_id = {x.record_id: x for x in [*data.registry(), *rows_]}

        def row(rid: str) -> dict:
            x, d = by_id[rid], decided.get(rid)
            return {"record_id": rid, "name": x.full_name(), "phone": x.phone, "zip": x.postal_code,
                    "email": x.email, "birth_date": x.birth_date.strftime("%m/%d/%Y") if x.birth_date else None,
                    "in": "batch" if d else "registry",
                    "keys": [{"kind": k, "value": v, "shown": show_key((k, v))} for k, v in contact_keys(x, key_list)],
                    "decision": {"action": d.action.value, "master_id": d.master_id} if d else None,
                    "answer_key": {"ring_id": truth[rid].ring_id}}

        def component(c) -> dict:
            batch_first = sorted(c.rows, key=lambda m: (m not in decided, m))   # batch rows, then registry
            return {"people": c.people, "size": len(c.rows), "batch_rows": len(c.batch_rows), "flagged": c.flagged,
                    "reason": c.reason, "rows": [row(m) for m in batch_first],
                    "keys_shared": [{"kind": k, "value": v, "shown": show_key((k, v))} for k, v in c.keys_shared]}

        # every flagged group, plus the `limit` largest unflagged ones, in the report's order
        unflagged = [c for c in report.components if not c.flagged][:limit]
        keep = {id(c) for c in unflagged}
        shown = [c for c in report.components if c.flagged or id(c) in keep]
        return {"batch": batch, "keys": list(key_list), "min_people": min_people, "matcher": "fs",
                "rows_in_batch": len(rows_), "components_total": len(report.components),
                "flagged_components": sum(c.flagged for c in report.components),
                "flagged_rows": report.flagged_rows,
                "components": [component(c) for c in shown],
                "answer_key": {"metrics": ring_metrics(report, truth)}}

    return SimpleNamespace(**{k: v for k, v in locals().items() if callable(v) and not k.startswith("_")})
