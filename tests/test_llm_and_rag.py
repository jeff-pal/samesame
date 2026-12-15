"""The judge's safety machinery, tested with a fake provider (no API key needed)."""

import asyncio
from datetime import date

import pytest

from samesame.evaluate import run as eval_run
from samesame.llm.judge import LLMJudge, SimulatedJudge
from samesame.llm.prompt import SYSTEM, render
from samesame.llm.providers import LLMResponse
from samesame.llm.schema import CandidateView, JudgeRequest, Precedent
from samesame.matchers import make_matcher
from samesame.models import Record
from samesame.rag.precedents import DEFAULT_RULES, PrecedentStore, load_rules


def rec(rid, first, last="Smith", dob=date(2004, 4, 5), program="MBA (Full-Time)", level="graduate",
        entry_term="Fall 2025", system="crm", email=None, phone=None) -> Record:
    return Record(record_id=rid, source_system=system, source_id=None, first_name=first, last_name=last,
                  birth_date=dob, email=email, phone=phone, postal_code="02139", level=level,
                  entry_term=entry_term, program=program)


def request_for(incoming: Record, candidates: list[Record], rules=(), precedents=()) -> JudgeRequest:
    views = [CandidateView(label=label, record=c, model_probability=0.5)
             for label, c in zip("ABCDEFG", candidates)]
    return JudgeRequest(incoming=incoming, candidates=views, rules=list(rules), precedents=list(precedents))


def run(coro):
    return asyncio.run(coro)


def request() -> JudgeRequest:
    return request_for(rec("b2-1", "Matheu", program="GR-MBA-FT", system="legacy_sis"),
                       [rec("r-1", "Mathew"), rec("r-2", "Matthew", dob=date(2003, 1, 1))])


class FakeProvider:
    """Replies from a script, one reply per call."""
    name, model = "fake", "fake-1"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    async def complete(self, system, prompt):
        self.calls += 1
        return LLMResponse(self.replies.pop(0), 100, 20, self.model)


GOOD = '{"decision": "match", "candidate_id": "r-1", "confidence": 0.93, "evidence": ["sounds alike"]}'


def test_invalid_json_is_retried_not_saved(tmp_path):
    p = FakeProvider(["sure, they match!", GOOD])
    j = LLMJudge(p, cache_dir=tmp_path)
    ans = run(j.judge(request()))
    assert ans.decision == "match" and p.calls == 2 and j.meter.retries == 1


def test_candidate_we_did_not_offer_is_rejected(tmp_path):
    bad = '{"decision": "match", "candidate_id": "r-999", "confidence": 0.99, "evidence": []}'
    j = LLMJudge(FakeProvider([bad] * 4), cache_dir=tmp_path, max_retries=3)
    ans = run(j.judge(request()))
    assert ans.decision == "unsure"        # safe default, a person decides


def test_label_answer_is_mapped_to_id(tmp_path):
    j = LLMJudge(FakeProvider(['{"decision":"match","candidate_id":"A","confidence":0.9,"evidence":[]}']),
                 cache_dir=tmp_path)
    assert run(j.judge(request())).candidate_id == "r-1"


def test_cache_means_one_call(tmp_path):
    p = FakeProvider([GOOD])
    j = LLMJudge(p, cache_dir=tmp_path)
    run(j.judge(request()))
    run(j.judge(request()))
    assert p.calls == 1 and j.meter.cache_hits == 1


# --- prompt and rules ------------------------------------------------------------------------

def test_prompt_has_no_k12_words():
    assert "student record" not in SYSTEM.lower() and "parent and child" in SYSTEM
    assert SYSTEM.startswith("You resolve applicant records for a US university's admissions office.")


def test_render_shows_source_system_and_rules_label():
    req = request()
    req.rules = list(DEFAULT_RULES)
    text = render(req)
    assert "legacy_sis" in text.splitlines()[0]
    assert "Admissions office rules:" in text
    assert "uploaded by" not in text


def test_load_rules_reads_file_or_defaults(tmp_path):
    assert load_rules(None) == DEFAULT_RULES
    assert load_rules(tmp_path / "missing.md") == DEFAULT_RULES
    f = tmp_path / "admissions_rules.md"
    f.write_text("# header\n- Rule one.\n- Rule two.\n")
    assert load_rules(f) == ["Rule one.", "Rule two."]


def test_default_rules_exact_text():
    assert len(DEFAULT_RULES) == 5
    assert DEFAULT_RULES[0].startswith("Legacy program codes look like GR-MBA-FT: level (UG or GR)")
    assert DEFAULT_RULES[4] == "Reapplicants keep their name and birth date but often change email and entry term."


# --- the simulated judge ---------------------------------------------------------------------

def test_simulated_judge_rejects_parent_child():
    parent = rec("r-9", "Robert", "Hayes", date(1968, 5, 2), level="graduate", entry_term="Fall 1994")
    child = rec("b5-1", "Robert", "Hayes", date(2008, 5, 2))
    ans = run(SimulatedJudge().judge(request_for(child, [parent])))
    assert ans.decision in ("new", "unsure")


def test_simulated_judge_never_links_across_entry_term_generation():
    # no birth date on the incoming row; entry terms 30 years apart; everything else agrees
    parent = rec("r-9", "Robert", "Hayes", date(1968, 5, 2), entry_term="Fall 1994",
                 email="rhayes@gmail.com", phone="6175550142")
    child = rec("b5-1", "Robert", "Hayes", None, entry_term="Fall 2025",
                email="rhayes@gmail.com", phone="6175550142")
    ans = run(SimulatedJudge().judge(request_for(child, [parent])))
    assert ans.decision != "match"


def test_simulated_judge_links_same_person_with_new_contact():
    old = rec("r-1", "Michael", "Chen", email="mchen@gmail.com", phone="6175550142")
    new = rec("b2-1", "Mike", "Chen", email="mike.chen@yahoo.com", phone="6175550142", system="events")
    ans = run(SimulatedJudge().judge(request_for(new, [old])))
    assert ans.decision == "match" and ans.candidate_id == "r-1"


def test_simulated_judge_keeps_twins_apart():
    a = rec("r-1", "Emma", "Clark", phone="6175550142")
    b = rec("b2-1", "Olivia", "Clark", phone="6175550142")
    assert run(SimulatedJudge().judge(request_for(b, [a]))).decision != "match"


def test_simulated_judge_needs_more_than_name_and_program():
    # a namesake: no birth date on the incoming row, no email or phone in common
    namesake = rec("r-2", "Andres", "Lopez", date(2001, 7, 2), program="MS Mechanical Engineering",
                   email="alopez@mail.example.com", phone="2125550190")
    inc = rec("b5-1", "Andres", "Lopez", None, program="MS Mechanical Engineering",
              email="andreslopez55@post.example.org", phone="3135550128")
    ans = run(SimulatedJudge().judge(request_for(inc, [namesake])))
    assert ans.decision != "match"
    assert "only name and program agree" in " ".join(ans.evidence)


def test_simulated_judge_knows_romanizations():
    old = rec("r-1", "Min", "Xu", date(2004, 2, 14), program="BS Computer Science", level="undergraduate")
    new = rec("b5-1", "Hsu", "Min", date(2004, 2, 14), program="BS Computer Science", level="undergraduate")
    ans = run(SimulatedJudge().judge(request_for(new, [old])))
    assert ans.decision == "match" and "romanizations" in " ".join(ans.evidence)


def test_rag_decodes_legacy_code():
    # with DEFAULT_RULES the judge reads GR-MBA-FT as MBA (Full-Time); without, it can't
    req = request()
    without = run(SimulatedJudge().judge(req))
    with_rules = run(SimulatedJudge().judge(request_for(req.incoming, [c.record for c in req.candidates],
                                                         rules=DEFAULT_RULES)))
    assert "can't read" in " ".join(without.evidence)
    assert "decodes to" in " ".join(with_rules.evidence)


def test_legacy_code_for_another_program_counts_against():
    inc = rec("b2-1", "Mathew", program="GR-CS-MS", system="legacy_sis")
    ans = run(SimulatedJudge().judge(request_for(inc, [rec("r-1", "Mathew")], rules=DEFAULT_RULES)))
    assert "different program" in " ".join(ans.evidence)


def test_precedent_search_finds_similar_cases(tmp_path):
    store = PrecedentStore(tmp_path / "p.jsonl")
    store.add(Precedent(precedent_id="p1", incoming=rec("a", "Jhon", program="GR-MBA-FT"),
                        candidate=rec("b", "John"), verdict="same"))
    store.add(Precedent(precedent_id="p2", incoming=rec("c", "Olivia", "Nguyen", program="UG-ENG-BA"),
                        candidate=rec("d", "Olivia", "Nguyen", program="BA English"), verdict="same"))
    hits = store.search("Jon Smith | GR-MBA-FT || John Smith | MBA (Full-Time)", k=1)
    assert hits[0][1].precedent_id == "p1"
    assert len(PrecedentStore(tmp_path / "p.jsonl")) == 2    # persisted as JSONL
    assert "SAME person" in store.items[0].one_line()


# --- the gate: the judge must not make fs worse ----------------------------------------------

@pytest.mark.parametrize("fx", ["batch2", "batch5"])
def test_llm_not_worse_than_fs(fx, request, small_data):
    registry, rows, truth = request.getfixturevalue(fx)
    fs, _, _ = eval_run(make_matcher("fs", small_data), registry, rows, truth)
    llm, _, _ = eval_run(make_matcher("llm", small_data), registry, rows, truth)
    assert llm.review <= fs.review + 2
    assert llm.fp <= fs.fp + 1


def test_rag_matcher_reads_admissions_rules(tmp_path):
    (tmp_path / "admissions_rules.md").write_text("# rules\n- Our office's own rule.\n")
    assert make_matcher("llm+rag", tmp_path).rules == ["Our office's own rule."]


def test_simulated_judge_knows_alums_come_back_for_grad_school():
    alum = rec("r-1", "Grace", "Okafor", date(2003, 3, 9), program="BA Economics", level="undergraduate",
               entry_term="Fall 2021", email="grace.okafor@mail.example.com", phone="2125550190")
    now = rec("b3-1", "Grace", "Okafor", date(2003, 3, 9), program="MS Finance", level="graduate",
              entry_term="Fall 2026", email="okafor.grace12@post.example.org", phone="3135550128")
    ans = run(SimulatedJudge().judge(request_for(now, [alum])))
    assert ans.decision == "match" and "alum back for grad school" in " ".join(ans.evidence)


def test_rag_decodes_legacy_codes_but_still_needs_an_anchor(batch2, small_data):
    """Batch 2 plants old-SIS rows with no birth date whose registry namesake is in another program.
    llm+rag reads the code (plain llm can't), but the only other tie is a name-built email handle,
    which two namesakes share too. So both judges send these rows to a person: no false merge."""
    registry, rows, truth = batch2
    planted = {"program_code", "dob_missing", "moved", "email_old", "id_missing"}
    code_rows = {r.record_id for r in rows if planted <= set(truth[r.record_id].damage)}
    assert code_rows
    llm, llm_dec, _ = eval_run(make_matcher("llm", small_data), registry, rows, truth)
    rag, rag_dec, _ = eval_run(make_matcher("llm+rag", small_data), registry, rows, truth)
    for d in rag_dec:
        if d.record_id in code_rows and d.stage == "llm+rag":
            assert "decodes to" in d.reason and d.action.value != "link"
    for d in llm_dec:
        if d.record_id in code_rows and d.stage == "llm":
            assert "a code I can't read" in d.reason
    assert rag.fp == 0 and llm.fp == 0 and rag.tp >= llm.tp


# --- hard guards outrank the judge -----------------------------------------------------------

class AlwaysMatchJudge:
    """A judge that says 'match' to whichever candidate it is shown first (or a fixed one)."""
    name = "always-match"

    def __init__(self, pick: str | None = None):
        from samesame.llm.judge import UsageMeter
        self.meter = UsageMeter()
        self.pick = pick

    async def judge(self, request):
        from samesame.llm.schema import JudgeAnswer
        cid = self.pick or request.candidates[0].record.record_id
        return JudgeAnswer(decision="match", candidate_id=cid, confidence=0.99, evidence=["trust me"])


def test_judge_cannot_link_parent_and_child_with_no_birth_date(batch2):
    """Robert Hayes Jr. applies with no birth date; his father, same name, phone, email and ZIP,
    entered in Fall 1994. The generation guard caps the pair in the gray zone; a judge that
    answers 'match' must not turn that into a link."""
    from samesame.matchers.llm_judge import LLMJudgeMatcher
    from samesame.models import Action
    registry, rows, _ = batch2
    father = rec("r-father", "Robert", "Hayes", date(1968, 5, 2), entry_term="Fall 1994",
                 email="rhayes@gmail.com", phone="6175550142")
    junior = rec("b2-junior", "Robert", "Hayes Jr.", None, entry_term="Fall 2025",
                 email="rhayes@gmail.com", phone="6175550142")
    m = LLMJudgeMatcher(AlwaysMatchJudge())
    decisions = {d.record_id: d for d in m.match([*registry, father], [*rows, junior])}
    d = decisions["b2-junior"]
    assert d.action != Action.LINK, d.reason
    assert "generation guard" in d.reason


def _cand(master, score, **features):
    from samesame.models import Candidate
    return Candidate(master=master, score=score, features={"match_weight": 5.0, **features})


def test_judge_match_on_birth_date_generation_gap_becomes_new():
    from samesame.matchers.llm_judge import LLMJudgeMatcher
    from samesame.models import Action
    inc = rec("b5-1", "Robert", "Hayes", date(2008, 5, 2))
    other = rec("r-1", "Roberta", "Hayes", date(2008, 1, 1))
    parent = rec("r-9", "Robert", "Hayes", date(1968, 5, 2))
    ranked = [_cand(other, 0.5), _cand(parent, 0.1, generation_gap="birth_date")]
    m = LLMJudgeMatcher(AlwaysMatchJudge(pick="r-9"))
    [d] = run(m._judge_all([(inc, ranked)]))
    assert d.action == Action.NEW and "generation guard" in d.reason


def test_judge_match_on_unanchored_candidate_becomes_review():
    from samesame.matchers.llm_judge import LLMJudgeMatcher
    from samesame.models import Action
    inc = rec("b5-1", "Liam", "Kowalski", None)
    namesake = rec("r-1", "Liam", "Kowalski", date(2004, 1, 1))
    m = LLMJudgeMatcher(AlwaysMatchJudge())
    [d] = run(m._judge_all([(inc, [_cand(namesake, 0.6, unanchored=1)])]))
    assert d.action == Action.REVIEW and "no birth date, email, phone or ZIP" in d.reason


def test_simulated_judge_ignores_name_built_email_handle():
    """michael.smith@ on two domains: two people called Michael Smith write that too."""
    from samesame.llm.judge import SimulatedJudge
    a = rec("r-1", "Michael", "Smith", None, email="michael.smith@mail.example.com")
    b = rec("b2-1", "Michael", "Smith", None, email="michael.smith@post.example.org")
    pts, ev, anchored = SimulatedJudge()._contact(b, a)
    assert not anchored and "same email name, other domain" not in ev
    c = rec("r-2", "Michael", "Smith", None, email="skater42@mail.example.com")
    d = rec("b2-2", "Michael", "Smith", None, email="skater42@post.example.org")
    assert SimulatedJudge()._contact(d, c)[2]


def test_confidence_is_strict_a_number_only():
    """A model that writes true or "0.9" is not following the format: invalid, so retry -> unsure."""
    import pytest
    from pydantic import ValidationError
    from samesame.llm.schema import JudgeAnswer
    assert JudgeAnswer.model_validate_json('{"decision": "new", "confidence": 0.9}').confidence == 0.9
    assert JudgeAnswer.model_validate_json('{"decision": "new", "confidence": 1}').confidence == 1.0
    for bad in ('true', '"0.9"'):
        with pytest.raises(ValidationError):
            JudgeAnswer.model_validate_json('{"decision": "new", "confidence": %s}' % bad)
