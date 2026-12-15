"""Every matcher on the same small golden set. The gate test is what CI runs."""

import importlib.util

import pytest

from samesame.evaluate import gate, run, true_master_map
from samesame.matchers import make_matcher
from samesame.matchers.base import Matcher, id_pass
from samesame.models import Action, Candidate, Record

NAMES = ["exact", "fuzzy", "fs", "llm", "llm+rag"]
if importlib.util.find_spec("splink"):
    NAMES.append("splink")


def rec(**overrides) -> Record:
    """A valid Record with defaults; override only what the test cares about."""
    base = dict(record_id="r-1", source_system="crm", source_id="1234567", first_name="Ana",
                last_name="Lopez", birth_date="2004-05-06", level="undergraduate",
                entry_term="Fall 2025", program="Biology")
    return Record(**{**base, **overrides})


def test_id_pass_uses_system(batch2):
    registry, rows, truth = batch2
    done, _ = id_pass(registry, rows)
    assert done
    assert not any("id_collision" in truth[d.record_id].damage for d in done)
    true_map = true_master_map(registry, truth)
    assert all(d.master_id == true_map.get(truth[d.record_id].person_id) for d in done)


def test_id_pass_skips_unknown_system():
    reg = [rec(record_id="r-1", known_ids={"crm": "1234567"})]
    inc = [rec(record_id="b2-1", source_system="test_scores", source_id="1234567")]
    done, rest = id_pass(reg, inc)
    assert done == [] and rest == inc


def test_generation_gap():
    from samesame.matchers.base import generation_gap
    parent = rec(record_id="r-9", birth_date="1970-03-01", level="graduate", entry_term="Fall 1995")
    assert generation_gap(rec(birth_date="2006-03-01"), parent) == "birth_date"     # -> new
    assert generation_gap(rec(birth_date=None), parent) == "entry_term"             # -> review
    assert generation_gap(rec(birth_date="1970-03-01"), parent) is None
    assert generation_gap(rec(birth_date=None, entry_term="Fall 2021"), rec(entry_term="Fall 2025")) is None


def _cand(master: Record, score: float, weight: float) -> Candidate:
    return Candidate(master=master, score=score, features={"match_weight": weight})


def test_guard_generations_caps_parent_child():
    from samesame.matchers.base import guard_generations
    upper, lower = 0.97, 0.20
    parent = rec(record_id="r-9", birth_date="1970-03-01", level="graduate", entry_term="Fall 1995")
    sibling = rec(record_id="r-2", first_name="Ana", birth_date="2006-07-07")
    # birth years far apart -> capped below lower (new); the other candidate now leads
    ranked = guard_generations(rec(birth_date="2006-03-01"),
                               [_cand(parent, 0.999, 12.0), _cand(sibling, 0.5, 1.0)], upper, lower)
    assert [c.master.record_id for c in ranked] == ["r-2", "r-9"]
    assert ranked[1].score < lower and ranked[1].features["generation_gap"] == "birth_date"
    # no birth date, entry terms far apart -> capped into the gray zone (review)
    ranked = guard_generations(rec(birth_date=None), [_cand(parent, 0.999, 12.0)], upper, lower)
    assert lower <= ranked[0].score < upper and ranked[0].features["generation_gap"] == "entry_term"
    # a normal pair is untouched
    ranked = guard_generations(rec(birth_date="2006-03-01"), [_cand(sibling, 0.9, 6.0)], upper, lower)
    assert ranked[0].score == 0.9 and "generation_gap" not in ranked[0].features


def test_decision_reason_names_the_generation_guard():
    from samesame.matchers.base import decide_with_thresholds, guard_generations
    parent = rec(record_id="r-9", birth_date="1970-03-01", level="graduate", entry_term="Fall 1995")
    child = rec(birth_date="2006-03-01")
    ranked = guard_generations(child, [_cand(parent, 0.999, 12.0)], 0.97, 0.20)
    d = decide_with_thresholds(child, ranked, 0.97, 0.20, 5.0, "fs", "match_weight")
    assert d.action == Action.NEW and "generation guard" in d.reason and "36" in d.reason
    ranked = guard_generations(rec(birth_date=None), [_cand(parent, 0.999, 12.0)], 0.97, 0.20)
    d = decide_with_thresholds(rec(birth_date=None), ranked, 0.97, 0.20, 5.0, "fs", "match_weight")
    assert d.action == Action.REVIEW and "generation guard" in d.reason and "entry terms" in d.reason


@pytest.mark.parametrize("name", NAMES)
def test_one_decision_per_row(name, batch2, small_data):
    master, incoming, truth = batch2
    m = make_matcher(name, small_data)
    assert isinstance(m, Matcher)
    metrics, decisions, _ = run(m, master, incoming, truth)
    assert sorted(d.record_id for d in decisions) == sorted(r.record_id for r in incoming)
    assert metrics.tp + metrics.fp + metrics.fn + metrics.tn + metrics.review == len(incoming)


def test_exact_is_precise(batch2, small_data):
    master, incoming, truth = batch2
    m, _, _ = run(make_matcher("exact", small_data), master, incoming, truth)
    assert m.precision >= 0.99
    assert m.recall < 0.8


def _fitted_fs(batch):
    from samesame.matchers.fellegi_sunter import FellegiSunterMatcher
    registry, rows, _ = batch
    _, rest = id_pass(registry, rows)
    fs = FellegiSunterMatcher()
    fs.fit(registry, rest)
    return fs


def test_fellegi_sunter_learns_sensible_weights(batch2):
    w = {(r["comparison"], r["level"]): r["weight_bits"] for r in _fitted_fs(batch2).model.parameters()}
    assert w[("birth_date", "exact")] > 5          # strong evidence for
    assert w[("birth_date", "different")] < -5     # strong evidence against
    assert w[("last_name", "exact")] > w[("entry_term", "same")]
    # A different program is never evidence FOR the same person; the exact program is evidence for.
    # (same field: a rare level, so its m sits on the floor; the data supports only the ordering.)
    prog = {lvl: wt for (c, lvl), wt in w.items() if c == "program"}
    assert prog["different program"] <= 0
    assert prog["same program"] > 0
    assert prog["same program"] >= prog["same field"] >= prog["different program"]


def test_fellegi_sunter_comparison_names():
    from samesame.matchers.fellegi_sunter import COMPARISONS
    assert [c.name for c in COMPARISONS] == ["first_name", "last_name", "birth_date", "email", "phone",
                                             "postal_code", "program", "level", "entry_term"]


SCORED = ["fuzzy", "fs"] + (["splink"] if "splink" in NAMES else [])


@pytest.mark.parametrize("fx", ["batch2", "batch5"])
@pytest.mark.parametrize("name", SCORED)
def test_false_merge_gate(name, fx, request, small_data):
    """The CI gate: a weight or threshold change must not raise false merges."""
    registry, rows, truth = request.getfixturevalue(fx)
    metrics, _, _ = run(make_matcher(name, small_data), registry, rows, truth)
    assert gate([metrics], max_false_merge_rate=0.01, min_precision=0.98) == []


@pytest.mark.parametrize("name", ["exact"] + SCORED + ["llm", "llm+rag"])
def test_traps_never_linked(name, batch2, batch5, small_data):
    """A parent and child, or two rows of a fake-applicant ring, must never be joined automatically."""
    for registry, rows, truth in (batch2, batch5):
        for d in make_matcher(name, small_data).match(registry, rows):
            tags = truth[d.record_id].damage
            if "parent_child" in tags or "ghost_ring" in tags:
                assert d.action != Action.LINK, (name, d.record_id, tags, d.reason)


@pytest.mark.parametrize("fx", ["batch2", "batch5"])
@pytest.mark.parametrize("name", ["llm", "llm+rag"])
def test_gate_false_merges(name, fx, request, small_data):
    """The CI gate for the judge matchers. "llm not worse than fs" lives in test_llm_and_rag.py."""
    registry, rows, truth = request.getfixturevalue(fx)
    metrics, _, _ = run(make_matcher(name, small_data), registry, rows, truth)
    assert gate([metrics], max_false_merge_rate=0.01, min_precision=0.98) == []


def test_fellegi_sunter_learns_that_people_move_and_change_level(small_data):
    """People move and alums come back for grad school (batch 3, Common App), so a different ZIP or
    level must not sit at the m floor (1e-3, about -9 bits): EM needs the names as context."""
    from samesame.generator import load_batch
    registry, rows = load_batch(small_data, 3)
    m = {(r["comparison"], r["level"]): r["m"] for r in _fitted_fs((registry, rows, None)).model.parameters()}
    assert m[("postal_code", "different")] > 0.01
    assert m[("level", "different")] > 0.005


def test_guard_unanchored_needs_more_than_name_program_and_term():
    from samesame.matchers.base import anchored, guard_unanchored
    upper, lower = 0.99, 0.20
    registry = rec(record_id="r-2", email="ana.lopez@mail.example.com", phone="2125550190", postal_code="02139")
    moved = rec(record_id="b5-1", birth_date=None, email="lopez.ana17@post.example.org", phone="3135550128",
                postal_code="60601")
    assert not anchored(moved, registry)
    ranked = guard_unanchored(moved, [_cand(registry, 0.995, 8.0)], upper, lower)
    assert lower <= ranked[0].score < upper and ranked[0].features["unanchored"] == 1
    # a birth date, a phone or a ZIP in common is enough; low scores are left alone
    for kw in ({"birth_date": registry.birth_date}, {"phone": "(212) 555-0190"}, {"postal_code": "02139"}):
        assert anchored(moved.model_copy(update=kw), registry)
    assert guard_unanchored(moved, [_cand(registry, 0.5, 1.0)], upper, lower)[0].score == 0.5


@pytest.mark.skipif("splink" not in NAMES, reason="splink extra not installed")
def test_splink_stays_close_to_fs(batch2, small_data):
    """Same model, different engine: Splink's recall on batch 2 stays within 0.03 of fs."""
    registry, rows, truth = batch2
    fs, _, _ = run(make_matcher("fs", small_data), registry, rows, truth)
    sp, _, _ = run(make_matcher("splink", small_data), registry, rows, truth)
    assert sp.fp == 0 and abs(sp.recall - fs.recall) <= 0.03, (fs.recall, sp.recall)


@pytest.mark.skipif("splink" not in NAMES, reason="splink extra not installed")
def test_splink_m_is_floored_and_program_null_across_levels(batch2):
    from samesame.matchers.splink_matcher import M_FLOOR, SplinkMatcher
    registry, rows, _ = batch2
    sp = SplinkMatcher()
    sp.match(registry, rows)
    model = sp.linker.misc.save_model_to_json()
    levels = {c["output_column_name"]: c["comparison_levels"] for c in model["comparisons"]}
    for comp in ("level", "postal_code"):
        else_m = [lv["m_probability"] for lv in levels[comp] if lv["sql_condition"] == "ELSE"][0]
        assert else_m >= M_FLOOR
    assert '"level_l" <> "level_r"' in levels["program_key"][0]["sql_condition"]


def test_fs_splink_llm_share_one_gray_zone():
    """One pair of thresholds for fs, splink and llm."""
    from samesame.matchers.base import FS_LOWER, FS_MARGIN_BITS, FS_UPPER
    from samesame.matchers.fellegi_sunter import FellegiSunterMatcher
    from samesame.matchers.llm_judge import LLMJudgeMatcher
    from samesame.matchers.splink_matcher import SplinkMatcher
    from samesame.llm.judge import SimulatedJudge
    fs, sp, llm = FellegiSunterMatcher(), SplinkMatcher(), LLMJudgeMatcher(SimulatedJudge())
    assert (fs.upper, fs.lower, fs.margin) == (FS_UPPER, FS_LOWER, FS_MARGIN_BITS)
    assert (sp.upper, sp.lower, sp.margin) == (FS_UPPER, FS_LOWER, FS_MARGIN_BITS)
    assert (llm.upper, llm.lower, llm.margin_bits) == (FS_UPPER, FS_LOWER, FS_MARGIN_BITS)
    # the course widget that states these numbers moved to the website repo, which checks it there


def test_missing_birth_date_adds_zero_bits(batch2):
    """No birth date on one side: that comparison is null and adds nothing, for or against."""
    from samesame.features import compare
    fs = _fitted_fs(batch2)
    registry, rows, _ = batch2
    a = rows[0].model_copy(update={"birth_date": None})
    f = compare(a, registry[0])
    parts = {name: (label, w) for name, label, w in fs.model.explain_pair(f)}
    assert parts["birth_date"] == ("null (missing)", 0.0)
    assert sum(w for _, _, w in fs.model.explain_pair(f)) == pytest.approx(fs.model.match_weight(f))


# --- Phase 3 hooks: behavior-preserving -------------------------------------------------------

@pytest.fixture(scope="module")
def fresh_data(tmp_path_factory):
    """Same seed and size as small_data, but private: no other test writes precedents into it."""
    from samesame.generator import generate
    d = tmp_path_factory.mktemp("fresh")
    generate(d, seed=7, n_people=250, batches=5)
    return d


def test_eval_numbers_identical_to_baseline(fresh_data):
    """tests/data/eval_baseline_small.json was captured with the code before the Phase 3 hooks."""
    import json
    from pathlib import Path

    from samesame.generator import load_batch, load_truth
    baseline = json.loads((Path(__file__).parent / "data" / "eval_baseline_small.json").read_text())
    truth = load_truth(fresh_data)
    for batch, rows in baseline.items():
        master, inc = load_batch(fresh_data, int(batch))
        for want in rows:
            if want["matcher"] == "splink" and not importlib.util.find_spec("splink"):
                continue
            got = run(make_matcher(want["matcher"], fresh_data), master, inc, truth)[0].as_dict()
            # The simulated judge's token count is len(prompt) // 4, and a prompt can vary by a
            # character or two with Python's hash seed (set order). Everything else must be exact.
            assert got["input_tokens"] == pytest.approx(want["input_tokens"], rel=1e-3)
            assert {k: got[k] for k in want if k != "input_tokens"} == \
                {k: v for k, v in want.items() if k != "input_tokens"}, (batch, want["matcher"])


def test_rule_score_weights_hook(batch2):
    from samesame.features import compare
    from samesame.matchers.fuzzy_rules import WEIGHTS, rule_score
    registry, rows, _ = batch2
    f = compare(rows[0], registry[0])
    assert rule_score(f) == rule_score(f, WEIGHTS)
    assert rule_score(f, dict.fromkeys(WEIGHTS, 0.0)) == 0.0
    assert rule_score(f, {**WEIGHTS, "name": 0.0}) < rule_score(f) or f["name_sim"] == 0


def test_samesameer_default_weights_unchanged(batch2):
    from samesame.matchers.fuzzy_rules import WEIGHTS, FuzzyRulesMatcher
    registry, rows, _ = batch2
    a = FuzzyRulesMatcher().match(registry, rows)
    b = FuzzyRulesMatcher(weights=dict(WEIGHTS)).match(registry, rows)
    assert [d.model_dump() for d in a] == [d.model_dump() for d in b]
    zero = FuzzyRulesMatcher(weights=dict.fromkeys(WEIGHTS, 0.0)).match(registry, rows)
    assert all(d.action == Action.NEW for d in zero if d.stage != "id")


def test_fs_trace_starts_at_guess_and_ends_at_fit(batch2):
    import numpy as np

    from samesame.matchers.fellegi_sunter import FellegiSunterMatcher
    registry, rows, _ = batch2
    _, rest = id_pass(registry, rows)
    fs = FellegiSunterMatcher()
    fs.fit(registry, rest)
    model = fs.model
    assert [p["name"] for p in model.passes] and len(model.passes) == 3
    names = [c.name for c in model.comparisons]
    for p in model.passes:
        it = [t for t in model.trace if t["pass"] == p["name"]]
        assert it[0]["iter"] == 0 and it[0]["prior"] == 0.1
        for comp, m in it[0]["m"].items():   # iteration 0 = the initial guess, (k+1)^3 normalized
            w = np.array([(k + 1) ** 3 for k in range(len(m))], dtype=float)
            assert m == pytest.approx(list(w / w.sum()))
        assert set(it[0]["m"]) == set(p["learn"])
        assert [t["iter"] for t in it] == list(range(len(it)))
    for j, name in enumerate(names):   # the last iteration that learned a comparison = the fitted m
        last = [t for t in model.trace if name in t["m"]][-1]
        assert last["m"][name] == pytest.approx(model.m[j].tolist())
    # history (one prior per EM iteration) is kept as it was
    assert len(model.history) == sum(1 for t in model.trace if t["iter"] > 0)


def test_redecide_at_default_thresholds_equals_match(batch5):
    from samesame.matchers.base import FS_LOWER, FS_MARGIN_BITS, FS_UPPER, redecide
    from samesame.matchers.fellegi_sunter import FellegiSunterMatcher
    registry, rows, _ = batch5
    want = FellegiSunterMatcher().match(registry, rows)
    done, rest = id_pass(registry, rows)
    fs = FellegiSunterMatcher()
    raw = fs.score_all(registry, rest)
    got = done + [redecide(r, raw[r.record_id], FS_UPPER, FS_LOWER, FS_MARGIN_BITS, "fs", "match_weight")
                  for r in rest]
    assert [d.model_dump() for d in got] == [d.model_dump() for d in want]
    # raw candidates are not touched by redecide: run it twice, same answer
    again = [redecide(r, raw[r.record_id], FS_UPPER, FS_LOWER, FS_MARGIN_BITS, "fs", "match_weight") for r in rest]
    assert [d.model_dump() for d in again] == [d.model_dump() for d in got[len(done):]]


def test_fs_train_twice_resets_trace(batch2):
    from samesame.matchers.fellegi_sunter import FellegiSunterMatcher
    registry, rows, _ = batch2
    _, rest = id_pass(registry, rows)
    fs = FellegiSunterMatcher()
    fs.fit(registry, rest)
    once = (list(fs.model.passes), list(fs.model.trace), list(fs.model.history), fs.model.prior)
    fs.fit(registry, rest)   # the same model trained again: a fresh record, not two runs stacked
    assert (fs.model.passes, fs.model.trace, fs.model.history, fs.model.prior) == once


def test_too_close_reason_speaks_bits_for_bits_matchers():
    from samesame.matchers.base import decide_with_thresholds
    a, b = rec(record_id="r-1"), rec(record_id="r-2", first_name="Abby")
    twins = [_cand(a, 0.9975, 8.64), _cand(b, 0.9975, 8.64)]
    d = decide_with_thresholds(rec(record_id="b5-1"), twins, 0.995, 0.20, 5.0, "fs", gap_key="match_weight")
    assert d.action == Action.REVIEW
    assert d.reason == "best +8.64 bits too close to runner-up +8.64 bits (gap 0.00 bits, needs 5)"
    # fuzzy compares scores: its reason keeps the score form
    f = decide_with_thresholds(rec(record_id="b2-1"), [_cand(a, 0.975, 0), _cand(b, 0.931, 0)], 0.85, 0.70, 0.05, "fuzzy")
    assert f.reason == "best 0.975 too close to runner-up 0.931 (gap 0.04)"
