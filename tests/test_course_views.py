"""The course views: every number the course shows comes from these functions (exported as static JSON)."""

import importlib.util
import json
import shutil
import time
from pathlib import Path

import pytest
from pydantic import ValidationError

from samesame.course.data import CourseData
from samesame.course.views import BadRequest, FuzzyEvalBody, NotFound, PairBody, ThresholdBody, make_views
from samesame.generator import read_jsonl

EX = Path(__file__).resolve().parents[1] / "exercises"


@pytest.fixture(scope="module")
def v(small_data):
    return make_views(CourseData(small_data))


def test_overview_counts(v, small_data):
    o = v.overview()
    assert o["registry_rows"] == len(read_jsonl(small_data / "registry.jsonl"))
    d2 = next(d for d in o["batches"] if d["batch"] == 2)
    assert d2["source_system"] == "legacy_sis"
    assert d2["rows"] == len(read_jsonl(small_data / "batch_02.jsonl"))
    assert 0 < d2["linked_by_id"] <= d2["has_source_id"] <= d2["rows"]
    assert sum(d2["damage"].values()) > 0


def test_examples_have_answer_key(v):
    r = v.examples(batch=2, limit=3)
    assert len(r["rows"]) == 3
    assert {"record", "answer_key"} <= r["rows"][0].keys()


def test_examples_filter_by_damage(v):
    tag = next(iter(next(d for d in v.overview()["batches"] if d["batch"] == 2)["damage"]))
    rows = v.examples(batch=2, damage=tag)["rows"]
    assert rows and all(tag in x["answer_key"]["damage"] for x in rows)


def test_missing_batch_not_found(v):
    with pytest.raises(NotFound, match="batch 99 not found"):
        v.examples(batch=99)


def test_examples_accepts_old_day_param(v):
    r = v.examples(day=2, limit=1)
    assert r["batch"] == 2 and len(r["rows"]) == 1


def test_source_returns_real_code(v):
    r = v.source("samesame.features.compare")
    assert r["code"].startswith("def compare(") and r["file"].endswith("features.py")
    assert r["end_line"] > r["start_line"] > 0


def test_source_method(v):
    assert "def candidates" in v.source("samesame.blocking.BlockIndex.candidates")["code"]


@pytest.mark.parametrize("bad", ["os.system", "samesame.features;import os", "__import__"])
def test_source_rejects_outside_package(v, bad):
    with pytest.raises(BadRequest):
        v.source(bad)


def test_source_cached_function(v):
    assert v.source("samesame.normalize.parse_program")["code"].startswith("@lru_cache")


def test_pairs_examples_twins_is_the_twin(v):
    """The twins example must pair the row with its twin, not a stranger who shares the first name."""
    found = False
    for batch in (2, 3, 4, 5):
        for p in v.pair_examples(batch)["pairs"]:
            if p["label"] != "twins":
                continue
            found = True
            # the row itself may be damaged, so check b against the row's true registry record
            true = v.blocking_one(p["a"]["record_id"])["answer_key"]["registry"]
            b = p["b"]
            assert b["record_id"] != true["record_id"]
            assert b["last_name"] == true["last_name"] and b["birth_date"] == true["birth_date"]
            assert b["phone"] == true["phone"] and b["first_name"] != true["first_name"]
    assert found


def test_source_unknown_symbol(v):
    with pytest.raises(NotFound):
        v.source("samesame.features.nope")


@pytest.mark.parametrize("bad", ["samesame.__main__", "samesame.features.__class__"])
def test_source_rejects_dunder(v, bad):
    with pytest.raises(BadRequest):
        v.source(bad)


def test_export_cli_needs_truth(tmp_path):
    from typer.testing import CliRunner

    from samesame.cli import app

    (tmp_path / "registry.jsonl").write_text("")
    r = CliRunner().invoke(app, ["export-site", "--data", str(tmp_path), "--out", str(tmp_path / "site")])
    assert r.exit_code == 1 and "ss generate" in r.output
    assert not (tmp_path / "site").exists()


def test_exercise_list():
    from samesame.course.exercises import Exercises
    ex = Exercises(EX)
    ids = [e["id"] for e in ex.list()]
    assert "00-meet-the-data" in ids and "01-model-code-plus-parameters" in ids
    assert {"repo", "branch"} <= ex.config().keys() and ex.list()[0]["steps"] > 0


def test_exercise_zip_is_self_contained():
    import io
    import zipfile

    from samesame.course.exercises import Exercises
    body = Exercises(EX).zip("00-meet-the-data")
    names = set(zipfile.ZipFile(io.BytesIO(body)).namelist())
    root = "00-meet-the-data/"
    assert {root + "00-meet-the-data.ipynb", root + "requirements.txt", root + "README.md",
            root + "data/registry.csv", root + "data/batch2.csv", root + "data/answer_key.csv",
            root + "solutions/00-meet-the-data.ipynb"} <= names
    assert not any("01-model" in n for n in names)   # only this exercise


def test_exercise_unknown_and_bad_ids():
    from samesame.course.exercises import Exercises
    ex = Exercises(EX)
    with pytest.raises(LookupError):
        ex.zip("99-nope")
    for bad in ("../../secret", "Bad_Id"):
        with pytest.raises(ValueError):
            ex.zip(bad)


# --- Phase 2: pipeline stages ---------------------------------------------------------------------

PAIR_LABELS = {"nickname", "swapped names", "twins", "legacy program code", "bait namesake",
               "parent/child", "moved"}


def test_examples_answer_key_uses_registry_names(v):
    key = v.examples(batch=2, limit=1)["rows"][0]["answer_key"]
    assert {"registry_id", "registry", "damage"} == key.keys()


def test_rows_shape_and_paging(v):
    r = v.rows(batch=2, limit=5)
    assert len(r["rows"]) == 5 and r["total"] > 5
    assert {"record", "answer_key"} == r["rows"][0].keys()
    assert r["damage_tags"] and all(n > 0 for n in r["damage_tags"].values())
    nxt = v.rows(batch=2, limit=5, offset=5)
    assert nxt["rows"][0]["record"]["record_id"] != r["rows"][0]["record"]["record_id"]


def test_rows_offset_past_end(v):
    full = v.rows(batch=2)
    r = v.rows(batch=2, offset=100000)
    assert r["rows"] == [] and r["total"] == full["total"]


def test_rows_filters(v):
    full = v.rows(batch=2, limit=100)
    tag = next(iter(full["damage_tags"]))
    f = v.rows(batch=2, damage=tag, limit=100)
    assert f["total"] == full["damage_tags"][tag]
    assert all(tag in x["answer_key"]["damage"] for x in f["rows"])
    name = full["rows"][0]["record"]["last_name"]
    q = v.rows(batch=2, q=name.upper(), limit=100)
    assert q["total"] >= 1 and any(x["record"]["last_name"] == name for x in q["rows"])
    assert v.rows(batch=2, q="zzzzqqq")["rows"] == []


def test_rows_unknown_batch(v):
    with pytest.raises(NotFound, match="batch 99"):
        v.rows(batch=99)


def test_idpass_counts(v):
    r = v.idpass(2)
    assert r["linked_correct"] == r["linked"] > 0
    assert set(r["by_reason"]) == {"linked", "id_missing", "id_changed", "id_collision_blocked", "unknown_id"}
    assert sum(r["by_reason"].values()) == r["rows"]
    assert r["by_reason"]["linked"] == r["linked"]
    assert r["by_reason"]["id_missing"] == r["rows"] - r["has_source_id"]
    collisions = v.rows(batch=2, limit=100)["damage_tags"].get("id_collision", 0)
    assert r["blind_wrong"] == collisions == r["by_reason"]["id_collision_blocked"]
    assert r["blind_linked"] == r["linked"] + collisions
    for reason, ex in r["examples"].items():
        assert len(ex) <= 3 and all({"record", "answer_key", "crosswalk_hit"} == e.keys() for e in ex)
    assert all(e["crosswalk_hit"] for e in r["examples"]["linked"])


def test_idpass_unknown_batch(v):
    with pytest.raises(NotFound):
        v.idpass(99)


def test_normalize_accents_hyphen_code(v):
    j = v.normalize(first="José", last="Smith-Richards", program="GR-MBA-FT", email=" Ann.Lee+x@Gmail.com ",
                    phone="+1 (617) 555-0142")
    assert j["first"]["clean"] == "jose" and j["first"]["words"][0]["word"] == "jose"
    assert [w["word"] for w in j["last"]["words"]] == ["smith", "richards"]
    assert all(w["phonetic"] for w in j["last"]["words"])
    assert j["program"]["is_code"] is True and "key" in j["program"]
    assert j["email"] == {"norm": "ann.lee@gmail.com", "local": "annlee"}
    assert j["phone"] == {"norm": "6175550142"}


def test_normalize_empty_and_readable_program(v):
    j = v.normalize()
    assert j["first"] == {"clean": "", "words": []} and j["phone"] == {"norm": ""}
    p = v.normalize(program="MBA (Full-Time)")["program"]
    assert p["degree"] == "mba" and p["format"] == "full time" and p["is_code"] is False


def test_blocking_record_shape(v):
    row = next(x for x in v.rows(batch=2, limit=100)["rows"] if x["answer_key"]["registry_id"])
    j = v.blocking_one(row["record"]["record_id"])
    assert j["record"]["record_id"] == row["record"]["record_id"]
    assert j["answer_key"]["registry_id"] == row["answer_key"]["registry_id"]
    assert j["keys"] and {"key", "kind", "bucket_size", "true_in_bucket"} == j["keys"][0].keys()
    assert all(k["kind"] in {"ph", "pre", "em", "tel"} and k["bucket_size"] >= 0 for k in j["keys"])
    assert j["found"] == any(k["true_in_bucket"] for k in j["keys"])
    assert j["candidates"] >= (1 if j["found"] else 0)


def test_blocking_new_applicant_not_found_is_null(v):
    new = next(x for x in v.rows(batch=2, limit=100)["rows"] if x["answer_key"]["registry_id"] is None)
    assert v.blocking_one(new["record"]["record_id"])["found"] is None


def test_blocking_unknown_record(v):
    with pytest.raises(NotFound, match="nope-9999"):
        v.blocking_one("nope-9999")
    with pytest.raises(NotFound):
        v.blocking_batch(99)


def test_blocking_batch_summary(v, batch2):
    registry, incoming, truth = batch2
    from samesame.evaluate import blocking_recall
    j = v.blocking_batch(2)
    assert j["rows"] == len(incoming) and j["pairs_all"] == len(registry) * len(incoming)
    assert 0 < j["recall"] <= 1 and j["reduction"] > 0.9
    assert j["recall"] == pytest.approx(blocking_recall(registry, incoming, truth), abs=1e-3)
    assert j["pairs_blocked"] == pytest.approx(j["avg_candidates"] * j["rows"], abs=1)
    # consistency: no missed rows exactly when recall is perfect
    assert (j["missed_examples"] == []) == (j["recall"] == 1)
    for rid in j["missed_examples"][:3]:
        assert v.blocking_one(rid)["found"] is False


def test_pair_get_and_answer_key(v):
    rows = v.rows(batch=2, limit=100)["rows"]
    row = next(x for x in rows if x["answer_key"]["registry_id"])
    rid, reg = row["record"]["record_id"], row["answer_key"]["registry_id"]
    j = v.pair_get(rid, reg)
    assert j["a"]["record_id"] == rid and j["b"]["record_id"] == reg
    assert {"first_sim", "dob", "email", "program"} <= j["features"].keys()
    assert j["answer_key"]["same_person"] is True
    assert {"a_damage", "b_damage"} <= j["answer_key"].keys()
    other = next(x for x in rows if x["answer_key"]["registry_id"] not in (None, reg))
    assert v.pair_get(rid, other["answer_key"]["registry_id"])["answer_key"]["same_person"] is False
    with pytest.raises(NotFound):
        v.pair_get(rid, "zz-1")


def test_pair_post_missing_fields_and_extras(v):
    a = {"first_name": "Ann", "last_name": "Lee", "birth_date": "2005-01-02", "email": "a@x.com",
         "program": "MBA", "level": "graduate", "entry_term": "Fall 2026", "junk": 1}
    b = {**a, "birth_date": None, "email": None}
    r = v.pair_post(PairBody.model_validate({"a": a, "b": b}))
    assert list(r) == ["features"]
    assert r["features"]["dob"] == "missing" and r["features"]["email"] == "missing"
    v.pair_post(PairBody.model_validate({"a": {}, "b": {}}))
    v.pair_post(PairBody.model_validate({"a": {"first_name": "Ann"}}))


def test_pairs_examples(v):
    j = v.pair_examples(2)
    assert j["pairs"] and {p["label"] for p in j["pairs"]} <= PAIR_LABELS
    assert len({p["label"] for p in j["pairs"]}) == len(j["pairs"])
    for p in j["pairs"]:
        assert p["why"] and p["a"]["record_id"] and p["b"]["record_id"]
    with pytest.raises(NotFound):
        v.pair_examples(99)


# --- Phase 3: fuzzy rules, Fellegi-Sunter, Splink, thresholds, eval -----------------------------

HAS_SPLINK = importlib.util.find_spec("splink") is not None
METRIC_KEYS = {"rows", "precision", "recall", "false_merges", "duplicates", "review", "linked"}


def _eval_metrics(small_data, name, batch=2):
    from samesame.evaluate import run
    from samesame.generator import load_batch, load_truth
    from samesame.matchers import make_matcher
    master, inc = load_batch(small_data, batch)
    return run(make_matcher(name, small_data), master, inc, load_truth(small_data))[0]


def test_eval_view_matches_evaluate(v, small_data):
    j = v.eval_(2, "exact,fuzzy,fs,llm")
    assert j["batch"] == 2 and [r["matcher"] for r in j["rows"]] == ["exact", "fuzzy", "fs", "llm"]
    for row in j["rows"]:
        want = _eval_metrics(small_data, row["matcher"]).as_dict()
        skip = {"seconds", "p95_judge_ms"}
        assert {k: v for k, v in row.items() if k not in skip} == {k: v for k, v in want.items() if k not in skip}
    assert j["rows"][3]["llm_calls"] > 0   # the simulated judge did the gray zone


def test_eval_view_bad_matcher(v):
    with pytest.raises(BadRequest, match="nope"):
        v.eval_(2, "fs,nope")
    with pytest.raises(NotFound):
        v.eval_(99, "exact")


def test_fuzzy_eval_defaults_equal_ss_eval(v, small_data):
    from samesame.matchers.fuzzy_rules import WEIGHTS
    j = v.fuzzy_eval(FuzzyEvalBody(batch=2))
    want = _eval_metrics(small_data, "fuzzy")
    m = j["metrics"]
    assert METRIC_KEYS <= m.keys() and j["weights_used"] == WEIGHTS
    assert (m["precision"], m["recall"], m["false_merges"], m["duplicates"], m["review"]) == \
        (want.precision, want.recall, want.fp, want.fn, want.review)
    assert m["linked"] == want.tp + want.fp and m["rows"] == want.rows


def test_fuzzy_eval_partial_weights_and_extremes(v):
    from samesame.matchers.fuzzy_rules import WEIGHTS
    j = v.fuzzy_eval(FuzzyEvalBody(batch=2, weights={"dob": 0.5}))
    assert j["weights_used"] == {**WEIGHTS, "dob": 0.5}
    zero = v.fuzzy_eval(FuzzyEvalBody(batch=2, weights=dict.fromkeys(WEIGHTS, 0)))
    assert zero["metrics"]["false_merges"] == 0   # nothing scores, only ID links remain
    for bad in ({"weights": {"name": -0.1}}, {"weights": {"shoe_size": 1}}, {"upper": 1.5},
                {"lower": -0.1}, {"upper": 0.5, "lower": 0.6}, {"margin": -1}):
        with pytest.raises(ValidationError):
            FuzzyEvalBody(batch=2, **bad)
    with pytest.raises(NotFound):
        v.fuzzy_eval(FuzzyEvalBody(batch=99))


def test_fs_params_equal_model_parameters(v, batch2):
    from samesame.matchers.base import id_pass
    from samesame.matchers.fellegi_sunter import FellegiSunterMatcher
    registry, rows, _ = batch2
    _, rest = id_pass(registry, rows)
    fs = FellegiSunterMatcher()
    fs.fit(registry, rest)
    j = v.fs_params(2)
    flat = [{"comparison": c["name"], "level": lv["label"], "m": lv["m"], "u": lv["u"],
             "weight_bits": lv["weight_bits"]} for c in j["comparisons"] for lv in c["levels"]]
    assert flat == fs.model.parameters()
    assert j["prior"] == fs.model.prior


def test_fs_em_trace(v):
    params = v.fs_params(2)
    j = v.fs_em(2)
    assert len(j["passes"]) == 3 and all({"name", "learn", "context", "pairs"} <= p.keys() for p in j["passes"])
    first = j["trace"][0]
    assert first["iter"] == 0 and first["prior"] == 0.1 and first["pass"] == j["passes"][0]["name"]
    for c in params["comparisons"]:   # the last iteration that learned a comparison = the fitted m
        last = [t for t in j["trace"] if c["name"] in t["m"]][-1]
        assert last["m"][c["name"]] == pytest.approx([lv["m"] for lv in c["levels"]])


def test_fs_pair_missing_field_is_zero_bits(v, small_data):
    rows = read_jsonl(small_data / "batch_05.jsonl")   # events: no birth dates
    a = next(x for x in rows if x.birth_date is None)
    key = v.rows(batch=5, q=a.last_name, limit=100)["rows"]
    b = next((x["answer_key"]["registry_id"] for x in key if x["record"]["record_id"] == a.record_id), None) \
        or "r-0001"
    j = v.fs_pair(a.record_id, b)
    assert {"features", "evidence", "total_bits", "probability"} <= j.keys()
    dob = next(e for e in j["evidence"] if e["comparison"] == "birth_date")
    assert dob["bits"] == 0.0 and "null" in dob["level"]
    assert j["total_bits"] == pytest.approx(sum(e["bits"] for e in j["evidence"]))
    assert j["probability"] == pytest.approx(1 / (1 + 2 ** -j["total_bits"]))
    with pytest.raises(NotFound):
        v.fs_pair(a.record_id, "zz-1")


def test_fs_cold_batch5_then_cached(small_data):
    cold_v = make_views(CourseData(small_data))   # its own, cold cache
    t0 = time.perf_counter()
    cold_v.fs_params(5)
    cold = time.perf_counter() - t0
    t0 = time.perf_counter()
    cold_v.fs_params(5)
    warm = time.perf_counter() - t0
    assert warm < 0.5 and warm < cold
    t0 = time.perf_counter()
    cold_v.thresholds(ThresholdBody(matcher="fs", batch=5))
    assert time.perf_counter() - t0 < 1.0


def test_thresholds_defaults_equal_ss_eval(v, small_data):
    for name in ("fs", "fuzzy", "llm") + (("splink",) if HAS_SPLINK else ()):
        j = v.thresholds(ThresholdBody(matcher=name, batch=2))
        want = _eval_metrics(small_data, name)
        m = j["metrics"]
        assert (m["false_merges"], m["duplicates"], m["review"], m["linked"]) == \
            (want.fp, want.fn, want.review, want.tp + want.fp), name
        assert sum(j["counts"].values()) == want.rows and set(j["counts"]) == {"link", "review", "new"}


def test_thresholds_extremes(v):
    v.thresholds(ThresholdBody(matcher="fs", batch=2, upper=0.995, lower=0.2, margin=0))
    same = v.thresholds(ThresholdBody(matcher="fs", batch=2, upper=0.5, lower=0.5))
    assert same["counts"]["review"] >= 0
    wide = v.thresholds(ThresholdBody(matcher="fs", batch=2, upper=1.0, lower=0.0))
    narrow = v.thresholds(ThresholdBody(matcher="fs", batch=2))
    assert wide["counts"]["review"] >= narrow["counts"]["review"]
    for bad in ({"upper": 0.2, "lower": 0.9}, {"upper": 1.2}, {"lower": -0.5}, {"margin": -1},
                {"matcher": "exact"}):
        with pytest.raises(ValidationError):
            ThresholdBody.model_validate({"matcher": "fs", "batch": 2, **bad})
    with pytest.raises(ValidationError, match="upper"):
        ThresholdBody(matcher="fs", batch=2, upper=0.2, lower=0.9)


def test_thresholds_twins_example(v):
    j = v.thresholds(ThresholdBody(matcher="fs", batch=2))
    ex = j["examples"]
    assert "twins_record_id" in ex
    if ex["twins_record_id"]:
        assert ex["twins"]["action"] in ("link", "review", "new")
        loose = v.thresholds(ThresholdBody(matcher="fs", batch=2, margin=0))
        assert loose["examples"]["twins_record_id"] == ex["twins_record_id"]
        assert loose["metrics"]["false_merges"] >= j["metrics"]["false_merges"]   # no margin, no safer


@pytest.mark.skipif(not HAS_SPLINK, reason="splink not installed")
def test_splink_params_shape(v):
    j = v.splink_params(2)
    assert j["available"] is True and 0 < j["prior"] < 1
    names = [c["name"] for c in j["comparisons"]]
    assert "first_name" in names and "dob" in names
    for c in j["comparisons"]:
        assert all({"label", "m", "u", "weight_bits"} <= lv.keys() for lv in c["levels"])
        assert c["levels"][0]["label"] == "different"   # weakest first, like fs
    fs_names = {c["name"] for c in v.fs_params(2)["comparisons"]}
    assert {c["fs_name"] for c in j["comparisons"]} == fs_names   # every splink row lines up with an fs row
    assert {c["name"]: c["fs_name"] for c in j["comparisons"]}["dob"] == "birth_date"


def test_splink_unavailable_shape(small_data, monkeypatch):
    from samesame.course import data as course_data
    monkeypatch.setattr(course_data, "splink_missing", lambda: "Splink is not installed: pip install -e '.[splink]'")
    c = make_views(CourseData(small_data))
    j = c.splink_params(2)
    assert j["available"] is False and "splink" in j["reason"]
    assert c.thresholds(ThresholdBody(matcher="splink", batch=2))["available"] is False
    e = c.eval_(2, "exact,splink")
    assert [r["matcher"] for r in e["rows"]] == ["exact"] and e["unavailable"][0]["matcher"] == "splink"


def test_non_finite_slider_values_are_rejected():
    for raw in ('{"weights": {"name": Infinity}}', '{"weights": {"dob": NaN}}', '{"upper": Infinity}',
                '{"margin": Infinity}', '{"lower": -Infinity}'):
        with pytest.raises(ValidationError):
            FuzzyEvalBody.model_validate(json.loads(raw))
    with pytest.raises(ValidationError, match="must be a finite number ≥ 0: name"):
        FuzzyEvalBody.model_validate(json.loads('{"weights": {"name": Infinity}}'))
    with pytest.raises(ValidationError):
        ThresholdBody.model_validate(json.loads('{"matcher": "fs", "margin": NaN}'))


# --- Phase 4: LLM judge (simulated), RAG, review cases ---------------------------------------------

@pytest.fixture()
def seeded(small_data, tmp_path):
    """Its own copy of the data with a one-precedent default precedents.jsonl."""
    data = tmp_path / "data"
    shutil.copytree(small_data, data, ignore=shutil.ignore_patterns("precedents.jsonl", "golden"))
    from samesame.llm.schema import Precedent
    reg = read_jsonl(data / "registry.jsonl")
    p = Precedent(precedent_id="p-00001", incoming=reg[0], candidate=reg[0], verdict="same", reviewer="seed")
    (data / "precedents.jsonl").write_text(p.model_dump_json() + "\n")
    course = CourseData(data)
    return make_views(course), course, data


def _llm_setup(small_data, batch):
    from samesame.generator import load_batch
    from samesame.llm.judge import SimulatedJudge
    from samesame.matchers.base import id_pass
    from samesame.matchers.llm_judge import LLMJudgeMatcher
    reg, inc = load_batch(small_data, batch)
    m = LLMJudgeMatcher(SimulatedJudge())
    done, rest = id_pass(reg, inc)
    return m, done, rest, m.base.rank_all(reg, rest)


def _gray_rows(small_data, batch=2):
    m, _, rest, ranked = _llm_setup(small_data, batch)
    return [(r, ranked[r.record_id]) for r in rest if m._base_decision(r, ranked[r.record_id]) is None]


def test_prompt_is_exactly_render_of_build_request(v, small_data):
    from samesame.llm.prompt import render
    m, _, _, _ = _llm_setup(small_data, 2)
    r, ranked = _gray_rows(small_data)[0]
    j = v.judge_prompt(r.record_id)
    assert j["sent_to_judge"] is True and "reason" not in j
    assert j["prompt"] == render(m.build_request(r, ranked))
    assert j["request"]["incoming"]["record_id"] == r.record_id
    assert j["system"].startswith("You resolve applicant records")


def test_prompt_with_rag_has_rules_and_precedents(seeded):
    from samesame.llm.judge import SimulatedJudge
    from samesame.llm.prompt import render
    from samesame.matchers.llm_judge import LLMJudgeMatcher
    from samesame.rag.precedents import PrecedentStore, load_rules
    sv, _, data = seeded
    r, ranked = _gray_rows(data)[0]
    j = sv.judge_prompt(r.record_id, rag=True)
    m = LLMJudgeMatcher(SimulatedJudge(), store=PrecedentStore(data / "precedents.jsonl"),
                        rules=load_rules(data / "admissions_rules.md"))
    req = m.build_request(r, ranked)
    assert j["prompt"] == render(req)
    assert j["rules"] == req.rules and j["rules"] and "Admissions office rules" in j["prompt"]
    assert [p["precedent_id"] for p in j["precedents"]] == [p.precedent_id for p in req.precedents]
    assert j["store"] == "default"


def test_prompt_not_sent_reasons(v, small_data):
    """Rows decided before the judge get a clear 'not sent' answer, not an error."""
    m, done, rest, ranked = _llm_setup(small_data, 2)
    j = v.judge_prompt(done[0].record_id)
    assert j["sent_to_judge"] is False and "id" in j["reason"] and j["prompt"] is None
    by_fs = next(r for r in rest if (d := m._base_decision(r, ranked[r.record_id])) and d.action.value == "link")
    j = v.judge_prompt(by_fs.record_id)
    assert j["sent_to_judge"] is False and j["decided_by"] == "fs" and j["action"] == "link"
    assert "model probability" in j["reason"]
    with pytest.raises(BadRequest):
        v.judge_prompt("r-0001")
    with pytest.raises(NotFound):
        v.judge_prompt("b2-9999")


def test_prompt_and_judge_with_no_candidates(seeded, monkeypatch):
    sv, course, data = seeded
    r, _ = _gray_rows(data)[0]
    fit = course.fitted("fs", 2)
    monkeypatch.setitem(fit.ranked, r.record_id, [])
    j = sv.judge_prompt(r.record_id)
    assert j["sent_to_judge"] is False and "no candidates" in j["reason"] and j["action"] == "new"
    j = sv.judge_run(r.record_id)
    assert j["sent_to_judge"] is False and "no candidates" in j["reason"] and j["attempts"] == []


def test_judge_simulated_matches_the_llm_matcher(v, small_data):
    from samesame.evaluate import run
    from samesame.generator import load_batch, load_truth
    from samesame.matchers import make_matcher
    reg, inc = load_batch(small_data, 2)
    want = {d.record_id: d for d in run(make_matcher("llm", small_data), reg, inc, load_truth(small_data))[1]}
    for r, _ in _gray_rows(small_data)[:4]:
        j = v.judge_run(r.record_id)
        assert j["available"] is True and j["simulated"] is True and j["sent_to_judge"] is True
        assert len(j["attempts"]) == 1 and j["attempts"][0]["valid"] is True
        assert j["answer"] == want[r.record_id].judge
        assert j["final_action"] == want[r.record_id].action.value
        assert {"input_tokens", "output_tokens", "ms"} <= j["usage"].keys()


def test_judge_guard_overrules_a_match(v, small_data, monkeypatch):
    """A confident 'match' on a candidate the generation guard capped is not a link."""
    from samesame.llm import judge as judge_mod
    from samesame.llm.schema import JudgeAnswer
    row = cand = None
    for batch in (2, 3, 4, 5):
        for r, ranked in _gray_rows(small_data, batch):
            hit = next((x for x in ranked[:3] if x.features.get("generation_gap") == "birth_date"), None)
            if hit:
                row, cand = r, hit
                break
        if row:
            break
    assert row is not None, "small data has a parent/child row in the gray zone"

    async def says_match(self, req):
        return JudgeAnswer(decision="match", candidate_id=cand.master.record_id, confidence=0.97,
                           evidence=["same name"])
    monkeypatch.setattr(judge_mod.SimulatedJudge, "judge", says_match)
    j = v.judge_run(row.record_id)
    assert j["answer"]["decision"] == "match" and j["final_action"] == "new"
    assert j["guard_override"] and "generation guard" in j["guard_override"]["reason"]
    assert j["guard_override"]["action"] == "new"


def test_judge_unknown_record(v):
    with pytest.raises(NotFound, match="b2-9999"):
        v.judge_run("b2-9999")


def test_judge_attempts_record_provider_errors_by_type_only():
    import asyncio

    from samesame.llm.judge import LLMJudge
    from samesame.llm.providers import LLMResponse
    from samesame.llm.schema import CandidateView, JudgeRequest
    from samesame.models import Record

    secret = "sk-test-not-for-output-90817"

    class Flaky:
        name, model = "fake", "f"

        def __init__(self):
            self.calls = 0

        async def complete(self, system, prompt):
            self.calls += 1
            if self.calls == 1:
                raise UnicodeError(f"oops {secret}")
            return LLMResponse('{"decision": "new", "confidence": 0.9, "evidence": []}', 1, 1, "f")
    rec = Record(record_id="b2-1", first_name="A", last_name="B", level="undergraduate", entry_term="Fall 2024",
                 program="BS Biology", source_system="crm")
    req = JudgeRequest(incoming=rec, candidates=[CandidateView(label="A", record=rec.model_copy(
        update={"record_id": "r-1"}), model_probability=0.5)])
    attempts, orig = [], asyncio.sleep

    async def fast(*_):
        return None
    asyncio.sleep = fast
    try:
        ans = asyncio.run(LLMJudge(Flaky(), cache_dir=None, max_retries=1).judge(req, attempts=attempts))
    finally:
        asyncio.sleep = orig
    assert ans.decision == "new"
    assert attempts[0] == {"raw": None, "valid": False, "errors": ["provider error: UnicodeError"]}
    assert secret not in json.dumps(attempts)


def test_rag_embed_matches_hashing_embedder(v):
    import numpy as np

    from samesame.rag.embeddings import HashingEmbedder
    j = v.rag_embed("Matheu Smith | GR-MBA-FT")
    e = HashingEmbedder()
    vec = e.embed(["Matheu Smith | GR-MBA-FT"])[0]
    assert j["dim"] == e.dim and j["nonzero"] == int(np.count_nonzero(vec))
    assert {g["gram"] for g in j["ngrams"]} == set(e.grams("Matheu Smith | GR-MBA-FT"))
    assert all(g["bucket"] == e._bucket(g["gram"]) for g in j["ngrams"])


def test_rag_precedents_default_store(seeded):
    sv, _, _ = seeded
    case = sv.review_cases(2)["cases"][0]
    j = sv.rag_precedents(case["record"]["record_id"], k=4)
    assert j["store"] == "default" and j["store_size"] == 1 and j["query_text"] and j["store_note"] is None
    assert [h["precedent"]["precedent_id"] for h in j["hits"]] == ["p-00001"]
    assert len(j["hits"][0]["shared_ngrams"]) <= 10


def test_review_cases_shape(seeded):
    sv, _, _ = seeded
    j = sv.review_cases(2)
    assert j["batch"] == 2 and j["cases"] and j["store"] == "default"
    case = j["cases"][0]
    assert {"record", "candidates", "reason", "fs_reason", "judge", "answer_key", "reviewed", "current"} <= case.keys()
    assert 1 <= len(case["candidates"]) <= 3 and {"record", "probability"} <= case["candidates"][0].keys()
    with pytest.raises(NotFound):
        sv.review_cases(99)


def _direct_rag_eval(data, store_path):
    from samesame.evaluate import run
    from samesame.generator import load_batch, load_truth
    from samesame.llm.judge import SimulatedJudge
    from samesame.matchers.llm_judge import LLMJudgeMatcher
    from samesame.rag.precedents import PrecedentStore, load_rules
    reg, inc = load_batch(data, 2)
    m = LLMJudgeMatcher(SimulatedJudge(), store=PrecedentStore(store_path), rules=load_rules(data / "admissions_rules.md"))
    return run(m, reg, inc, load_truth(data))[0].as_dict()


def test_llm_rag_eval_uses_the_default_store(seeded):
    sv, _, data = seeded
    skip = {"seconds", "p95_judge_ms"}
    j = sv.eval_(2, "llm+rag")
    assert j["precedents"] == {"store": "default", "size": 1, "note": None}
    assert {k: v for k, v in j["rows"][0].items() if k not in skip} == \
        {k: v for k, v in _direct_rag_eval(data, data / "precedents.jsonl").items() if k not in skip}


# --- Phase 5: ghost rings -----------------------------------------------------------------------

def _rings_report(small_data, batch, keys=("phone",), min_people=5):
    from samesame.generator import load_batch
    from samesame.rings import find_rings
    registry, incoming = load_batch(small_data, batch)
    return find_rings(registry, incoming, keys, min_people)   # fs decisions, computed the CLI's way


def test_rings_batch5_flags_the_ring(v, small_data):
    j = v.rings(5)
    want = _rings_report(small_data, 5)
    assert j["batch"] == 5 and j["keys"] == ["phone"] and j["min_people"] == 5 and j["matcher"] == "fs"
    assert j["components_total"] == len(want.components)
    assert j["flagged_rows"] == want.flagged_rows and len(j["flagged_rows"]) > 0
    first = j["components"][0]
    assert first["flagged"] and first["people"] == want.components[0].people
    assert first["size"] == len(first["rows"]) == len(want.components[0].rows)
    assert first["reason"] == want.components[0].reason
    assert first["keys_shared"][0]["kind"] == "phone" and first["keys_shared"][0]["shown"].startswith("phone (")
    row = first["rows"][0]
    assert {"record_id", "name", "phone", "zip", "email", "birth_date", "in", "keys", "decision", "answer_key"} <= row.keys()
    shared = first["keys_shared"][0]
    holders = [x for x in first["rows"] if any(k["kind"] == shared["kind"] and k["value"] == shared["value"] for k in x["keys"])]
    assert len(holders) >= 2   # the widget draws edges from these normalized keys, no matching client-side
    for x in first["rows"]:
        assert x["in"] in ("registry", "batch")
        assert (x["decision"] is None) == (x["in"] == "registry")
        if x["birth_date"]:
            assert len(x["birth_date"]) == 10 and x["birth_date"][2] == "/"   # MM/DD/YYYY on display
    flagged_batch = [x for x in first["rows"] if x["in"] == "batch"]
    assert flagged_batch and all(x["answer_key"]["ring_id"] for x in flagged_batch)
    m = j["answer_key"]["metrics"]
    assert m["precision"] == 1.0 and m["recall"] == 1.0 and m["flagged"] == len(j["flagged_rows"])


def test_rings_sorted_by_people_then_size(v):
    comps = v.rings(5, limit=500)["components"]
    order = [(-c["people"], -c["size"]) for c in comps]
    assert order == sorted(order) and all(c["size"] >= 2 for c in comps)


def test_rings_limit_trims_components_not_flags(v):
    j = v.rings(5, limit=1)
    assert len(j["components"]) == j["flagged_components"] + 1 and j["components_total"] > 2
    assert j["flagged_components"] >= 1 and len(j["flagged_rows"]) >= 1


def test_rings_batch2_no_flags_not_an_error(v, small_data):
    j = v.rings(2)
    assert j["flagged_rows"] == [] and j["flagged_components"] == 0
    assert j["answer_key"]["metrics"]["precision"] is None
    assert j["components_total"] == len(_rings_report(small_data, 2).components)


def test_rings_keys_order_and_zip(v, small_data):
    j = v.rings(5, keys="zip,phone")
    assert j["keys"] == ["phone", "zip"]
    assert j["flagged_rows"] == _rings_report(small_data, 5, ("phone", "zip")).flagged_rows


@pytest.mark.parametrize("kw", [{"keys": "device"}, {"keys": ""}, {"keys": "phone,ssn"},
                                {"min_people": 1}, {"min_people": 51}])
def test_rings_bad_input(v, kw):
    with pytest.raises(BadRequest):
        v.rings(5, **kw)


def test_rings_bad_input_message_is_readable(v):
    with pytest.raises(BadRequest, match="phone, zip, email"):
        v.rings(5, keys="device")


def test_rings_unknown_batch(v):
    with pytest.raises(NotFound, match="batch 99 not found"):
        v.rings(99)


def test_rings_cached_after_first_call(small_data, monkeypatch):
    rv = make_views(CourseData(small_data))
    rv.rings(5)   # fs fits here
    from samesame.matchers.fellegi_sunter import FellegiSunterMatcher
    fits = []
    real = FellegiSunterMatcher.score_all
    monkeypatch.setattr(FellegiSunterMatcher, "score_all",
                        lambda self, *a, **k: fits.append(1) or real(self, *a, **k))
    rv.rings(5, keys="zip", min_people=3)
    assert fits == []   # new options, same fs decisions: no refit


def test_course_fs_decisions_equal_the_matcher(small_data):
    """The cached fs decisions (one fit, redecided at the defaults) are exactly FellegiSunterMatcher.match."""
    from samesame.generator import load_batch
    from samesame.rings import fs_decisions
    registry, incoming = load_batch(small_data, 5)
    got = CourseData(small_data).fs_decisions(5)
    want = fs_decisions(registry, incoming)
    assert [(d.record_id, d.action, d.master_id) for d in got] == [(d.record_id, d.action, d.master_id) for d in want]


@pytest.mark.parametrize("batch,keys", [(5, "phone"), (5, "zip"), (2, "zip")])
def test_rings_limit_never_cuts_flagged_groups(v, batch, keys):
    """Every flagged group is sent, plus the `limit` largest unflagged ones, in the report's order."""
    full = v.rings(batch, keys=keys, min_people=2, limit=500)
    j = v.rings(batch, keys=keys, min_people=2, limit=3)
    assert j["flagged_components"] > 3
    assert sum(c["flagged"] for c in j["components"]) == j["flagged_components"]
    assert sum(not c["flagged"] for c in j["components"]) == min(3, j["components_total"] - j["flagged_components"])
    key = lambda c: (c["rows"][0]["record_id"], c["size"])   # noqa: E731
    order = [key(c) for c in full["components"]]
    sent = [order.index(key(c)) for c in j["components"]]
    assert sent == sorted(sent)
