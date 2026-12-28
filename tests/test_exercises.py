"""Exercise notebooks are standalone: they run without this repo's code, and their checks agree with it."""

import ast
import json
import re
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "exercises"
SOLUTIONS = sorted((EX / "solutions").glob("*.ipynb"))
STARTERS = sorted(EX.glob("*.ipynb"))


def run(path: Path) -> str:
    nb = nbformat.read(path, as_version=4)
    NotebookClient(nb, timeout=120, kernel_name="python3", resources={"metadata": {"path": str(EX)}}).execute()
    out = []
    for c in nb.cells:
        for o in c.get("outputs", []):
            out.append(o.get("text", "") if o.get("output_type") == "stream" else json.dumps(o.get("data", {})))
    return "\n".join(out)


def test_notebooks_exist():
    assert {p.name for p in STARTERS} == {p.name for p in SOLUTIONS} and len(STARTERS) >= 2


def test_data_files_are_the_admissions_set():
    assert {p.name for p in (EX / "data").glob("*.csv")} == {"registry.csv", "batch2.csv", "answer_key.csv",
                                                              "precedents.csv", "batch5.csv",
                                                              "answer_key_batch5.csv", "batch5_fs_decisions.csv"}
    key_header = (EX / "data" / "answer_key.csv").read_text().splitlines()[0]
    assert key_header == "record_id,true_registry_id,damage"
    reg_header = (EX / "data" / "registry.csv").read_text().splitlines()[0].split(",")
    assert {"crm_id", "common_app_id", "test_scores_id", "legacy_sis_id", "entry_term"} <= set(reg_header)
    assert "known_ids" not in reg_header


@pytest.mark.parametrize("path", SOLUTIONS, ids=lambda p: p.stem)
def test_solution_all_checks_pass(path):
    out = run(path)
    assert "✅" in out and "❌" not in out and "⏳" not in out, out


@pytest.mark.parametrize("path", STARTERS, ids=lambda p: p.stem)
def test_starter_runs_without_errors(path):
    out = run(path)   # raises CellExecutionError on any exception
    assert "⏳" in out


@pytest.mark.parametrize("path", STARTERS + SOLUTIONS, ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_standalone(path):
    nb = nbformat.read(path, as_version=4)
    src = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    # the one allowed mention: the GitHub address the data is downloaded from
    configs = re.findall(r"^CONFIG = (.*)$", src, flags=re.M)
    assert [ast.literal_eval(c) for c in configs] == [nb.metadata["ss"]["config"]]
    src = src.replace(f"CONFIG = {configs[0]}", "")
    assert "samesame" not in src and "import ss" not in src


def test_exact_numbers_match_the_repo(batch2_full):
    """Notebook 00's expected values must equal what the repo's own exact matcher scores."""
    nb = nbformat.read(EX / "00-meet-the-data.ipynb", as_version=4)
    expected = nb.metadata["ss"]["expected"]
    m = batch2_full
    assert expected["scores"]["false_merges"] == m.fp
    assert expected["scores"]["duplicates"] == m.fn
    assert abs(expected["scores"]["recall"] - m.recall) < 1e-9


@pytest.fixture(scope="module")
def seed42(tmp_path_factory):
    """Same data the build exports: the generator's defaults, seed 42."""
    from samesame.generator import generate, load_batch, load_truth

    data = tmp_path_factory.mktemp("seed42")
    generate(data, seed=42)
    master, incoming = load_batch(data, 2)
    return data, master, incoming, load_truth(data)


def _repo_run(seed42, name):
    from samesame.evaluate import run as eval_run
    from samesame.matchers import make_matcher

    data, master, incoming, truth = seed42
    matcher = make_matcher(name, data)
    metrics, decisions, _ = eval_run(matcher, master, incoming, truth)
    return matcher, metrics, decisions


@pytest.fixture(scope="module")
def batch2_full(seed42):
    return _repo_run(seed42, "exact")[1]


# --- Phase 3 notebooks: 08 fuzzy score, 09 Fellegi-Sunter, 11 thresholds -----------------------
PHASE3 = ["08-fuzzy-score", "09-fellegi-sunter", "11-thresholds"]


def _expected(stem: str) -> dict:
    return nbformat.read(EX / f"{stem}.ipynb", as_version=4).metadata["ss"]["expected"]


@pytest.mark.parametrize("stem", PHASE3)
def test_phase3_notebooks_are_built(stem):
    assert (EX / f"{stem}.ipynb").exists() and (EX / "solutions" / f"{stem}.ipynb").exists()


@pytest.fixture(scope="module")
def repo_fs(seed42):
    return _repo_run(seed42, "fs")


def test_id_pass_agrees_with_the_repo(repo_fs):
    """The shared pipeline cell links by (source_system, source_id) exactly as the repo's id pass does."""
    _, _, decisions = repo_fs
    assert _expected("08-fuzzy-score")["n_id_linked"] == sum(d.stage == "id" for d in decisions)


def test_fuzzy_notebook_is_precision_first_like_the_repo(seed42):
    """Simpler score, other numbers; but like the repo's fuzzy matcher, no false merge at the default bars."""
    app = _repo_run(seed42, "fuzzy")[1]
    assert _expected("08-fuzzy-score")["scores"]["false_merges"] == app.fp == 0


def test_fs_notebook_u_is_exercise_01s():
    """Same random pairs, same counting: u for birth date must equal exercise 01's."""
    assert _expected("09-fellegi-sunter")["u_dob"] == _expected("01-model-code-plus-parameters")["u_dob"]


def test_fs_notebook_m_is_close_to_the_repo(repo_fs):
    """EM without labels, simplified (5 comparisons, 2 passes): m and the weight for an exact birth date
    land near the repo's model. Not equal: other random pairs, other blocking, fewer comparisons."""
    model = repo_fs[0].model
    row = next(r for r in model.parameters() if r["comparison"] == "birth_date" and r["level"] == "exact")
    exp = _expected("09-fellegi-sunter")
    assert abs(exp["m_dob"]["exact"] - row["m"]) < 0.02
    assert abs(exp["w_dob"]["exact"] - row["weight_bits"]) < 1.0


def test_thresholds_notebook_uses_the_09_model(repo_fs):
    """11 pastes in a compact copy of 09's model: same parameters. And no false merge at 0.995 / 5 bits."""
    assert _expected("11-thresholds")["fs_check"] == _expected("09-fellegi-sunter")["fs_check"]
    assert _expected("11-thresholds")["scores"]["false_merges"] == repo_fs[1].fp == 0


# --- Phase 4 notebooks: 12 judge validation, 13 RAG search ----------------------------------------
PHASE4 = ["12-judge-validation", "13-rag-search"]
PREC_COLUMNS = ["precedent_id", "verdict", "reviewer", "note", "incoming_id", "incoming_first_name",
                "incoming_last_name", "incoming_program", "candidate_id", "candidate_first_name",
                "candidate_last_name", "candidate_program"]


@pytest.mark.parametrize("stem", PHASE4)
def test_phase4_notebooks_are_built(stem):
    assert (EX / f"{stem}.ipynb").exists() and (EX / "solutions" / f"{stem}.ipynb").exists()


@pytest.fixture(scope="module")
def reviewed(seed42, tmp_path_factory):
    """A copy of the seed-42 data after `ss review --batch 2 --oracle`: its precedents.jsonl is the default store."""
    import shutil

    from samesame.cli import review

    src = seed42[0]
    data = tmp_path_factory.mktemp("reviewed")
    for f in src.iterdir():
        if f.is_file():
            shutil.copy(f, data)
    review(batch=2, data=data, oracle=True)
    return data


@pytest.fixture(scope="module")
def course(reviewed):
    """The course views on the reviewed copy: what the site's static JSON is exported from."""
    from samesame.course.data import CourseData
    from samesame.course.views import make_views

    data = CourseData(reviewed)
    return data, make_views(data)


def test_precedents_csv_is_what_fm_review_oracle_writes(reviewed):
    """exercises/data/precedents.csv = data/precedents.jsonl after `ss review --batch 2 --oracle`, flattened."""
    import pandas as pd

    from samesame.rag.precedents import PrecedentStore

    csv = pd.read_csv(EX / "data" / "precedents.csv", dtype=str, keep_default_na=False)
    assert list(csv.columns) == PREC_COLUMNS
    items = PrecedentStore(reviewed / "precedents.jsonl").items
    assert len(csv) == len(items) > 10
    for row, p in zip(csv.to_dict("records"), items):
        assert (row["precedent_id"], row["verdict"], row["incoming_id"], row["candidate_id"]) == (
            p.precedent_id, p.verdict, p.incoming.record_id, p.candidate.record_id)
        text = (f"{row['incoming_first_name']} {row['incoming_last_name']} | {row['incoming_program']} || "
                f"{row['candidate_first_name']} {row['candidate_last_name']} | {row['candidate_program']}")
        assert text == p.text()


def test_prompt_notebook_is_the_apps_prompt(course):
    """12 rebuilds the judge prompt for Rebecca Harris (b2-0111) line for line, as render() writes it."""
    app = course[1].judge_prompt("b2-0111")
    assert app["sent_to_judge"]
    assert _expected("12-judge-validation")["prompt_lines"] == app["prompt"].splitlines()


def test_validation_notebook_agrees_with_pydantic(course):
    """Each canned reply: the notebook's plain-Python check says valid exactly when the repo's parse_answer does."""
    from samesame.llm.judge import parse_answer
    from samesame.llm.schema import JudgeRequest

    req = JudgeRequest.model_validate(course[1].judge_prompt("b2-0111")["request"])
    exp = _expected("12-judge-validation")
    assert len(exp["CANNED"]) == len(exp["verdicts"]) >= 6
    assert sum(v["valid"] for v in exp["verdicts"]) == 1
    for text, verdict in zip(exp["CANNED"], exp["verdicts"]):
        try:
            answer, ok = parse_answer(text, req), True
        except Exception:
            answer, ok = None, False
        assert ok == verdict["valid"], text
        if ok:
            assert (answer.decision, answer.candidate_id) == (verdict["decision"], verdict["candidate_id"])


def test_rag_notebook_matches_the_apps_search(course):
    """13's top hits for Preeya Gupta (b2-0003) equal views.rag_precedents on the same store: ids, similarity,
    shared n-grams. Same cleaning, same n-grams, same hash, same 512 buckets."""
    exp = _expected("13-rag-search")
    app = course[1].rag_precedents("b2-0003", k=4)
    assert exp["query"] == app["query_text"]
    assert [(h["precedent_id"], h["similarity"]) for h in exp["top"]] == [
        (h["precedent"]["precedent_id"], h["similarity"]) for h in app["hits"]]
    assert exp["shared"] == app["hits"][0]["shared_ngrams"]


def test_rag_notebook_embedding_matches_the_app(course):
    exp = _expected("13-rag-search")
    app = course[1].rag_embed(exp["demo_text"])
    assert exp["n_grams"] == sum(g["count"] for g in app["ngrams"])
    assert exp["vector_head"] == [[v["bucket"], v["value"]] for v in app["vector"][:5]]


def _build_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("build_exercises", ROOT / "scripts" / "build_exercises.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_unmatched_solution_marker_fails_the_build():
    b = _build_module()
    with pytest.raises(ValueError, match="SOLUTION"):
        b.starter_code("x = 1\n# BEGIN SOLUTION\ny = 2\n")


def test_buttons_follow_the_config_baked_into_notebooks(tmp_path):
    """config.json changed after the notebooks were built → the index must report what the notebooks contain."""
    import shutil

    from samesame.course.exercises import Exercises

    shutil.copy(EX / "00-meet-the-data.ipynb", tmp_path)
    (tmp_path / "config.json").write_text('{"repo": "someone/else", "branch": "main"}')
    baked = nbformat.read(tmp_path / "00-meet-the-data.ipynb", as_version=4).metadata["ss"]["config"]
    assert baked["repo"] != "someone/else"
    assert Exercises(tmp_path).config() == baked


def test_cell_ids_are_stable():
    nb = nbformat.read(EX / "00-meet-the-data.ipynb", as_version=4)
    assert nb.cells[0].id == "00-meet-the-data-0"


# --- Phase 5 notebook: G ghost ring -----------------------------------------------------------------
GHOST = "G-ghost-ring"


def test_ghost_notebook_is_built_and_listed():
    """A letter prefix like the chapter (G), and the app lists it and zips it like the numbered ones."""
    from samesame.course.exercises import Exercises

    assert (EX / f"{GHOST}.ipynb").exists() and (EX / "solutions" / f"{GHOST}.ipynb").exists()
    ex = Exercises(EX)
    assert GHOST in [e["id"] for e in ex.list()]
    assert len(ex.zip(GHOST)) > 0


def test_batch5_csvs_follow_the_batch2_shape(seed42):
    """batch5.csv has batch2.csv's columns; its answer key adds ring_id from truth.json."""
    import pandas as pd

    data, master, _, truth = seed42
    from samesame.generator import load_batch

    _, b5 = load_batch(data, 5)
    assert (EX / "data" / "batch5.csv").read_text().splitlines()[0] == \
        (EX / "data" / "batch2.csv").read_text().splitlines()[0]
    key = pd.read_csv(EX / "data" / "answer_key_batch5.csv", dtype=str, keep_default_na=False)
    assert list(key.columns) == ["record_id", "true_registry_id", "damage", "ring_id"]
    assert list(key.record_id) == [r.record_id for r in b5]
    assert dict(zip(key.record_id, key.ring_id)) == {r.record_id: truth[r.record_id].ring_id or "" for r in b5}


def test_batch5_decisions_are_fs(course):
    """batch5_fs_decisions.csv is fs's answer on batch 5, as the course (and so views.rings) uses it."""
    import pandas as pd

    csv = pd.read_csv(EX / "data" / "batch5_fs_decisions.csv", dtype=str, keep_default_na=False)
    assert list(csv.columns) == ["record_id", "action", "master_id"]
    app = course[0].fs_decisions(5)
    assert [tuple(r) for r in csv.itertuples(index=False)] == [
        (d.record_id, d.action.value, d.master_id or "") for d in app]


def test_ghost_notebook_flags_what_the_app_flags(course):
    """G's flagged rows on phone, min_people 5, equal views.rings for batch 5."""
    exp = _expected(GHOST)
    app = course[1].rings(5, "phone", 5)
    assert exp["flagged"] == sorted(app["flagged_rows"]) and len(exp["flagged"]) == 12
    m = app["answer_key"]["metrics"]
    assert exp["metrics"] == {"precision": m["precision"], "recall": m["recall"]}


def test_ghost_notebook_sweep_agrees_with_rings(course):
    """Every (keys, min_people) cell of the notebook's sweep: same flag count and hits as the app."""
    exp = _expected(GHOST)
    for keys, row in exp["sweep"].items():
        for mp, (n, hits) in row.items():
            app = course[1].rings(5, keys, int(mp))
            assert (n, hits) == (len(app["flagged_rows"]), app["answer_key"]["metrics"]["true_positives"]), (keys, mp)
