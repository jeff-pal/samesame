"""`ss export-site` and the experiment runner: the files the website reads, and results/ runs."""

import json
from pathlib import Path

import pytest

from samesame.course.data import CourseData, splink_missing
from samesame.course.export import export_site, key_sets
from samesame.course.parity import export_parity
from samesame.course.views import ThresholdBody, make_views
from samesame.matchers import ALL

EXERCISES = Path(__file__).resolve().parents[1] / "exercises"
QUIET = {"log": lambda _msg: None}


@pytest.fixture(scope="module")
def site(small_data, tmp_path_factory):
    out = tmp_path_factory.mktemp("site")
    return out, export_site(small_data, out, EXERCISES, **QUIET)


@pytest.fixture(scope="module")
def views(small_data):
    data = CourseData(small_data)
    return data, make_views(data)


def _load(root: Path, rel: str):
    return json.loads((root / rel).read_text())


def test_manifest(site, small_data):
    out, manifest = site
    assert _load(out, "manifest.json") == manifest
    has_splink = splink_missing() is None
    assert manifest["schema"] == 1 and manifest["seed"] == 7
    assert manifest["batches"] == [2, 3, 4, 5] and manifest["splink"] is has_splink
    assert manifest["registry_rows"] == len(CourseData(small_data).registry())
    assert manifest["matchers"] == [m for m in ALL if has_splink or m != "splink"]
    assert manifest["key_sets"] == [",".join(k) for k in key_sets()] and len(manifest["key_sets"]) == 7
    assert manifest["thresholds"]["fs"] == [0.995, 0.2]


def test_every_batch_has_its_files(site):
    out, manifest = site
    for top in ("overview.json", "providers.json", "registry.json", "truth.json", "sources.json", "exercises.json"):
        assert (out / top).is_file(), top
    for n in manifest["batches"]:
        for rel in (f"batches/{n}.json", f"idpass/{n}.json", f"blocking/{n}.json", f"blocking/{n}/rows.json",
                    f"pairs/{n}.json", f"fs/{n}/params.json", f"fs/{n}/em.json", f"fs/{n}/model.json",
                    f"engine/fs/{n}.json", f"engine/fuzzy/{n}.json", f"eval/{n}.json", f"judge/{n}.json",
                    f"rag/{n}.json", f"review/{n}.json", f"rings/{n}/phone.json"):
            assert (out / rel).is_file(), rel
        for keys in manifest["key_sets"]:
            assert (out / f"rings/{n}/{keys}.json").is_file()
        if manifest["splink"]:
            assert (out / f"splink/{n}/params.json").is_file() and (out / f"engine/splink/{n}.json").is_file()
        judge = _load(out, f"judge/{n}.json")
        assert judge["system"].startswith("You resolve applicant records")
        rows = _load(out, f"batches/{n}.json")["rows"]
        assert set(judge["rows"]) == {r["record"]["record_id"] for r in rows}
        assert all("system" not in p for r in judge["rows"].values() for p in r["prompt"].values())


def test_exercise_zips(site):
    out, _ = site
    ids = [e["id"] for e in _load(out, "exercises.json")["exercises"]]
    assert ids and all((out / "exercises" / f"{i}.zip").is_file() for i in ids)


def test_fs_model_scores_like_the_fitted_model(site, views):
    out, _ = site
    data, _ = views
    model = data.fitted("fs", 2).matcher.model
    j = _load(out, "fs/2/model.json")
    assert j["prior"] == model.prior
    assert [c["name"] for c in j["comparisons"]] == [c.name for c in model.comparisons]
    for c in j["comparisons"]:
        assert len(c["labels"]) == len(c["m"]) == len(c["u"])


def test_engine_fs_matches_the_views(site, views):
    """The slider data: every batch row is either settled by the ID pass or has its scored candidates,
    in the fitted model's order, and the hardest twin is the one the views pick."""
    out, manifest = site
    data, v = views
    for n in manifest["batches"]:
        e = _load(out, f"engine/fs/{n}.json")
        fit = data.fitted("fs", n)
        assert len(e["rest"]) + len(e["id_decisions"]) == len(data.incoming(n))
        assert e["hardest_twin"] == v.hardest_twin("fs", n)
        for row in e["rest"]:
            assert [c["id"] for c in row["candidates"]] == [c.master.record_id for c in fit.ranked[row["record_id"]]]
    # what the slider starts from: the default thresholds' counts cover the same rows
    counts = v.thresholds(ThresholdBody(matcher="fs", batch=2))["counts"]
    e = _load(out, "engine/fs/2.json")
    assert sum(counts.values()) == len(e["rest"]) + len(e["id_decisions"])


def test_export_is_deterministic(site, small_data, tmp_path):
    """Same data, same bytes (except eval timings), so the site's git diff stays quiet."""
    out, _ = site
    again = tmp_path / "again"
    export_site(small_data, again, EXERCISES, **QUIET)
    for rel in ("manifest.json", "batches/2.json", "engine/fs/2.json", "engine/fuzzy/5.json", "fs/2/model.json",
                "judge/2.json", "pairs/4.json", "rings/5/phone.json", "sources.json", "exercises.json"):
        assert (out / rel).read_bytes() == (again / rel).read_bytes(), rel
    for zip_ in (out / "exercises").glob("*.zip"):
        assert zip_.read_bytes() == (again / "exercises" / zip_.name).read_bytes(), zip_.name


def test_parity_vectors(small_data, tmp_path, views):
    _, v = views
    out = tmp_path / "parity"
    export_parity(small_data, out, **QUIET)
    for name in ("normalize", "compare", "fs_pair", "thresholds", "fuzzy_eval", "embed", "rings", "precedents"):
        assert (out / f"{name}.json").is_file(), name
    grid = _load(out, "thresholds.json")
    first = grid[0]
    assert first["input"]["matcher"] == "fs" and first["input"]["upper"] is None
    assert first["output"] == json.loads(json.dumps(v.thresholds(ThresholdBody(matcher="fs", batch=2))))
    prec = _load(out, "precedents.json")
    assert prec["store"] and prec["queries"]


# --- experiments --------------------------------------------------------------------------------

def test_sweep_writes_results_and_matches_the_views(small_data, tmp_path, views):
    from samesame.experiments import sweep
    from samesame.matchers.base import FS_MARGIN_BITS, FS_UPPER
    _, v = views
    out = sweep(small_data, "fs", 2, [0.9, FS_UPPER], [0.0, FS_MARGIN_BITS], None, tmp_path / "sweep")
    res = json.loads((out / "results.json").read_text())
    assert res["params"]["matcher"] == "fs" and len(res["points"]) == 4
    default = next(p for p in res["points"] if p["upper"] == FS_UPPER and p["margin"] == FS_MARGIN_BITS)
    m = v.thresholds(ThresholdBody(matcher="fs", batch=2))["metrics"]
    assert (default["false_merges"], default["duplicates"], default["review"], default["precision"]) == \
        (m["false_merges"], m["duplicates"], m["review"], m["precision"])
    report = (out / "report.md").read_text()
    assert report.startswith("# Threshold sweep: fs on batch 2") and report.count("\n| ") == 1 + 4
    with pytest.raises(ValueError):
        sweep(small_data, "exact", 2, [0.9], [0.0], None, tmp_path / "nope")


def test_bench_one_seed(tmp_path):
    from samesame.evaluate import run
    from samesame.experiments import bench
    from samesame.generator import load_batch, load_truth
    from samesame.matchers import make_matcher
    out = bench([1], 60, [2], ["exact", "fs"], tmp_path / "bench", cache=tmp_path / "cache", **QUIET)
    res = json.loads((out / "results.json").read_text())
    assert [(r["matcher"], r["batch"]) for r in res["runs"]] == [("exact", 2), ("fs", 2)]
    assert [(s["matcher"], s["batch"]) for s in res["summary"]] == [("exact", 2), ("fs", 2)]
    fs = res["summary"][1]
    assert fs["precision"]["n"] == 1 and fs["precision"]["std"] == 0.0
    data = tmp_path / "cache" / "seed-1-p60"
    registry, incoming = load_batch(data, 2)
    want = run(make_matcher("fs", data), registry, incoming, load_truth(data))[0]
    assert fs["precision"]["mean"] == want.precision and res["runs"][1]["fp"] == want.fp
    report = (out / "report.md").read_text()
    assert "| exact | 2 |" in report and "| fs | 2 |" in report
