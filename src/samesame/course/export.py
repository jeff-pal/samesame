"""`ss export-site`: the course data set as static JSON, for jeffpalheta.com/research/identity-resolution.

The course is an experiment like any other: one seeded `ss generate` set (seed 42, 600 people,
batches 2-5), every matcher run on it, every number the chapters show computed here, once.
The site never calls Python. It reads these files, and runs the few small pure functions a
reader can drive with a slider or a text box (normalize, compare, the fuzzy score, the
thresholds, the hashing embedder, ring flags) as TypeScript ports. `--parity` writes test
vectors so the site's test suite proves those ports give the same answers as this package.

Layout (all JSON unless noted, paths relative to --out):

    manifest.json                    what was exported, from which data and version
    overview.json, providers.json, exercises.json, exercises/<id>.zip, sources.json, truth.json
    registry.json                    registry records
    batches/<n>.json                 every row of batch n with its answer key (rows, examples)
    idpass/<n>.json  blocking/<n>.json  blocking/<n>/rows.json  pairs/<n>.json
    fs/<n>/{params,em,model}.json    splink/<n>/params.json
    eval/<n>.json                    every matcher's `ss eval` row on batch n
    engine/{fs,splink,fuzzy}/<n>.json   candidates scored once, for the threshold and weight sliders
    judge/<n>.json                   prompt and simulated answer for every row, without and with RAG
    rag/<n>.json                     the precedent-search query text of every row
    review/<n>.json                  the gray zone a reviewer sees
    rings/<n>/<keys>.json            contact-key groups for each key set; the slider flags them
"""

from __future__ import annotations

import io
import json
import zipfile
from itertools import combinations
from pathlib import Path

from .. import __version__
from ..matchers import ALL
from ..matchers.base import FS_LOWER, FS_UPPER, anchored, generation_gap, guard_note
from ..models import Candidate, Record
from ..rings import KEYS, find_rings, show_key
from .data import CourseData, splink_missing
from .views import make_views

PROVIDERS = [
    {"name": "simulated", "available": True, "model": "rule-based stand-in (not a language model)"},
    {"name": "anthropic", "available": False, "reason": "runs from the SameSame repo: ss eval --llm anthropic"},
    {"name": "openai", "available": False, "reason": "runs from the SameSame repo: ss eval --llm openai"},
    {"name": "ollama", "available": False, "reason": "runs from the SameSame repo: ss eval --llm ollama"},
]


def _write(root: Path, rel: str, obj) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False))


def _rec(r: Record) -> dict:
    return r.model_dump(mode="json")


def key_sets() -> list[tuple[str, ...]]:
    """Every non-empty set of contact keys, in KEYS order: phone, zip, email, phone,zip, ..."""
    return [c for n in range(1, len(KEYS) + 1) for c in combinations(KEYS, n)]


def _candidate_facts(x: Record, c: Candidate, with_features: bool) -> dict:
    """What a slider needs about one scored candidate. Guards depend on the thresholds, so they run in
    the browser; what they look at (generation gap, anchors) doesn't, so it is computed here."""
    why = generation_gap(x, c.master)
    out = {"id": c.master.record_id, "score": c.score,
           "match_weight": c.features.get("match_weight"),
           "gen": why, "anchored": anchored(x, c.master)}
    if why:   # the guard's note, exactly as base.guard_note writes it
        probe = c.model_copy(update={"features": {**c.features, "generation_gap": why}})
        out["gen_note"] = guard_note(x, probe)
    if with_features:
        out["f"] = {k: c.features[k] for k in ("name_sim", "first_phonetic", "last_phonetic", "dob", "email",
                                               "phone", "postal", "program", "level_eq", "term_eq")}
    return out


def engine(views, data: CourseData, name: str, batch: int) -> dict:
    """Candidates scored once (before any guard), plus the rows the ID pass settled."""
    fit = data.fitted(name, batch)
    rest = []
    for x in fit.rest:
        if name == "fuzzy":
            cands = [Candidate(master=m, score=0.0, features=dict(f)) for m, f in fit.pairs[x.record_id]]
        else:
            cands = fit.ranked[x.record_id]
        rest.append({"record_id": x.record_id,
                     "candidates": [_candidate_facts(x, c, name == "fuzzy") for c in cands]})
    rid = views.hardest_twin(name, batch)
    twin = data.lookalike(views.record(rid)) if rid else None
    return {"matcher": name, "batch": batch,
            "id_decisions": [d.model_dump(mode="json") for d in fit.id_decisions], "rest": rest,
            "hardest_twin": rid, "twin_id": twin.record_id if twin else None}


def fs_model(data: CourseData, batch: int) -> dict:
    """The fitted Fellegi-Sunter model, enough to score any pair in the browser."""
    model = data.fitted("fs", batch).matcher.model
    return {"prior": model.prior,
            "comparisons": [{"name": c.name, "labels": list(c.labels), "m": [float(v) for v in model.m[j]],
                             "u": [float(v) for v in model.u[j]]} for j, c in enumerate(model.comparisons)]}


def rings_groups(data: CourseData, batch: int, keys: tuple[str, ...]) -> dict:
    """Every contact-key group of size >= 2. Groups don't depend on the flag bar; flags do, so the
    browser applies min_people (people >= bar and a batch row) and the limit, as views.rings does."""
    rows_ = data.incoming(batch)
    report = find_rings(data.registry(), rows_, keys, 2, data.fs_decisions(batch))
    decided = {d.record_id: d for d in data.fs_decisions(batch)}
    truth = data.truth()
    by_id = {x.record_id: x for x in [*data.registry(), *rows_]}
    from ..rings import contact_keys

    def row(rid: str) -> dict:
        x, d = by_id[rid], decided.get(rid)
        return {"record_id": rid, "name": x.full_name(), "phone": x.phone, "zip": x.postal_code,
                "email": x.email, "birth_date": x.birth_date.strftime("%m/%d/%Y") if x.birth_date else None,
                "in": "batch" if d else "registry",
                "keys": [{"kind": k, "value": v, "shown": show_key((k, v))} for k, v in contact_keys(x, keys)],
                "decision": {"action": d.action.value, "master_id": d.master_id} if d else None,
                "answer_key": {"ring_id": truth[rid].ring_id}}

    comps = []
    for c in report.components:
        batch_first = sorted(c.rows, key=lambda m: (m not in decided, m))
        comps.append({"people": c.people, "size": len(c.rows), "batch_rows": len(c.batch_rows),
                      "batch_ids": c.batch_rows, "reason": c.reason, "rows": [row(m) for m in batch_first],
                      "keys_shared": [{"kind": k, "value": v, "shown": show_key((k, v))} for k, v in c.keys_shared]})
    return {"batch": batch, "keys": list(keys), "matcher": "fs", "rows_in_batch": len(rows_),
            "ring_rows": sorted(x.record_id for x in rows_ if truth[x.record_id].ring_id), "components": comps}


def exercises_index(root: Path) -> tuple[dict, dict[str, bytes]]:
    from .exercises import Exercises
    ex = Exercises(root)
    items = ex.list()
    return {**ex.config(), "exercises": items}, {e["id"]: ex.zip(e["id"]) for e in items}


def all_symbols() -> dict:
    """get_source for every function, class and method in the package, keyed by dotted name."""
    import importlib
    import inspect
    import pkgutil

    import samesame
    from .source import get_source
    names: list[str] = []
    for mod in pkgutil.walk_packages(samesame.__path__, "samesame."):
        if mod.name.endswith("__main__"):
            continue
        m = importlib.import_module(mod.name)
        for name, obj in vars(m).items():
            # names a module imports from elsewhere in the package count too: chapters cite
            # samesame.normalize.parse_program, the path a reader would import it from
            obj = inspect.unwrap(obj) if callable(obj) else obj   # lru_cache and friends
            if not (inspect.isfunction(obj) or inspect.isclass(obj)) or not obj.__module__.startswith("samesame"):
                continue
            names.append(f"{mod.name}.{name}")
            if inspect.isclass(obj):
                names += [f"{mod.name}.{name}.{k}" for k, v in vars(obj).items()
                          if inspect.isfunction(inspect.unwrap(v.__func__ if isinstance(v, (staticmethod, classmethod)) else v))]
    out = {}
    for sym in names:
        try:
            out[sym] = get_source(sym)
        except (LookupError, ValueError, TypeError, OSError):
            continue
    return dict(sorted(out.items()))


def export_site(data_dir: Path, out: Path, exercises_dir: Path | None = None, log=print) -> dict:
    data = CourseData(data_dir)
    v = make_views(data)
    batches = data.batches()
    has_splink = splink_missing() is None
    _write(out, "overview.json", v.overview())
    _write(out, "providers.json", PROVIDERS)
    _write(out, "registry.json", [_rec(m) for m in data.registry()])
    truth = data.truth()
    _write(out, "truth.json", {rid: {"person_id": t.person_id, "damage": t.damage, "ring_id": t.ring_id}
                               for rid, t in truth.items()})
    for n in batches:
        log(f"batch {n}: rows, ID pass, blocking, pairs")
        rows_ = data.incoming(n)
        _write(out, f"batches/{n}.json", {"batch": n, "rows": [data.row(x) for x in rows_]})
        _write(out, f"idpass/{n}.json", v.idpass(n))
        _write(out, f"blocking/{n}.json", v.blocking_batch(n))
        _write(out, f"blocking/{n}/rows.json", {x.record_id: v.blocking_one(x.record_id) for x in rows_})
        _write(out, f"pairs/{n}.json", v.pair_examples(n))
        log(f"batch {n}: Fellegi-Sunter{', Splink' if has_splink else ''}, fuzzy")
        _write(out, f"fs/{n}/params.json", v.fs_params(n))
        _write(out, f"fs/{n}/em.json", v.fs_em(n))
        _write(out, f"fs/{n}/model.json", fs_model(data, n))
        _write(out, f"engine/fs/{n}.json", engine(v, data, "fs", n))
        _write(out, f"engine/fuzzy/{n}.json", engine(v, data, "fuzzy", n))
        if has_splink:
            _write(out, f"splink/{n}/params.json", v.splink_params(n))
            _write(out, f"engine/splink/{n}.json", engine(v, data, "splink", n))
        log(f"batch {n}: eval (all matchers)")
        _write(out, f"eval/{n}.json", v.eval_(n, ",".join(m for m in ALL if has_splink or m != "splink")))
        log(f"batch {n}: judge prompts and simulated answers, RAG queries, review cases")
        from ..llm.prompt import SYSTEM
        judge = {}
        for x in rows_:   # the system prompt is the same for every row: stored once, put back by the site
            prompts = {k: {kk: vv for kk, vv in v.judge_prompt(x.record_id, rag).items() if kk != "system"}
                       for k, rag in (("plain", False), ("rag", True))}
            judge[x.record_id] = {"prompt": prompts, "run": {"plain": v.judge_run(x.record_id, False),
                                                             "rag": v.judge_run(x.record_id, True)}}
        _write(out, f"judge/{n}.json", {"system": SYSTEM, "rows": judge})
        _write(out, f"rag/{n}.json", {x.record_id: v.rag_precedents(x.record_id, 1)["query_text"] for x in rows_})
        _write(out, f"review/{n}.json", v.review_cases(n))
        for keys in key_sets():
            _write(out, f"rings/{n}/{','.join(keys)}.json", rings_groups(data, n, keys))
    log("sources and exercises")
    _write(out, "sources.json", all_symbols())
    if exercises_dir and exercises_dir.exists():
        index, zips = exercises_index(exercises_dir)
        _write(out, "exercises.json", index)
        for ex_id, body in zips.items():
            (out / "exercises").mkdir(parents=True, exist_ok=True)
            (out / "exercises" / f"{ex_id}.zip").write_bytes(_stable_zip(body))
    summary = json.loads((data_dir / "summary.json").read_text()) if (data_dir / "summary.json").exists() else {}
    manifest = {"schema": 1, "samesame_version": __version__, "seed": summary.get("seed"),
                "registry_rows": len(data.registry()), "batches": batches, "splink": has_splink,
                "matchers": [m for m in ALL if has_splink or m != "splink"], "key_sets": [",".join(k) for k in key_sets()],
                "thresholds": {"fs": [FS_UPPER, FS_LOWER]}}
    _write(out, "manifest.json", manifest)
    return manifest


def _stable_zip(body: bytes) -> bytes:
    """The same zip bytes on every export (fixed timestamps), so the site's git diff stays quiet."""
    src = zipfile.ZipFile(io.BytesIO(body))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for info in src.infolist():
            fixed = zipfile.ZipInfo(info.filename, date_time=(2026, 1, 1, 0, 0, 0))
            fixed.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(fixed, src.read(info.filename))
    return buf.getvalue()
