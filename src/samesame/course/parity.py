"""Parity vectors: inputs and this package's answers, for the site's TypeScript ports.

The site runs a few pure functions in the browser (a reader drags a slider or types a name).
Each vector here is one call of the real Python view; the site's test suite replays the same
inputs through its port and must get the same JSON back. When a Python rule changes, re-export,
and the site's tests say which port to update.
"""

from __future__ import annotations

import json
import random
import shutil
import tempfile
from pathlib import Path

from ..matchers.fuzzy_rules import WEIGHTS
from ..rings import KEYS
from .data import CourseData
from .export import _write, key_sets
from .views import FuzzyEvalBody, PairBody, ThresholdBody, make_views

EDGE_TEXT = ["", "  ", "José O'Brien", "Zoë Ñúñez-García", "ÅSA  ström", "Mc-Donald  Jr.", "Ŝtefan Łukasz",
             "Jon O'Brien-Smith", "MBA (Full-Time)", "GR-MBA-FT", "UG-ME-BS", "B.S. Comp Sci (PT)",
             "Bachelor of Science in Mech Eng", "MS Data Sci", "MPP", "BA Econ - part time", "MS Fin/FT",
             "J.Doe+tag@Gmail.com", " Maria.Lopez98@gmail.com ", "noatsign", "+1 (617) 555-0142",
             "555-0101", "Xavier", "Thompson", "Knight", "Wright", "Schmidt", "Phillips", "Ghislaine",
             "Aaron", "Gnome", "Wheeler", "Hugh", "Chloe", "Science", "Sean", "Shaw", "Matheu", "Mathew"]


def _sample(items: list, n: int, seed: int = 7) -> list:
    items = list(items)
    return items if len(items) <= n else random.Random(seed).sample(items, n)


def export_parity(data_dir: Path, out: Path, log=print) -> None:
    data = CourseData(data_dir)
    v = make_views(data)
    rows = [x for n in data.batches() for x in data.incoming(n)]
    every = data.registry() + rows

    log("parity: normalize")
    texts = set(EDGE_TEXT)
    for r in _sample(every, 500):
        texts |= {r.first_name, r.last_name, r.program, r.email or "", r.phone or ""}
    # The package's source files, so the site's tests can check every line number a chapter cites.
    pkg = Path(__file__).resolve().parents[1]
    _write(out, "source_files.json", {str(f.relative_to(pkg)): f.read_text(encoding="utf-8")
                                      for f in sorted(pkg.rglob("*.py"))})
    _write(out, "normalize.json", [{"input": t, "output": v.normalize(t, t, t, t, t)} for t in sorted(texts)])

    log("parity: compare")
    pairs = []
    for x in _sample(rows, 250):
        for m in data.block_index.candidates(x)[:6]:
            pairs.append({"a": x.model_dump(mode="json"), "b": m.model_dump(mode="json")})
    edits = [({"first_name": "Liam", "last_name": "Nguyen"}, {"first_name": "Nguyen", "last_name": "Liam"}),
             ({"first_name": "Ana", "last_name": "Garcia", "birth_date": "2004-03-05"},
              {"first_name": "Ana", "last_name": "Garcia Lopez", "birth_date": "2004-05-03"}),
             ({"email": "maria.lopez+x@gmail.com"}, {"email": "Maria.Lopez@GMAIL.com"}),
             ({"first_name": "Ethan", "last_name": "Haddad", "email": "ethan.haddad44@a.com"},
              {"first_name": "Ethan", "last_name": "Haddad", "email": "ethan_haddad07@b.com"}),
             ({"program": "GR-MBA-FT"}, {"program": "MBA (Full-Time)"}), ({}, {})]
    out_pairs = [{**p, "output": v.pair_post(PairBody(a=p["a"], b=p["b"]))["features"]} for p in pairs]
    out_pairs += [{"a": a, "b": b, "edited": True, "output": v.pair_post(PairBody(a=a, b=b))["features"]}
                  for a, b in edits]
    _write(out, "compare.json", out_pairs)

    log("parity: Fellegi-Sunter pairs")
    fs_pairs = [("b2-0472", "r-0519"), ("b4-0343", "r-0148"), ("b5-0240", "r-0052"), ("b2-0010", "r-0519"),
                ("b5-0035", "b5-0088"), ("r-0001", "r-0002")]
    fs_pairs = [(a, b) for a, b in fs_pairs if data.find(a) and data.find(b)]   # picked on seed 42; smaller sets lack some
    for x in _sample(rows, 60, seed=3):
        for m in data.block_index.candidates(x)[:2]:
            fs_pairs.append((x.record_id, m.record_id))
    _write(out, "fs_pair.json", [{"a": a, "b": b, "output": v.fs_pair(a, b)} for a, b in fs_pairs])

    log("parity: thresholds and fuzzy weights")
    grid = []
    for matcher, batches, settings in [
        ("fs", (2, 5), [(None, None, None), (0.9, 0.2, 5.0), (0.995, 0.5, 0.0), (0.5, 0.1, 2.0), (1.0, 0.0, 10.0),
                        (0.99, 0.99, 5.0), (0.8, 0.3, 1.5)]),
        ("splink", (2,), [(None, None, None), (0.9, 0.2, 3.0)]),
        ("fuzzy", (2,), [(None, None, None), (0.9, 0.6, 0.0), (0.7, 0.5, 0.1), (0.85, 0.7, 0.05), (1.0, 0.0, 0.2)]),
    ]:
        for n in batches:
            for up, low, margin in settings:
                body = ThresholdBody(matcher=matcher, batch=n, upper=up, lower=low, margin=margin)
                grid.append({"input": {"matcher": matcher, "batch": n, "upper": up, "lower": low, "margin": margin},
                             "output": v.thresholds(body)})
    _write(out, "thresholds.json", grid)
    weights = [{}, {"name": 0.6}, {"email": 0, "phone": 0, "postal": 0}, {k: 0.125 for k in WEIGHTS},
               {"dob": 0.5, "term": 0.0}, {"program": 0.3, "level": 0.2}]
    _write(out, "fuzzy_eval.json", [
        {"input": {"weights": w, "upper": up, "lower": low},
         "output": v.fuzzy_eval(FuzzyEvalBody(batch=2, weights=w, upper=up, lower=low))}
        for w in weights for up, low in ((None, None), (0.8, 0.6))])

    log("parity: embeddings")
    embed_texts = ["", "Rebecca Harris | BS Biology", "Rebeca Harris | Biology BS", "Preeya Gupta | UG-ME-BS",
                   "Priya Gupta | BS Mechanical Engineering", "José Ñúñez-García || Zoë", "a"]
    embed_texts += [f"{r.first_name} {r.last_name} | {r.program}" for r in _sample(every, 40)]
    _write(out, "embed.json", [{"input": t, "output": v.rag_embed(t)} for t in embed_texts])

    log("parity: rings")
    rings = []
    cases = [(n, ",".join(keys), mp, 12) for n in (2, 5) for keys in key_sets() for mp in (5, 12)]
    cases += [(5, "phone", 2, 12), (5, "phone", 3, 500), (5, "phone", 50, 12), (2, "phone", 2, 3)]
    for n, keys, mp, limit in cases:
        rings.append({"input": {"batch": n, "keys": keys, "min_people": mp, "limit": limit},
                      "output": v.rings(n, keys, mp, limit)})
    _write(out, "rings.json", rings)

    log("parity: api routes")
    # The site answers the old /api/learn paths from the export (src/lib/ir/api.ts). Each case is
    # one path and what the Python view returns for it; the site replays the path through its adapter.
    q = lambda **kw: "&".join(f"{k}={v}" for k, v in kw.items())   # noqa: E731
    api: list[dict] = []

    def case(path: str, output, method: str = "GET", body=None) -> None:
        api.append({"method": method, "path": path, "body": body, "output": output})

    case("/api/learn/overview", v.overview())
    for n in data.batches():
        case(f"/api/learn/idpass?batch={n}", v.idpass(n))
        case(f"/api/learn/blocking?batch={n}", v.blocking_batch(n))
        case(f"/api/learn/pairs/examples?batch={n}", v.pair_examples(n))
        case(f"/api/learn/fs/params?batch={n}", v.fs_params(n))
        case(f"/api/learn/fs/em?batch={n}", v.fs_em(n))
        case(f"/api/learn/eval?batch={n}", v.eval_(n))
        case(f"/api/learn/review/cases?batch={n}", v.review_cases(n))
    case("/api/learn/splink/params?batch=2", v.splink_params(2))
    for m in ("exact", "fuzzy", "splink", "llm%2Brag", "fs,llm", "llm,llm%2Brag"):
        case(f"/api/learn/eval?{q(batch=2, matchers=m)}", v.eval_(2, m.replace("%2B", "+")))
    for kw in ({}, {"damage": "moved"}, {"damage": "nickname", "limit": 2}, {"batch": 5, "damage": "id_changed", "limit": 3}):
        case("/api/learn/examples?" + q(**kw), v.examples(**kw))
    for kw in ({}, {"batch": 3, "offset": 40, "limit": 7}, {"q": "garcia"}, {"batch": 5, "damage": "moved", "q": "a", "offset": 2, "limit": 5},
               {"batch": 2, "limit": 1, "offset": 604}):
        case("/api/learn/rows?" + q(**kw), v.rows(**kw))
    known = lambda *ids: all(data.find(i) is not None for i in ids)   # noqa: E731  (small test data sets lack the course's rows)
    for rid in [x.record_id for x in _sample(rows, 12, seed=3)] + [i for i in ("b2-0472", "b4-0343", "b5-0240") if known(i)]:
        case(f"/api/learn/blocking/{rid}", v.blocking_one(rid))
        case(f"/api/learn/rag/precedents/{rid}?k=4", v.rag_precedents(rid, 4))
        for rag in (False, True):
            case(f"/api/learn/judge/prompt/{rid}?rag={str(rag).lower()}", v.judge_prompt(rid, rag))
            case(f"/api/learn/judge/{rid}", v.judge_run(rid, rag), "POST", {"provider": "simulated", "rag": rag})
    for a, b in [p for p in [("b2-0472", "r-0519"), ("b4-0343", "r-0148"), ("b2-0010", "r-0519"), ("r-0001", "r-0002")] if known(*p)]:
        case(f"/api/learn/pair?a={a}&b={b}", v.pair_get(a, b))
        case(f"/api/learn/fs/pair?a={a}&b={b}", v.fs_pair(a, b))
    if known("b2-0472", "r-0519") and 5 in data.batches():
        case("/api/learn/fs/pair?a=b2-0472&b=r-0519&batch=5", v.fs_pair("b2-0472", "r-0519", 5))
    for sym in ("samesame.features.compare", "samesame.normalize.parse_program",
                "samesame.matchers.llm_judge.LLMJudgeMatcher._guard_overrules"):
        case(f"/api/learn/source?symbol={sym}", v.source(sym))
    for body in ({"matcher": "fs", "batch": 2}, {"matcher": "splink", "batch": 2, "upper": 0.9},
                 {"matcher": "fuzzy", "batch": 5, "upper": 0.8, "lower": 0.5, "margin": 0.1}):
        case("/api/learn/thresholds", v.thresholds(ThresholdBody(**body)), "POST", body)
    body = {"batch": 2, "weights": {**WEIGHTS, "name": 0.5}}
    case("/api/learn/fuzzy/eval", v.fuzzy_eval(FuzzyEvalBody(**body)), "POST", body)
    _write(out, "api.json", json.loads(json.dumps(api, default=str)))

    log("parity: precedent search (oracle-reviewed copy of the data)")
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "data"
        shutil.copytree(data_dir, copy, ignore=shutil.ignore_patterns("precedents.jsonl", "golden"))
        from ..review import gray_zone_cases, oracle_reviewer, run_review
        from ..rag.precedents import PrecedentStore
        reviewed = CourseData(copy)
        store = PrecedentStore(copy / "precedents.jsonl")
        cases = gray_zone_cases(reviewed.rag_baseline(2), reviewed.incoming(2), reviewed.registry())
        run_review(cases, oracle_reviewer(reviewed.registry(), reviewed.truth()), store,
                   copy / "golden" / "labels.jsonl", "oracle", 2)
        rv = make_views(CourseData(copy))
        items = [json.loads(x) for x in (copy / "precedents.jsonl").read_text().splitlines() if x.strip()]
        ids = [c.incoming.record_id for c in cases] + [x.record_id for x in _sample(rows, 30, seed=5)]
        _write(out, "precedents.json", {"store": items, "queries": [
            {"record_id": rid, "k": k, "output": rv.rag_precedents(rid, k)} for rid in ids for k in (4, 20)]})
