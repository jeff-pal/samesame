"""Experiments: questions about identity resolution answered with numbers, written to results/.

One data set is one draw. A matcher that wins on seed 42 may lose on seed 7, so `bench`
regenerates the data under several seeds and reports the mean and the spread (sample standard
deviation) of each metric. `sweep` asks a different question on one data set: how do precision,
recall and the review load move as the link bar and the margin move? It fits the matcher once
and re-decides from the stored scores, the same way the course's sliders do.

Each run writes two files:
    results/<name>/results.json   every number, plus the parameters that produced them
    results/<name>/report.md      the table a person reads
"""

from __future__ import annotations

import json
import platform
import statistics
from collections.abc import Callable
from pathlib import Path

from . import __version__
from .evaluate import score
from .evaluate import run
from .generator import generate, load_batch, load_truth
from .matchers import make_matcher

METRICS = ("precision", "recall", "false_merge_rate", "duplicate_rate", "review_rate", "seconds")


def _spread(values: list[float]) -> dict:
    return {"mean": statistics.fmean(values), "std": statistics.stdev(values) if len(values) > 1 else 0.0,
            "min": min(values), "max": max(values), "n": len(values)}


def _meta(**params) -> dict:
    return {"samesame_version": __version__, "python": platform.python_version(), "params": params}


def bench(seeds: list[int], people: int, batches: list[int], matchers: list[str], out: Path,
          cache: Path = Path(".cache/bench"), log: Callable[[str], None] = print) -> Path:
    """Every matcher on every (seed, batch). Data sets live in .cache/bench/seed-N; data/ is never touched."""
    runs: list[dict] = []
    for seed in seeds:
        data = cache / f"seed-{seed}-p{people}"
        if not (data / "truth.json").exists():
            log(f"seed {seed}: generating {people} people")
            generate(data, seed=seed, n_people=people, batches=max(batches))
        truth = load_truth(data)
        for n in batches:
            registry, incoming = load_batch(data, n)
            for name in matchers:
                log(f"seed {seed} batch {n}: {name}")
                m, _, _ = run(make_matcher(name, data), registry, incoming, truth)
                runs.append({"seed": seed, "batch": n, "matcher": name,
                             **{k: getattr(m, k) for k in (*METRICS, "rows", "tp", "fp", "fn", "review")}})
    summary = []
    for name in matchers:
        for n in batches:
            mine = [r for r in runs if r["matcher"] == name and r["batch"] == n]
            summary.append({"matcher": name, "batch": n, **{k: _spread([r[k] for r in mine]) for k in METRICS}})
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(
        {**_meta(seeds=seeds, people=people, batches=batches, matchers=matchers), "summary": summary, "runs": runs},
        indent=1))
    (out / "report.md").write_text(_bench_report(summary, seeds, people))
    return out


def _bench_report(summary: list[dict], seeds: list[int], people: int) -> str:
    def cell(s: dict, pct: bool = True) -> str:
        f = (lambda x: f"{100 * x:.1f}%") if pct else (lambda x: f"{x:.2f}s")
        return f"{f(s['mean'])} ± {f(s['std'])}"
    lines = [f"# Benchmark: {len(seeds)} seeds × {people} people", "",
             f"Seeds {', '.join(map(str, seeds))}. Mean ± sample standard deviation across seeds.", "",
             "| Matcher | Batch | Precision | Recall | False merges | Duplicates | Review | Time |",
             "|---|---|---|---|---|---|---|---|"]
    for s in summary:
        lines.append(f"| {s['matcher']} | {s['batch']} | {cell(s['precision'])} | {cell(s['recall'])} | "
                     f"{cell(s['false_merge_rate'])} | {cell(s['duplicate_rate'])} | {cell(s['review_rate'])} | "
                     f"{cell(s['seconds'], False)} |")
    return "\n".join(lines) + "\n"


def sweep(data_dir: Path, matcher: str, batch: int, uppers: list[float], margins: list[float],
          lower: float | None, out: Path) -> Path:
    """Precision / recall / review for every (link bar, margin), from one fitted model."""
    from .course.data import CourseData
    from .matchers.base import FS_LOWER, decide_with_thresholds, redecide
    from .matchers.fuzzy_rules import WEIGHTS, FuzzyRulesMatcher, rank_features

    if matcher not in ("fs", "splink", "fuzzy"):
        raise ValueError(f"sweep runs on fs, splink or fuzzy, not {matcher!r}")
    data = CourseData(data_dir)
    fit = data.fitted(matcher, batch)
    low = lower if lower is not None else (FuzzyRulesMatcher().lower if matcher == "fuzzy" else FS_LOWER)
    points = []
    for up in uppers:
        for margin in margins:
            if up < low:
                continue
            if matcher == "fuzzy":
                rest = [decide_with_thresholds(x, rank_features(x, fit.pairs[x.record_id], WEIGHTS, up, low),
                                               up, low, margin, stage="rules") for x in fit.rest]
            else:
                rest = [redecide(x, fit.ranked[x.record_id], up, low, margin, stage=matcher, gap_key="match_weight")
                        for x in fit.rest]
            m, _ = score(matcher, fit.id_decisions + rest, data.registry(), data.truth())
            points.append({"upper": up, "lower": low, "margin": margin, "precision": m.precision,
                           "recall": m.recall, "false_merges": m.fp, "duplicates": m.fn, "review": m.review,
                           "rows": m.rows})
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(
        {**_meta(data=str(data_dir), matcher=matcher, batch=batch, uppers=uppers, margins=margins, lower=low),
         "points": points}, indent=1))
    unit = "score" if matcher == "fuzzy" else "bits"
    lines = [f"# Threshold sweep: {matcher} on batch {batch}", "",
             f"New bar fixed at {low}. Margin in {unit}. Precision is of automatic links; recall counts only links.", "",
             "| Link bar | Margin | Precision | Recall | False merges | Duplicates | Review |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {p['upper']} | {p['margin']:g} | {p['precision']:.3f} | {p['recall']:.3f} | {p['false_merges']} | "
              f"{p['duplicates']} | {p['review']} |" for p in points]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    return out
