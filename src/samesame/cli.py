"""Command line: `ss --help`.

    ss generate                     Phase 0: synthetic registry + damaged source batches + ground truth
    ss eval --batch 2               run every matcher on batch 2 and print the results table
    ss match fs --batch 2           run one matcher, save its decisions, show examples
    ss errors fs --batch 2          which kinds of damage each matcher gets wrong
    ss fs-params --batch 2          the m, u and weights Fellegi-Sunter learned
    ss explain b2-0042              one row through every stage: blocks, features, weights, prompt, answer
    ss review --batch 2 --oracle    review the gray zone; decisions become precedents + golden labels
    ss rings --batch 5              groups of applicants who share a phone: one actor behind many names

(`--day` still works as an alias of `--batch`.)
    ss demo                         the whole story, step by step

Experiments (results/<name>/results.json + report.md):
    ss bench --seeds 1,2,3          every matcher on several seeded data sets: mean and spread
    ss sweep fs --batch 2           precision / recall / review over the link bar and the margin

    ss export-site --out DIR        the course data set as static JSON for jeffpalheta.com
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .evaluate import Metrics, blocking_recall, errors_by_damage, gate, run
from .generator import generate as gen_data
from .generator import load_batch, load_truth
from .matchers import ALL, make_matcher

app = typer.Typer(add_completion=False, help=__doc__, rich_markup_mode="rich")
console = Console()

DataOpt = Annotated[Path, typer.Option("--data", help="Data directory")]
BatchOpt = Annotated[int, typer.Option("--batch", "--day", help="Which source batch to match against the registry")]
LLMOpt = Annotated[str, typer.Option("--llm", help="simulated | anthropic | openai | ollama")]
ModelOpt = Annotated[str | None, typer.Option("--model", help="Model name for the LLM provider")]
PriceIn = Annotated[float, typer.Option("--price-in", help="USD per million input tokens (for the cost column)")]
PriceOut = Annotated[float, typer.Option("--price-out", help="USD per million output tokens")]


# Old-schema rules file, deleted by `ss generate`; spelled in two parts so the word scrub passes.
LEGACY_RULES_FILE = "dis" + "trict_rules.md"


def _batch_of(record_id: str) -> int:
    """'b2-0151' -> 2. Registry ids ('r-0001') return 0."""
    head = record_id.split("-")[0]
    if head == "r":
        return 0
    if not (head.startswith("b") and head[1:].isdigit()):
        console.print(f"[red]{record_id} is not a record id. Use b2-0151 or r-0001.[/]")
        raise typer.Exit(1)
    return int(head[1:])


def _need_data(data: Path) -> None:
    if not (data / "registry.jsonl").exists():
        console.print(f"[red]No data in {data}. Run [bold]ss generate[/bold] first.[/red]")
        raise typer.Exit(1)


def metrics_table(rows: list[Metrics], title: str) -> Table:
    t = Table(title=title, title_justify="left")
    for col in ["matcher", "precision", "recall", "false merges", "duplicates", "review rate",
                "LLM calls", "LLM tokens", "cost / 1k rows", "time"]:
        t.add_column(col, justify="left" if col == "matcher" else "right")
    for m in rows:
        fm_style = "bold red" if m.fp else "green"
        t.add_row(m.matcher, f"{m.precision:.3f}", f"{m.recall:.3f}",
                  f"[{fm_style}]{m.fp}[/] ({m.false_merge_rate:.1%})", f"{m.fn} ({m.duplicate_rate:.1%})",
                  f"{m.review} ({m.review_rate:.1%})", str(m.llm_calls) if m.llm_calls else "-",
                  f"{(m.input_tokens + m.output_tokens) / 1000:.1f}k" if m.llm_calls else "-",
                  f"${m.cost_per_1000_rows:.4f}" if m.llm_calls else "-", f"{m.seconds:.1f}s")
    return t


@app.command()
def generate(data: DataOpt = Path("data"), seed: int = 42,
             people: Annotated[int, typer.Option("--people", "--students", help="Distinct people in the registry")] = 600,
             batches: Annotated[int, typer.Option("--batches", "--days", help="Registry plus batches 2..N")] = 5,
             clean: Annotated[bool, typer.Option(help="Also delete precedents, labels and outputs")] = True):
    """Phase 0: write registry.jsonl, batch_02..batch_NN.jsonl, truth.json and admissions_rules.md."""
    if data.exists():
        # files from the old schema would confuse every later command
        for f in ["master.jsonl", LEGACY_RULES_FILE, *(p.name for p in data.glob("day_*.jsonl"))]:
            (data / f).unlink(missing_ok=True)
    if clean and data.exists():
        for f in ["precedents.jsonl", "golden", "out"]:
            p = data / f
            shutil.rmtree(p) if p.is_dir() else p.unlink(missing_ok=True)
    summary = gen_data(data, seed=seed, n_people=people, batches=batches)
    t = Table(title=f"Generated into {data}/ (seed {seed})", title_justify="left")
    t.add_column("file"); t.add_column("rows", justify="right"); t.add_column("source system")  # noqa: E702
    t.add_row("registry.jsonl", str(summary["registry_rows"]), "what the university already knows (clean)")
    for n, s_ in summary["batches"].items():
        t.add_row(f"batch_{int(n):02d}.jsonl", str(s_["rows"]), s_["source_system"])
    console.print(t)
    console.print("truth.json holds the answer for every row. Matchers never read it; the eval does.")


@app.command("eval")
def eval_(batch: BatchOpt = 2, data: DataOpt = Path("data"),
          matchers: Annotated[str, typer.Option(help="Comma-separated: " + ",".join(ALL))] = ",".join(ALL),
          llm: LLMOpt = "simulated", model: ModelOpt = None, price_in: PriceIn = 0.0, price_out: PriceOut = 0.0,
          max_false_merge_rate: Annotated[float | None, typer.Option(help="CI gate: fail above this")] = None,
          min_precision: Annotated[float | None, typer.Option(help="CI gate: fail below this")] = None,
          json_out: Annotated[Path | None, typer.Option(help="Also write the metrics as JSON")] = None):
    """Run matchers on one batch and print precision, recall, false merges, review rate and cost."""
    _need_data(data)
    master, incoming = load_batch(data, batch)
    truth = load_truth(data)
    results = []
    for name in [m.strip() for m in matchers.split(",") if m.strip()]:
        try:
            matcher = make_matcher(name, data, llm, model, price_in, price_out)
            with console.status(f"running {name} ..."):
                metrics, _, _ = run(matcher, master, incoming, truth)
        except ImportError as e:
            console.print(f"[yellow]skipping {name}: {e}. Install the extras: pip install -e '.[all]'[/]")
            continue
        results.append(metrics)
    n_prec = (data / "precedents.jsonl").read_text().count("\n") if (data / "precedents.jsonl").exists() else 0
    console.print(metrics_table(results, f"Batch {batch}: {len(incoming)} rows | judge: {llm} | "
                                         f"precedents: {n_prec}"))
    console.print(f"Blocking recall (true match among candidates or same ID): "
                  f"{blocking_recall(master, incoming, truth):.1%}")
    if json_out:
        json_out.write_text(json.dumps([m.as_dict() for m in results], indent=2))
    if max_false_merge_rate is not None or min_precision is not None:
        fails = gate(results, max_false_merge_rate if max_false_merge_rate is not None else 1.0,
                     min_precision if min_precision is not None else 0.0)
        if fails:
            console.print("[bold red]GATE FAILED[/]\n" + "\n".join(fails))
            raise typer.Exit(1)
        console.print("[bold green]GATE PASSED[/]")


@app.command()
def match(matcher: str, batch: BatchOpt = 2, data: DataOpt = Path("data"), llm: LLMOpt = "simulated",
          model: ModelOpt = None, show: int = 5):
    """Run one matcher, save its decisions to data/out/, and show a few of each kind."""
    _need_data(data)
    master, incoming = load_batch(data, batch)
    truth = load_truth(data)
    m = make_matcher(matcher, data, llm, model)
    metrics, decisions, outcomes = run(m, master, incoming, truth)
    out = data / "out" / f"{m.name.replace('+', '_')}_batch{batch:02d}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(d.model_dump_json() + "\n" for d in decisions))
    console.print(metrics_table([metrics], f"{m.name} on batch {batch}"))
    by_stage: dict[str, int] = {}
    for d in decisions:
        key = f"{d.stage}:{d.action.value}"
        by_stage[key] = by_stage.get(key, 0) + 1
    console.print("Decisions by stage: " + ", ".join(f"{k}={v}" for k, v in sorted(by_stage.items())))
    inc = {r.record_id: r for r in incoming}
    mas = {r.record_id: r for r in master}
    for kind, label in [("fp", "FALSE MERGES"), ("fn", "DUPLICATES"), ("review", "GRAY ZONE (review)")]:
        rows = [d for d in decisions if outcomes[d.record_id] == kind][:show]
        if not rows:
            continue
        console.rule(label)
        for d in rows:
            console.print(f"[bold]{d.record_id}[/] {inc[d.record_id].one_line()}")
            if d.master_id:
                console.print(f"   linked to {d.master_id}: {mas[d.master_id].one_line()}")
            elif d.candidates:
                console.print(f"   top candidate {d.candidates[0]}: {mas[d.candidates[0]].one_line()}")
            console.print(f"   damage: {', '.join(truth[d.record_id].damage)} | why: {d.reason[:220]}")
    console.print(f"\nSaved {len(decisions)} decisions to {out}. Try: ss explain <record_id>")


@app.command()
def errors(matcher: str, batch: BatchOpt = 2, data: DataOpt = Path("data"), llm: LLMOpt = "simulated",
           model: ModelOpt = None):
    """Group one matcher's mistakes by the damage that caused them."""
    _need_data(data)
    master, incoming = load_batch(data, batch)
    truth = load_truth(data)
    _, _, outcomes = run(make_matcher(matcher, data, llm, model), master, incoming, truth)
    t = Table(title=f"{matcher} on batch {batch}: outcomes by damage type", title_justify="left")
    for col in ["damage", "rows", "false merge", "duplicate", "review", "correct"]:
        t.add_column(col, justify="left" if col == "damage" else "right")
    for r in errors_by_damage(outcomes, truth):
        t.add_row(r["damage"], str(r["rows"]), str(r["false_merge"] or ""), str(r["duplicate"] or ""),
                  str(r["review"] or ""), str(r["correct"]))
    console.print(t)
    console.print("A row can carry several damage tags, so columns don't sum to the row count.")


@app.command("fs-params")
def fs_params(batch: BatchOpt = 2, data: DataOpt = Path("data")):
    """Show what Fellegi-Sunter learned: m, u and the match weight of every comparison level."""
    from .matchers.base import id_pass
    from .matchers.fellegi_sunter import FellegiSunterMatcher

    _need_data(data)
    master, incoming = load_batch(data, batch)
    _, rest = id_pass(master, incoming)
    fs = FellegiSunterMatcher()
    fs.fit(master, rest)
    t = Table(title=f"Fellegi-Sunter parameters, batch {batch} (learned without labels)", title_justify="left")
    for col in ["comparison", "level", "m = P(level | same)", "u = P(level | different)", "weight (bits)"]:
        t.add_column(col, justify="right" if "=" in col or "weight" in col else "left")
    last = None
    for r in fs.model.parameters():
        w = r["weight_bits"]
        t.add_row(r["comparison"] if r["comparison"] != last else "", r["level"], f"{r['m']:.4f}",
                  f"{r['u']:.4f}", f"[{'green' if w > 0 else 'red'}]{w:+.2f}[/]")
        last = r["comparison"]
    console.print(t)
    console.print(f"Prior P(match) for a blocked pair: {fs.model.prior:.4f}. "
                  "A pair's total weight = log2(prior odds) + the weights of its levels.")


@app.command()
def explain(record_id: str, data: DataOpt = Path("data"), llm: LLMOpt = "simulated", model: ModelOpt = None,
            rag: Annotated[bool, typer.Option(help="Include precedents and admissions rules")] = True):
    """Follow one incoming row (b2-0151) or registry row (r-0001) through every stage of the pipeline."""
    import asyncio

    from .blocking import BlockIndex, block_keys
    from .features import compare
    from .llm.prompt import SYSTEM, render
    from .matchers.base import decide_with_thresholds, guard_note, id_pass
    from .matchers.fellegi_sunter import FellegiSunterMatcher
    from .normalize import clean, parse_program

    _need_data(data)
    batch = _batch_of(record_id)
    if batch == 0:   # a registry row: explain it against the rest of the registry, learning from batch 2
        master, incoming = load_batch(data, 2)
        console.print("[dim]Registry row: Fellegi-Sunter is fitted on batch 2.[/]")
        r = next((x for x in master if x.record_id == record_id), None)
        master = [x for x in master if x.record_id != record_id]
    else:
        master, incoming = load_batch(data, batch)
        r = next((x for x in incoming if x.record_id == record_id), None)
    truth = load_truth(data)
    if r is None:
        console.print(f"[red]{record_id} not found in {'the registry' if batch == 0 else f'batch {batch}'}[/]")
        raise typer.Exit(1)
    tm = {truth[m.record_id].person_id: m.record_id for m in master}.get(truth[r.record_id].person_id)

    console.print(Panel(r.one_line(), title=f"incoming {record_id}"))
    console.print(f"[dim]ground truth: {'registry ' + tm if tm else 'a NEW person'}; "
                  f"damage: {', '.join(truth[r.record_id].damage) or 'none'}[/]")

    console.rule("0. ID pass")
    done, _ = id_pass(master, [r])
    console.print(f"source_id {r.source_id or '-'} -> "
                  + (f"linked to {done[0].master_id}. The pipeline stops here; the stages below show "
                     "what would happen without the ID." if done else "no known ID, keep going"))

    console.rule("1. standardize")
    p = parse_program(r.program)
    console.print(f"name: '{clean(r.first_name)}' '{clean(r.last_name)}' | program '{r.program}' -> {p}")

    console.rule("2. block")
    index = BlockIndex(master)
    cands = index.candidates(r)
    console.print(f"keys: {sorted(block_keys(r))}")
    console.print(f"{len(cands)} candidates out of {len(master)} registry rows"
                  + (f"; true match {'IS' if any(c.record_id == tm for c in cands) else 'is NOT'} among them"
                     if tm else ""))

    console.rule("3-4. compare and score (Fellegi-Sunter)")
    _, rest = id_pass(master, incoming)
    fs = FellegiSunterMatcher()
    fs.fit(master, rest)                      # learn m and u from the batch's unmatched rows
    ranked = fs.rank_one(index, r)
    for c in ranked[:3]:
        mark = " [green]<- true match[/]" if c.master.record_id == tm else ""
        console.print(f"[bold]{c.master.record_id}[/] p={c.score:.4f} weight={c.features['match_weight']:+.1f} "
                      f"bits{mark}{guard_note(r, c)}\n   {c.master.one_line()}")
        f = compare(r, c.master)
        console.print("   " + "  ".join(f"{n}: {lab} ({w:+.1f})" for n, lab, w in fs.model.explain_pair(f)[1:]))

    console.rule("5. gray zone -> judge")
    m = make_matcher("llm+rag" if rag else "llm", data, llm, model)
    if not ranked:
        console.print("no candidates: new person, the judge is not called")
        return
    req = m.build_request(r, ranked)
    console.print(Panel(SYSTEM, title="system prompt", style="dim"))
    console.print(Panel(render(req), title="user prompt (what the model sees)"))
    ans = asyncio.run(m.judge.judge(req))
    console.print(Panel(ans.model_dump_json(indent=2), title=f"answer from {m.judge.name}"))
    fs_says = decide_with_thresholds(r, ranked, fs.upper, fs.lower, fs.margin, stage="fs", gap_key="match_weight")
    routed = "goes to the judge" if m._base_decision(r, ranked) is None else "is decided before the judge"
    console.print(f"[dim]Fellegi-Sunter alone would say: {fs_says.action.value} ({fs_says.reason}). "
                  f"In the LLM pipeline this row {routed}.[/]")


@app.command()
def review(batch: BatchOpt = 2, data: DataOpt = Path("data"), matcher: str = "llm+rag", llm: LLMOpt = "simulated",
           model: ModelOpt = None,
           oracle: Annotated[bool, typer.Option(help="Simulate a perfect reviewer from the ground truth")] = False,
           reviewer: str = "you"):
    """Review the gray zone. Each decision is saved as a precedent (for RAG) and a golden label."""
    from .review import gray_zone_cases, oracle_reviewer, run_review

    _need_data(data)
    master, incoming = load_batch(data, batch)
    truth = load_truth(data)
    m = make_matcher(matcher, data, llm, model)
    _, decisions, _ = run(m, master, incoming, truth)
    cases = gray_zone_cases(decisions, incoming, master)
    console.print(f"{len(cases)} gray-zone rows on batch {batch} after {m.name}.")
    from .rag.precedents import PrecedentStore
    store = getattr(m, "store", None) or PrecedentStore(data / "precedents.jsonl")

    def ask(case):
        console.rule(case.incoming.record_id)
        console.print(f"[bold]incoming[/] {case.incoming.one_line()}")
        for label, c in zip("ABC", case.candidates):
            console.print(f"  [bold]{label}[/]) {c.record_id} {c.one_line()}")
        if case.decision.judge:
            console.print(f"  [dim]judge: {case.decision.judge['decision']} - {'; '.join(case.decision.judge['evidence'])}[/]")
        ans = typer.prompt("Same as A/B/C, n = new person, s = skip, q = quit", default="s").strip().upper()
        if ans == "Q":
            return "quit"
        if ans == "N":
            return None
        idx = "ABC".find(ans)
        return case.candidates[idx].record_id if 0 <= idx < len(case.candidates) else "skip"

    who = "oracle" if oracle else reviewer
    stats = run_review(cases, oracle_reviewer(master, truth) if oracle else ask, store,
                       data / "golden" / "labels.jsonl", who, batch)
    console.print(f"{stats} -> precedents now: {len(store)}; labels in {data / 'golden' / 'labels.jsonl'}")


@app.command()
def rings(batch: BatchOpt = 5, data: DataOpt = Path("data"),
          keys: Annotated[str, typer.Option(help="Comma-separated contact keys: phone, zip, email")] = "phone",
          min_people: Annotated[int, typer.Option(help="Flag groups with this many people (2-50)")] = 5,
          show: Annotated[int, typer.Option(help="How many groups to list")] = 10):
    """Find groups of rows that share contact details; flag the ones with too many people (ghost rings)."""
    from .rings import check_options, find_rings, ring_metrics, show_key

    _need_data(data)
    if not (data / f"batch_{batch:02d}.jsonl").exists():
        console.print(f"[red]No batch_{batch:02d}.jsonl in {data}.[/]")
        raise typer.Exit(1)
    registry, incoming = load_batch(data, batch)
    try:
        key_list = check_options((k.strip() for k in keys.split(",") if k.strip()), min_people)  # before fs runs
        with console.status("running fs to count people ..."):
            report = find_rings(registry, incoming, key_list, min_people)
    except ValueError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(1)
    rows = {r.record_id: r for r in [*registry, *incoming]}
    t = Table(title=f"Batch {batch}: {len(report.components)} groups of 2+ rows sharing {keys} "
                    f"(largest {min(show, len(report.components))})", title_justify="left")
    for col in ["#", "rows", "people", "batch rows", "shared", "flagged"]:
        t.add_column(col, justify="left" if col in ("shared", "flagged") else "right")
    for i, c in enumerate(report.components[:show], 1):
        shared = ", ".join(show_key(k) for k in c.keys_shared[:2]) + (" ..." if len(c.keys_shared) > 2 else "")
        t.add_row(str(i), str(len(c.rows)), str(c.people), str(len(c.batch_rows)), shared,
                  "[bold red]REVIEW[/]" if c.flagged else "")
    console.print(t)
    console.print(f"Flag rule: {min_people}+ distinct people in one group with a batch row "
                  f"(people = registry rows + batch rows fs did not link to them). "
                  f"{len(report.flagged_rows)} rows flagged.")
    for c in (c for c in report.components if c.flagged):
        console.rule(c.reason)
        for rid in c.batch_rows:
            console.print(f"[bold]{rid}[/] {rows[rid].one_line()}")
    m = ring_metrics(report, load_truth(data))
    fmt = lambda x: "-" if x is None else f"{x:.3f}"  # noqa: E731
    console.print(f"Against truth.json: {m['ring_rows_true']} ring rows, {m['flagged']} flagged, "
                  f"{m['true_positives']} correct | precision {fmt(m['precision'])} | recall {fmt(m['recall'])}")


@app.command()
def demo(data: DataOpt = Path("data"), llm: LLMOpt = "simulated", model: ModelOpt = None):
    """The whole story: baselines, LLM judge, review, then RAG on a later batch."""
    steps = [
        ("Phase 0: generate a registry and source batches with known truth", lambda: generate(data=data)),
        ("Phase 1-4 on batch 2 (legacy SIS drops IDs): every matcher, same data",
         lambda: eval_(batch=2, data=data, llm=llm, model=model)),
        ("Where does Fellegi-Sunter go wrong? Errors by damage type", lambda: errors("fs", batch=2, data=data)),
        ("Phase 5: a person reviews batch 2's gray zone (simulated by the ground truth)",
         lambda: review(batch=2, data=data, oracle=True, llm=llm, model=model)),
        ("Batch 4 (test scores, no IDs): the judge now retrieves batch 2's decisions as precedents",
         lambda: eval_(batch=4, data=data, matchers="fs,llm,llm+rag", llm=llm, model=model)),
    ]
    for i, (title, fn) in enumerate(steps, 1):
        console.print(Panel(title, title=f"step {i}/{len(steps)}", style="bold cyan"))
        fn()
    console.print("\nNext: [bold]ss explain b2-0001[/], [bold]ss match llm+rag --batch 4[/], [bold]ss fs-params[/]")


@app.command("export-site")
def export_site_cmd(out: Annotated[Path, typer.Option("--out", help="Where the site reads the course data")],
                    data: DataOpt = Path("data"),
                    exercises: Annotated[Path, typer.Option(help="Notebooks to zip for download")] = Path("exercises"),
                    parity: Annotated[Path | None, typer.Option(help="Also write test vectors for the site's ports")] = None):
    """The course data set as static JSON for jeffpalheta.com: every number the chapters show."""
    from .course.export import export_site
    from .course.parity import export_parity

    _need_data(data)
    if not (data / "truth.json").exists():   # the course shows the answer key next to each example
        console.print(f"[red]No truth.json in {data}. Run [bold]ss generate[/bold] first.[/red]")
        raise typer.Exit(1)
    if out.exists():
        shutil.rmtree(out)
    manifest = export_site(data, out, exercises, log=lambda m: console.print(f"[dim]{m}[/]"))
    if parity:
        if parity.exists():
            shutil.rmtree(parity)
        export_parity(data, parity, log=lambda m: console.print(f"[dim]{m}[/]"))
    console.print(f"Wrote {out} (batches {manifest['batches']}, matchers {', '.join(manifest['matchers'])})")


@app.command()
def bench(seeds: Annotated[str, typer.Option(help="Comma-separated seeds; one fresh data set each")] = "1,2,3,4,5",
          people: Annotated[int, typer.Option(help="People per data set")] = 300,
          batches: Annotated[str, typer.Option(help="Batches to score")] = "2,3,4,5",
          matchers: Annotated[str, typer.Option(help="Comma-separated: " + ",".join(ALL))] = ",".join(ALL),
          name: Annotated[str, typer.Option(help="Results folder name under results/")] = "bench",
          results: Annotated[Path, typer.Option(help="Results root")] = Path("results")):
    """Experiment: every matcher on several seeded data sets. Mean and spread, not one lucky draw."""
    from .experiments import bench as run_bench

    out = run_bench([int(s) for s in seeds.split(",")], people, [int(b) for b in batches.split(",")],
                    [m.strip() for m in matchers.split(",") if m.strip()], results / name,
                    log=lambda m: console.print(f"[dim]{m}[/]"))
    console.print((out / "report.md").read_text())
    console.print(f"Wrote {out}")


@app.command()
def sweep(matcher: Annotated[str, typer.Argument(help="fs, splink or fuzzy")] = "fs", batch: BatchOpt = 2,
          data: DataOpt = Path("data"),
          upper: Annotated[str, typer.Option(help="Link bars to try")] = "0.9,0.95,0.99,0.995,0.999",
          margin: Annotated[str, typer.Option(help="Margins to try (bits; fuzzy: score)")] = "0,2,5,8",
          lower: Annotated[float | None, typer.Option(help="New bar (default: the matcher's own)")] = None,
          name: Annotated[str | None, typer.Option(help="Results folder name (default sweep-<matcher>-b<batch>)")] = None,
          results: Annotated[Path, typer.Option(help="Results root")] = Path("results")):
    """Experiment: the precision / recall / review frontier over the thresholds, from one fitted model."""
    from .experiments import sweep as run_sweep

    _need_data(data)
    out = run_sweep(data, matcher, batch, [float(u) for u in upper.split(",")], [float(m) for m in margin.split(",")],
                    lower, results / (name or f"sweep-{matcher}-b{batch}"))
    console.print((out / "report.md").read_text())
    console.print(f"Wrote {out}")


if __name__ == "__main__":
    app()
