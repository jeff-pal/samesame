"""Build the standalone exercise notebooks (maintainer tool; learners never run this).

    python scripts/build_exercises.py

1. Generate the synthetic admissions data (seed 42) in a temp dir and export CSVs to exercises/data/.
   precedents.csv is the default precedent store: what `ss review --batch 2 --oracle` writes to
   precedents.jsonl, flattened to the fields a precedent's search text uses (plus ids and verdict).
   Batch 5 (the ghost ring) ships too: batch5.csv, answer_key_batch5.csv (the batch-2 key plus ring_id), and
   batch5_fs_decisions.csv, fs's own decisions (ring detection runs after matching; the notebooks can't run fs).
2. For each exercises/src/NN-slug.py or X-slug.py (percent format, `# %%` cells):
   - run the SOLUTION code to compute the values the self-checks expect,
   - write exercises/solutions/NN-slug.ipynb (full solution) and exercises/NN-slug.ipynb (starter, TODOs).

Markers inside code cells:
    # BEGIN SOLUTION ... # END SOLUTION    replaced in the starter by the `# STARTER:` lines inside it,
                                           or by `pass  # TODO` (same indentation) if there are none
    __EXPECTED__                           replaced by the expected values (a dict literal)
    __CONFIG__                             replaced by exercises/config.json (repo for data downloads)
Header lines at the top of the source:
    # TITLE: ...   # MINUTES: 30   # EXPECT: name1, name2   (names the solution defines)
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import pprint
import re
import sys
import tempfile
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "exercises"


CROSSWALK = ["crm", "common_app", "test_scores", "legacy_sis"]   # registry ID columns: <system>_id
COLUMNS = ["record_id", "source_system", "source_id", "first_name", "last_name", "birth_date", "email", "phone",
           "postal_code", "level", "entry_term", "program"] + [f"{s}_id" for s in CROSSWALK]


PREC_COLUMNS = ["precedent_id", "verdict", "reviewer", "note", "incoming_id", "incoming_first_name",
                "incoming_last_name", "incoming_program", "candidate_id", "candidate_first_name",
                "candidate_last_name", "candidate_program"]


def precedent_rows(data: Path) -> list[dict]:
    """Run `ss review --batch 2 --oracle` on `data` (writes data/precedents.jsonl) and flatten each precedent.
    decided_on is left out: it is the build day, and would change the CSV on every rebuild."""
    from samesame.cli import review
    from samesame.rag.precedents import PrecedentStore

    with contextlib.redirect_stdout(io.StringIO()):
        review(batch=2, data=data, oracle=True)
    rows = []
    for p in PrecedentStore(data / "precedents.jsonl").items:
        row = {"precedent_id": p.precedent_id, "verdict": p.verdict, "reviewer": p.reviewer, "note": p.note}
        for side, r in (("incoming", p.incoming), ("candidate", p.candidate)):
            row |= {f"{side}_id": r.record_id, f"{side}_first_name": r.first_name,
                    f"{side}_last_name": r.last_name, f"{side}_program": r.program}
        rows.append(row)
    return rows


def export_data(out: Path) -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from samesame.generator import generate, load_batch, load_truth
    from samesame.rings import fs_decisions

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        generate(d, seed=42)
        registry, batch2 = load_batch(d, 2)
        _, batch5 = load_batch(d, 5)
        truth = load_truth(d)
        precedents = precedent_rows(d)
        decisions5 = fs_decisions(registry, batch5)
    import pandas as pd

    def table(rows):
        flat = []
        for r in rows:
            row = r.model_dump(mode="json", exclude={"known_ids"})
            extra = set(r.known_ids) - set(CROSSWALK)
            assert not extra, f"known_ids system without a CSV column: {extra}"
            row.update({f"{s}_id": r.known_ids.get(s, "") for s in CROSSWALK})
            flat.append(row)
        return pd.DataFrame(flat)[COLUMNS]

    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.csv"):   # drop files from older builds
        old.unlink()
    table(registry).to_csv(out / "registry.csv", index=False)
    table(batch2).to_csv(out / "batch2.csv", index=False)
    table(batch5).to_csv(out / "batch5.csv", index=False)
    by_person = {truth[m.record_id].person_id: m.record_id for m in registry}

    def answer_key(rows):
        return [{"record_id": r.record_id, "true_registry_id": by_person.get(truth[r.record_id].person_id) or "",
                 "damage": " ".join(truth[r.record_id].damage)} for r in rows]

    pd.DataFrame(answer_key(batch2)).to_csv(out / "answer_key.csv", index=False)
    key5 = [k | {"ring_id": truth[k["record_id"]].ring_id or ""} for k in answer_key(batch5)]
    pd.DataFrame(key5).to_csv(out / "answer_key_batch5.csv", index=False)
    pd.DataFrame([{"record_id": d.record_id, "action": d.action.value, "master_id": d.master_id or ""}
                  for d in decisions5]).to_csv(out / "batch5_fs_decisions.csv", index=False)
    pd.DataFrame(precedents, columns=PREC_COLUMNS).to_csv(out / "precedents.csv", index=False)


def parse(src: str) -> tuple[dict, list[tuple[str, str]]]:
    header, cells, kind, buf = {}, [], None, []
    for line in src.splitlines():
        m = re.match(r"# %%( \[markdown\])?\s*$", line)
        if m:
            if kind:
                cells.append((kind, "\n".join(buf).strip("\n")))
            kind, buf = ("markdown" if m.group(1) else "code"), []
            continue
        if kind is None:
            if h := re.match(r"# (TITLE|MINUTES|EXPECT): (.*)", line):
                header[h.group(1).lower()] = h.group(2).strip()
            continue
        buf.append(line)
    if kind:
        cells.append((kind, "\n".join(buf).strip("\n")))
    out = []
    for k, text in cells:
        if k == "code" and (inc := re.fullmatch(r"# INCLUDE: (\S+)", text.strip())):
            text = (EX / "src" / inc.group(1)).read_text().strip("\n")   # shared setup, pasted in
        if k == "markdown":   # markdown cells are written as `# ` comment lines
            text = "\n".join(re.sub(r"^# ?", "", ln) for ln in text.splitlines())
        out.append((k, text))
    return header, out


SOL = re.compile(r"^([ \t]*)# BEGIN SOLUTION\n(.*?)^[ \t]*# END SOLUTION\n?", re.M | re.S)


def _assert_markers(text: str, result: str) -> str:
    """A typo'd marker must fail the build, never ship a solution inside a starter."""
    if text.count("# BEGIN SOLUTION") != text.count("# END SOLUTION") or "SOLUTION" in "".join(
            ln for ln in result.splitlines(True) if re.match(r"\s*# (BEGIN|END) SOLUTION", ln)):
        raise ValueError("unmatched # BEGIN SOLUTION / # END SOLUTION marker")
    return result


def solution_code(text: str) -> str:
    def keep(m):
        body = "".join(ln + "\n" for ln in m.group(2).splitlines() if not ln.strip().startswith("# STARTER:"))
        return body
    return _assert_markers(text, SOL.sub(keep, text))


def starter_code(text: str) -> str:
    def stub(m):
        indent = m.group(1)
        starter = [re.sub(r"^\s*# STARTER: ?", "", ln) for ln in m.group(2).splitlines()
                   if ln.strip().startswith("# STARTER:")]
        lines = starter or ["pass  # TODO: your code here"]
        return "".join(f"{indent}{ln}\n" for ln in lines)
    return _assert_markers(text, SOL.sub(stub, text))


def expected_values(cells: list[tuple[str, str]], names: list[str], config: str) -> dict:
    ns: dict = {"display": lambda *a, **k: None}
    noop = lambda *a, **k: None   # noqa: E731  (checks are skipped while computing what they expect)
    cwd = os.getcwd()
    os.chdir(EX)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            for k, text in cells:
                if k == "code":
                    code = solution_code(text).replace("__EXPECTED__", "{}").replace("__CONFIG__", config)
                    exec(compile(code, "<solution>", "exec"), ns)
                    ns["check"] = noop
    finally:
        os.chdir(cwd)
    def plain(v):
        if hasattr(v, "item"):
            return v.item()
        if isinstance(v, dict):
            return {str(k): plain(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [plain(x) for x in v]
        return v
    return {n: plain(ns[n]) for n in names}


def build_one(src_path: Path, config: str) -> None:
    header, cells = parse(src_path.read_text())
    names = [n.strip() for n in header.get("expect", "").split(",") if n.strip()]
    expected = expected_values(cells, names, config)
    exp_literal = pprint.pformat(expected, width=100, sort_dicts=True)   # a Python literal (None, not null)
    assert ast.literal_eval(exp_literal) == expected, "expected values must be plain literals (no nan/inf)"
    for variant, transform, path in [("solution", solution_code, EX / "solutions" / f"{src_path.stem}.ipynb"),
                                     ("starter", starter_code, EX / f"{src_path.stem}.ipynb")]:
        nb = nbformat.v4.new_notebook()
        nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                       "language_info": {"name": "python"},
                       "ss": {"id": src_path.stem, "title": header.get("title", src_path.stem),
                              "minutes": int(header.get("minutes", 30)), "variant": variant,
                              "steps": sum(1 for k, t in cells if k == "markdown" and t.lstrip().startswith("## Step")),
                              "expected": expected, "config": ast.literal_eval(config)}}
        for i, (k, text) in enumerate(cells):
            if k == "markdown":
                cell = nbformat.v4.new_markdown_cell(text)
            else:
                code = transform(text).replace("__EXPECTED__", exp_literal).replace("__CONFIG__", config)
                cell = nbformat.v4.new_code_cell(code)
            cell.id = f"{src_path.stem}-{i}"   # stable ids: a rebuild only changes what really changed
            nb.cells.append(cell)
        path.parent.mkdir(parents=True, exist_ok=True)
        nbformat.write(nb, path)
    print(f"built {src_path.stem}: {len(cells)} cells, expected {', '.join(names)}")


def main() -> None:
    export_data(EX / "data")
    config = repr(json.loads((EX / "config.json").read_text()))
    for src in sorted(p for p in (EX / "src").glob("*.py") if not p.name.startswith("_")):
        build_one(src, config)


if __name__ == "__main__":
    main()
