"""Exercise notebooks for download: each zip holds one notebook, its solution, the data and setup notes."""

from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path

import nbformat

EXERCISE_ID = re.compile(r"([0-9]{2}|[A-Z])-[a-z0-9-]+")   # 09-fellegi-sunter, or a lettered chapter: G-ghost-ring


def _notebooks(root: Path) -> list[Path]:
    return sorted(p for p in root.glob("*.ipynb") if EXERCISE_ID.fullmatch(p.stem))


class Exercises:
    def __init__(self, root: Path) -> None:
        self.root = root

    def config(self) -> dict:
        """The repo the notebooks were BUILT with (they download data from it), not today's config.json.
        If someone edits config.json but forgets `make exercises`, the cloud buttons stay off."""
        for p in _notebooks(self.root):
            baked = nbformat.read(p, as_version=4).metadata.get("ss", {}).get("config")
            if baked is not None:
                return {"repo": baked.get("repo", ""), "branch": baked.get("branch", "main")}
        p = self.root / "config.json"
        return json.loads(p.read_text()) if p.exists() else {"repo": "", "branch": "main"}

    def list(self) -> list[dict]:
        out = []
        for p in _notebooks(self.root):
            meta = nbformat.read(p, as_version=4).metadata.get("ss", {})
            out.append({"id": p.stem, "title": meta.get("title", p.stem), "minutes": meta.get("minutes"),
                        "steps": meta.get("steps", 0)})
        return out

    def zip(self, ex_id: str) -> bytes:
        """Raises ValueError for a malformed id, LookupError for an unknown one."""
        if not EXERCISE_ID.fullmatch(ex_id):
            raise ValueError(f"bad exercise id {ex_id!r}")
        nb = self.root / f"{ex_id}.ipynb"
        if not nb.exists():
            raise LookupError(f"exercise {ex_id} not found")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(nb, f"{ex_id}/{nb.name}")
            sol = self.root / "solutions" / nb.name
            if sol.exists():
                z.write(sol, f"{ex_id}/solutions/{nb.name}")
            for f in sorted((self.root / "data").glob("*.csv")):
                z.write(f, f"{ex_id}/data/{f.name}")
            if (self.root / "requirements.txt").exists():
                z.write(self.root / "requirements.txt", f"{ex_id}/requirements.txt")
            title = nbformat.read(nb, as_version=4).metadata.get("ss", {}).get("title", ex_id)
            z.writestr(f"{ex_id}/README.md", ZIP_README.format(id=ex_id, title=title))
        return buf.getvalue()


ZIP_README = """# {title}

A standalone exercise: it only needs the files in this folder and a few public libraries.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
jupyter lab {id}.ipynb
```

VS Code works too: open this folder, open the notebook, pick the `.venv` kernel.

## How it works

1. Write your code where you see `# TODO`.
2. Run the cell, then the **check** cell under it: ✅ correct · ❌ wrong (with a hint) · ⏳ not done yet.
3. Stuck? The full solution is in `solutions/{id}.ipynb`. Try first.

`data/` holds a synthetic university applicant registry and one damaged batch. Nothing in it is a real person.
`answer_key.csv` is only for grading: a matcher must never read it.
"""
