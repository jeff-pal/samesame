"""Scrub: shipped paths must not contain words from the project's earlier framing.

The banned words are assembled at runtime so this file does not contain them.
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
BANNED = [
    "Bea" + "ble",
    "ros" + "ter",
    "dis" + "trict",
    "K" + "-12",
]
SHIPPED_DIRS = ["src", "tests", "exercises", "results", ".devcontainer", ".github"]   # missing paths are skipped
SHIPPED_FILES = ["README.md", "pyproject.toml"]
SKIP_DIRS = {"node_modules", "dist", ".ipynb_checkpoints", "__pycache__"}


def _files(paths):
    for rel in paths:
        p = ROOT / rel
        if p.is_file():
            yield p
        elif p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and not (SKIP_DIRS & set(f.relative_to(ROOT).parts)):
                    yield f


def _hits(paths):
    out = []
    for f in _files(paths):
        try:
            text = f.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue  # binary
        for n, line in enumerate(text.splitlines(), 1):
            low = line.lower()
            if any(w.lower() in low for w in BANNED):
                out.append(f"{f.relative_to(ROOT)}:{n}")
    return out


def test_shipped_paths_are_scrubbed():
    hits = _hits(SHIPPED_DIRS + SHIPPED_FILES)
    assert not hits, "banned words at:\n" + "\n".join(hits)

