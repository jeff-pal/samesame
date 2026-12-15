"""The precedents table: every human review decision, searchable by similarity.

This is the 'R' in RAG. When the judge sees a gray-zone row, we retrieve the k
past decisions most similar to it and put them in the prompt as examples. The
store grows with every review, so the system learns this university's patterns
(legacy program codes, naming habits) without retraining any model.

Stored as JSONL (one precedent per line) so you can open it and read it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..llm.schema import Precedent
from ..models import Record
from .embeddings import Embedder, HashingEmbedder


def query_text(incoming: Record, candidate: Record | None) -> str:
    left = f"{incoming.first_name} {incoming.last_name} | {incoming.program}"
    if candidate is None:
        return left
    return f"{left} || {candidate.first_name} {candidate.last_name} | {candidate.program}"


class PrecedentStore:
    def __init__(self, path: Path, embedder: Embedder | None = None) -> None:
        self.path = path
        self.embedder = embedder or HashingEmbedder()
        self.items: list[Precedent] = []
        self._vectors: np.ndarray | None = None
        if path.exists():
            self.items = [Precedent.model_validate_json(x) for x in path.read_text().splitlines() if x.strip()]

    def __len__(self) -> int:
        return len(self.items)

    def add(self, p: Precedent) -> None:
        self.items.append(p)
        self._vectors = None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(p.model_dump_json() + "\n")

    def _matrix(self) -> np.ndarray:
        if self._vectors is None:
            self._vectors = self.embedder.embed([p.text() for p in self.items])
        return self._vectors

    def search(self, text: str, k: int = 4, min_similarity: float = 0.2) -> list[tuple[float, Precedent]]:
        if not self.items:
            return []
        q = self.embedder.embed([text])[0]
        sims = self._matrix() @ q
        top = np.argsort(-sims)[:k]
        return [(float(sims[i]), self.items[i]) for i in top if sims[i] >= min_similarity]


DEFAULT_RULES = [
    "Legacy program codes look like GR-MBA-FT: level (UG or GR), program (MBA = Business Administration, "
    "CS = Computer Science, FIN = Finance, DS = Data Science, PP = Public Policy, ECON, BIO, ENG, ME, PSY), "
    "format (FT = full-time, PT = part-time, BS/BA/MS = degree).",
    "Applicants often use a nickname on event and inquiry forms (Mike, Liz, Alex).",
    "International applicants may write the family name first (Zhang Wei).",
    "Hispanic compound surnames are often cut to the first part (García López -> Garcia).",
    "Reapplicants keep their name and birth date but often change email and entry term.",
]


def load_rules(path: Path | None) -> list[str]:
    """Admissions office rules: local knowledge the model can't know. One rule per line.

    Reads data/admissions_rules.md (the generator writes it); falls back to DEFAULT_RULES.
    """
    if path and path.exists():
        return [ln.lstrip("-* ").strip() for ln in path.read_text().splitlines()
                if ln.strip() and not ln.startswith("#")]
    return list(DEFAULT_RULES)
