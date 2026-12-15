"""Embeddings: turn text into vectors so that similar text lands close together.

HashingEmbedder   offline and instant. Counts character n-grams ("mat", "ath", "the")
                  and hashes them into a fixed-size vector. Similar spellings share
                  n-grams, so "Matheu | MA7-CHO-1" lands near "Mathew | MA7-CHO-1".
                  It knows nothing about meaning, which is fine for names and codes.
OllamaEmbedder    a real embedding model running locally (e.g. nomic-embed-text).

Search = cosine similarity between the query vector and every stored vector.
With a few thousand precedents a numpy matrix is enough; at millions you would
move to pgvector or DuckDB VSS. The interface stays the same.
"""

from __future__ import annotations

import hashlib
import os
from typing import Protocol

import numpy as np

from ..normalize import clean


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    name = "hashing"

    def __init__(self, dim: int = 512, ngrams: tuple[int, ...] = (2, 3, 4)) -> None:
        self.dim, self.ngrams = dim, ngrams

    def _bucket(self, gram: str) -> int:
        return int.from_bytes(hashlib.blake2b(gram.encode(), digest_size=4).digest(), "little") % self.dim

    def grams(self, text: str) -> list[str]:
        """Every character n-gram of the cleaned text, padded with a space at each end, in order."""
        t = f" {clean(text.replace('-', ' '))} "
        return [t[j:j + n] for n in self.ngrams for j in range(len(t) - n + 1)]

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for gram in self.grams(t):
                out[i, self._bucket(gram)] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-9)


class OllamaEmbedder:
    name = "ollama"

    def __init__(self, model: str = "nomic-embed-text", host: str | None = None) -> None:
        self.model = model
        self.host = host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        self.dim = 0

    def embed(self, texts: list[str]) -> np.ndarray:
        import httpx

        r = httpx.post(f"{self.host}/api/embed", json={"model": self.model, "input": texts}, timeout=120)
        r.raise_for_status()
        arr = np.array(r.json()["embeddings"], dtype=np.float32)
        self.dim = arr.shape[1]
        return arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-9)


def make_embedder(name: str) -> Embedder:
    return OllamaEmbedder() if name == "ollama" else HashingEmbedder()
