"""Embedding backends.

* ``SentenceTransformerEmbedder``: real semantic embeddings (``pip install .[embeddings]``).
* ``HashingEmbedder``: dependency-free, deterministic feature-hashing of word unigrams+bigrams.
  It is lexical, not semantic; it exists so the pipeline runs offline and in CI. Experiments
  should record which backend was used.
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


def _normalise(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype("float32")


class HashingEmbedder:
    def __init__(self, dim: int = 384):
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype="float32")
        toks = re.findall(r"[a-z0-9]+", text.lower())
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:], strict=False)]
        for f in feats:
            h = int.from_bytes(hashlib.md5(f.encode()).digest()[:8], "little")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return v

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        return _normalise(np.stack([self._vec(t) for t in texts]))


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("Install the extra: pip install -e '.[embeddings]'") from exc
        self._model = SentenceTransformer(model_name)
        self.dim = int(self._model.get_sentence_embedding_dimension())
        self.name = model_name

    def embed(self, texts: list[str]) -> np.ndarray:  # pragma: no cover - needs model download
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        return _normalise(np.asarray(self._model.encode(texts, batch_size=32)))


def build_embedder(cfg: dict) -> Embedder:
    backend = cfg.get("backend", "hashing")
    if backend == "sentence_transformers":
        return SentenceTransformerEmbedder(cfg.get("model_name",
                                                   "sentence-transformers/all-MiniLM-L6-v2"))
    if backend == "hashing":
        return HashingEmbedder(int(cfg.get("dim", 384)))
    raise ValueError(f"unknown embeddings backend: {backend}")
