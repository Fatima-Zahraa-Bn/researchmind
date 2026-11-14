"""FAISS inner-product index over normalised vectors, with chunk metadata and filtering."""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np

from researchmind.models.schemas import Chunk, RetrievedChunk


class FaissVectorStore:
    def __init__(self, dim: int):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.chunks: list[Chunk] = []
        self._ids: set[str] = set()

    def __len__(self) -> int:
        return len(self.chunks)

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> int:
        """Add chunks (skipping ids already indexed). Returns number added."""
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors length mismatch")
        keep = [i for i, c in enumerate(chunks) if c.chunk_id not in self._ids]
        if not keep:
            return 0
        self.index.add(np.ascontiguousarray(vectors[keep], dtype="float32"))
        for i in keep:
            self.chunks.append(chunks[i])
            self._ids.add(chunks[i].chunk_id)
        return len(keep)

    def search(self, query_vec: np.ndarray, k: int = 8,
               paper_ids: set[str] | None = None) -> list[RetrievedChunk]:
        if len(self) == 0:
            return []
        # over-fetch when filtering so k results survive the filter
        fetch = len(self) if paper_ids else min(k, len(self))
        scores, idx = self.index.search(query_vec.reshape(1, -1).astype("float32"), fetch)
        out: list[RetrievedChunk] = []
        for s, i in zip(scores[0], idx[0], strict=False):
            if i < 0:
                continue
            c = self.chunks[i]
            if paper_ids and c.paper_id not in paper_ids:
                continue
            out.append(RetrievedChunk(chunk=c, score=float(s)))
            if len(out) >= k:
                break
        return out

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "index.faiss"))
        (directory / "chunks.jsonl").write_text(
            "\n".join(c.model_dump_json() for c in self.chunks))

    @classmethod
    def load(cls, directory: Path) -> FaissVectorStore:
        index = faiss.read_index(str(directory / "index.faiss"))
        store = cls(index.d)
        store.index = index
        lines = (directory / "chunks.jsonl").read_text().splitlines()
        store.chunks = [Chunk.model_validate(json.loads(line)) for line in lines if line]
        store._ids = {c.chunk_id for c in store.chunks}
        return store
