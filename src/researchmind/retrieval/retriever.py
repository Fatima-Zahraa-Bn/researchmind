"""Corpus = papers + chunk index. Literature search builds it; agents query it."""

from __future__ import annotations

from researchmind.memory.shared_memory import SharedMemory
from researchmind.models.schemas import Paper, RetrievedChunk
from researchmind.retrieval.chunking import chunk_paper
from researchmind.retrieval.embeddings import Embedder
from researchmind.retrieval.vector_store import FaissVectorStore


class Retriever:
    def __init__(self, embedder: Embedder, memory: SharedMemory | None = None,
                 chunk_size: int = 180, overlap: int = 40):
        self.embedder = embedder
        self.store = FaissVectorStore(embedder.dim)
        self.memory = memory
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.papers: dict[str, Paper] = {}

    def index_papers(self, papers: list[Paper]) -> int:
        added = 0
        for p in papers:
            self.papers.setdefault(p.paper_id, p)
            chunks = chunk_paper(p, self.chunk_size, self.overlap)
            if chunks:
                added += self.store.add(chunks, self.embedder.embed([c.text for c in chunks]))
            if self.memory:
                self.memory.upsert_paper(p)
                self.memory.add_chunks(chunks)
        return added

    def retrieve(self, query: str, k: int = 8,
                 paper_ids: set[str] | None = None) -> list[RetrievedChunk]:
        return self.store.search(self.embedder.embed([query])[0], k, paper_ids)

    def get_chunk_text(self, chunk_id: str) -> str | None:
        for c in self.store.chunks:
            if c.chunk_id == chunk_id:
                return c.text
        return None
