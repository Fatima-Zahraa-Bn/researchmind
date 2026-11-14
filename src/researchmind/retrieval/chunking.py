"""Word-window chunking that preserves paper / section / position provenance."""

from __future__ import annotations

import re

from researchmind.models.schemas import Chunk, Paper
from researchmind.retrieval.document_loader import paper_to_sections

_CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def clean_text(text: str) -> str:
    text = _CTRL.sub(" ", text)
    text = re.sub(r"<[^>]{1,40}>", " ", text)  # stray JATS/HTML tags in abstracts
    return " ".join(text.split())


def chunk_text(text: str, size: int = 180, overlap: int = 40) -> list[str]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("require size > 0 and 0 <= overlap < size")
    words = clean_text(text).split()
    if not words:
        return []
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return chunks


def chunk_paper(paper: Paper, size: int = 180, overlap: int = 40) -> list[Chunk]:
    out: list[Chunk] = []
    for section, text in paper_to_sections(paper):
        for i, piece in enumerate(chunk_text(text, size, overlap)):
            out.append(Chunk(chunk_id=f"{paper.paper_id}:{section}:{i}", paper_id=paper.paper_id,
                             section=section, position=i, text=piece))
    return out
