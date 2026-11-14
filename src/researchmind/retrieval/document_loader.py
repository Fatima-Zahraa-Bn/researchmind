"""Merge, deduplicate and rank papers from several sources; turn them into documents.

Full-text PDF parsing is planned for a later phase; for now only metadata + abstracts that the
APIs legally expose are used, and papers without an abstract are kept as metadata-only (they can
be listed but cannot be cited as evidence, since there is no passage to quote).
"""

from __future__ import annotations

import math
import re

from researchmind.models.schemas import Paper, normalise_title

_STOP = set("a an and are as at be by for from how in is it of on or that the to with what "
            "which do does compare compared vs versus".split())


def _merge(a: Paper, b: Paper) -> Paper:
    """Merge metadata of two records describing the same work, preferring non-empty fields."""
    data = a.model_dump()
    for field, value in b.model_dump().items():
        if field == "sources":
            data["sources"] = sorted(set(a.sources) | set(b.sources))
        elif field == "abstract":
            if value and len(value) > len(data.get("abstract") or ""):
                data["abstract"] = value
        elif data.get(field) in (None, "", [], 0) and value not in (None, "", []):
            data[field] = value
    data["paper_id"] = a.paper_id
    return Paper.model_validate(data)


def deduplicate(papers: list[Paper]) -> list[Paper]:
    """Deduplicate by DOI, arXiv id and normalised title (in that order)."""
    out: list[Paper] = []
    index: dict[str, int] = {}
    for p in papers:
        keys = [k for k in (
            f"doi:{p.doi}" if p.doi else None,
            f"arxiv:{p.arxiv_id}" if p.arxiv_id else None,
            f"title:{normalise_title(p.title)}",
        ) if k]
        hit = next((index[k] for k in keys if k in index), None)
        if hit is None:
            out.append(p)
            hit = len(out) - 1
        else:
            out[hit] = _merge(out[hit], p)
        for k in keys:
            index[k] = hit
    return out


def _terms(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP and len(t) > 2}


def rank(papers: list[Paper], query: str) -> list[Paper]:
    """Transparent lexical ranking: term overlap with title/abstract + small citation prior.

    Semantic ranking happens later at the chunk level via the vector index.
    """
    q = _terms(query)
    for p in papers:
        title_t, abs_t = _terms(p.title), _terms(p.abstract or "")
        overlap = (2 * len(q & title_t) + len(q & abs_t)) / max(1, 3 * len(q))
        cites = math.log1p(p.cited_by_count or 0) / 10
        has_text = 0.2 if p.abstract else 0.0
        p.relevance_score = round(overlap + min(cites, 0.3) + has_text, 4)
    return sorted(papers, key=lambda p: p.relevance_score, reverse=True)


def paper_to_sections(paper: Paper) -> list[tuple[str, str]]:
    """Return [(section, text)] that may be chunked. Only real retrieved text."""
    return [("abstract", paper.abstract)] if paper.abstract else []
