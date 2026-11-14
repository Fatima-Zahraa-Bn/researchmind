"""OpenAlex works search adapter (https://docs.openalex.org)."""

from __future__ import annotations

import re
from typing import Any

from researchmind.models.schemas import Paper
from researchmind.tools.http import CachedHttpClient

OPENALEX_URL = "https://api.openalex.org/works"


def reconstruct_abstract(inverted: dict[str, list[int]] | None) -> str | None:
    """OpenAlex ships abstracts as an inverted index {word: [positions]}."""
    if not inverted:
        return None
    positions: list[tuple[int, str]] = [(p, w) for w, ps in inverted.items() for p in ps]
    return " ".join(w for _, w in sorted(positions)) or None


def parse_work(work: dict[str, Any]) -> Paper | None:
    title = (work.get("title") or work.get("display_name") or "").strip()
    if not title:
        return None
    doi = work.get("doi")
    arxiv_id = None
    for loc in work.get("locations") or []:
        landing = (loc or {}).get("landing_page_url") or ""
        m = re.search(r"arxiv\.org/abs/([^\s?#]+?)(v\d+)?$", landing)
        if m:
            arxiv_id = m.group(1)
            break
    venue = (((work.get("primary_location") or {}).get("source") or {}) or {}).get("display_name")
    authors = [
        (a.get("author") or {}).get("display_name")
        for a in work.get("authorships") or []
        if (a.get("author") or {}).get("display_name")
    ]
    p = Paper(
        paper_id="",
        title=title,
        authors=authors,
        year=work.get("publication_year"),
        venue=venue,
        doi=doi,
        arxiv_id=arxiv_id,
        openalex_id=work.get("id"),
        url=doi if doi else work.get("id"),
        abstract=reconstruct_abstract(work.get("abstract_inverted_index")),
        cited_by_count=work.get("cited_by_count"),
        sources=["openalex"],
    )
    p.paper_id = Paper.make_id(p.doi, p.arxiv_id, p.title)
    return p


class OpenAlexClient:
    def __init__(self, http: CachedHttpClient, contact_email: str | None = None):
        self.http = http
        self.contact_email = contact_email

    def search(self, query: str, limit: int = 15) -> list[Paper]:
        params: dict[str, Any] = {"search": query, "per-page": min(limit, 50)}
        if self.contact_email:
            params["mailto"] = self.contact_email
        data = self.http.get_json(OPENALEX_URL, params)
        return [p for p in (parse_work(w) for w in data.get("results", [])) if p]
