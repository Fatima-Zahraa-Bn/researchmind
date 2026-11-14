"""arXiv Atom API adapter (https://info.arxiv.org/help/api/)."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

from researchmind.models.schemas import Paper
from researchmind.tools.http import CachedHttpClient

ARXIV_URL = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def _clean(text: str | None) -> str:
    return " ".join((text or "").split())


def parse_feed(xml_text: str) -> list[Paper]:
    root = ET.fromstring(xml_text)
    papers: list[Paper] = []
    for entry in root.findall("a:entry", NS):
        title = _clean(entry.findtext("a:title", namespaces=NS))
        abs_url = _clean(entry.findtext("a:id", namespaces=NS))
        if not title or "arxiv.org/abs/" not in abs_url:
            continue  # error entries have no abs URL
        arxiv_id = re.sub(r"v\d+$", "", abs_url.rsplit("/abs/", 1)[1])
        published = entry.findtext("a:published", namespaces=NS) or ""
        doi = entry.findtext("arxiv:doi", namespaces=NS)
        venue = entry.findtext("arxiv:journal_ref", namespaces=NS)
        p = Paper(
            paper_id="",
            title=title,
            authors=[_clean(a.findtext("a:name", namespaces=NS))
                     for a in entry.findall("a:author", NS)],
            year=int(published[:4]) if published[:4].isdigit() else None,
            venue=_clean(venue) or "arXiv",
            doi=doi,
            arxiv_id=arxiv_id,
            url=f"https://arxiv.org/abs/{arxiv_id}",
            abstract=_clean(entry.findtext("a:summary", namespaces=NS)) or None,
            sources=["arxiv"],
        )
        p.paper_id = Paper.make_id(p.doi, p.arxiv_id, p.title)
        papers.append(p)
    return papers


class ArxivClient:
    def __init__(self, http: CachedHttpClient):
        self.http = http

    def search(self, query: str, limit: int = 15) -> list[Paper]:
        params = {"search_query": f"all:{query}", "start": 0, "max_results": min(limit, 50),
                  "sortBy": "relevance"}
        return parse_feed(self.http.get_text(ARXIV_URL, params))
