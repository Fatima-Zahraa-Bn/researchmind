"""Literature search facade over several sources with per-source failure isolation."""

from __future__ import annotations

from typing import Protocol

from researchmind.models.schemas import Paper
from researchmind.utils.exceptions import ToolError
from researchmind.utils.logging import get_logger

log = get_logger("literature")


class SourceClient(Protocol):
    def search(self, query: str, limit: int = 15) -> list[Paper]: ...


class LiteratureSearch:
    def __init__(self, sources: dict[str, SourceClient]):
        self.sources = sources

    def search(self, query: str, limit: int = 15) -> tuple[list[Paper], list[str]]:
        """Return (papers, errors). A failing source does not abort the others."""
        papers: list[Paper] = []
        errors: list[str] = []
        for name, client in self.sources.items():
            try:
                papers.extend(client.search(query, limit))
            except (ToolError, ValueError) as exc:
                errors.append(f"{name}: {exc}")
                log.warning("source failed", extra={"data": {"source": name, "err": str(exc)}})
        return papers, errors


def build_literature_search(retrieval_cfg: dict) -> LiteratureSearch:
    import os

    from researchmind.tools.arxiv import ArxivClient
    from researchmind.tools.http import CachedHttpClient
    from researchmind.tools.openalex import OpenAlexClient

    http = CachedHttpClient(
        cache_dir=retrieval_cfg.get("cache_dir"),
        timeout_s=float(retrieval_cfg.get("request_timeout_s", 30)),
        max_retries=int(retrieval_cfg.get("max_retries", 3)),
        min_interval_s=float(retrieval_cfg.get("min_interval_s", 1.0)),
    )
    available = {
        "openalex": lambda: OpenAlexClient(http, os.environ.get("RESEARCHMIND_CONTACT_EMAIL")),
        "arxiv": lambda: ArxivClient(http),
    }
    names = retrieval_cfg.get("sources", ["openalex", "arxiv"])
    return LiteratureSearch({n: available[n]() for n in names if n in available})
