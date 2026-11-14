"""Test doubles. A scripted LLM and an in-memory literature source.

These exist only to test orchestration logic deterministically; they never appear in a real run.
"""

from __future__ import annotations

import json
import re

from researchmind.models.provider import LLMProvider, Message
from researchmind.models.schemas import Paper


class ScriptedLLM(LLMProvider):
    """Answers based on which schema the system prompt asks for."""

    name = "scripted"

    def __init__(self, handlers: dict, **kw):
        super().__init__(model="scripted-test", **kw)
        self.handlers = handlers
        self.calls: list[str] = []

    def _raw_complete(self, messages: list[Message], json_mode: bool):
        system = messages[0]["content"]
        user = messages[-1]["content"]
        for key, fn in self.handlers.items():
            if key in system:
                self.calls.append(key)
                out = fn(user, messages)
                return (out if isinstance(out, str) else json.dumps(out)), 100, 50
        raise AssertionError(f"no handler for prompt: {system[:80]}")


def chunk_ids_in(text: str) -> list[str]:
    return re.findall(r'chunk_id="([^"]+)"', text)


def claim_ids_in(text: str) -> list[str]:
    return re.findall(r'<claim id="([^"]+)"', text) or re.findall(r"\[C:([A-Za-z0-9_]+)\]", text)


class FakeSource:
    def __init__(self, papers: list[Paper], fail: bool = False):
        self.papers = papers
        self.fail = fail
        self.queries: list[str] = []

    def search(self, query: str, limit: int = 15) -> list[Paper]:
        from researchmind.utils.exceptions import ToolError
        self.queries.append(query)
        if self.fail:
            raise ToolError("simulated outage")
        return self.papers[:limit]


def make_paper(i: int, title: str, abstract: str | None, **kw) -> Paper:
    p = Paper(paper_id="", title=title, abstract=abstract, year=2020 + i,
              authors=[f"Author {i}"], sources=["fake"], **kw)
    p.paper_id = Paper.make_id(p.doi, p.arxiv_id, p.title)
    return p
