"""LangGraph working memory (layer 1 of the three-layer memory).

Only serialisable, validated data lives here. Heavy services (LLM client, retriever, SQLite)
live in ``RunContext`` and are bound to nodes when the graph is built.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from researchmind.models.schemas import (
    AgentMessage,
    Budget,
    EvidenceRecord,
    Paper,
    ResearchPlan,
    ResearchReport,
    ReviewResult,
    Task,
    Usage,
)


class ResearchState(TypedDict, total=False):
    run_id: str
    question: str
    strategy: str
    budget: Budget
    started_at: float

    plan: ResearchPlan | None
    tasks: list[Task]                  # task queue + history (status on each task)
    papers: list[Paper]
    evidence: list[EvidenceRecord]     # evidence references (claim -> chunk)
    review: ReviewResult | None
    revision_count: int
    revision_subquestions: list[str]   # subquestions the supervisor asked to revise

    report: ResearchReport | None
    usage: Usage                       # budget counters
    next_agent: str
    termination_reason: str | None

    # append-only channels
    messages: Annotated[list[AgentMessage], operator.add]
    errors: Annotated[list[str], operator.add]
    trace: Annotated[list[dict[str, Any]], operator.add]


def initial_state(run_id: str, question: str, strategy: str, budget: Budget,
                  started_at: float) -> ResearchState:
    return ResearchState(
        run_id=run_id, question=question, strategy=strategy, budget=budget,
        started_at=started_at, plan=None, tasks=[], papers=[], evidence=[], review=None,
        revision_count=0, revision_subquestions=[], report=None, usage=Usage(),
        next_agent="planner", termination_reason=None, messages=[], errors=[], trace=[],
    )
