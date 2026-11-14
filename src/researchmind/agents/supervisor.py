"""Supervisor / Orchestrator: routing, bounded revisions, budget enforcement, termination.

The routing decision is deterministic and inspectable (no LLM call), which keeps cost low and
makes the hierarchical strategy's behaviour reproducible.
"""

from __future__ import annotations

import time

from researchmind.agents.base import RunContext, msg
from researchmind.models.schemas import Budget, MessageType, Usage
from researchmind.orchestration.state import ResearchState

END = "__end__"


def budget_exhausted(state: ResearchState) -> str | None:
    b: Budget = state.get("budget") or Budget()
    u: Usage = state.get("usage") or Usage()
    if u.llm_calls >= b.max_llm_calls:
        return "max_llm_calls"
    if u.input_tokens + u.output_tokens >= b.max_tokens:
        return "max_tokens"
    if time.time() - state.get("started_at", time.time()) >= b.max_seconds:
        return "max_seconds"
    return None


def decide(state: ResearchState) -> tuple[str, str | None, dict]:
    """Return (next_agent, termination_reason, extra_state_updates)."""
    if state.get("report") is not None:
        return END, "completed", {}
    over = budget_exhausted(state)
    if state.get("plan") is None:
        return (END, over, {}) if over else ("planner", None, {})
    if over:
        # graceful degradation: write up what we have, otherwise stop
        return ("synthesis", None, {}) if state.get("evidence") else (END, over, {})
    if not state.get("papers"):
        if any(t.startswith("literature") for t in (state.get("errors") or [])):
            return END, "no_papers_retrieved", {}
        return "literature", None, {}
    if not any(p.abstract for p in state["papers"]):
        return END, "no_accessible_text", {}
    if not _analysed(state):
        return "analyst", None, {}
    if state.get("review") is None:
        return "reviewer", None, {}
    review = state["review"]
    b: Budget = state.get("budget") or Budget()
    if review.requires_revision and state.get("revision_count", 0) < b.max_revisions:
        targets = sorted({i.subquestion_id for i in review.issues
                          if i.subquestion_id and i.severity in ("medium", "high")})
        if targets:
            return "analyst", None, {"revision_subquestions": targets,
                                     "revision_count": state.get("revision_count", 0) + 1}
    return "synthesis", None, {}


def _analysed(state: ResearchState) -> bool:
    return any(m.sender == "analyst" for m in state.get("messages") or [])


def run(state: ResearchState, ctx: RunContext) -> dict:
    nxt, reason, extra = decide(state)
    ctx.tracer.write("route", run_id=state["run_id"], next=nxt, reason=reason,
                     usage=(state.get("usage") or Usage()).model_dump())
    out: dict = {"next_agent": nxt, **extra,
                 "trace": [{"ts": time.time(), "node": "supervisor", "next": nxt,
                            "reason": reason}]}
    if nxt == END:
        out["termination_reason"] = reason
        out["messages"] = [msg("supervisor", "all", "run", MessageType.TERMINATION_REQUEST,
                               {"reason": reason})]
    else:
        mtype = (MessageType.REVISION_REQUEST if extra.get("revision_subquestions")
                 else MessageType.TASK_ASSIGNMENT)
        out["messages"] = [msg("supervisor", nxt, nxt, mtype, extra)]
    return out
