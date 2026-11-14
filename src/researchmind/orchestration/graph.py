"""LangGraph wiring for the hierarchical (supervisor-routed) strategy.

    START -> supervisor -> {planner|literature|analyst|reviewer|synthesis} -> supervisor ... -> END

Every worker returns control to the supervisor, which decides the next step, triggers bounded
revision loops (reviewer -> analyst) and enforces the budget. A worker that raises is caught and
converted into a TASK_FAILURE message; after two failures of the same agent the run stops.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from langgraph.graph import END, START, StateGraph

from researchmind.agents import analyst, literature, planner, reviewer, supervisor, synthesis
from researchmind.agents.base import RunContext, msg
from researchmind.models.schemas import MessageType
from researchmind.orchestration.state import ResearchState
from researchmind.utils.exceptions import ResearchMindError
from researchmind.utils.logging import get_logger

log = get_logger("graph")

WORKERS: dict[str, Callable[[ResearchState, RunContext], dict]] = {
    "planner": planner.run,
    "literature": literature.run,
    "analyst": analyst.run,
    "reviewer": reviewer.run,
    "synthesis": synthesis.run,
}
MAX_FAILURES_PER_AGENT = 2


def _wrap(name: str, fn: Callable[[ResearchState, RunContext], dict], ctx: RunContext):
    def node(state: ResearchState) -> dict:
        t0 = time.time()
        try:
            out = fn(state, ctx)
            status = "ok"
        except (ResearchMindError, ValueError) as exc:
            log.exception("agent failed", extra={"data": {"agent": name}})
            out = {"errors": [f"{name}: FAILED: {exc}"],
                   "messages": [msg(name, "supervisor", name, MessageType.TASK_FAILURE,
                                    {"error": str(exc)[:500]})]}
            status = "failed"
        out.setdefault("trace", [])
        out["trace"] = out["trace"] + [{"ts": t0, "node": name, "status": status,
                                        "seconds": round(time.time() - t0, 3)}]
        ctx.tracer.write("node", run_id=state["run_id"], node=name, status=status)
        return out
    return node


def _route(state: ResearchState) -> str:
    nxt = state.get("next_agent", supervisor.END)
    failures = sum(1 for m in state.get("messages") or []
                   if m.message_type == MessageType.TASK_FAILURE and m.sender == nxt)
    if nxt == supervisor.END or failures >= MAX_FAILURES_PER_AGENT:
        return END
    return nxt


def build_hierarchical_graph(ctx: RunContext):
    g = StateGraph(ResearchState)
    g.add_node("supervisor", lambda s: supervisor.run(s, ctx))
    for name, fn in WORKERS.items():
        g.add_node(name, _wrap(name, fn, ctx))
        g.add_edge(name, "supervisor")
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", _route, {**{n: n for n in WORKERS}, END: END})
    return g.compile()
