"""Research Planner: question -> validated ResearchPlan."""

from __future__ import annotations

from researchmind.agents.base import RunContext, add_usage, cfg, msg
from researchmind.models.provider import structured_call
from researchmind.models.schemas import MessageType, ResearchPlan
from researchmind.orchestration.state import ResearchState

SYSTEM = """You are the Research Planner of a scientific research team.
Decompose the research question into focused subquestions that can each be answered from
published literature. For every subquestion give 1-2 short keyword search queries suitable for
scholarly search engines (OpenAlex, arXiv) and state what evidence would answer it.
Identify the domain, key concepts, inclusion/exclusion criteria and overall complexity.
Do not answer the question yourself."""


def run(state: ResearchState, ctx: RunContext) -> dict:
    max_sq = int(cfg(ctx, "planner", "max_subquestions", 5))
    user = (f"Research question: {state['question']}\n"
            f"Produce at most {max_sq} subquestions.")
    plan, usage = structured_call(ctx.llm, SYSTEM, user, ResearchPlan)
    plan.subquestions = plan.subquestions[:max_sq]
    ctx.tracer.write("plan", run_id=state["run_id"], plan=plan.model_dump())
    return {
        "plan": plan,
        "usage": add_usage(state, usage),
        "messages": [msg("planner", "supervisor", "plan", MessageType.TASK_RESULT,
                         {"subquestions": [s.question for s in plan.subquestions]})],
    }
