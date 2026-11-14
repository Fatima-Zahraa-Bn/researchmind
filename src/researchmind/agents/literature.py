"""Literature Researcher: run plan queries against real APIs, dedupe, rank, index.

Purely tool-driven (no LLM): every paper in the corpus comes from an API response.
"""

from __future__ import annotations

from researchmind.agents.base import RunContext, msg
from researchmind.models.schemas import MessageType, Paper
from researchmind.orchestration.state import ResearchState
from researchmind.retrieval.document_loader import deduplicate, rank


def collect(queries: list[str], question: str, ctx: RunContext) -> tuple[list[Paper], list[str]]:
    per_source = int(ctx.retrieval_cfg.get("max_results_per_source", 15))
    max_papers = int(ctx.retrieval_cfg.get("max_papers", 20))
    found: list[Paper] = []
    errors: list[str] = []
    for q in dict.fromkeys(queries):  # preserve order, drop duplicate queries
        papers, errs = ctx.literature.search(q, per_source)
        found.extend(papers)
        errors.extend(errs)
    ranked = rank(deduplicate(found), question)[:max_papers]
    ctx.retriever.index_papers(ranked)
    return ranked, errors


def run(state: ResearchState, ctx: RunContext) -> dict:
    plan = state["plan"]
    assert plan is not None
    queries = [q for sq in plan.subquestions for q in sq.search_queries]
    papers, errors = collect(queries, state["question"], ctx)
    with_text = sum(1 for p in papers if p.abstract)
    ctx.tracer.write("literature", run_id=state["run_id"], queries=queries,
                     n_papers=len(papers), n_with_text=with_text, errors=errors)
    return {
        "papers": papers,
        "errors": [f"literature: {e}" for e in errors],
        "messages": [msg("literature", "supervisor", "literature", MessageType.TASK_RESULT,
                         {"n_papers": len(papers), "n_with_abstract": with_text,
                          "chunks_indexed": len(ctx.retriever.store)})],
    }
