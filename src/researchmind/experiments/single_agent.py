"""Strategy A: single-agent baseline with the SAME literature tools, corpus and retriever.

One LLM call reads the retrieved passages and writes claims + report. No planner, no review.
Differences in outcome versus multi-agent strategies are then attributable to coordination,
not to retrieval.
"""

from __future__ import annotations

import re
import time

from researchmind.agents.analyst import claims_to_evidence
from researchmind.agents.base import UNTRUSTED_NOTICE, RunContext, format_passages
from researchmind.agents.literature import collect
from researchmind.agents.synthesis import render_report
from researchmind.models.provider import structured_call
from researchmind.models.schemas import SingleAgentOutput, Usage
from researchmind.orchestration.state import ResearchState

SYSTEM = f"""You are a scientific research assistant working alone. Using ONLY the passages,
extract factual claims (each citing the chunk_ids that support it) and write a literature report
answering the question. In the report, cite claims as [C:<n>] where n is the 1-based index of
the claim in your claims list. Never invent facts, numbers or papers.
{UNTRUSTED_NOTICE}"""


def run_single_agent(state: ResearchState, ctx: RunContext) -> ResearchState:
    question = state["question"]
    k = int(ctx.retrieval_cfg.get("retrieval", {}).get("top_k", 8)) * 2
    papers, errors = collect([question], question, ctx)
    state["papers"] = papers
    state["errors"] = list(state.get("errors") or []) + [f"literature: {e}" for e in errors]
    shown = ctx.retriever.retrieve(question, k)
    if not shown:
        state["termination_reason"] = "no_accessible_text"
        return state
    user = f"Question: {question}\n\nPassages:\n{format_passages(shown, ctx)}"
    out, usage = structured_call(ctx.llm, SYSTEM, user, SingleAgentOutput)
    records, dropped = claims_to_evidence(out.claims, shown, None)
    # map positional citations [C:n] -> claim ids (only for claims that survived validation)
    idx_map: dict[str, str] = {}
    kept = iter(records)
    for i, c in enumerate(out.claims, start=1):
        if any(cid in {rc.chunk.chunk_id for rc in shown} for cid in c.chunk_ids):
            idx_map[str(i)] = next(kept).claim_id
    rep = out.report

    def remap(text: str) -> str:
        return re.sub(r"\[C:(\d+)\]", lambda m: f"[C:{idx_map.get(m.group(1), 'missing')}]", text)

    rep.abstract = remap(rep.abstract)
    for s in rep.sections:
        s.body = remap(s.body)
    report, invalid = render_report(
        question, "single_agent", rep, records, {p.paper_id: p for p in papers},
        search_summary=f"Single query search; papers retained: {len(papers)}; "
                       f"claims: {len(records)}.")
    ctx.memory.add_evidence(state["run_id"], records)
    state.update(evidence=records, report=report,
                 usage=(state.get("usage") or Usage()).add(usage),
                 termination_reason="completed")
    state["errors"] = state["errors"] + [f"single_agent: {d}" for d in dropped] + [
        f"single_agent: invalid citation {c}" for c in invalid]
    state["trace"] = [{"ts": time.time(), "node": "single_agent", "status": "ok"}]
    return state
