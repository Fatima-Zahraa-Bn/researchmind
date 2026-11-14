"""Scientific Analyst: extract claims per subquestion, each linked to retrieved passages.

The LLM may only cite chunk ids it was shown. Claim evidence text is filled in by the system
from the chunk store, so quotes cannot be fabricated; claims citing unknown ids are dropped.
"""

from __future__ import annotations

from researchmind.agents.base import (
    UNTRUSTED_NOTICE,
    RunContext,
    add_usage,
    cfg,
    format_passages,
    msg,
)
from researchmind.models.provider import structured_call
from researchmind.models.schemas import (
    AnalystOutput,
    EvidenceRecord,
    LLMClaim,
    MessageType,
    RetrievedChunk,
    SubQuestion,
    Usage,
)
from researchmind.orchestration.state import ResearchState

SYSTEM = f"""You are the Scientific Analyst of a research team.
From the passages provided, extract factual claims that help answer the subquestion.
Rules:
- Every claim must cite one or more chunk_ids of passages that directly support it.
- Only state what the passages say. Mark claims that go beyond the text as kind="interpretation".
- Never invent numbers, datasets, methods or results that are not in the passages.
- If passages are insufficient, list what is missing under evidence_gaps.
{UNTRUSTED_NOTICE}"""


def claims_to_evidence(claims: list[LLMClaim], shown: list[RetrievedChunk],
                       subquestion_id: str | None) -> tuple[list[EvidenceRecord], list[str]]:
    by_id = {rc.chunk.chunk_id: rc.chunk for rc in shown}
    records: list[EvidenceRecord] = []
    dropped: list[str] = []
    for c in claims:
        valid = [cid for cid in c.chunk_ids if cid in by_id]
        if not valid:
            dropped.append(f"claim cites unknown chunk ids {c.chunk_ids}: {c.claim_text[:80]}")
            continue
        chunk = by_id[valid[0]]  # primary evidence; extra ids kept in later phases
        records.append(EvidenceRecord(claim_text=c.claim_text, paper_id=chunk.paper_id,
                                      chunk_id=chunk.chunk_id, evidence_text=chunk.text,
                                      subquestion_id=subquestion_id, kind=c.kind))
    return records, dropped


def analyse_subquestion(sq: SubQuestion, ctx: RunContext, k: int, feedback: str = ""
                        ) -> tuple[list[EvidenceRecord], list[str], Usage, list[str]]:
    query = f"{sq.question} {' '.join(sq.search_queries)}"
    shown = ctx.retriever.retrieve(query, k)
    if not shown:
        return [], [f"no passages retrieved for: {sq.question}"], Usage(), []
    user = (f"Subquestion: {sq.question}\nEvidence requirements: {sq.evidence_requirements}\n"
            + (f"Reviewer feedback to address:\n{feedback}\n" if feedback else "")
            + f"\nPassages:\n{format_passages(shown, ctx)}")
    out, usage = structured_call(ctx.llm, SYSTEM, user, AnalystOutput)
    records, dropped = claims_to_evidence(out.claims, shown, sq.id)
    return records, dropped, usage, out.evidence_gaps


def run(state: ResearchState, ctx: RunContext) -> dict:
    plan = state["plan"]
    assert plan is not None
    k = int(cfg(ctx, "analyst", "evidence_per_subquestion", 6))
    targets = set(state.get("revision_subquestions") or [])
    review = state.get("review")
    evidence = list(state.get("evidence") or [])
    if targets:  # revision: replace evidence for targeted subquestions only
        evidence = [e for e in evidence if e.subquestion_id not in targets]
    usage = add_usage(state, Usage())
    errors: list[str] = []
    gaps: dict[str, list[str]] = {}
    for sq in plan.subquestions:
        if targets and sq.id not in targets:
            continue
        feedback = ""
        if targets and review:
            feedback = "\n".join(f"- [{i.severity}] {i.issue_type}: {i.description}"
                                 for i in review.issues
                                 if i.subquestion_id in (sq.id, None))
        records, dropped, u, g = analyse_subquestion(sq, ctx, k, feedback)
        evidence.extend(records)
        usage = usage.add(u)
        errors.extend(f"analyst: {d}" for d in dropped)
        gaps[sq.id] = g
    ctx.memory.add_evidence(state["run_id"], evidence)
    ctx.tracer.write("analysis", run_id=state["run_id"], n_claims=len(evidence),
                     revision=bool(targets), dropped=len(errors))
    return {
        "evidence": evidence,
        "usage": usage,
        "errors": errors,
        "review": None,  # new evidence must be reviewed again
        "revision_subquestions": [],
        "messages": [msg("analyst", "supervisor", "analysis", MessageType.TASK_RESULT,
                         {"n_claims": len(evidence), "evidence_gaps": gaps},
                         [e.claim_id for e in evidence])],
    }
