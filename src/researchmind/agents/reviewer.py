"""Critical Reviewer: deterministic checks + independent LLM review of claim support."""

from __future__ import annotations

from researchmind.agents.base import UNTRUSTED_NOTICE, RunContext, add_usage, cfg, msg
from researchmind.models.provider import structured_call
from researchmind.models.schemas import (
    EvidenceRecord,
    LLMReviewResult,
    MessageType,
    ReviewIssue,
    ReviewResult,
    Usage,
    VerificationStatus,
)
from researchmind.orchestration.state import ResearchState

SYSTEM = f"""You are an independent Critical Reviewer. For each claim, judge ONLY from its quoted
evidence passage whether the passage supports it: supported, partially_supported, unsupported
(passage does not establish it) or contradicted (passage says otherwise).
Also flag overgeneralisations, contradictions between claims, and important omissions.
Use issue severity "high" only for problems that would make the final report misleading.
{UNTRUSTED_NOTICE}"""

_SEVERITY = {"low": 0, "medium": 1, "high": 2}


_REJECTED = {VerificationStatus.UNSUPPORTED, VerificationStatus.CONTRADICTED}


def deterministic_checks(state: ResearchState, evidence: list[EvidenceRecord],
                         ctx: RunContext) -> list[ReviewIssue]:
    """Coverage + provenance checks. Run after verdicts so rejected claims don't count."""
    issues: list[ReviewIssue] = []
    plan = state["plan"]
    covered = {e.subquestion_id for e in evidence if e.verification_status not in _REJECTED}
    for sq in plan.subquestions if plan else []:
        if sq.id not in covered:
            issues.append(ReviewIssue(issue_type="omission", severity="high",
                                      subquestion_id=sq.id,
                                      description=f"No supported claims for subquestion: "
                                                  f"{sq.question}",
                                      suggested_action="Re-analyse with broader retrieval."))
    for e in evidence:
        if ctx.memory.get_chunk(e.chunk_id) is None:
            issues.append(ReviewIssue(claim_id=e.claim_id, issue_type="citation_error",
                                      severity="high", subquestion_id=e.subquestion_id,
                                      description="Cited chunk does not exist in shared memory."))
    return issues


def _claims_block(evidence: list[EvidenceRecord]) -> str:
    return "\n".join(
        f'<claim id="{e.claim_id}" kind="{e.kind}">{e.claim_text}</claim>\n'
        f"<passage chunk_id=\"{e.chunk_id}\">{e.evidence_text}</passage>" for e in evidence)


def run(state: ResearchState, ctx: RunContext) -> dict:
    evidence = [e.model_copy() for e in state.get("evidence") or []]
    issues: list[ReviewIssue] = []
    usage = add_usage(state, Usage())
    summary = ""
    if evidence:
        llm_out, u = structured_call(ctx.llm, SYSTEM, _claims_block(evidence), LLMReviewResult)
        usage = usage.add(u)
        summary = llm_out.summary
        verdicts = {v.claim_id: v for v in llm_out.claim_verdicts}
        sq_of = {e.claim_id: e.subquestion_id for e in evidence}
        for e in evidence:
            v = verdicts.get(e.claim_id)
            e.verification_status = (VerificationStatus(v.status) if v
                                     else VerificationStatus.UNVERIFIED)
            if v and v.status in ("unsupported", "contradicted"):
                issues.append(ReviewIssue(claim_id=e.claim_id, issue_type="unsupported",
                                          severity="medium", subquestion_id=e.subquestion_id,
                                          description=v.rationale or f"Claim {v.status}"))
        for i in llm_out.issues:
            if i.claim_id in sq_of and not i.subquestion_id:
                i.subquestion_id = sq_of[i.claim_id]
            issues.append(i)
    issues = deterministic_checks(state, evidence, ctx) + issues
    block = _SEVERITY[cfg(ctx, "reviewer", "block_on_severity", "high")]
    blocking = [i for i in issues if _SEVERITY[i.severity] >= block]
    result = ReviewResult(issues=issues, requires_revision=bool(blocking), summary=summary)
    ctx.memory.add_evidence(state["run_id"], evidence)
    ctx.tracer.write("review", run_id=state["run_id"], n_issues=len(issues),
                     n_blocking=len(blocking),
                     statuses={s.value: sum(e.verification_status == s for e in evidence)
                               for s in VerificationStatus})
    return {
        "evidence": evidence,
        "review": result,
        "usage": usage,
        "messages": [msg("reviewer", "supervisor", "review", MessageType.REVIEW_FEEDBACK,
                         {"n_issues": len(issues), "requires_revision": result.requires_revision},
                         [i.claim_id for i in issues if i.claim_id])],
    }
