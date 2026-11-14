"""Scientific Synthesizer + report rendering with claim-level traceability.

The LLM writes prose citing claims as [C:<claim_id>]. Rendering then:
* drops citations to unknown or rejected claims (and records them),
* replaces citations with numbered references to real papers,
* appends an evidence appendix quoting the exact passage behind every cited claim.
"""

from __future__ import annotations

import re

from researchmind.agents.base import RunContext, add_usage, cfg, msg
from researchmind.models.provider import structured_call
from researchmind.models.schemas import (
    EvidenceRecord,
    LLMReport,
    MessageType,
    Paper,
    ResearchReport,
    VerificationStatus,
)
from researchmind.orchestration.state import ResearchState

SYSTEM = """You are the Scientific Synthesizer. Write a concise, evidence-grounded literature
report answering the research question using ONLY the claims provided.
- Cite every factual statement with the claim id in the form [C:<claim_id>].
- Include sections: Background, Literature synthesis (organised by subquestion), Comparison,
  Contradictory or missing evidence, Conclusion.
- Clearly separate reported findings from your interpretation, and state where evidence is
  absent. Do not introduce facts, numbers or papers that are not in the claims."""

CITE = re.compile(r"\[C:([A-Za-z0-9_\-]+)\]")
USABLE = {VerificationStatus.SUPPORTED, VerificationStatus.PARTIALLY_SUPPORTED,
          VerificationStatus.UNVERIFIED}


def usable_claims(evidence: list[EvidenceRecord]) -> list[EvidenceRecord]:
    return [e for e in evidence if e.verification_status in USABLE]


def _fmt_ref(n: int, p: Paper) -> str:
    authors = ", ".join(p.authors[:3]) + (" et al." if len(p.authors) > 3 else "")
    ident = f"https://doi.org/{p.doi}" if p.doi else (p.url or "")
    return f"[{n}] {authors or 'Unknown authors'} ({p.year or 'n.d.'}). {p.title}. " \
           f"{p.venue or ''}. {ident}".replace(" . ", " ")


def render_report(question: str, strategy: str, llm_report: LLMReport,
                  evidence: list[EvidenceRecord], papers: dict[str, Paper],
                  plan_summary: str = "", search_summary: str = ""
                  ) -> tuple[ResearchReport, list[str]]:
    claims = {e.claim_id: e for e in usable_claims(evidence)}
    ref_num: dict[str, int] = {}
    cited: list[str] = []
    invalid: list[str] = []

    def replace(m: re.Match[str]) -> str:
        cid = m.group(1)
        e = claims.get(cid)
        if e is None or e.paper_id not in papers:
            invalid.append(cid)
            return ""
        if cid not in cited:
            cited.append(cid)
        n = ref_num.setdefault(e.paper_id, len(ref_num) + 1)
        return f"[{n}]"

    def collapse(text: str) -> str:
        text = CITE.sub(replace, text)
        return re.sub(r"\](\s*)\[", r"],[", text).replace(" ,", ",")

    parts = [f"# {llm_report.title}", "", f"**Research question:** {question}  ",
             f"**Coordination strategy:** {strategy}", "", "## Abstract", "",
             collapse(llm_report.abstract), ""]
    if search_summary or plan_summary:
        parts += ["## Search methodology", "", plan_summary, "", search_summary, ""]
    for s in llm_report.sections:
        parts += [f"## {s.heading}", "", collapse(s.body), ""]
    if llm_report.limitations:
        parts += ["## Limitations", ""] + [f"- {collapse(x)}" for x in llm_report.limitations]
        parts += ["- Evidence is limited to retrieved abstracts/metadata; full texts were not "
                  "analysed in this version.", ""]
    parts += ["## References", ""]
    for pid, n in sorted(ref_num.items(), key=lambda kv: kv[1]):
        parts.append(_fmt_ref(n, papers[pid]))
    parts += ["", "## Evidence appendix", "",
              "| Claim | Status | Ref | Source passage (excerpt) |", "|---|---|---|---|"]
    for cid in cited:
        e = claims[cid]
        excerpt = e.evidence_text[:300].replace("|", "\\|")
        parts.append(f"| {e.claim_text.replace('|', '/')} | {e.verification_status.value} | "
                     f"[{ref_num[e.paper_id]}] | {excerpt}… |")
    report = ResearchReport(question=question, strategy=strategy, title=llm_report.title,
                            markdown="\n".join(parts), cited_claim_ids=cited,
                            references=[papers[p] for p in ref_num])
    return report, invalid


def run(state: ResearchState, ctx: RunContext) -> dict:
    evidence = state.get("evidence") or []
    plan = state["plan"]
    usable = usable_claims(evidence)
    max_words = int(cfg(ctx, "synthesis", "max_report_words", 2500))
    claims_txt = "\n".join(
        f"[C:{e.claim_id}] (subquestion {e.subquestion_id}, {e.kind}, "
        f"{e.verification_status.value}) {e.claim_text}" for e in usable) or "(no usable claims)"
    sq_txt = "\n".join(f"- {sq.id}: {sq.question}" for sq in plan.subquestions) if plan else ""
    user = (f"Research question: {state['question']}\nSubquestions:\n{sq_txt}\n\n"
            f"Claims:\n{claims_txt}\n\nKeep the report under {max_words} words.")
    llm_report, usage = structured_call(ctx.llm, SYSTEM, user, LLMReport)
    papers = {p.paper_id: p for p in state.get("papers") or []}
    rejected = len(evidence) - len(usable)
    plan_summary = ("Subquestions investigated:\n" + "\n".join(
        f"- {sq.question} (queries: {', '.join(sq.search_queries)})"
        for sq in plan.subquestions)) if plan else ""
    search_summary = (f"Sources: {', '.join(ctx.literature.sources)}. Papers retained after "
                      f"deduplication and ranking: {len(papers)}. Claims extracted: "
                      f"{len(evidence)}; excluded by review as unsupported/contradicted: "
                      f"{rejected}. Revision rounds: {state.get('revision_count', 0)}.")
    report, invalid = render_report(state["question"], state.get("strategy", "hierarchical"),
                                    llm_report, evidence, papers, plan_summary, search_summary)
    ctx.tracer.write("synthesis", run_id=state["run_id"], cited=len(report.cited_claim_ids),
                     invalid_citations=invalid)
    return {
        "report": report,
        "usage": add_usage(state, usage),
        "errors": [f"synthesis: dropped citation to unknown/rejected claim {c}" for c in invalid],
        "messages": [msg("synthesis", "supervisor", "synthesis", MessageType.TASK_COMPLETED,
                         {"title": report.title}, report.cited_claim_ids)],
    }
