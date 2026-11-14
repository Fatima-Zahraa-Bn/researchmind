"""Strategy registry and the public ``run_research`` entry point."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from researchmind.agents.base import RunContext
from researchmind.experiments.single_agent import run_single_agent
from researchmind.models.schemas import Budget, new_id
from researchmind.orchestration.graph import build_hierarchical_graph
from researchmind.orchestration.state import ResearchState, initial_state

STRATEGIES = ("hierarchical", "single_agent")  # sequential/debate/adaptive: Phase 5


def run_research(question: str, ctx: RunContext, strategy: str = "hierarchical",
                 budget: Budget | None = None, output_dir: Path | None = None,
                 run_id: str | None = None) -> ResearchState:
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; available: {STRATEGIES}")
    budget = budget or Budget(**(ctx.agents_cfg.get("budget") or {}))
    run_id = run_id or new_id("run")
    state = initial_state(run_id, question, strategy, budget, time.time())
    ctx.tracer.write("run_start", run_id=run_id, question=question, strategy=strategy,
                     budget=budget.model_dump(), llm_model=ctx.llm.model,
                     embedder=ctx.retriever.embedder.name)
    if strategy == "single_agent":
        final = run_single_agent(state, ctx)
    else:
        graph = build_hierarchical_graph(ctx)
        final = graph.invoke(state, {"recursion_limit": 60})
    ctx.tracer.write("run_end", run_id=run_id, termination=final.get("termination_reason"),
                     usage=final["usage"].model_dump())
    if output_dir:
        save_outputs(final, output_dir)
    return final


def summarize(state: ResearchState) -> dict[str, Any]:
    ev = state.get("evidence") or []
    statuses: dict[str, int] = {}
    for e in ev:
        statuses[e.verification_status.value] = statuses.get(e.verification_status.value, 0) + 1
    report = state.get("report")
    return {
        "run_id": state["run_id"],
        "question": state["question"],
        "strategy": state.get("strategy"),
        "termination_reason": state.get("termination_reason"),
        "n_papers": len(state.get("papers") or []),
        "n_claims": len(ev),
        "claim_statuses": statuses,
        "n_cited_claims": len(report.cited_claim_ids) if report else 0,
        "revision_rounds": state.get("revision_count", 0),
        "usage": state["usage"].model_dump(),
        "elapsed_s": round(time.time() - state["started_at"], 2),
        "n_errors": len(state.get("errors") or []),
    }


def save_outputs(state: ResearchState, output_dir: Path) -> Path:
    run_dir = output_dir / state["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    if state.get("report"):
        (run_dir / "report.md").write_text(state["report"].markdown)
    (run_dir / "summary.json").write_text(json.dumps(summarize(state), indent=2))
    with (run_dir / "evidence.jsonl").open("w") as fh:
        for e in state.get("evidence") or []:
            fh.write(e.model_dump_json() + "\n")
    with (run_dir / "papers.jsonl").open("w") as fh:
        for p in state.get("papers") or []:
            fh.write(p.model_dump_json() + "\n")
    with (run_dir / "messages.jsonl").open("w") as fh:
        for m in state.get("messages") or []:
            fh.write(m.model_dump_json() + "\n")
    (run_dir / "errors.json").write_text(json.dumps(state.get("errors") or [], indent=2))
    return run_dir
