from researchmind.agents import supervisor
from researchmind.agents.base import msg
from researchmind.models.schemas import Budget, MessageType, VerificationStatus
from researchmind.orchestration.coordination import run_research, summarize
from tests.conftest import default_handlers


def test_hierarchical_end_to_end(make_ctx, tmp_path):
    ctx = make_ctx()
    state = run_research("How do VLA models compare with modular pipelines?", ctx,
                         output_dir=tmp_path)
    assert state["termination_reason"] == "completed"
    report = state["report"]
    assert report is not None and report.cited_claim_ids
    md = report.markdown
    # every reference is a real retrieved paper; bogus/fabricated citations removed
    assert "[C:" not in md and "claim_bogus" not in md
    assert "10.0000/test.1" in md or "10.0000/test.2" in md
    assert "## Evidence appendix" in md
    # fabricated chunk citation was dropped by the analyst, not passed downstream
    assert any("unknown chunk ids" in e for e in state["errors"])
    assert all(e.chunk_id != "nope:0" for e in state["evidence"])
    assert ctx.llm.calls[0] == "Research Planner"
    assert (tmp_path / state["run_id"] / "report.md").exists()
    s = summarize(state)
    assert s["n_papers"] == 3 and s["usage"]["llm_calls"] == len(ctx.llm.calls)


def test_revision_loop_is_bounded_and_targeted(make_ctx):
    handlers, counter = default_handlers(fail_first_review=True)
    ctx = make_ctx(handlers=handlers)
    state = run_research("q", ctx)
    assert state["revision_count"] == 1
    assert counter["reviews"] == 2
    assert any(m.message_type == MessageType.REVISION_REQUEST for m in state["messages"])
    assert state["report"] is not None


def test_revision_never_exceeds_max(make_ctx):
    handlers, _ = default_handlers(review_status="unsupported")
    # every claim unsupported -> omission issues each round
    ctx = make_ctx(handlers=handlers)
    state = run_research("q", ctx, budget=Budget(max_revisions=2))
    assert state["revision_count"] == 2
    # unsupported claims are excluded from the report
    assert not state["report"].cited_claim_ids
    assert all(e.verification_status == VerificationStatus.UNSUPPORTED
               for e in state["evidence"])


def test_budget_stops_run(make_ctx):
    ctx = make_ctx()
    state = run_research("q", ctx, budget=Budget(max_llm_calls=1))
    # planner used the only call; with no evidence the supervisor stops without synthesis
    assert state["report"] is None
    assert state["termination_reason"] == "max_llm_calls"


def test_source_outage_terminates_cleanly(make_ctx):
    ctx = make_ctx(fail_source=True)
    state = run_research("q", ctx)
    assert state["termination_reason"] == "no_papers_retrieved"
    assert any("simulated outage" in e for e in state["errors"])


def test_agent_failure_is_contained(make_ctx):
    handlers, _ = default_handlers()
    handlers["Research Planner"] = lambda u, m: "not json at all"
    ctx = make_ctx(handlers=handlers)
    state = run_research("q", ctx)
    assert state.get("report") is None
    fails = [m for m in state["messages"] if m.message_type == MessageType.TASK_FAILURE]
    assert len(fails) == 2  # retried once, then stopped


def test_single_agent_baseline_uses_same_tools(make_ctx):
    def single(user, _):
        import re
        ids = re.findall(r'chunk_id="([^"]+)"', user)
        return {"claims": [{"claim_text": "c1", "chunk_ids": [ids[0]]},
                           {"claim_text": "fake", "chunk_ids": ["x:y"]},
                           {"claim_text": "c3", "chunk_ids": [ids[-1]]}],
                "report": {"title": "Baseline", "abstract": "A [C:1] [C:2] [C:3]",
                           "sections": [{"heading": "Body", "body": "B [C:3]"}]}}
    ctx = make_ctx(handlers={"working alone": single})
    state = run_research("vision language action", ctx, strategy="single_agent")
    assert state["report"].strategy == "single_agent"
    assert len(state["evidence"]) == 2 and len(state["report"].cited_claim_ids) == 2
    assert ctx.llm.calls == ["working alone"]


def test_supervisor_routing_table():
    from researchmind.models.schemas import ResearchPlan, ReviewResult
    plan = ResearchPlan(domain="d", subquestions=[{"question": "q", "search_queries": ["x"]}])
    base = {"budget": Budget(), "started_at": 1e12, "messages": [], "errors": []}
    assert supervisor.decide({**base, "plan": None})[0] == "planner"
    assert supervisor.decide({**base, "plan": plan, "papers": []})[0] == "literature"
    s = {**base, "plan": plan, "review": ReviewResult(requires_revision=False)}
    from tests.fakes import make_paper
    s["papers"] = [make_paper(1, "t", "a")]
    s["messages"] = [msg("analyst", "supervisor", "a", MessageType.TASK_RESULT)]
    assert supervisor.decide(s)[0] == "synthesis"
