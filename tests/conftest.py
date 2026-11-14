from __future__ import annotations

import pytest

from researchmind.agents.base import RunContext
from researchmind.memory.shared_memory import SharedMemory
from researchmind.retrieval.embeddings import HashingEmbedder
from researchmind.retrieval.retriever import Retriever
from researchmind.tools.literature import LiteratureSearch
from tests.fakes import FakeSource, ScriptedLLM, chunk_ids_in, claim_ids_in, make_paper

PAPERS = [
    make_paper(1, "Vision language action models for robot manipulation",
               "We train a vision language action model that maps images and instructions "
               "directly to robot actions and evaluate generalization to unseen objects.",
               doi="10.0000/test.1"),
    make_paper(2, "Modular perception planning and control pipeline",
               "A modular pipeline with separate perception, planning and control modules is "
               "evaluated on manipulation tasks and offers interpretability.",
               doi="10.0000/test.2"),
    make_paper(3, "Metadata only paper without abstract", None, doi="10.0000/test.3"),
]


def default_handlers(review_status: str = "supported", fail_first_review: bool = False):
    state = {"reviews": 0}

    def planner(user, _):
        return {"domain": "robotics", "key_concepts": ["VLA", "modular"],
                "subquestions": [
                    {"id": "sq_a", "question": "How do VLA models generalize?",
                     "search_queries": ["vision language action model"]},
                    {"id": "sq_b", "question": "What are modular pipeline strengths?",
                     "search_queries": ["modular perception planning control"]}],
                "complexity": "medium"}

    def analyst(user, _):
        ids = chunk_ids_in(user)
        return {"claims": [{"claim_text": f"Claim from {ids[0]}", "chunk_ids": [ids[0]]},
                           {"claim_text": "Fabricated claim", "chunk_ids": ["nope:0"]}],
                "evidence_gaps": []}

    def reviewer(user, _):
        state["reviews"] += 1
        ids = claim_ids_in(user)
        if fail_first_review and state["reviews"] == 1:
            return {"claim_verdicts": [{"claim_id": i, "status": "unsupported",
                                        "rationale": "not shown"} for i in ids],
                    "issues": [{"claim_id": ids[0], "issue_type": "unsupported",
                                "severity": "high", "description": "weak"}]}
        return {"claim_verdicts": [{"claim_id": i, "status": review_status} for i in ids],
                "issues": [], "summary": "ok"}

    def synthesis(user, _):
        ids = re.findall(r"\[C:([A-Za-z0-9_]+)\]", user)
        cites = " ".join(f"[C:{i}]" for i in ids)
        return {"title": "Test report", "abstract": f"Summary {cites}",
                "sections": [{"heading": "Literature synthesis",
                              "body": f"Findings {cites} and a bogus one [C:claim_bogus]."}],
                "limitations": ["Small corpus"]}

    import re
    return {"Research Planner": planner, "Scientific Analyst": analyst,
            "Critical Reviewer": reviewer, "Scientific Synthesizer": synthesis}, state


@pytest.fixture
def make_ctx():
    def _make(handlers=None, papers=None, fail_source=False, agents_cfg=None):
        if handlers is None:
            handlers, _ = default_handlers()
        llm = ScriptedLLM(handlers)
        memory = SharedMemory(":memory:")
        retriever = Retriever(HashingEmbedder(256), memory, chunk_size=50, overlap=10)
        source = FakeSource(PAPERS if papers is None else papers, fail=fail_source)
        return RunContext(llm=llm, retriever=retriever,
                          literature=LiteratureSearch({"fake": source}), memory=memory,
                          agents_cfg=agents_cfg or {"budget": {"max_llm_calls": 40}},
                          retrieval_cfg={"max_papers": 10, "max_results_per_source": 10})
    return _make
