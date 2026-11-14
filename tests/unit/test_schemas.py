import pytest
from pydantic import ValidationError

from researchmind.models.schemas import (
    AgentMessage,
    MessageType,
    Paper,
    ResearchPlan,
    Usage,
)


def test_agent_message_defaults():
    m = AgentMessage(sender="a", receiver="b", task_id="t", message_type="TASK_RESULT")
    assert m.message_type is MessageType.TASK_RESULT
    assert m.message_id.startswith("msg_") and m.timestamp.tzinfo is not None


def test_agent_message_rejects_unknown_type():
    with pytest.raises(ValidationError):
        AgentMessage(sender="a", receiver="b", task_id="t", message_type="CHAT")


def test_plan_requires_subquestions_with_queries():
    with pytest.raises(ValidationError):
        ResearchPlan(domain="x", subquestions=[])
    with pytest.raises(ValidationError):
        ResearchPlan(domain="x", subquestions=[{"question": "q", "search_queries": []}])


def test_doi_normalisation_and_stable_ids():
    p = Paper(paper_id="x", title="T", doi="https://doi.org/10.1/ABC")
    assert p.doi == "10.1/abc"
    assert Paper.make_id("10.1/abc", None, "T") == Paper.make_id("10.1/abc", "2401.1", "Other")
    assert Paper.make_id(None, None, "Hello,  World!") == Paper.make_id(None, None, "hello world")


def test_usage_add():
    u = Usage(llm_calls=1, input_tokens=10).add(Usage(llm_calls=2, output_tokens=5))
    assert (u.llm_calls, u.input_tokens, u.output_tokens) == (3, 10, 5)
