import pytest
from pydantic import BaseModel

from researchmind.models.llm_factory import build_provider
from researchmind.models.provider import (
    OllamaProvider,
    OpenAICompatibleProvider,
    extract_json,
    structured_call,
)
from researchmind.utils.exceptions import ConfigError, StructuredOutputError
from tests.fakes import ScriptedLLM


class Out(BaseModel):
    answer: int


def test_extract_json_variants():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('Sure!\n```json\n{"a": {"b": "}"}}\n```') == {"a": {"b": "}"}}
    assert extract_json('noise {"a": "x{y"} trailing') == {"a": "x{y"}
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_structured_call_retries_with_feedback():
    replies = iter(['{"answer": "not a number"}', '{"answer": 42}'])
    llm = ScriptedLLM({"": lambda u, m: next(replies)})
    out, usage = structured_call(llm, "sys", "user", Out)
    assert out.answer == 42 and usage.llm_calls == 2


def test_structured_call_gives_up():
    llm = ScriptedLLM({"": lambda u, m: "nope"})
    with pytest.raises(StructuredOutputError):
        structured_call(llm, "sys", "user", Out, max_attempts=2)


def test_factory_builds_both_kinds():
    cfg = {"providers": {
        "o": {"kind": "openai_compatible", "base_url": "http://localhost:8000/v1",
              "api_key": "", "model": "m", "temperature": "0.1", "max_tokens": "100"},
        "l": {"kind": "ollama", "base_url": "http://localhost:11434", "model": "llama"}}}
    assert isinstance(build_provider(cfg, "o"), OpenAICompatibleProvider)
    assert isinstance(build_provider(cfg, "l"), OllamaProvider)
    with pytest.raises(ConfigError):
        build_provider(cfg, "missing")


def test_factory_requires_openai_key():
    cfg = {"providers": {"o": {"kind": "openai_compatible",
                               "base_url": "https://api.openai.com/v1", "api_key": "",
                               "model": "m"}}}
    with pytest.raises(ConfigError):
        build_provider(cfg, "o")
