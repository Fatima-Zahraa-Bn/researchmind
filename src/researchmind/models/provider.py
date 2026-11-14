"""LLM provider abstraction with validated structured output.

Providers expose one primitive, ``complete(messages)``. Structured output is implemented once,
on top of it, by asking for JSON, extracting it, validating it with Pydantic and retrying with
the validation error fed back to the model. This keeps OpenAI-compatible APIs and local Ollama
models interchangeable.
"""

from __future__ import annotations

import json
import re
import time
from abc import ABC, abstractmethod
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from researchmind.models.schemas import Usage
from researchmind.utils.exceptions import LLMError, StructuredOutputError
from researchmind.utils.logging import get_logger

log = get_logger("llm")

T = TypeVar("T", bound=BaseModel)
Message = dict[str, str]  # {"role": "system"|"user"|"assistant", "content": str}


class LLMResponse(BaseModel):
    text: str
    usage: Usage
    model: str


class LLMProvider(ABC):
    """Base class. Subclasses implement ``_raw_complete``."""

    name: str = "base"

    def __init__(
        self,
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        timeout_s: float = 120,
        price_input_per_mtok: float = 0.0,
        price_output_per_mtok: float = 0.0,
        max_retries: int = 2,
    ):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.price_in = price_input_per_mtok
        self.price_out = price_output_per_mtok
        self.max_retries = max_retries

    @abstractmethod
    def _raw_complete(self, messages: list[Message], json_mode: bool) -> tuple[str, int, int]:
        """Return (text, input_tokens, output_tokens)."""

    def complete(self, messages: list[Message], json_mode: bool = False) -> LLMResponse:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                text, tin, tout = self._raw_complete(messages, json_mode)
                cost = (tin * self.price_in + tout * self.price_out) / 1_000_000
                return LLMResponse(
                    text=text,
                    model=self.model,
                    usage=Usage(llm_calls=1, input_tokens=tin, output_tokens=tout,
                                estimated_cost_usd=cost),
                )
            except (httpx.HTTPError, KeyError, ValueError) as exc:
                last_exc = exc
                log.warning("llm call failed", extra={"data": {"attempt": attempt, "err": str(exc)}})
                time.sleep(min(2**attempt, 8))
        raise LLMError(f"{self.name} call failed after retries: {last_exc}")


def extract_json(text: str) -> Any:
    """Extract the first JSON object from model text (handles ```json fences and chatter)."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else None
    if candidate is None:
        start = text.find("{")
        if start == -1:
            raise ValueError("no JSON object in output")
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start : i + 1]
                    break
        if candidate is None:
            raise ValueError("unterminated JSON object in output")
    return json.loads(candidate)


def structured_call(
    provider: LLMProvider,
    system: str,
    user: str,
    schema: type[T],
    max_attempts: int = 3,
) -> tuple[T, Usage]:
    """Call the LLM and return an instance of ``schema`` plus accumulated usage."""
    schema_json = json.dumps(schema.model_json_schema())
    messages: list[Message] = [
        {"role": "system", "content": f"{system}\n\nRespond ONLY with one JSON object that "
                                       f"validates against this JSON Schema:\n{schema_json}"},
        {"role": "user", "content": user},
    ]
    usage = Usage()
    last_err = ""
    for _ in range(max_attempts):
        resp = provider.complete(messages, json_mode=True)
        usage = usage.add(resp.usage)
        try:
            return schema.model_validate(extract_json(resp.text)), usage
        except (ValueError, ValidationError) as exc:
            last_err = str(exc)[:1500]
            messages = messages + [
                {"role": "assistant", "content": resp.text},
                {"role": "user", "content": f"Your output was invalid: {last_err}\n"
                                            "Return only the corrected JSON object."},
            ]
    raise StructuredOutputError(f"{schema.__name__}: could not obtain valid output: {last_err}")


class OpenAICompatibleProvider(LLMProvider):
    name = "openai_compatible"

    def __init__(self, base_url: str, api_key: str, **kw: Any):
        super().__init__(**kw)
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def _raw_complete(self, messages: list[Message], json_mode: bool) -> tuple[str, int, int]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        r = httpx.post(f"{self.base_url}/chat/completions", json=body, headers=headers,
                       timeout=self.timeout_s)
        if r.status_code == 400 and json_mode:
            body.pop("response_format")  # some compatible servers reject it
            r = httpx.post(f"{self.base_url}/chat/completions", json=body, headers=headers,
                           timeout=self.timeout_s)
        r.raise_for_status()
        data = r.json()
        usage = data.get("usage") or {}
        return (data["choices"][0]["message"]["content"] or "",
                int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0)))


class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(self, base_url: str, **kw: Any):
        super().__init__(**kw)
        self.base_url = base_url.rstrip("/")

    def _raw_complete(self, messages: list[Message], json_mode: bool) -> tuple[str, int, int]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": self.temperature, "num_predict": self.max_tokens},
        }
        if json_mode:
            body["format"] = "json"
        r = httpx.post(f"{self.base_url}/api/chat", json=body, timeout=self.timeout_s)
        r.raise_for_status()
        data = r.json()
        return (data["message"]["content"], int(data.get("prompt_eval_count", 0)),
                int(data.get("eval_count", 0)))
