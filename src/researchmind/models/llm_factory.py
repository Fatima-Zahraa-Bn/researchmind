"""Build an LLM provider from configs/models.yaml."""

from __future__ import annotations

from typing import Any

from researchmind.models.provider import LLMProvider, OllamaProvider, OpenAICompatibleProvider
from researchmind.utils.exceptions import ConfigError

_COMMON = ("model", "temperature", "max_tokens", "timeout_s",
           "price_input_per_mtok", "price_output_per_mtok")


def build_provider(models_cfg: dict[str, Any], name: str | None = None) -> LLMProvider:
    name = name or models_cfg.get("default_provider") or "ollama"
    providers = models_cfg.get("providers", {})
    if name not in providers:
        raise ConfigError(f"Unknown provider '{name}'. Available: {sorted(providers)}")
    cfg = providers[name]
    common = {k: cfg[k] for k in _COMMON if k in cfg and cfg[k] not in ("", None)}
    for k in ("temperature", "timeout_s", "price_input_per_mtok", "price_output_per_mtok"):
        if k in common:
            common[k] = float(common[k])
    if "max_tokens" in common:
        common["max_tokens"] = int(common["max_tokens"])
    kind = cfg.get("kind")
    if kind == "openai_compatible":
        if not cfg.get("api_key") and "api.openai.com" in str(cfg.get("base_url", "")):
            raise ConfigError("OPENAI_API_KEY is not set (see .env.example)")
        return OpenAICompatibleProvider(base_url=cfg["base_url"], api_key=cfg.get("api_key", ""),
                                        **common)
    if kind == "ollama":
        return OllamaProvider(base_url=cfg["base_url"], **common)
    raise ConfigError(f"Unknown provider kind '{kind}' for '{name}'")
