"""YAML configuration loading with ${VAR} / ${VAR:-default} environment expansion."""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from researchmind.utils.exceptions import ConfigError

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def config_dir() -> Path:
    return Path(os.environ.get("RESEARCHMIND_CONFIG_DIR", PROJECT_ROOT / "configs"))


def load_dotenv(path: Path | None = None) -> None:
    """Minimal .env loader (does not override variables already set)."""
    path = path or PROJECT_ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def expand_env(value: Any) -> Any:
    """Recursively expand ${VAR} and ${VAR:-default} in strings."""
    if isinstance(value, str):
        def repl(m: re.Match[str]) -> str:
            return os.environ.get(m.group(1)) or (m.group(2) or "")
        return _ENV_PATTERN.sub(repl, value)
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    return value


def load_yaml(name: str) -> dict[str, Any]:
    """Load configs/<name>.yaml with environment expansion."""
    path = config_dir() / f"{name}.yaml"
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")
    with path.open() as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"Config {path} must be a mapping")
    return expand_env(data)


@lru_cache(maxsize=1)
def load_all() -> dict[str, dict[str, Any]]:
    load_dotenv()
    return {name: load_yaml(name) for name in ("models", "retrieval", "agents", "experiments")}
