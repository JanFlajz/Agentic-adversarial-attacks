"""Experiment configuration: configs/*.yaml, with LLM endpoint settings overridable from .env."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"
_ENV_OVERRIDES = {"base_url": "LLM_BASE_URL", "api_key": "LLM_API_KEY", "model": "LLM_MODEL"}


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Load a YAML config; LLM_BASE_URL, LLM_API_KEY and LLM_MODEL override the `llm` section."""
    load_dotenv(ROOT / ".env")
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    llm = cfg.setdefault("llm", {})
    for key, env in _ENV_OVERRIDES.items():
        if os.getenv(env):
            llm[key] = os.environ[env]
    return cfg


def resolve(path: str | Path) -> Path:
    """Resolve a path from the config relative to the repository root."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path
