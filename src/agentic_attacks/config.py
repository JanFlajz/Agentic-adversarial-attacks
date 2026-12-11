"""Experiment configuration: configs/*.yaml, with LLM endpoint settings overridable from .env."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"
_ENV_OVERRIDES = {  # `llm` key: (environment variable, type)
    "base_url": ("LLM_BASE_URL", str),
    "api_key": ("LLM_API_KEY", str),
    "model": ("LLM_MODEL", str),
    "concurrency": ("LLM_CONCURRENCY", int),
}


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Load a YAML config; LLM_BASE_URL, LLM_API_KEY, LLM_MODEL and LLM_CONCURRENCY (from the
    environment or .env) override the `llm` section."""
    load_dotenv(ROOT / ".env")
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    llm = cfg.setdefault("llm", {})
    for key, (env, kind) in _ENV_OVERRIDES.items():
        if os.getenv(env):
            llm[key] = kind(os.environ[env])
    return cfg


def resolve(path: str | Path) -> Path:
    """Resolve a path from the config relative to the repository root."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def results_root() -> Path:
    """The results directory: resolve("results") by default, or RESULTS_DIR (env) when set, so
    a second backbone writes to its own tree (e.g. RESULTS_DIR=results_llama) instead of the
    run directories, grid report and answer cache of the default model. Keep it a path under
    the repository (the Metacentrum job copies it back by name)."""
    return resolve(os.getenv("RESULTS_DIR") or "results")
