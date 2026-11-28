"""Configuration management for AI Analyst Crew.

Loads settings from environment variables (and `.env` via python-dotenv) with
sensible laptop-friendly defaults for free-tier LLM providers and offline mock mode.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# Provider defaults: all real providers use the OpenAI-compatible Chat Completions API.
PROVIDER_DEFAULTS: dict[str, dict[str, str | None]] = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "llama-3.3-70b-versatile",
        "api_key_env": "GROQ_API_KEY",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "default_model": "gemini-2.5-flash",
        "api_key_env": "GEMINI_API_KEY",
    },
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "default_model": "qwen2.5:3b",
        "api_key_env": None,
    },
    "mock": {
        "base_url": "",
        "default_model": "mock-analyst-v1",
        "api_key_env": None,
    },
}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for a pipeline run or server instance."""

    llm_provider: str = "groq"
    llm_model: str = ""
    groq_api_key: str = ""
    gemini_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434/v1"

    max_questions: int = 5
    search_results: int = 4
    research_workers: int = 4
    max_revisions: int = 2
    pass_threshold: float = 7.0

    llm_max_retries: int = 3
    llm_timeout_seconds: float = 30.0
    token_budget: int = 60000

    price_in_per_m: float = 0.0
    price_out_per_m: float = 0.0

    runs_dir: Path = Path("runs")

    def __post_init__(self) -> None:
        provider = self.llm_provider.strip().lower()
        if provider not in PROVIDER_DEFAULTS:
            valid = ", ".join(sorted(PROVIDER_DEFAULTS))
            raise ValueError(
                f"Unsupported LLM_PROVIDER '{self.llm_provider}'. Choose one of: {valid}"
            )
        object.__setattr__(self, "llm_provider", provider)
        if not self.llm_model.strip():
            default_model = PROVIDER_DEFAULTS[provider]["default_model"] or ""
            object.__setattr__(self, "llm_model", default_model)

    @classmethod
    def from_env(
        cls,
        provider: str | None = None,
        model: str | None = None,
        dotenv_path: str | Path | None = None,
        **overrides: Any,
    ) -> Settings:
        """Build Settings from `.env` + process environment + explicit overrides."""
        load_dotenv(dotenv_path=dotenv_path, override=False)

        resolved_provider = (provider or os.getenv("LLM_PROVIDER") or "groq").strip().lower()
        resolved_model = (model if model is not None else os.getenv("LLM_MODEL", "")).strip()

        kwargs: dict[str, Any] = {
            "llm_provider": resolved_provider,
            "llm_model": resolved_model,
            "groq_api_key": os.getenv("GROQ_API_KEY", "").strip(),
            "gemini_api_key": os.getenv("GEMINI_API_KEY", "").strip(),
            "ollama_base_url": os.getenv(
                "OLLAMA_BASE_URL", "http://localhost:11434/v1"
            ).strip(),
            "max_questions": _env_int("MAX_QUESTIONS", 5),
            "search_results": _env_int("SEARCH_RESULTS", 4),
            "research_workers": _env_int("RESEARCH_WORKERS", 4),
            "max_revisions": _env_int("MAX_REVISIONS", 2),
            "pass_threshold": _env_float("PASS_THRESHOLD", 7.0),
            "llm_max_retries": _env_int("LLM_MAX_RETRIES", 3),
            "llm_timeout_seconds": _env_float("LLM_TIMEOUT_SECONDS", 30.0),
            "token_budget": _env_int("TOKEN_BUDGET", 60000),
            "price_in_per_m": _env_float("PRICE_IN_PER_M", 0.0),
            "price_out_per_m": _env_float("PRICE_OUT_PER_M", 0.0),
            "runs_dir": Path(os.getenv("RUNS_DIR", "runs")),
        }
        kwargs.update(overrides)
        return cls(**kwargs)

    @property
    def base_url(self) -> str:
        """OpenAI-compatible base URL for the active provider."""
        if self.llm_provider == "ollama":
            return self.ollama_base_url
        return PROVIDER_DEFAULTS[self.llm_provider]["base_url"] or ""

    @property
    def api_key(self) -> str:
        """Resolve and validate the API key for the active provider."""
        if self.llm_provider == "mock":
            return "mock-key"
        if self.llm_provider == "ollama":
            return "ollama"
        if self.llm_provider == "groq":
            if not self.groq_api_key:
                raise ValueError(
                    "GROQ_API_KEY is not set. Add it to your .env file or use LLM_PROVIDER=mock."
                )
            return self.groq_api_key
        if self.llm_provider == "gemini":
            if not self.gemini_api_key:
                raise ValueError(
                    "GEMINI_API_KEY is not set. Add it to your .env file or use LLM_PROVIDER=mock."
                )
            return self.gemini_api_key
        raise ValueError(f"Unsupported provider: {self.llm_provider}")
