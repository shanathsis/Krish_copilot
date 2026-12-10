"""Central settings. Every value can be overridden with an environment variable."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


@dataclass(frozen=True)
class Settings:
    # LLM (Groq). gpt-oss-120b is the strongest model on Groq's free tier as of Dec 2026;
    # Llama 3.x on Groq is Enterprise-only now. Any Groq chat model with tool use works.
    model: str = field(default_factory=lambda: _env("KRISHI_MODEL", "openai/gpt-oss-120b"))
    judge_model: str = field(default_factory=lambda: _env("KRISHI_JUDGE_MODEL", "openai/gpt-oss-20b"))
    reasoning_effort: str = field(default_factory=lambda: _env("KRISHI_REASONING_EFFORT", "medium"))
    temperature: float = 0.2

    # Retrieval
    embed_model: str = field(default_factory=lambda: _env("KRISHI_EMBED_MODEL", "intfloat/multilingual-e5-small"))
    chunk_chars: int = 900
    chunk_overlap: int = 150
    top_k: int = 5
    candidates_per_retriever: int = 20  # each retriever's shortlist before fusion

    # Agent
    max_steps: int = 6           # max LLM calls per question (stops runaway tool loops)
    max_tool_output_chars: int = 6000
    history_turns: int = 4       # previous Q/A pairs sent with each question

    # Paths
    docs_dir: Path = ROOT / "data" / "docs"
    index_dir: Path = ROOT / "artifacts" / "index"
    bundle_path: Path = ROOT / "artifacts" / "agripredict_bundle.joblib"


def get_settings() -> Settings:
    return Settings()
