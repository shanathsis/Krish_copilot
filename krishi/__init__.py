"""Krishi Copilot: a multilingual RAG + tool-calling assistant for Indian agriculture."""
from __future__ import annotations

from pathlib import Path

from .agent import Agent, AgentResult
from .config import Settings, get_settings

__all__ = ["Agent", "AgentResult", "Settings", "get_settings", "build_agent"]


def build_agent(settings: Settings | None = None, llm=None, with_embeddings: bool = True,
                http_get=None) -> Agent:
    """Wire everything together. Pieces that are missing degrade gracefully:
    no index -> knowledge tool says the KB is empty; no embedding model -> BM25 only."""
    from .rag.store import HybridIndex
    from .tools import AgriPredict, make_knowledge_tool, make_weather_tool

    s = settings or get_settings()
    if llm is None:
        from .llm import GroqChat

        llm = GroqChat(s.model, temperature=s.temperature, reasoning_effort=s.reasoning_effort)

    index = None
    if (Path(s.index_dir) / "chunks.jsonl").exists():
        embedder = None
        if with_embeddings:
            from .rag.embedder import E5Embedder

            embedder = E5Embedder(s.embed_model)
        index = HybridIndex(s.index_dir, embedder).load()

    tools = [make_knowledge_tool(index, s.top_k, s.candidates_per_retriever)]
    tools.append(make_weather_tool(http_get) if http_get else make_weather_tool())
    if Path(s.bundle_path).exists():
        tools.extend(AgriPredict.load(s.bundle_path).tools())
    return Agent(llm, tools, s)
