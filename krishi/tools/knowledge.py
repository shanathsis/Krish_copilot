"""search_knowledge_base: retrieval over the ingested agricultural documents."""
from __future__ import annotations

from ..rag.store import HybridIndex
from .base import Tool, ToolInputError, TurnContext


def make_knowledge_tool(index: HybridIndex | None, top_k: int = 5, candidates: int = 20) -> Tool:
    def search_knowledge_base(query: str, ctx: TurnContext, top_k_override: int | None = None) -> dict:
        if not query or not query.strip():
            raise ToolInputError("query must be a non-empty string")
        if index is None or index.size == 0:
            return {"results": [], "note": "The knowledge base is empty. Tell the user that "
                    "document answers are unavailable until documents are ingested."}
        hits = index.search(query, top_k=top_k_override or top_k, candidates=candidates)
        results = []
        for h in hits:
            ref = ctx.register_source(h.chunk.id, h.chunk.source, h.chunk.page, h.chunk.text)
            results.append({"ref": ref, "source": h.chunk.source, "page": h.chunk.page,
                            "text": h.chunk.text})
        return {"results": results,
                "note": "Cite facts with their ref in square brackets, e.g. [S1]. "
                        "If none of these passages answer the question, say so."}

    return Tool(
        name="search_knowledge_base",
        description=(
            "Search official agricultural documents: government scheme guidelines "
            "(PM-KISAN, PMFBY crop insurance), crop production guides, pest and disease "
            "management, recommended varieties. Use for any factual question about "
            "schemes, eligibility, cultivation practices or crop protection. "
            "Write the query in English with specific keywords, even if the user wrote "
            "in Telugu or Hindi. Call it again with a different query if results are weak."),
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "English search query with key terms"},
                "top_k_override": {"type": "integer", "minimum": 1, "maximum": 10,
                                   "description": "Optional number of passages (default 5)"},
            },
            "required": ["query"],
        },
        fn=search_knowledge_base,
        needs_context=True,
    )
