"""Hybrid retrieval: dense vectors (ChromaDB) + keyword search (BM25), fused with RRF.

Why hybrid?
  * Dense search finds paraphrases ("money for farmers" ~ "income support").
  * BM25 finds exact terms that embeddings blur: scheme names, variety codes
    like "RNR 15048", numbers, abbreviations like "PMFBY".
Reciprocal Rank Fusion (RRF) merges the two ranked lists using only ranks, so
the two very different score scales never need to be calibrated.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from .chunker import Chunk
from .embedder import Embedder

COLLECTION = "krishi_docs"
_TOKEN = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def rrf(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """score(d) = sum over lists of 1 / (k + rank). k=60 is the value from the
    original RRF paper (Cormack et al., 2009); it damps the weight of top ranks."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores


@dataclass
class Hit:
    chunk: Chunk
    score: float
    dense_rank: int | None
    bm25_rank: int | None


class HybridIndex:
    def __init__(self, index_dir: Path, embedder: Embedder | None = None):
        self.index_dir = Path(index_dir)
        self.embedder = embedder
        self.chunks: dict[str, Chunk] = {}
        self._bm25 = None
        self._bm25_ids: list[str] = []
        self._collection = None

    # ------------------------------------------------------------------ build
    def build(self, chunks: list[Chunk], batch: int = 256) -> None:
        import chromadb

        self.index_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(self.index_dir / "chroma"))
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass
        col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
        for i in range(0, len(chunks), batch):
            part = chunks[i:i + batch]
            vecs = self.embedder.embed_documents([c.text for c in part])
            col.add(ids=[c.id for c in part], embeddings=[v.tolist() for v in vecs],
                    documents=[c.text for c in part],
                    metadatas=[{"source": c.source, "page": c.page} for c in part])
        with open(self.index_dir / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
        self._load_chunks(chunks)
        self._collection = col

    # ------------------------------------------------------------------- load
    def load(self) -> "HybridIndex":
        path = self.index_dir / "chunks.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"No index at {self.index_dir}. Run: python scripts/ingest.py")
        with open(path, encoding="utf-8") as f:
            self._load_chunks([Chunk(**json.loads(line)) for line in f])
        if self.embedder is not None:
            import chromadb

            client = chromadb.PersistentClient(path=str(self.index_dir / "chroma"))
            self._collection = client.get_collection(COLLECTION)
        return self

    def _load_chunks(self, chunks: list[Chunk]) -> None:
        from rank_bm25 import BM25Okapi

        self.chunks = {c.id: c for c in chunks}
        self._bm25_ids = [c.id for c in chunks]
        self._bm25 = BM25Okapi([tokenize(c.text) for c in chunks]) if chunks else None

    @property
    def size(self) -> int:
        return len(self.chunks)

    @property
    def sources(self) -> list[str]:
        return sorted({c.source for c in self.chunks.values()})

    # ----------------------------------------------------------------- search
    def _dense(self, query: str, n: int) -> list[str]:
        if self._collection is None or self.embedder is None:
            return []
        vec = self.embedder.embed_query(query)
        res = self._collection.query(query_embeddings=[vec.tolist()], n_results=min(n, self.size))
        return res["ids"][0]

    def _keyword(self, query: str, n: int) -> list[str]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self._bm25_ids[i] for i in order[:n] if scores[i] > 0]

    def search(self, query: str, top_k: int = 5, candidates: int = 20) -> list[Hit]:
        if not self.chunks:
            return []
        dense = self._dense(query, candidates)
        keyword = self._keyword(query, candidates)
        fused = rrf([r for r in (dense, keyword) if r])
        best = sorted(fused, key=fused.get, reverse=True)[:top_k]
        return [Hit(self.chunks[i], round(fused[i], 5),
                    dense.index(i) + 1 if i in dense else None,
                    keyword.index(i) + 1 if i in keyword else None) for i in best]
