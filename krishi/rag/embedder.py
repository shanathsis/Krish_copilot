"""Text embeddings.

Groq does not offer an embeddings endpoint, so embeddings run locally with
sentence-transformers. multilingual-e5-small (~470 MB, 384-dim) supports
English, Telugu and Hindi in one vector space, so a Telugu question can match
an English document.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np


class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class E5Embedder:
    """E5 models expect 'query: ' / 'passage: ' prefixes; skipping them hurts recall."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self.model.encode([f"passage: {t}" for t in texts], batch_size=32,
                                 normalize_embeddings=True, show_progress_bar=len(texts) > 64)

    def embed_query(self, text: str) -> np.ndarray:
        return self.model.encode([f"query: {text}"], normalize_embeddings=True)[0]
