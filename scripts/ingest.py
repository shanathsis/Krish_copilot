"""Build the search index from the documents in data/docs/.

    python scripts/ingest.py

Loads PDFs/TXT/MD/HTML -> splits into overlapping chunks -> embeds with
multilingual-e5-small -> stores vectors in ChromaDB and chunk text for BM25.
Re-run whenever you add or remove documents (the index is rebuilt from scratch).
"""
from __future__ import annotations

import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from krishi.config import get_settings  # noqa: E402
from krishi.rag.chunker import chunk_pages  # noqa: E402
from krishi.rag.embedder import E5Embedder  # noqa: E402
from krishi.rag.loader import load_directory  # noqa: E402
from krishi.rag.store import HybridIndex  # noqa: E402


def main() -> None:
    s = get_settings()
    pages, warnings = load_directory(s.docs_dir)
    for w in warnings:
        print(f"WARNING  {w}")
    if not pages:
        sys.exit(f"No readable documents in {s.docs_dir}. See data/SOURCES.md for what to download.")

    chunks = chunk_pages(pages, s.chunk_chars, s.chunk_overlap)
    per_doc = Counter(c.source for c in chunks)
    print(f"{len(pages)} pages -> {len(chunks)} chunks")
    for doc, n in per_doc.most_common():
        print(f"  {n:5d}  {doc}")

    t = time.time()
    print(f"Embedding with {s.embed_model} (first run downloads the model) ...")
    HybridIndex(s.index_dir, E5Embedder(s.embed_model)).build(chunks)
    print(f"Index written to {s.index_dir} in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
