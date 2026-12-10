"""Split pages into overlapping chunks that respect paragraph/sentence boundaries."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from .loader import Page

# Sentence ends: ". ", "? ", "! " plus the Devanagari danda "।" used in Hindi.
_SENT_SPLIT = re.compile(r"(?<=[.!?।])\s+")


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    page: int

    def to_dict(self) -> dict:
        return asdict(self)


def _units(text: str, max_chars: int) -> list[str]:
    """Paragraphs, split further into sentences (and hard-cut) when too long."""
    out = []
    for para in text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        if len(para) <= max_chars:
            out.append(para)
            continue
        for sent in _SENT_SPLIT.split(para):
            while len(sent) > max_chars:      # e.g. a table flattened into one line
                out.append(sent[:max_chars])
                sent = sent[max_chars:]
            if sent.strip():
                out.append(sent.strip())
    return out


def chunk_pages(pages: list[Page], max_chars: int = 900, overlap: int = 150) -> list[Chunk]:
    """Greedy packing of units up to max_chars. The tail of each chunk (~overlap chars)
    is repeated at the start of the next so facts spanning a boundary stay retrievable."""
    chunks: list[Chunk] = []
    for page in pages:
        buf = ""
        n = 0
        for unit in _units(page.text, max_chars):
            if buf and len(buf) + len(unit) + 1 > max_chars:
                chunks.append(Chunk(f"{page.source}:p{page.page}:c{n}", buf, page.source, page.page))
                n += 1
                tail = buf[-overlap:]
                cut = tail.find(" ")
                buf = (tail[cut + 1:] if cut != -1 else tail) + " " + unit
            else:
                buf = f"{buf} {unit}" if buf else unit
        if buf.strip():
            chunks.append(Chunk(f"{page.source}:p{page.page}:c{n}", buf.strip(), page.source, page.page))
    return chunks
