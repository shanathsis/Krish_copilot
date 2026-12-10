"""Load documents (PDF, TXT, MD, HTML) into page-level text records."""
from __future__ import annotations

import html
import re
from dataclasses import dataclass
from pathlib import Path

SUPPORTED = {".pdf", ".txt", ".md", ".html", ".htm"}


@dataclass
class Page:
    source: str   # file name, used for citations
    page: int     # 1-based; 1 for non-paginated files
    text: str


def _clean(text: str) -> str:
    text = text.replace("­", "")              # soft hyphens
    text = re.sub(r"-\n(\w)", r"\1", text)         # re-join hyphenated line breaks
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def _html_to_text(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style|nav|footer|header).*?</\1>", " ", raw)
    raw = re.sub(r"(?i)<br\s*/?>|</p>|</li>|</h\d>|</tr>", "\n", raw)
    raw = re.sub(r"<[^>]+>", " ", raw)
    return html.unescape(raw)


def load_file(path: Path) -> list[Page]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return [Page(path.name, i + 1, _clean(p.extract_text() or ""))
                for i, p in enumerate(reader.pages)]
    raw = path.read_text(encoding="utf-8", errors="ignore")
    if suffix in {".html", ".htm"}:
        raw = _html_to_text(raw)
    return [Page(path.name, 1, _clean(raw))]


def load_directory(folder: Path) -> tuple[list[Page], list[str]]:
    """Return (pages, warnings). Pages with almost no text are dropped and reported:
    usually a scanned PDF (needs OCR) or a PDF with a broken font encoding."""
    pages, warnings = [], []
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() not in SUPPORTED or path.name.startswith("."):
            continue
        try:
            file_pages = load_file(path)
        except Exception as exc:  # a corrupt file should not stop ingestion
            warnings.append(f"{path.name}: could not read ({exc})")
            continue
        kept = [p for p in file_pages if len(p.text) >= 80]
        if len(kept) < len(file_pages):
            warnings.append(f"{path.name}: {len(file_pages) - len(kept)} of {len(file_pages)} "
                            f"pages had little or no extractable text")
        pages.extend(kept)
    return pages, warnings
