"""Language handling: detect the script a message is written in.

Detection is by Unicode block, not a model: Telugu and Devanagari have their own
blocks, so counting characters is fast, free and deterministic. It cannot tell
Romanised Telugu/Hindi ("vari pantaki...") from English; the UI language
selector covers that case.
"""
from __future__ import annotations

LANGUAGES = {"en": "English", "te": "Telugu", "hi": "Hindi"}

_RANGES = {"te": (0x0C00, 0x0C7F), "hi": (0x0900, 0x097F)}


def detect_language(text: str, default: str = "en") -> str:
    counts = {lang: 0 for lang in _RANGES}
    letters = 0
    for ch in text:
        cp = ord(ch)
        for lang, (lo, hi) in _RANGES.items():
            if lo <= cp <= hi:
                counts[lang] += 1
        if ch.isalpha():
            letters += 1
    if not letters:
        return default
    lang, n = max(counts.items(), key=lambda kv: kv[1])
    # Needs a real share of the letters, so one Hindi word in English stays English.
    return lang if n / letters >= 0.3 else "en"


def language_instruction(code: str) -> str:
    name = LANGUAGES.get(code, "English")
    if code == "en":
        return "Answer in English."
    return (f"Answer in {name}, written in {name} script. Keep numbers, units and "
            f"scheme names (e.g. PM-KISAN) readable; add the English crop name in brackets "
            f"the first time if it helps.")
