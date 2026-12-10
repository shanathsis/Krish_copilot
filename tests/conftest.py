import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from krishi.llm import ChatResponse, ToolCall  # noqa: E402

BUNDLE = ROOT / "artifacts" / "agripredict_bundle.joblib"


class HashEmbedder:
    """Deterministic bag-of-words embedder: no model download, good enough for tests."""
    dim = 128

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim)
        for tok in text.lower().split():
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts):
        return np.array([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)


class ScriptedLLM:
    """Returns pre-written responses in order and records what it was sent."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat(self, messages, tools=None, tool_choice="auto", json_mode=False):
        self.calls.append({"messages": [dict(m) for m in messages], "tool_choice": tool_choice})
        return self.responses.pop(0)


def tool_call(name, args, id="c1"):
    import json

    return ChatResponse(content="", tool_calls=[ToolCall(id, name, args, json.dumps(args))],
                        usage={"prompt_tokens": 10, "completion_tokens": 5})


def answer(text):
    return ChatResponse(content=text, usage={"prompt_tokens": 20, "completion_tokens": 30})


@pytest.fixture
def embedder():
    return HashEmbedder()


@pytest.fixture(scope="session")
def agripredict():
    if not BUNDLE.exists():
        pytest.skip("Model bundle missing: run python scripts/build_models.py --compact")
    from krishi.tools.agripredict import AgriPredict

    return AgriPredict.load(BUNDLE)
