import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from run_eval import score_language, score_retrieval, score_tool_routing  # noqa: E402

from krishi.agent import AgentResult  # noqa: E402


def test_tool_routing():
    assert score_tool_routing(["a"], ["a", "b"])
    assert not score_tool_routing(["a", "b"], ["a"])
    assert score_tool_routing([], [])          # off-topic: no tools is correct
    assert not score_tool_routing([], ["a"])


def test_retrieval_hit():
    r = AgentResult(answer="", language="en",
                    retrieved={"S1": {"source": "PM-KISAN-FAQ.pdf", "page": 1, "text": ""}})
    assert score_retrieval("pm-kisan", r) is True
    assert score_retrieval("pmfby", r) is False
    assert score_retrieval(None, r) is None


def test_language_score():
    assert score_language("te", "వరి దిగుబడి హెక్టారుకు 3.1 టన్నులు")
    assert not score_language("hi", "Rice yield is 3.1 t/ha")


def test_question_file_is_valid():
    import json

    path = Path(__file__).resolve().parents[1] / "eval" / "questions.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    assert len({r["id"] for r in rows}) == len(rows) >= 20
    for r in rows:
        assert r["language"] in {"en", "te", "hi"}
        assert score_language(r["language"], r["question"]), r["id"]   # question script matches label
