from conftest import ScriptedLLM, answer, tool_call

from krishi.agent import Agent
from krishi.config import Settings
from krishi.language import detect_language
from krishi.rag.chunker import chunk_pages
from krishi.rag.loader import Page
from krishi.rag.store import HybridIndex
from krishi.tools import make_knowledge_tool
from krishi.tools.base import Tool, TurnContext


def _kb(tmp_path, embedder):
    idx = HybridIndex(tmp_path, embedder)
    idx.build(chunk_pages([Page("pm-kisan-faq.pdf", 3,
                                "PM-KISAN gives Rs 6000 per year in three instalments.")]))
    return make_knowledge_tool(idx)


def test_language_detection():
    assert detect_language("What is the rice yield?") == "en"
    assert detect_language("వరి దిగుబడి ఎంత?") == "te"
    assert detect_language("गेहूं की पैदावार कितनी होगी?") == "hi"
    assert detect_language("Is PM-KISAN called किसान in Hindi?") == "en"
    assert detect_language("12345") == "en"


def test_tool_loop_citations_and_invented_refs(tmp_path, embedder):
    llm = ScriptedLLM([
        tool_call("search_knowledge_base", {"query": "PM-KISAN amount per year"}),
        answer("Farmers get Rs 6000 a year [S1] in three instalments [S7]."),
    ])
    agent = Agent(llm, [_kb(tmp_path, embedder)], Settings())
    res = agent.run("పీఎం కిసాన్ ఎంత?")

    assert res.language == "te"
    assert "Telugu" in llm.calls[0]["messages"][0]["content"]      # language instruction sent
    assert res.tools_used == ["search_knowledge_base"]
    assert list(res.sources) == ["S1"] and res.sources["S1"]["page"] == 3
    assert "[S7]" not in res.answer and "[S1]" in res.answer          # invented ref removed
    tool_msg = llm.calls[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and "6000" in tool_msg["content"]
    assert res.usage == {"prompt_tokens": 30, "completion_tokens": 35}


def test_unknown_tool_is_reported_back_to_model():
    llm = ScriptedLLM([tool_call("launch_rocket", {}), answer("I can't do that.")])
    res = Agent(llm, [], Settings()).run("hi")
    assert "Unknown tool" in res.steps[0].result["error"]
    assert res.answer == "I can't do that."


def test_step_limit_forces_final_answer():
    echo = Tool("echo", "d", {"type": "object", "properties": {}}, lambda: {"ok": True})
    s = Settings(max_steps=3)
    llm = ScriptedLLM([tool_call("echo", {}), tool_call("echo", {}), answer("done")])
    res = Agent(llm, [echo], s).run("loop forever")
    assert llm.calls[-1]["tool_choice"] == "none"
    assert res.answer == "done" and res.llm_calls == 3 and res.hit_step_limit


def test_history_is_trimmed_and_language_override():
    llm = ScriptedLLM([answer("ok")])
    hist = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(20)]
    Agent(llm, [], Settings(history_turns=2)).run("rice?", history=hist, language="hi")
    msgs = llm.calls[0]["messages"]
    assert len(msgs) == 1 + 4 + 1 and msgs[1]["content"] == "m16"
    assert "Hindi" in msgs[0]["content"]


def test_empty_knowledge_base_message():
    out = make_knowledge_tool(None).run({"query": "anything"}, TurnContext())
    assert out["results"] == [] and "empty" in out["note"]
