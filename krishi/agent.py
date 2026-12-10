"""The agent loop: a hand-written ReAct-style tool-calling loop.

    question -> LLM -> (tool calls -> run tools -> results back to LLM)* -> answer

Written without LangChain/LangGraph on purpose: about 100 lines, every step is
visible, and each step is recorded in a trace that the UI and the evaluation
script both use.
"""
from __future__ import annotations

import datetime as dt
import json
import re
import time
from dataclasses import dataclass, field

from .config import Settings
from .language import detect_language, language_instruction
from .llm import ChatModel
from .prompts import SYSTEM_PROMPT
from .tools.base import Tool, TurnContext

_REF = re.compile(r"\[(S\d+)\]")


@dataclass
class Step:
    tool: str
    arguments: dict
    result: dict
    ms: int


@dataclass
class AgentResult:
    answer: str
    language: str
    steps: list[Step] = field(default_factory=list)
    sources: dict[str, dict] = field(default_factory=dict)        # refs cited in the answer
    retrieved: dict[str, dict] = field(default_factory=dict)      # every ref retrieved
    usage: dict[str, int] = field(default_factory=dict)
    latency_ms: int = 0
    llm_calls: int = 0
    hit_step_limit: bool = False

    @property
    def tools_used(self) -> list[str]:
        return [s.tool for s in self.steps]


def _truncate(obj: dict, limit: int) -> str:
    text = json.dumps(obj, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + ' ..."[truncated]"'


class Agent:
    def __init__(self, llm: ChatModel, tools: list[Tool], settings: Settings):
        self.llm = llm
        self.tools = {t.name: t for t in tools}
        self.settings = settings

    def _system(self, lang: str) -> str:
        return SYSTEM_PROMPT.format(today=dt.date.today().strftime("%d %B %Y"),
                                    language_instruction=language_instruction(lang))

    def run(self, question: str, history: list[dict] | None = None,
            language: str | None = None) -> AgentResult:
        """language: 'en' | 'te' | 'hi', or None to auto-detect from the question's script."""
        t0 = time.perf_counter()
        lang = language or detect_language(question)
        ctx = TurnContext()
        result = AgentResult(answer="", language=lang)
        usage = {"prompt_tokens": 0, "completion_tokens": 0}

        messages = [{"role": "system", "content": self._system(lang)}]
        # Only plain text of earlier turns is kept, not old tool outputs: cheaper and
        # avoids stale source refs leaking into the new answer.
        for turn in (history or [])[-2 * self.settings.history_turns:]:
            messages.append({"role": turn["role"], "content": turn["content"]})
        messages.append({"role": "user", "content": question})
        schemas = [t.schema() for t in self.tools.values()]

        answer = ""
        for step_no in range(self.settings.max_steps):
            last = step_no == self.settings.max_steps - 1
            # On the final allowed step, forbid tools so the model must answer.
            resp = self.llm.chat(messages, tools=schemas, tool_choice="none" if last else "auto")
            result.llm_calls += 1
            for k, v in resp.usage.items():
                usage[k] = usage.get(k, 0) + v

            if not resp.tool_calls:
                answer = resp.content
                result.hit_step_limit = last and step_no > 0
                break

            messages.append({
                "role": "assistant", "content": resp.content or None,
                "tool_calls": [{"id": c.id, "type": "function",
                                "function": {"name": c.name,
                                             "arguments": c.raw_arguments or json.dumps(c.arguments)}}
                               for c in resp.tool_calls]})
            for call in resp.tool_calls:
                s = time.perf_counter()
                tool = self.tools.get(call.name)
                out = (tool.run(call.arguments, ctx) if tool
                       else {"error": f"Unknown tool '{call.name}'. Available: {list(self.tools)}"})
                result.steps.append(Step(call.name, call.arguments, out,
                                         int((time.perf_counter() - s) * 1000)))
                messages.append({"role": "tool", "tool_call_id": call.id,
                                 "content": _truncate(out, self.settings.max_tool_output_chars)})

        result.answer = answer.strip() or "Sorry, I could not produce an answer. Please rephrase."
        result.retrieved = ctx.sources
        cited = dict.fromkeys(_REF.findall(result.answer))
        # Drop citations the model invented (refs no tool returned).
        for ref in cited:
            if ref not in ctx.sources:
                result.answer = result.answer.replace(f"[{ref}]", "")
        result.sources = {r: ctx.sources[r] for r in cited if r in ctx.sources}
        result.usage = usage
        result.latency_ms = int((time.perf_counter() - t0) * 1000)
        return result
