"""Thin wrapper around the Groq chat API.

The rest of the code talks to the `ChatModel` protocol, not to Groq directly.
That keeps the agent testable (tests pass a fake model) and makes switching
provider a one-file change.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""


@dataclass
class ChatResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)


class ChatModel(Protocol):
    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             tool_choice: str = "auto", json_mode: bool = False) -> ChatResponse: ...


def _parse_args(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        val = json.loads(raw)
        return val if isinstance(val, dict) else {"value": val}
    except json.JSONDecodeError:
        return {"_unparsed": raw}


class GroqChat:
    """Groq chat completions with tool calling and retry on rate limits."""

    def __init__(self, model: str, api_key: str | None = None, temperature: float = 0.2,
                 reasoning_effort: str | None = "medium", max_retries: int = 4):
        from groq import Groq  # imported lazily so tests don't need the package

        key = api_key or os.getenv("GROQ_API_KEY")
        if not key:
            raise RuntimeError("GROQ_API_KEY is not set. Get a free key at https://console.groq.com/keys")
        self.client = Groq(api_key=key)
        self.model = model
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort
        self.max_retries = max_retries

    def chat(self, messages, tools=None, tool_choice="auto", json_mode=False) -> ChatResponse:
        import groq

        kwargs: dict[str, Any] = {"model": self.model, "messages": messages,
                                  "temperature": self.temperature}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        # Reasoning models (gpt-oss) accept a reasoning-effort knob; others reject it.
        if self.reasoning_effort and self.model.startswith("openai/gpt-oss"):
            kwargs["reasoning_effort"] = self.reasoning_effort

        delay = 2.0
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.client.chat.completions.create(**kwargs)
                break
            except (groq.RateLimitError, groq.APIConnectionError, groq.InternalServerError):
                if attempt == self.max_retries:
                    raise
                time.sleep(delay)
                delay *= 2  # exponential backoff

        msg = resp.choices[0].message
        calls = [ToolCall(id=c.id, name=c.function.name,
                          arguments=_parse_args(c.function.arguments),
                          raw_arguments=c.function.arguments or "")
                 for c in (msg.tool_calls or [])]
        usage = {}
        if resp.usage:
            usage = {"prompt_tokens": resp.usage.prompt_tokens,
                     "completion_tokens": resp.usage.completion_tokens}
        return ChatResponse(content=msg.content or "", tool_calls=calls, usage=usage)
