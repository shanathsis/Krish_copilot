"""Tool plumbing shared by all tools."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


class ToolInputError(ValueError):
    """Bad arguments from the model. The message is sent back to the model so it can retry."""


@dataclass
class TurnContext:
    """Per-question state shared by tools: numbered sources for citations."""
    sources: dict[str, dict] = field(default_factory=dict)   # "S1" -> {source, page, text}
    _by_chunk: dict[str, str] = field(default_factory=dict)

    def register_source(self, chunk_id: str, source: str, page: int, text: str) -> str:
        if chunk_id not in self._by_chunk:
            ref = f"S{len(self.sources) + 1}"
            self._by_chunk[chunk_id] = ref
            self.sources[ref] = {"source": source, "page": page, "text": text, "chunk_id": chunk_id}
        return self._by_chunk[chunk_id]


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict           # JSON schema for the arguments
    fn: Callable[..., dict]
    needs_context: bool = False

    def schema(self) -> dict:
        return {"type": "function",
                "function": {"name": self.name, "description": self.description,
                             "parameters": self.parameters}}

    def run(self, args: dict[str, Any], ctx: TurnContext) -> dict:
        """Never raises: errors become a structured result the model can read and recover from."""
        try:
            if "_unparsed" in args:
                raise ToolInputError("Arguments were not valid JSON. Send a JSON object.")
            return self.fn(ctx=ctx, **args) if self.needs_context else self.fn(**args)
        except ToolInputError as exc:
            return {"error": str(exc)}
        except TypeError as exc:   # unexpected / missing argument names
            return {"error": f"Invalid arguments for {self.name}: {exc}"}
        except Exception as exc:   # network failures etc.
            return {"error": f"{self.name} failed: {type(exc).__name__}: {exc}"}
