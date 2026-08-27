"""Provider-neutral conversation model and streaming event protocol.

The agent loop must not care which vendor is behind the socket. Everything
upstream of a provider adapter speaks in the types defined here; each adapter
translates them to and from its own wire format.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["system", "user", "assistant", "tool"]


# ------------------------------------------------------------------ messages


@dataclass
class ToolCall:
    """A tool invocation requested by the model."""

    id: str
    name: str
    arguments: dict[str, Any]

    def arguments_json(self) -> str:
        return json.dumps(self.arguments, ensure_ascii=False)


@dataclass
class Message:
    """One entry in the conversation history.

    A single assistant message may carry both prose and tool calls, which is
    why `tool_calls` lives alongside `content` rather than in a separate type.
    """

    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    # Set on tool-result messages to link back to the originating call.
    tool_call_id: str | None = None
    # Reasoning summary text, when the provider exposes it.
    reasoning: str = ""
    name: str | None = None

    def is_empty(self) -> bool:
        return not self.content and not self.tool_calls and not self.reasoning


@dataclass
class ToolSpec:
    """A tool advertised to the model, in JSON Schema form."""

    name: str
    description: str
    parameters: dict[str, Any]

    def to_openai(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def to_anthropic(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.parameters,
        }

    def to_responses(self) -> dict[str, Any]:
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


# -------------------------------------------------------------------- events


@dataclass
class TextDelta:
    """A chunk of the assistant's visible answer."""

    text: str


@dataclass
class ReasoningDelta:
    """A chunk of the model's reasoning summary, when exposed."""

    text: str


@dataclass
class ToolCallDelta:
    """Progress on assembling a tool call; arguments arrive incrementally."""

    index: int
    id: str | None = None
    name: str | None = None
    arguments_fragment: str = ""


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.total_tokens + other.total_tokens,
        )


@dataclass
class StreamDone:
    """End of one assistant turn."""

    message: Message
    usage: Usage
    finish_reason: str


StreamEvent = TextDelta | ReasoningDelta | ToolCallDelta | Usage | StreamDone


# ------------------------------------------------------------------- adapter


class ModelClient(ABC):
    """One provider's wire protocol."""

    def __init__(self, provider: Any, model: str) -> None:
        self.provider = provider
        self.model = model

    @abstractmethod
    def stream(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        *,
        system: str,
        max_output_tokens: int,
        temperature: float | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Yields events for one assistant turn, ending with `StreamDone`."""
        raise NotImplementedError

    @staticmethod
    def _parse_arguments(raw: str, tool_name: str) -> dict[str, Any]:
        """Tool arguments arrive as a JSON string that models sometimes botch.

        A parse failure is surfaced to the model as a tool error rather than
        crashing the turn, so the empty dict here is intentional.
        """
        if not raw or not raw.strip():
            return {}
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {"__parse_error__": raw, "__tool__": tool_name}
        return parsed if isinstance(parsed, dict) else {"value": parsed}


class ToolCallAccumulator:
    """Reassembles streamed tool-call fragments into complete calls.

    Every OpenAI-compatible endpoint streams tool arguments as a series of
    string fragments keyed by index, with the id and name usually arriving only
    in the first chunk. This keeps that bookkeeping out of the adapters.
    """

    def __init__(self) -> None:
        self._by_index: dict[int, dict[str, Any]] = {}

    def add(self, delta: ToolCallDelta) -> None:
        slot = self._by_index.setdefault(
            delta.index, {"id": None, "name": None, "arguments": ""}
        )
        if delta.id:
            slot["id"] = delta.id
        if delta.name:
            slot["name"] = delta.name
        if delta.arguments_fragment:
            slot["arguments"] += delta.arguments_fragment

    def finish(self) -> list[ToolCall]:
        calls: list[ToolCall] = []
        for index in sorted(self._by_index):
            slot = self._by_index[index]
            name = slot["name"]
            if not name:
                continue
            calls.append(
                ToolCall(
                    id=slot["id"] or f"call_{index}",
                    name=name,
                    arguments=ModelClient._parse_arguments(slot["arguments"], name),
                )
            )
        return calls

    def __bool__(self) -> bool:
        return bool(self._by_index)
