"""Anthropic Messages API adapter.

Deliberately raw HTTP rather than the `anthropic` SDK: this project keeps four
providers behind one httpx + SSE + event-model spine, and pulling an official
SDK in for a single adapter would fork that design.

Three things differ from the OpenAI dialects and drive most of the code here:

  1. The system prompt is a top-level `system` field, not a message.
  2. Tool calls are `tool_use` content blocks; results go back as `tool_result`
     blocks inside a *user* message, keyed by `tool_use_id`.
  3. `max_tokens` is required, not optional.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import httpx

from ..config import ModelProvider
from ..errors import ProviderError
from ._http import RETRYABLE_STATUS, build_client, iter_sse, raise_for_error, sleep_backoff
from .base import (
    Message,
    ModelClient,
    ReasoningDelta,
    StreamDone,
    StreamEvent,
    TextDelta,
    ToolCall,
    ToolCallDelta,
    ToolSpec,
    Usage,
)

ANTHROPIC_VERSION = "2023-06-01"


def _to_wire(messages: list[Message]) -> list[dict[str, Any]]:
    """Converts the neutral history into Anthropic's block format.

    Consecutive tool results must be merged into a single user message: the API
    rejects a `tool_result` that is not the leading content of a user turn, and
    splitting parallel results across turns teaches the model to stop batching
    tool calls.
    """
    wire: list[dict[str, Any]] = []

    for msg in messages:
        if msg.role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": msg.tool_call_id or "",
                "content": msg.content or "(no output)",
            }
            # Fold into the previous user turn when it is also tool results.
            if wire and wire[-1]["role"] == "user" and isinstance(wire[-1]["content"], list):
                previous = wire[-1]["content"]
                if previous and previous[0].get("type") == "tool_result":
                    previous.append(block)
                    continue
            wire.append({"role": "user", "content": [block]})
            continue

        if msg.role == "assistant":
            blocks: list[dict[str, Any]] = []
            if msg.content:
                blocks.append({"type": "text", "text": msg.content})
            for call in msg.tool_calls:
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": call.id,
                        "name": call.name,
                        "input": call.arguments,
                    }
                )
            if blocks:
                wire.append({"role": "assistant", "content": blocks})
            continue

        if msg.role == "user":
            wire.append({"role": "user", "content": [{"type": "text", "text": msg.content}]})

    return wire


class AnthropicClient(ModelClient):
    def __init__(self, provider: ModelProvider, model: str) -> None:
        super().__init__(provider, model)

    def _headers(self) -> dict[str, str]:
        headers = {
            "content-type": "application/json",
            "anthropic-version": ANTHROPIC_VERSION,
            **self.provider.http_headers,
        }
        key = self.provider.resolve_api_key()
        if key:
            # OAuth bearer tokens go on Authorization; API keys on x-api-key.
            if key.startswith("sk-ant-oat"):
                headers["Authorization"] = f"Bearer {key}"
                headers["anthropic-beta"] = "oauth-2025-04-20"
            else:
                headers["x-api-key"] = key
        return headers

    async def stream(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        *,
        system: str,
        max_output_tokens: int,
        temperature: float | None = None,
    ) -> AsyncIterator[StreamEvent]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": _to_wire(messages),
            # Required by this API, unlike the OpenAI dialects.
            "max_tokens": max_output_tokens or 8192,
            "stream": True,
        }
        if system:
            payload["system"] = system
        if tools:
            payload["tools"] = [t.to_anthropic() for t in tools]
        # Current Claude models reject sampling parameters outright, so
        # temperature is passed only when the caller insists.
        if temperature is not None:
            payload["temperature"] = temperature

        client = build_client(
            self.provider.base_url,
            self._headers(),
            idle_timeout_ms=self.provider.stream_idle_timeout_ms,
        )
        try:
            async for event in self._attempt_with_retries(client, payload):
                yield event
        finally:
            await client.aclose()

    async def _attempt_with_retries(
        self, client: httpx.AsyncClient, payload: dict[str, Any]
    ) -> AsyncIterator[StreamEvent]:
        attempts = max(1, self.provider.request_max_retries)
        for attempt in range(attempts):
            try:
                async for event in self._attempt(client, payload):
                    yield event
                return
            except ProviderError as exc:
                if not _is_retryable(exc) or attempt == attempts - 1:
                    raise
                await sleep_backoff(attempt)
            except httpx.TransportError as exc:
                if attempt == attempts - 1:
                    raise ProviderError(
                        f"Could not reach {self.provider.base_url}: {exc}"
                    ) from exc
                await sleep_backoff(attempt)

    async def _attempt(
        self, client: httpx.AsyncClient, payload: dict[str, Any]
    ) -> AsyncIterator[StreamEvent]:
        async with client.stream("POST", "/messages", json=payload) as response:
            if response.status_code >= 400:
                await raise_for_error(response, self.provider.name)

            text_parts: list[str] = []
            reasoning_parts: list[str] = []
            # Tool inputs stream as partial JSON keyed by content-block index.
            open_blocks: dict[int, dict[str, Any]] = {}
            calls: list[ToolCall] = []
            usage = Usage()
            stop_reason = "end_turn"

            async for chunk in iter_sse(response):
                kind = chunk.get("type") or chunk.get("__event__")

                if kind == "message_start":
                    raw = (chunk.get("message") or {}).get("usage") or {}
                    usage = Usage(
                        input_tokens=int(raw.get("input_tokens") or 0),
                        output_tokens=int(raw.get("output_tokens") or 0),
                    )

                elif kind == "content_block_start":
                    index = int(chunk.get("index", 0))
                    block = chunk.get("content_block") or {}
                    if block.get("type") == "tool_use":
                        open_blocks[index] = {
                            "id": block.get("id", f"call_{index}"),
                            "name": block.get("name", ""),
                            "json": "",
                        }
                        yield ToolCallDelta(
                            index=index, id=block.get("id"), name=block.get("name")
                        )

                elif kind == "content_block_delta":
                    index = int(chunk.get("index", 0))
                    delta = chunk.get("delta") or {}
                    delta_type = delta.get("type")

                    if delta_type == "text_delta":
                        piece = delta.get("text") or ""
                        if piece:
                            text_parts.append(piece)
                            yield TextDelta(piece)

                    elif delta_type == "thinking_delta":
                        piece = delta.get("thinking") or ""
                        if piece:
                            reasoning_parts.append(piece)
                            yield ReasoningDelta(piece)

                    elif delta_type == "input_json_delta":
                        fragment = delta.get("partial_json") or ""
                        if index in open_blocks and fragment:
                            open_blocks[index]["json"] += fragment
                            yield ToolCallDelta(index=index, arguments_fragment=fragment)

                elif kind == "content_block_stop":
                    index = int(chunk.get("index", 0))
                    slot = open_blocks.pop(index, None)
                    if slot:
                        calls.append(
                            ToolCall(
                                id=slot["id"],
                                name=slot["name"],
                                arguments=self._parse_arguments(slot["json"], slot["name"]),
                            )
                        )

                elif kind == "message_delta":
                    delta = chunk.get("delta") or {}
                    if delta.get("stop_reason"):
                        stop_reason = str(delta["stop_reason"])
                    raw = chunk.get("usage") or {}
                    if "output_tokens" in raw:
                        usage.output_tokens = int(raw["output_tokens"] or 0)

                elif kind == "error":
                    detail = (chunk.get("error") or {}).get("message", "unknown error")
                    raise ProviderError(f"{self.provider.name} stream error: {detail}")

            usage.total_tokens = usage.input_tokens + usage.output_tokens

            # `refusal` is a successful HTTP 200 that carries no usable content;
            # surface it as a finish reason rather than an empty answer.
            finish = "tool_calls" if calls else stop_reason

            message = Message(
                role="assistant",
                content="".join(text_parts),
                reasoning="".join(reasoning_parts),
                tool_calls=calls,
            )
            yield StreamDone(message=message, usage=usage, finish_reason=finish)


def _is_retryable(exc: ProviderError) -> bool:
    text = str(exc)
    return any(f"returned {code}" in text for code in RETRYABLE_STATUS)
