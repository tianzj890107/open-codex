"""OpenAI Responses API adapter.

This is the dialect `codex-rs` prefers for OpenAI itself. Compared to Chat
Completions it exposes reasoning summaries and models the conversation as a
flat list of typed *items* rather than messages with attached tool calls, which
is why the history conversion below flattens each assistant turn into separate
`message` and `function_call` items.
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


def _to_wire(messages: list[Message]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    for msg in messages:
        if msg.role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": msg.tool_call_id or "",
                    "output": msg.content or "(no output)",
                }
            )
            continue

        if msg.role == "assistant":
            if msg.content:
                items.append(
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": msg.content}],
                    }
                )
            for call in msg.tool_calls:
                items.append(
                    {
                        "type": "function_call",
                        "call_id": call.id,
                        "name": call.name,
                        "arguments": call.arguments_json(),
                    }
                )
            continue

        items.append(
            {
                "type": "message",
                "role": msg.role,
                "content": [{"type": "input_text", "text": msg.content}],
            }
        )

    return items


class ResponsesClient(ModelClient):
    def __init__(self, provider: ModelProvider, model: str) -> None:
        super().__init__(provider, model)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", **self.provider.http_headers}
        key = self.provider.resolve_api_key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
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
            "input": _to_wire(messages),
            "stream": True,
            # The agent drives its own loop; the server must not run one.
            "parallel_tool_calls": True,
            "store": False,
        }
        if system:
            payload["instructions"] = system
        if tools:
            payload["tools"] = [t.to_responses() for t in tools]
        if max_output_tokens:
            payload["max_output_tokens"] = max_output_tokens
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
        async with client.stream("POST", "/responses", json=payload) as response:
            if response.status_code >= 400:
                await raise_for_error(response, self.provider.name)

            text_parts: list[str] = []
            reasoning_parts: list[str] = []
            pending: dict[str, dict[str, Any]] = {}
            calls: list[ToolCall] = []
            usage = Usage()
            finish = "stop"
            index = 0

            async for chunk in iter_sse(response):
                kind = chunk.get("type") or chunk.get("__event__") or ""

                if kind == "response.output_text.delta":
                    piece = chunk.get("delta") or ""
                    if piece:
                        text_parts.append(piece)
                        yield TextDelta(piece)

                elif kind in (
                    "response.reasoning_summary_text.delta",
                    "response.reasoning_text.delta",
                ):
                    piece = chunk.get("delta") or ""
                    if piece:
                        reasoning_parts.append(piece)
                        yield ReasoningDelta(piece)

                elif kind == "response.output_item.added":
                    item = chunk.get("item") or {}
                    if item.get("type") == "function_call":
                        item_id = str(item.get("id") or item.get("call_id") or index)
                        pending[item_id] = {
                            "call_id": item.get("call_id") or item_id,
                            "name": item.get("name", ""),
                            "arguments": "",
                            "index": index,
                        }
                        yield ToolCallDelta(
                            index=index,
                            id=item.get("call_id"),
                            name=item.get("name"),
                        )
                        index += 1

                elif kind == "response.function_call_arguments.delta":
                    item_id = str(chunk.get("item_id") or "")
                    fragment = chunk.get("delta") or ""
                    slot = pending.get(item_id)
                    if slot and fragment:
                        slot["arguments"] += fragment
                        yield ToolCallDelta(
                            index=slot["index"], arguments_fragment=fragment
                        )

                elif kind == "response.output_item.done":
                    item = chunk.get("item") or {}
                    if item.get("type") == "function_call":
                        item_id = str(item.get("id") or item.get("call_id") or "")
                        slot = pending.pop(item_id, None)
                        raw_args = (
                            item.get("arguments")
                            if item.get("arguments") is not None
                            else (slot or {}).get("arguments", "")
                        )
                        name = item.get("name") or (slot or {}).get("name", "")
                        calls.append(
                            ToolCall(
                                id=item.get("call_id") or item_id,
                                name=name,
                                arguments=self._parse_arguments(raw_args or "", name),
                            )
                        )

                elif kind in ("response.completed", "response.incomplete"):
                    body = chunk.get("response") or {}
                    raw = body.get("usage") or {}
                    usage = Usage(
                        input_tokens=int(raw.get("input_tokens") or 0),
                        output_tokens=int(raw.get("output_tokens") or 0),
                        total_tokens=int(raw.get("total_tokens") or 0),
                    )
                    if kind == "response.incomplete":
                        finish = str(
                            (body.get("incomplete_details") or {}).get("reason")
                            or "incomplete"
                        )

                elif kind in ("response.failed", "error"):
                    body = chunk.get("response") or chunk
                    detail = (body.get("error") or {}).get("message", "unknown error")
                    raise ProviderError(f"{self.provider.name} stream error: {detail}")

            if usage.total_tokens == 0:
                usage.total_tokens = usage.input_tokens + usage.output_tokens

            message = Message(
                role="assistant",
                content="".join(text_parts),
                reasoning="".join(reasoning_parts),
                tool_calls=calls,
            )
            yield StreamDone(
                message=message,
                usage=usage,
                finish_reason="tool_calls" if calls else finish,
            )


def _is_retryable(exc: ProviderError) -> bool:
    text = str(exc)
    return any(f"returned {code}" in text for code in RETRYABLE_STATUS)
