"""OpenAI Chat Completions adapter.

This is the workhorse. The same dialect is spoken by OpenAI, DeepSeek, Qwen,
Moonshot, Zhipu, OpenRouter, Ollama, LM Studio, vLLM, and most self-hosted
gateways, so pointing `base_url` at any of them is all that is required.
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
    ToolCallAccumulator,
    ToolCallDelta,
    ToolSpec,
    Usage,
)


def _to_wire(messages: list[Message], system: str) -> list[dict[str, Any]]:
    wire: list[dict[str, Any]] = []
    if system:
        wire.append({"role": "system", "content": system})

    for msg in messages:
        if msg.role == "tool":
            wire.append(
                {
                    "role": "tool",
                    "tool_call_id": msg.tool_call_id or "",
                    "content": msg.content,
                }
            )
            continue

        if msg.role == "assistant":
            entry: dict[str, Any] = {"role": "assistant"}
            # A null content with tool calls is valid and expected.
            entry["content"] = msg.content or None
            if msg.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": call.arguments_json()},
                    }
                    for call in msg.tool_calls
                ]
            wire.append(entry)
            continue

        wire.append({"role": msg.role, "content": msg.content})

    return wire


class ChatCompletionsClient(ModelClient):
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
            "messages": _to_wire(messages, system),
            "stream": True,
            # Ask for usage in the final chunk; endpoints that do not support
            # this option ignore it.
            "stream_options": {"include_usage": True},
        }
        if tools:
            payload["tools"] = [t.to_openai() for t in tools]
            payload["tool_choice"] = "auto"
        if max_output_tokens:
            payload["max_tokens"] = max_output_tokens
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
        last_error: Exception | None = None

        for attempt in range(attempts):
            try:
                async for event in self._attempt(client, payload):
                    yield event
                return
            except ProviderError as exc:
                # Only transient failures are worth retrying, and only before
                # any content has been emitted.
                if not _is_retryable(exc) or attempt == attempts - 1:
                    raise
                last_error = exc
                await sleep_backoff(attempt)
            except httpx.TransportError as exc:
                if attempt == attempts - 1:
                    raise ProviderError(
                        f"Could not reach {self.provider.base_url}: {exc}"
                    ) from exc
                last_error = exc
                await sleep_backoff(attempt)

        if last_error:
            raise ProviderError(str(last_error))

    async def _attempt(
        self, client: httpx.AsyncClient, payload: dict[str, Any]
    ) -> AsyncIterator[StreamEvent]:
        params = self.provider.query_params or None

        async with client.stream(
            "POST", "/chat/completions", json=payload, params=params
        ) as response:
            if response.status_code >= 400:
                await raise_for_error(response, self.provider.name)

            text_parts: list[str] = []
            reasoning_parts: list[str] = []
            accumulator = ToolCallAccumulator()
            usage = Usage()
            finish_reason = "stop"

            async for chunk in iter_sse(response):
                if "usage" in chunk and isinstance(chunk["usage"], dict):
                    u = chunk["usage"]
                    usage = Usage(
                        input_tokens=int(u.get("prompt_tokens") or 0),
                        output_tokens=int(u.get("completion_tokens") or 0),
                        total_tokens=int(u.get("total_tokens") or 0),
                    )

                choices = chunk.get("choices")
                if not choices:
                    continue
                choice = choices[0]

                if choice.get("finish_reason"):
                    finish_reason = str(choice["finish_reason"])

                delta = choice.get("delta") or {}

                # DeepSeek-R1 and compatible endpoints expose chain-of-thought
                # summaries under a non-standard key.
                thought = delta.get("reasoning_content") or delta.get("reasoning")
                if isinstance(thought, str) and thought:
                    reasoning_parts.append(thought)
                    yield ReasoningDelta(thought)

                content = delta.get("content")
                if isinstance(content, str) and content:
                    text_parts.append(content)
                    yield TextDelta(content)

                for raw_call in delta.get("tool_calls") or []:
                    fragment = ToolCallDelta(
                        index=int(raw_call.get("index", 0)),
                        id=raw_call.get("id"),
                        name=(raw_call.get("function") or {}).get("name"),
                        arguments_fragment=(raw_call.get("function") or {}).get("arguments")
                        or "",
                    )
                    accumulator.add(fragment)
                    yield fragment

            calls = accumulator.finish()
            if calls and finish_reason == "stop":
                finish_reason = "tool_calls"

            message = Message(
                role="assistant",
                content="".join(text_parts),
                reasoning="".join(reasoning_parts),
                tool_calls=calls,
            )
            yield StreamDone(message=message, usage=usage, finish_reason=finish_reason)


def _is_retryable(exc: ProviderError) -> bool:
    text = str(exc)
    return any(f"returned {code}" in text for code in RETRYABLE_STATUS)
