"""Shared HTTP plumbing: SSE parsing and retry policy."""

from __future__ import annotations

import asyncio
import json
import random
from collections.abc import AsyncIterator
from typing import Any

import httpx

from ..errors import AuthError, ProviderError

RETRYABLE_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})


def build_client(
    base_url: str,
    headers: dict[str, str],
    *,
    idle_timeout_ms: int,
) -> httpx.AsyncClient:
    timeout = httpx.Timeout(
        connect=30.0,
        read=idle_timeout_ms / 1000.0,
        write=60.0,
        pool=30.0,
    )
    return httpx.AsyncClient(base_url=base_url, headers=headers, timeout=timeout)


async def iter_sse(response: httpx.Response) -> AsyncIterator[dict[str, Any]]:
    """Yields parsed JSON payloads from a `text/event-stream` response.

    Handles the two conventions in the wild: bare `data:` lines (OpenAI) and
    `event:`/`data:` pairs (Anthropic, Responses API). The event name, when
    present, is folded into the payload under `__event__`.
    """
    event_name: str | None = None

    async for raw in response.aiter_lines():
        line = raw.rstrip("\r")

        if line == "":
            event_name = None
            continue
        if line.startswith(":"):
            continue  # keep-alive comment

        if line.startswith("event:"):
            event_name = line[6:].strip()
            continue

        if not line.startswith("data:"):
            continue

        payload = line[5:].strip()
        if payload == "[DONE]":
            return
        if not payload:
            continue

        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            continue

        if isinstance(parsed, dict):
            if event_name and "type" not in parsed:
                parsed["__event__"] = event_name
            yield parsed


async def raise_for_error(response: httpx.Response, provider_name: str) -> None:
    """Turns an HTTP error into a message worth showing a user."""
    if response.status_code < 400:
        return

    body = await response.aread()
    text = body.decode("utf-8", errors="replace")[:2000]

    detail = text
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            err = parsed.get("error")
            if isinstance(err, dict):
                detail = err.get("message") or detail
            elif isinstance(err, str):
                detail = err
            elif "message" in parsed:
                detail = str(parsed["message"])
    except json.JSONDecodeError:
        pass

    if response.status_code in (401, 403):
        raise AuthError(
            f"{provider_name} rejected the credentials ({response.status_code}): {detail}"
        )
    raise ProviderError(f"{provider_name} returned {response.status_code}: {detail}")


async def sleep_backoff(attempt: int, *, base: float = 1.0, cap: float = 30.0) -> None:
    """Exponential backoff with jitter, so retries do not synchronise."""
    delay = min(cap, base * (2**attempt))
    await asyncio.sleep(delay * (0.5 + random.random() * 0.5))
