"""Model providers: one adapter per wire dialect, one factory to pick it."""

from __future__ import annotations

from ..config import ModelProvider
from ..errors import ConfigError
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


def create_client(provider: ModelProvider, model: str) -> ModelClient:
    """Instantiates the adapter matching the provider's `wire_api`."""
    if provider.wire_api == "chat":
        from .chat_completions import ChatCompletionsClient

        return ChatCompletionsClient(provider, model)

    if provider.wire_api == "responses":
        from .responses import ResponsesClient

        return ResponsesClient(provider, model)

    if provider.wire_api == "anthropic":
        from .anthropic import AnthropicClient

        return AnthropicClient(provider, model)

    raise ConfigError(f"Unsupported wire_api: {provider.wire_api!r}")


__all__ = [
    "Message",
    "ModelClient",
    "ReasoningDelta",
    "StreamDone",
    "StreamEvent",
    "TextDelta",
    "ToolCall",
    "ToolCallDelta",
    "ToolSpec",
    "Usage",
    "create_client",
]
