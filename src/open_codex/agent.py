"""The turn loop.

One *turn* is: send history to the model, stream its reply, execute whatever
tools it asked for, feed the results back, and repeat until it answers without
requesting another tool. That loop is the whole agent; everything else in this
package exists to serve it.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

from . import __version__
from .config import Config
from .context import (
    apply_compaction,
    build_compaction_request,
    build_system_prompt,
    conversation_tokens,
    should_compact,
)
from .errors import InterruptedTurn, ProviderError
from .providers import create_client
from .providers.base import (
    Message,
    ReasoningDelta,
    StreamDone,
    TextDelta,
    ToolSpec,
    Usage,
)
from .rollout import NullWriter, RolloutWriter, SessionMeta, new_session_id
from .tools.plan import Plan
from .tools.registry import ToolContext, builtin_specs, dispatch

# A turn that asks for tools this many times without answering is looping.
MAX_TOOL_ROUNDS = 40


# --------------------------------------------------------------------- events


@dataclass
class AgentEvent:
    kind: str
    data: dict[str, Any] = field(default_factory=dict)


def event(kind: str, **data: Any) -> AgentEvent:
    return AgentEvent(kind=kind, data=data)


# --------------------------------------------------------------------- session


class Session:
    """Owns the conversation history and drives turns against it."""

    def __init__(
        self,
        config: Config,
        *,
        approve: Any,
        messages: list[Message] | None = None,
        session_id: str | None = None,
        ephemeral: bool = False,
        resumed_from: SessionMeta | None = None,
    ) -> None:
        self.config = config
        self.messages: list[Message] = list(messages or [])
        self.system_prompt = build_system_prompt(config)
        self.client = create_client(config.provider, config.model)
        self.usage = Usage()
        self.interrupted = asyncio.Event()

        if resumed_from is not None:
            self.id = resumed_from.id
        else:
            self.id = session_id or new_session_id()

        if ephemeral:
            self.writer: RolloutWriter | NullWriter = NullWriter()
        elif resumed_from is not None:
            self.writer = RolloutWriter(resumed_from, append=True)
        else:
            from datetime import datetime, timezone

            self.writer = RolloutWriter(
                SessionMeta(
                    id=self.id,
                    created_at=datetime.now(timezone.utc).isoformat(),
                    cwd=str(config.cwd),
                    model=config.model,
                    provider=config.provider.name,
                    cli_version=__version__,
                )
            )

        self._pending_events: list[AgentEvent] = []
        self.tools: ToolContext = ToolContext(
            config=config,
            approve=approve,
            on_event=self._queue_event,
        )

    # -- event plumbing ----------------------------------------------------

    def _queue_event(self, kind: str, payload: dict[str, Any]) -> None:
        """Tools are synchronous callers; their events are drained by the loop."""
        self._pending_events.append(AgentEvent(kind=kind, data=payload))
        self.writer.record_event(kind, {k: str(v)[:4000] for k, v in payload.items()})

    def _drain_events(self) -> list[AgentEvent]:
        drained = self._pending_events
        self._pending_events = []
        return drained

    # -- public API --------------------------------------------------------

    @property
    def plan(self) -> Plan:
        return self.tools.plan

    def interrupt(self) -> None:
        self.interrupted.set()

    def tool_specs(self) -> list[ToolSpec]:
        specs = builtin_specs(self.config)
        specs.extend(self.tools.mcp_tools.values())
        return specs

    def context_usage(self) -> tuple[int, int]:
        used = conversation_tokens(self.system_prompt, self.messages)
        return used, self.config.model_context_window

    async def run_turn(self, user_input: str) -> AsyncIterator[AgentEvent]:
        """Runs one user turn to completion, yielding events as they occur."""
        self.interrupted.clear()

        user_message = Message(role="user", content=user_input)
        self.messages.append(user_message)
        self.writer.record_message(user_message)

        if should_compact(self.system_prompt, self.messages, self.config):
            async for compaction_event in self._compact():
                yield compaction_event

        yield event("turn_start")

        try:
            async for turn_event in self._run_rounds():
                yield turn_event
        except InterruptedTurn:
            yield event("interrupted")
        except ProviderError as exc:
            yield event("error", message=str(exc))
        finally:
            yield event("turn_end", usage=self.usage)

    # -- internals ---------------------------------------------------------

    async def _run_rounds(self) -> AsyncIterator[AgentEvent]:
        for _round in range(MAX_TOOL_ROUNDS):
            done = None
            async for stream_event in self.client.stream(
                self.messages,
                self.tool_specs(),
                system=self.system_prompt,
                max_output_tokens=self.config.model_max_output_tokens,
                temperature=self.config.temperature,
            ):
                if self.interrupted.is_set():
                    raise InterruptedTurn("Interrupted by the user.")

                if isinstance(stream_event, TextDelta):
                    yield event("text_delta", text=stream_event.text)
                elif isinstance(stream_event, ReasoningDelta):
                    if self.config.show_reasoning:
                        yield event("reasoning_delta", text=stream_event.text)
                elif isinstance(stream_event, StreamDone):
                    done = stream_event

            if done is None:
                yield event("error", message="The model returned no response.")
                return

            self.usage = self.usage + done.usage
            assistant = done.message

            if not assistant.is_empty():
                self.messages.append(assistant)
                self.writer.record_message(assistant)

            if assistant.content:
                yield event("message", text=assistant.content)

            if not assistant.tool_calls:
                yield event("final", text=assistant.content)
                return

            for call in assistant.tool_calls:
                if self.interrupted.is_set():
                    raise InterruptedTurn("Interrupted by the user.")

                yield event("tool_start", name=call.name, arguments=call.arguments)

                outcome = await dispatch(call.name, call.arguments, self.tools)

                for queued in self._drain_events():
                    yield queued

                result = Message(
                    role="tool",
                    content=outcome.output,
                    tool_call_id=call.id,
                    name=call.name,
                )
                self.messages.append(result)
                self.writer.record_message(result)

                yield event(
                    "tool_end",
                    name=call.name,
                    success=outcome.success,
                    output=outcome.output,
                    diff=outcome.diff,
                    plan=outcome.plan,
                )

            # A long tool sequence can push history past the budget mid-turn.
            if should_compact(self.system_prompt, self.messages, self.config):
                async for compaction_event in self._compact():
                    yield compaction_event

        yield event(
            "error",
            message=(
                f"Stopped after {MAX_TOOL_ROUNDS} tool rounds without a final "
                f"answer. The model may be stuck in a loop."
            ),
        )

    async def _compact(self) -> AsyncIterator[AgentEvent]:
        """Replaces old history with a model-written summary."""
        yield event("compaction_start")

        request = build_compaction_request(self.messages)
        summary_parts: list[str] = []

        try:
            async for stream_event in self.client.stream(
                request,
                [],  # no tools: the model must answer with prose
                system="You are compacting a coding session transcript.",
                max_output_tokens=min(4096, self.config.model_max_output_tokens),
            ):
                if isinstance(stream_event, TextDelta):
                    summary_parts.append(stream_event.text)
        except ProviderError as exc:
            yield event("error", message=f"Compaction failed: {exc}")
            return

        summary = "".join(summary_parts).strip()
        if not summary:
            yield event("error", message="Compaction produced nothing; history kept.")
            return

        before = conversation_tokens(self.system_prompt, self.messages)
        self.messages = apply_compaction(self.messages, summary)
        after = conversation_tokens(self.system_prompt, self.messages)

        self.writer.record_event("compacted", {"summary": summary})
        yield event("compaction_end", before=before, after=after, summary=summary)


def default_approver(auto: bool = False) -> Callable[..., Any]:
    """Non-interactive approver used by `exec` mode."""

    async def approve(*, title: str, detail: str, reason: str, kind: str) -> str:
        return "approve" if auto else "reject"

    return approve
