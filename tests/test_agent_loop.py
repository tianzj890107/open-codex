"""End-to-end turn-loop tests against a stub model client.

No network: a `StubClient` replays scripted assistant turns, which lets the
whole loop — tool dispatch, result feedback, multi-round continuation,
compaction — be exercised deterministically.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from open_codex.agent import Session
from open_codex.config import BUILTIN_PROVIDERS, Config
from open_codex.providers.base import (
    Message,
    ModelClient,
    StreamDone,
    StreamEvent,
    TextDelta,
    ToolCall,
    ToolSpec,
    Usage,
)


class StubClient(ModelClient):
    """Replays a scripted list of assistant turns, one per round."""

    def __init__(self, turns: list[Message]) -> None:
        super().__init__(provider=BUILTIN_PROVIDERS["ollama"], model="stub")
        self.turns = list(turns)
        self.calls: list[list[Message]] = []

    async def stream(  # type: ignore[override]
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        *,
        system: str,
        max_output_tokens: int,
        temperature: float | None = None,
    ) -> AsyncIterator[StreamEvent]:
        self.calls.append(list(messages))
        turn = self.turns.pop(0) if self.turns else Message(role="assistant", content="done")

        if turn.content:
            for piece in turn.content.split(" "):
                yield TextDelta(piece + " ")

        yield StreamDone(
            message=turn,
            usage=Usage(input_tokens=10, output_tokens=5, total_tokens=15),
            finish_reason="tool_calls" if turn.tool_calls else "stop",
        )


def make_config(tmp_path: Path, **kwargs) -> Config:
    return Config(
        model="stub",
        provider=BUILTIN_PROVIDERS["ollama"],
        cwd=tmp_path.resolve(),
        approval_policy=kwargs.pop("approval_policy", "never"),
        include_agents_md=kwargs.pop("include_agents_md", False),
        **kwargs,
    )


async def approve_all(**_kwargs) -> str:
    return "approve"


async def reject_all(**_kwargs) -> str:
    return "reject"


def make_session(tmp_path: Path, turns: list[Message], **cfg) -> Session:
    config = make_config(tmp_path, **cfg)
    session = Session(config, approve=approve_all, ephemeral=True)
    session.client = StubClient(turns)
    return session


async def collect(session: Session, prompt: str) -> list:
    return [evt async for evt in session.run_turn(prompt)]


# ---------------------------------------------------------------- basic loop


@pytest.mark.asyncio
async def test_plain_answer_ends_the_turn(tmp_path):
    session = make_session(tmp_path, [Message(role="assistant", content="Hello there")])
    events = await collect(session, "hi")

    kinds = [e.kind for e in events]
    assert "final" in kinds
    assert "turn_end" in kinds
    text = "".join(e.data["text"] for e in events if e.kind == "text_delta")
    assert "Hello there" in text


@pytest.mark.asyncio
async def test_history_accumulates(tmp_path):
    session = make_session(tmp_path, [Message(role="assistant", content="ok")])
    await collect(session, "first")

    assert [m.role for m in session.messages] == ["user", "assistant"]
    assert session.messages[0].content == "first"


@pytest.mark.asyncio
async def test_usage_is_accumulated(tmp_path):
    session = make_session(tmp_path, [Message(role="assistant", content="ok")])
    await collect(session, "hi")
    assert session.usage.total_tokens == 15


# ------------------------------------------------------------- tool dispatch


@pytest.mark.asyncio
async def test_tool_call_result_is_fed_back(tmp_path):
    """The loop must round-trip a tool result into the next request."""
    turns = [
        Message(
            role="assistant",
            tool_calls=[
                ToolCall(id="c1", name="read_file", arguments={"path": "note.txt"})
            ],
        ),
        Message(role="assistant", content="The file says hello."),
    ]
    (tmp_path / "note.txt").write_text("hello\n", encoding="utf-8")

    session = make_session(tmp_path, turns)
    events = await collect(session, "read note.txt")

    roles = [m.role for m in session.messages]
    assert roles == ["user", "assistant", "tool", "assistant"]

    tool_message = session.messages[2]
    assert tool_message.tool_call_id == "c1"
    assert "hello" in tool_message.content

    # The second request must have carried the tool result.
    second_request = session.client.calls[1]  # type: ignore[attr-defined]
    assert any(m.role == "tool" for m in second_request)

    assert [e.kind for e in events].count("tool_start") == 1


@pytest.mark.asyncio
async def test_apply_patch_creates_a_file(tmp_path):
    patch = (
        "*** Begin Patch\n*** Add File: made.py\n+print('hi')\n*** End Patch\n"
    )
    turns = [
        Message(
            role="assistant",
            tool_calls=[ToolCall(id="c1", name="apply_patch", arguments={"patch": patch})],
        ),
        Message(role="assistant", content="Created it."),
    ]
    session = make_session(tmp_path, turns)
    await collect(session, "make a file")

    assert (tmp_path / "made.py").read_text(encoding="utf-8") == "print('hi')\n"


@pytest.mark.asyncio
async def test_rejected_patch_leaves_disk_untouched(tmp_path):
    patch = "*** Begin Patch\n*** Add File: nope.py\n+x = 1\n*** End Patch\n"
    turns = [
        Message(
            role="assistant",
            tool_calls=[ToolCall(id="c1", name="apply_patch", arguments={"patch": patch})],
        ),
        Message(role="assistant", content="Understood."),
    ]
    config = make_config(tmp_path, approval_policy="untrusted")
    session = Session(config, approve=reject_all, ephemeral=True)
    session.client = StubClient(turns)

    await collect(session, "make a file")

    assert not (tmp_path / "nope.py").exists()
    assert "declined" in session.messages[2].content


@pytest.mark.asyncio
async def test_read_only_mode_hides_apply_patch(tmp_path):
    session = make_session(tmp_path, [], sandbox_mode="read-only")
    names = {spec.name for spec in session.tool_specs()}
    assert "apply_patch" not in names
    assert "shell" in names


@pytest.mark.asyncio
async def test_update_plan_is_recorded(tmp_path):
    turns = [
        Message(
            role="assistant",
            tool_calls=[
                ToolCall(
                    id="c1",
                    name="update_plan",
                    arguments={
                        "plan": [
                            {"step": "read the code", "status": "completed"},
                            {"step": "write the fix", "status": "in_progress"},
                        ]
                    },
                )
            ],
        ),
        Message(role="assistant", content="Working on it."),
    ]
    session = make_session(tmp_path, turns)
    await collect(session, "plan it")

    assert len(session.plan.steps) == 2
    assert session.plan.progress() == (1, 2)


@pytest.mark.asyncio
async def test_unknown_tool_is_reported_not_fatal(tmp_path):
    turns = [
        Message(
            role="assistant",
            tool_calls=[ToolCall(id="c1", name="nonexistent", arguments={})],
        ),
        Message(role="assistant", content="I'll try something else."),
    ]
    session = make_session(tmp_path, turns)
    events = await collect(session, "go")

    assert "Unknown tool" in session.messages[2].content
    assert any(e.kind == "final" for e in events)


@pytest.mark.asyncio
async def test_malformed_tool_arguments_are_reported(tmp_path):
    turns = [
        Message(
            role="assistant",
            tool_calls=[
                ToolCall(
                    id="c1",
                    name="read_file",
                    arguments={"__parse_error__": "{bad json", "__tool__": "read_file"},
                )
            ],
        ),
        Message(role="assistant", content="Retrying."),
    ]
    session = make_session(tmp_path, turns)
    await collect(session, "go")
    assert "not valid JSON" in session.messages[2].content


@pytest.mark.asyncio
async def test_read_file_outside_workspace_is_blocked(tmp_path):
    turns = [
        Message(
            role="assistant",
            tool_calls=[
                ToolCall(id="c1", name="read_file", arguments={"path": "../secret.txt"})
            ],
        ),
        Message(role="assistant", content="Blocked."),
    ]
    (tmp_path.parent / "secret.txt").write_text("classified\n", encoding="utf-8")

    session = make_session(tmp_path, turns)
    await collect(session, "read it")

    assert "outside the workspace" in session.messages[2].content
    assert "classified" not in session.messages[2].content


# -------------------------------------------------------------- interruption


@pytest.mark.asyncio
async def test_interrupt_mid_turn_stops_before_the_next_tool(tmp_path):
    turns = [
        Message(
            role="assistant",
            tool_calls=[ToolCall(id="c1", name="read_file", arguments={"path": "a.txt"})],
        ),
        Message(role="assistant", content="should never run"),
    ]
    (tmp_path / "a.txt").write_text("x\n", encoding="utf-8")

    session = make_session(tmp_path, turns)

    events = []
    async for evt in session.run_turn("go"):
        events.append(evt)
        # Interrupt the moment the model asks for its first tool.
        if evt.kind == "tool_start":
            session.interrupt()

    assert any(e.kind == "interrupted" for e in events)
    assert not any(
        m.role == "assistant" and m.content == "should never run"
        for m in session.messages
    )


@pytest.mark.asyncio
async def test_a_stale_interrupt_does_not_kill_the_next_turn(tmp_path):
    """The flag is cleared per turn, so an interrupt cannot leak forward."""
    session = make_session(tmp_path, [Message(role="assistant", content="fresh")])
    session.interrupt()

    events = await collect(session, "go")
    assert any(e.kind == "final" for e in events)
    assert not any(e.kind == "interrupted" for e in events)


# ----------------------------------------------------------------- rollout


@pytest.mark.asyncio
async def test_rollout_roundtrip(tmp_path, monkeypatch):
    """A session written to disk must reload with the same history."""
    monkeypatch.setenv("OPEN_CODEX_HOME", str(tmp_path / "home"))

    from open_codex.rollout import list_sessions, load_messages

    config = make_config(tmp_path)
    session = Session(config, approve=approve_all)
    session.client = StubClient([Message(role="assistant", content="stored")])
    await collect(session, "remember this")

    sessions = list_sessions(limit=5)
    assert len(sessions) == 1
    assert sessions[0].turns == 1
    assert "remember this" in sessions[0].preview

    _meta, messages = load_messages(sessions[0].path)
    assert [m.role for m in messages] == ["user", "assistant"]
    assert messages[0].content == "remember this"
    assert messages[1].content == "stored"


@pytest.mark.asyncio
async def test_ephemeral_session_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("OPEN_CODEX_HOME", str(tmp_path / "home"))
    from open_codex.rollout import list_sessions

    session = make_session(tmp_path, [Message(role="assistant", content="x")])
    await collect(session, "hi")
    assert list_sessions(limit=5) == []
