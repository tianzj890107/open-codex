"""Wire-level tests against a real local HTTP server.

The stub-client tests exercise the turn loop but bypass HTTP entirely. These
start an actual socket server that speaks each provider's SSE dialect, so the
request shape, the streaming parser, and the tool-call accumulator are all
exercised for real.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import sys
from collections.abc import AsyncIterator

import pytest

from open_codex.config import ModelProvider
from open_codex.providers import create_client
from open_codex.providers.base import Message, StreamDone, TextDelta, ToolSpec


@pytest.fixture(scope="module")
def event_loop_policy():
    """Run this module on the selector loop.

    `asyncio.start_server` on the Windows Proactor loop leaves overlapped
    accepts pending at interpreter shutdown, which escalates from a warning to
    an access violation. Only the fake server here needs sockets without
    subprocesses, so the override is scoped to this module — `test_shell.py`
    stays on the default loop precisely because it must spawn processes.

    pytest-asyncio 1.4 deprecates overriding this fixture in favour of a
    `pytest_asyncio_loop_factories` hook, but that hook does not yet accept a
    module-scoped override and reintroduces the crash. A deprecation warning
    is the better trade against a hard interpreter fault; revisit when the
    replacement API supports per-module loop selection.
    """
    if sys.platform == "win32":
        return asyncio.WindowsSelectorEventLoopPolicy()
    return asyncio.get_event_loop_policy()

# Captured request bodies, so tests can assert on what was actually sent.
RECEIVED: list[dict] = []
SCRIPT: list[str] = []
STATUS: list[int] = [200]


async def _handle(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter
) -> None:
    """A minimal HTTP/1.1 responder.

    Deliberately an asyncio server rather than `http.server` in a thread: a
    blocking socket thread alongside the Windows Proactor loop crashes the
    interpreter during loop teardown.
    """
    try:
        request_line = await reader.readline()
        if not request_line:
            return
        path = request_line.decode().split(" ")[1] if b" " in request_line else "/"

        headers: dict[str, str] = {}
        while True:
            line = await reader.readline()
            if line in (b"\r\n", b"\n", b""):
                break
            name, _, value = line.decode().partition(":")
            headers[name.strip()] = value.strip()

        length = int(headers.get("Content-Length", "0"))
        raw = await reader.readexactly(length) if length else b"{}"
        RECEIVED.append(
            {"path": path, "headers": headers, "body": json.loads(raw.decode() or "{}")}
        )

        status = STATUS[0]
        content_type = (
            "text/event-stream" if status < 400 else "application/json"
        )
        body = (
            "".join(SCRIPT)
            if status < 400
            else json.dumps({"error": {"message": "invalid key"}})
        )

        # Connection: close lets the client see end-of-body at EOF, which is
        # how SSE terminates here.
        writer.write(
            (
                f"HTTP/1.1 {status} X\r\n"
                f"Content-Type: {content_type}\r\n"
                f"Content-Length: {len(body.encode())}\r\n"
                "Connection: close\r\n"
                "\r\n"
            ).encode()
        )
        writer.write(body.encode())
        await writer.drain()
    except (asyncio.IncompleteReadError, ConnectionResetError):
        return
    finally:
        writer.close()
        with contextlib.suppress(ConnectionResetError, BrokenPipeError):
            await writer.wait_closed()


@pytest.fixture()
async def server() -> AsyncIterator[str]:
    RECEIVED.clear()
    STATUS[0] = 200
    srv = await asyncio.start_server(_handle, "127.0.0.1", 0)
    host, port = srv.sockets[0].getsockname()[:2]
    try:
        yield f"http://{host}:{port}"
    finally:
        srv.close()
        await srv.wait_closed()


def sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


# ------------------------------------------------------- chat completions


def chat_provider(base_url: str) -> ModelProvider:
    return ModelProvider(
        name="test-chat", base_url=base_url, wire_api="chat", api_key="test-key"
    )


@pytest.mark.asyncio
async def test_chat_streams_text_and_usage(server):
    SCRIPT[:] = [
        sse({"choices": [{"delta": {"content": "Hello"}}]}),
        sse({"choices": [{"delta": {"content": " world"}}]}),
        sse({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
        sse(
            {
                "choices": [],
                "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
            }
        ),
        "data: [DONE]\n\n",
    ]

    client = create_client(chat_provider(server), "test-model")
    events = [
        e
        async for e in client.stream(
            [Message(role="user", content="hi")],
            [],
            system="be brief",
            max_output_tokens=100,
        )
    ]

    text = "".join(e.text for e in events if isinstance(e, TextDelta))
    assert text == "Hello world"

    done = events[-1]
    assert isinstance(done, StreamDone)
    assert done.message.content == "Hello world"
    assert done.usage.total_tokens == 15
    assert done.finish_reason == "stop"


@pytest.mark.asyncio
async def test_chat_sends_auth_and_system(server):
    SCRIPT[:] = [sse({"choices": [{"delta": {}, "finish_reason": "stop"}]}), "data: [DONE]\n\n"]

    client = create_client(chat_provider(server), "test-model")
    async for _ in client.stream(
        [Message(role="user", content="hi")], [], system="SYSTEM TEXT", max_output_tokens=64
    ):
        pass

    request = RECEIVED[0]
    assert request["path"] == "/chat/completions"
    assert request["headers"]["Authorization"] == "Bearer test-key"

    messages = request["body"]["messages"]
    assert messages[0] == {"role": "system", "content": "SYSTEM TEXT"}
    assert messages[1]["content"] == "hi"
    assert request["body"]["stream"] is True
    assert request["body"]["max_tokens"] == 64


@pytest.mark.asyncio
async def test_chat_reassembles_a_split_tool_call(server):
    """Arguments arrive as fragments; the accumulator must rebuild the JSON."""
    SCRIPT[:] = [
        sse(
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "function": {"name": "shell", "arguments": ""},
                                }
                            ]
                        }
                    }
                ]
            }
        ),
        sse(
            {
                "choices": [
                    {"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"comm'}}]}}
                ]
            }
        ),
        sse(
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {"index": 0, "function": {"arguments": 'and": "ls -la"}'}}
                            ]
                        }
                    }
                ]
            }
        ),
        sse({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}),
        "data: [DONE]\n\n",
    ]

    client = create_client(chat_provider(server), "test-model")
    done = None
    async for evt in client.stream(
        [Message(role="user", content="list files")],
        [ToolSpec(name="shell", description="run", parameters={"type": "object"})],
        system="",
        max_output_tokens=100,
    ):
        if isinstance(evt, StreamDone):
            done = evt

    assert done is not None
    assert len(done.message.tool_calls) == 1
    call = done.message.tool_calls[0]
    assert call.id == "call_1"
    assert call.name == "shell"
    assert call.arguments == {"command": "ls -la"}
    assert done.finish_reason == "tool_calls"


@pytest.mark.asyncio
async def test_chat_tool_result_roundtrip_shape(server):
    """A tool result must go back as role=tool with its call id."""
    SCRIPT[:] = [sse({"choices": [{"delta": {}, "finish_reason": "stop"}]}), "data: [DONE]\n\n"]

    from open_codex.providers.base import ToolCall

    history = [
        Message(role="user", content="run it"),
        Message(
            role="assistant",
            tool_calls=[ToolCall(id="c1", name="shell", arguments={"command": "ls"})],
        ),
        Message(role="tool", content="exit_code: 0", tool_call_id="c1"),
    ]

    client = create_client(chat_provider(server), "test-model")
    async for _ in client.stream(history, [], system="", max_output_tokens=64):
        pass

    messages = RECEIVED[0]["body"]["messages"]
    assistant = messages[1]
    assert assistant["tool_calls"][0]["function"]["name"] == "shell"
    assert messages[2] == {
        "role": "tool",
        "tool_call_id": "c1",
        "content": "exit_code: 0",
    }


@pytest.mark.asyncio
async def test_chat_reads_deepseek_reasoning_field(server):
    """DeepSeek-style endpoints expose reasoning under a non-standard key."""
    from open_codex.providers.base import ReasoningDelta

    SCRIPT[:] = [
        sse({"choices": [{"delta": {"reasoning_content": "let me think"}}]}),
        sse({"choices": [{"delta": {"content": "answer"}}]}),
        sse({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
        "data: [DONE]\n\n",
    ]

    client = create_client(chat_provider(server), "test-model")
    events = [
        e
        async for e in client.stream(
            [Message(role="user", content="hi")], [], system="", max_output_tokens=64
        )
    ]

    reasoning = "".join(e.text for e in events if isinstance(e, ReasoningDelta))
    assert reasoning == "let me think"


# ------------------------------------------------------------------ anthropic


@pytest.mark.asyncio
async def test_anthropic_headers_and_system_placement(server):
    SCRIPT[:] = [
        "event: message_start\ndata: "
        + json.dumps({"type": "message_start", "message": {"usage": {"input_tokens": 5}}})
        + "\n\n",
        "event: message_stop\ndata: " + json.dumps({"type": "message_stop"}) + "\n\n",
    ]

    provider = ModelProvider(
        name="test-anthropic",
        base_url=server,
        wire_api="anthropic",
        api_key="sk-ant-test",
    )
    client = create_client(provider, "claude-opus-5")
    async for _ in client.stream(
        [Message(role="user", content="hi")], [], system="SYS", max_output_tokens=1024
    ):
        pass

    request = RECEIVED[0]
    assert request["path"] == "/messages"
    assert request["headers"]["x-api-key"] == "sk-ant-test"
    assert request["headers"]["anthropic-version"] == "2023-06-01"
    # The system prompt is a top-level field, not a message.
    assert request["body"]["system"] == "SYS"
    assert request["body"]["messages"][0]["role"] == "user"
    assert request["body"]["max_tokens"] == 1024


@pytest.mark.asyncio
async def test_anthropic_tool_use_block(server):
    def event(name: str, payload: dict) -> str:
        return f"event: {name}\ndata: {json.dumps(payload)}\n\n"

    SCRIPT[:] = [
        event("message_start", {"type": "message_start", "message": {"usage": {"input_tokens": 9}}}),
        event(
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "tool_use", "id": "toolu_1", "name": "shell"},
            },
        ),
        event(
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": '{"command"'},
            },
        ),
        event(
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": ': "pwd"}'},
            },
        ),
        event("content_block_stop", {"type": "content_block_stop", "index": 0}),
        event(
            "message_delta",
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 7}},
        ),
        event("message_stop", {"type": "message_stop"}),
    ]

    provider = ModelProvider(
        name="test-anthropic", base_url=server, wire_api="anthropic", api_key="sk-ant-test"
    )
    client = create_client(provider, "claude-opus-5")

    done = None
    async for evt in client.stream(
        [Message(role="user", content="where am i")],
        [ToolSpec(name="shell", description="run", parameters={"type": "object"})],
        system="",
        max_output_tokens=1024,
    ):
        if isinstance(evt, StreamDone):
            done = evt

    assert done is not None
    assert len(done.message.tool_calls) == 1
    assert done.message.tool_calls[0].arguments == {"command": "pwd"}
    assert done.usage.input_tokens == 9
    assert done.usage.output_tokens == 7


@pytest.mark.asyncio
async def test_anthropic_merges_parallel_tool_results(server):
    """Consecutive tool results must land in one user turn."""
    SCRIPT[:] = ["event: message_stop\ndata: " + json.dumps({"type": "message_stop"}) + "\n\n"]

    from open_codex.providers.base import ToolCall

    history = [
        Message(role="user", content="go"),
        Message(
            role="assistant",
            tool_calls=[
                ToolCall(id="a", name="shell", arguments={"command": "ls"}),
                ToolCall(id="b", name="shell", arguments={"command": "pwd"}),
            ],
        ),
        Message(role="tool", content="out-a", tool_call_id="a"),
        Message(role="tool", content="out-b", tool_call_id="b"),
    ]

    provider = ModelProvider(
        name="test-anthropic", base_url=server, wire_api="anthropic", api_key="k"
    )
    client = create_client(provider, "claude-opus-5")
    async for _ in client.stream(history, [], system="", max_output_tokens=512):
        pass

    messages = RECEIVED[0]["body"]["messages"]
    assert len(messages) == 3  # user, assistant, and ONE merged tool-result turn
    results = messages[2]["content"]
    assert [b["tool_use_id"] for b in results] == ["a", "b"]


# ------------------------------------------------------------------ responses


@pytest.mark.asyncio
async def test_responses_streams_text_and_flattens_history(server):
    SCRIPT[:] = [
        sse({"type": "response.output_text.delta", "delta": "part one "}),
        sse({"type": "response.output_text.delta", "delta": "part two"}),
        sse(
            {
                "type": "response.completed",
                "response": {"usage": {"input_tokens": 4, "output_tokens": 6, "total_tokens": 10}},
            }
        ),
    ]

    provider = ModelProvider(
        name="test-responses", base_url=server, wire_api="responses", api_key="key"
    )
    client = create_client(provider, "gpt-test")

    events = [
        e
        async for e in client.stream(
            [Message(role="user", content="hi")], [], system="INSTRUCTIONS", max_output_tokens=99
        )
    ]

    text = "".join(e.text for e in events if isinstance(e, TextDelta))
    assert text == "part one part two"

    body = RECEIVED[0]["body"]
    assert RECEIVED[0]["path"] == "/responses"
    assert body["instructions"] == "INSTRUCTIONS"
    assert body["input"][0]["content"][0]["type"] == "input_text"

    done = events[-1]
    assert isinstance(done, StreamDone)
    assert done.usage.total_tokens == 10


@pytest.mark.asyncio
async def test_responses_function_call(server):
    SCRIPT[:] = [
        sse(
            {
                "type": "response.output_item.added",
                "item": {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_x",
                    "name": "read_file",
                },
            }
        ),
        sse(
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_1",
                "delta": '{"path": "a.py"}',
            }
        ),
        sse(
            {
                "type": "response.output_item.done",
                "item": {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_x",
                    "name": "read_file",
                    "arguments": '{"path": "a.py"}',
                },
            }
        ),
        sse({"type": "response.completed", "response": {"usage": {}}}),
    ]

    provider = ModelProvider(
        name="test-responses", base_url=server, wire_api="responses", api_key="key"
    )
    client = create_client(provider, "gpt-test")

    done = None
    async for evt in client.stream(
        [Message(role="user", content="read a.py")],
        [ToolSpec(name="read_file", description="", parameters={"type": "object"})],
        system="",
        max_output_tokens=99,
    ):
        if isinstance(evt, StreamDone):
            done = evt

    assert done is not None
    assert done.message.tool_calls[0].id == "call_x"
    assert done.message.tool_calls[0].arguments == {"path": "a.py"}
    assert done.finish_reason == "tool_calls"


# ---------------------------------------------------------------- error paths


@pytest.mark.asyncio
async def test_auth_error_is_typed(server):
    """A 401 must surface as AuthError, not a generic ProviderError."""
    from open_codex.errors import AuthError

    STATUS[0] = 401
    client = create_client(chat_provider(server), "m")

    with pytest.raises(AuthError, match="invalid key"):
        async for _ in client.stream(
            [Message(role="user", content="hi")], [], system="", max_output_tokens=10
        ):
            pass


@pytest.mark.asyncio
async def test_server_error_is_retried_then_raised(server):
    """5xx is retryable, so the client must try more than once before failing."""
    from open_codex.errors import ProviderError

    STATUS[0] = 503
    provider = ModelProvider(
        name="test-chat",
        base_url=server,
        wire_api="chat",
        api_key="k",
        request_max_retries=2,
    )
    client = create_client(provider, "m")

    with pytest.raises(ProviderError):
        async for _ in client.stream(
            [Message(role="user", content="hi")], [], system="", max_output_tokens=10
        ):
            pass

    assert len(RECEIVED) == 2
