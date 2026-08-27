"""Minimal MCP client over stdio.

Speaks newline-delimited JSON-RPC 2.0 to external MCP servers, discovers their
tools, and exposes them to the model under `namespaced` names so two servers
offering a `search` tool cannot collide.

Only the subset the agent needs is implemented: initialize, tools/list, and
tools/call. Resources, prompts, and sampling are out of scope.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from dataclasses import dataclass, field
from typing import Any

from ..config import McpServerConfig
from ..providers.base import ToolSpec

JSONRPC_VERSION = "2.0"
PROTOCOL_VERSION = "2025-06-18"


@dataclass
class McpTool:
    server: str
    remote_name: str
    spec: ToolSpec


@dataclass
class ServerState:
    config: McpServerConfig
    process: asyncio.subprocess.Process
    tools: list[McpTool] = field(default_factory=list)
    _next_id: int = 0
    _pending: dict[int, asyncio.Future[Any]] = field(default_factory=dict)
    _reader: asyncio.Task[None] | None = None


class McpClient:
    """Manages every configured MCP server for one session."""

    def __init__(self) -> None:
        self._servers: dict[str, ServerState] = {}
        self._by_tool_name: dict[str, McpTool] = {}
        self.errors: list[str] = []

    @property
    def tool_specs(self) -> dict[str, ToolSpec]:
        return {name: tool.spec for name, tool in self._by_tool_name.items()}

    async def start_all(self, servers: tuple[McpServerConfig, ...]) -> None:
        """Launches every enabled server. A failure is recorded, not raised —
        one broken server must not prevent the session from starting."""
        enabled = [s for s in servers if s.enabled]
        if not enabled:
            return
        await asyncio.gather(*(self._start_one(s) for s in enabled))

    async def _start_one(self, config: McpServerConfig) -> None:
        import os

        try:
            process = await asyncio.create_subprocess_exec(
                config.command,
                *config.args,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                env={**os.environ, **config.env},
            )
        except (OSError, ValueError) as exc:
            self.errors.append(f"MCP server {config.name!r} failed to launch: {exc}")
            return

        state = ServerState(config=config, process=process)
        self._servers[config.name] = state
        state._reader = asyncio.create_task(self._read_loop(state))

        timeout = config.startup_timeout_ms / 1000
        try:
            await asyncio.wait_for(self._handshake(state), timeout=timeout)
            await asyncio.wait_for(self._load_tools(state), timeout=timeout)
        except asyncio.TimeoutError:
            self.errors.append(f"MCP server {config.name!r} timed out during startup.")
            await self._stop_one(state)
        except Exception as exc:  # noqa: BLE001 - never let one server break startup
            self.errors.append(f"MCP server {config.name!r} error: {exc}")
            await self._stop_one(state)

    async def _handshake(self, state: ServerState) -> None:
        await self._request(
            state,
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "open-codex", "version": "0.1.0"},
            },
        )
        self._notify(state, "notifications/initialized", {})

    async def _load_tools(self, state: ServerState) -> None:
        result = await self._request(state, "tools/list", {})
        for entry in (result or {}).get("tools", []):
            remote_name = entry.get("name")
            if not remote_name:
                continue
            local_name = f"{state.config.name}__{remote_name}"
            schema = entry.get("inputSchema") or {
                "type": "object",
                "properties": {},
            }
            tool = McpTool(
                server=state.config.name,
                remote_name=remote_name,
                spec=ToolSpec(
                    name=local_name,
                    description=(
                        entry.get("description")
                        or f"{remote_name} (from MCP server {state.config.name})"
                    ),
                    parameters=schema,
                ),
            )
            state.tools.append(tool)
            self._by_tool_name[local_name] = tool

    # -- transport ---------------------------------------------------------

    async def _read_loop(self, state: ServerState) -> None:
        stdout = state.process.stdout
        if stdout is None:
            return
        while True:
            try:
                raw = await stdout.readline()
            except (asyncio.CancelledError, ValueError):
                return
            if not raw:
                return
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(message, dict):
                continue
            request_id = message.get("id")
            if request_id is None:
                continue  # server-initiated notification; ignored
            future = state._pending.pop(request_id, None)
            if future is None or future.done():
                continue
            if "error" in message:
                detail = (message["error"] or {}).get("message", "unknown error")
                future.set_exception(RuntimeError(detail))
            else:
                future.set_result(message.get("result"))

    async def _request(
        self, state: ServerState, method: str, params: dict[str, Any]
    ) -> Any:
        state._next_id += 1
        request_id = state._next_id
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        state._pending[request_id] = future
        self._send(
            state,
            {"jsonrpc": JSONRPC_VERSION, "id": request_id, "method": method, "params": params},
        )
        return await future

    def _notify(self, state: ServerState, method: str, params: dict[str, Any]) -> None:
        self._send(state, {"jsonrpc": JSONRPC_VERSION, "method": method, "params": params})

    def _send(self, state: ServerState, payload: dict[str, Any]) -> None:
        stdin = state.process.stdin
        if stdin is None or stdin.is_closing():
            raise RuntimeError(f"MCP server {state.config.name!r} is not accepting input.")
        stdin.write((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))

    # -- public calls ------------------------------------------------------

    async def call(self, local_name: str, arguments: dict[str, Any]) -> str:
        tool = self._by_tool_name.get(local_name)
        if tool is None:
            return f"Unknown MCP tool: {local_name}"
        state = self._servers.get(tool.server)
        if state is None:
            return f"MCP server {tool.server!r} is not running."

        try:
            result = await asyncio.wait_for(
                self._request(
                    state,
                    "tools/call",
                    {"name": tool.remote_name, "arguments": arguments},
                ),
                timeout=120,
            )
        except asyncio.TimeoutError:
            return f"MCP tool {local_name} timed out."
        except Exception as exc:  # noqa: BLE001 - report to the model, don't crash
            return f"MCP tool {local_name} failed: {exc}"

        return _render_result(result)

    async def stop_all(self) -> None:
        await asyncio.gather(
            *(self._stop_one(s) for s in list(self._servers.values())),
            return_exceptions=True,
        )
        self._servers.clear()
        self._by_tool_name.clear()

    async def _stop_one(self, state: ServerState) -> None:
        if state._reader is not None:
            state._reader.cancel()
        for future in state._pending.values():
            if not future.done():
                future.cancel()
        state._pending.clear()
        try:
            if state.process.returncode is None:
                state.process.terminate()
                await asyncio.wait_for(state.process.wait(), timeout=5)
        except (asyncio.TimeoutError, ProcessLookupError, OSError):
            with contextlib.suppress(ProcessLookupError, OSError):
                state.process.kill()
        self._servers.pop(state.config.name, None)


def _render_result(result: Any) -> str:
    """Flattens an MCP tool result into text the model can read."""
    if result is None:
        return "(no result)"
    if isinstance(result, str):
        return result
    if not isinstance(result, dict):
        return json.dumps(result, ensure_ascii=False)

    parts: list[str] = []
    for block in result.get("content", []) or []:
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        if kind == "text":
            parts.append(str(block.get("text", "")))
        elif kind == "resource":
            resource = block.get("resource") or {}
            parts.append(str(resource.get("text") or resource.get("uri") or ""))
        else:
            parts.append(f"[{kind} content omitted]")

    text = "\n".join(p for p in parts if p).strip()
    if result.get("isError"):
        return f"Error: {text or 'the tool reported a failure'}"
    return text or json.dumps(result, ensure_ascii=False)
