"""The interactive REPL.

Streaming output is written directly to the console rather than through a Rich
Live region: a scrolling transcript survives resizes, pipes, and terminal
quirks that a full-screen layout does not, and it keeps the whole session in
the user's scrollback.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.patch_stdout import patch_stdout
from rich.console import Console
from rich.text import Text

from .. import __version__
from ..agent import Session
from ..config import Config, home_dir
from ..tools.mcp import McpClient
from ..tools.shell import ExecResult
from . import render

HELP = """\
Commands

  /help                 show this message
  /plan                 show the current plan
  /status               model, workspace, and context usage
  /diff                 show uncommitted changes in the workspace
  /compact              summarise the conversation now
  /approval <mode>      untrusted | on-request | on-failure | never
  /sandbox <mode>       read-only | workspace-write | danger-full-access
  /clear                start a fresh conversation in this session
  /quit                 exit

Anything else is sent to the agent. Ctrl-C interrupts a running turn; Ctrl-D exits.
"""


class Repl:
    def __init__(self, config: Config, *, session: Session | None = None) -> None:
        self.config = config
        self.console = Console()
        self.mcp = McpClient()
        self.session = session
        self._streaming_text = False
        self._streaming_reasoning = False

        history_path = home_dir() / "history"
        history_path.parent.mkdir(parents=True, exist_ok=True)

        bindings = KeyBindings()

        @bindings.add("escape", "enter")
        def _(event: Any) -> None:
            """Alt-Enter inserts a newline; Enter alone submits."""
            event.current_buffer.insert_text("\n")

        self.prompt = PromptSession(
            history=FileHistory(str(history_path)),
            key_bindings=bindings,
            multiline=False,
        )

    # -- lifecycle ---------------------------------------------------------

    async def run(self) -> int:
        render.banner(
            self.console,
            version=__version__,
            model=self.config.model,
            provider=self.config.provider.name,
            cwd=str(self.config.cwd),
        )

        if self.config.provider.requires_auth() and not self.config.provider.resolve_api_key():
            env_key = self.config.provider.env_key or "the provider's API key"
            self.console.print(
                render.render_error(
                    f"No credentials for provider {self.config.provider.name!r}.\n"
                    f"Set {env_key} in your environment, or choose another provider "
                    f"with --provider (e.g. --provider ollama for a local model)."
                )
            )
            return 1

        await self.mcp.start_all(self.config.mcp_servers)
        for problem in self.mcp.errors:
            self.console.print(Text(f"  {problem}", style=render.STYLE_FAIL))

        if self.session is None:
            self.session = Session(self.config, approve=self._approve)
        else:
            self.session.tools.approve = self._approve

        self.session.tools.mcp_tools = self.mcp.tool_specs
        self.session.tools.mcp_call = self.mcp.call
        if self.mcp.tool_specs:
            names = ", ".join(sorted(self.mcp.tool_specs))
            self.console.print(Text(f"  MCP tools: {names}", style=render.STYLE_DIM))
            self.console.print()

        try:
            return await self._loop()
        finally:
            await self.mcp.stop_all()

    async def _loop(self) -> int:
        while True:
            try:
                with patch_stdout():
                    line = await self.prompt.prompt_async(
                        HTML("<ansicyan><b>› </b></ansicyan>")
                    )
            except (EOFError, KeyboardInterrupt):
                self.console.print(Text("bye", style=render.STYLE_DIM))
                return 0

            text = line.strip()
            if not text:
                continue

            if text.startswith("/"):
                if await self._handle_command(text):
                    return 0
                continue

            await self._run_turn(text)

    # -- commands ----------------------------------------------------------

    async def _handle_command(self, line: str) -> bool:
        """Returns True when the REPL should exit."""
        parts = line.split()
        name, args = parts[0].lower(), parts[1:]
        assert self.session is not None

        if name in ("/quit", "/exit"):
            return True

        if name == "/help":
            self.console.print(Text(HELP, style=render.STYLE_DIM))

        elif name == "/plan":
            self.console.print(render.render_plan(self.session.plan))

        elif name == "/status":
            used, window = self.session.context_usage()
            self.console.print(
                render.render_status(
                    model=self.config.model,
                    provider=self.config.provider.name,
                    cwd=str(self.config.cwd),
                    approval=self.config.approval_policy,
                    sandbox=self.config.sandbox_mode,
                    used_tokens=used,
                    context_window=window,
                )
            )
            usage = self.session.usage
            self.console.print(
                Text(
                    f"  tokens this session: {usage.input_tokens} in / "
                    f"{usage.output_tokens} out",
                    style=render.STYLE_DIM,
                )
            )

        elif name == "/diff":
            await self._show_git_diff()

        elif name == "/compact":
            async for evt in self.session._compact():  # noqa: SLF001 - deliberate
                self._render_event(evt)

        elif name == "/clear":
            self.session.messages.clear()
            self.console.print(Text("  conversation cleared", style=render.STYLE_DIM))

        elif name == "/approval":
            self._set_mode("approval_policy", args, ("untrusted", "on-request", "on-failure", "never"))

        elif name == "/sandbox":
            self._set_mode(
                "sandbox_mode", args, ("read-only", "workspace-write", "danger-full-access")
            )

        else:
            self.console.print(
                Text(f"  unknown command: {name} (try /help)", style=render.STYLE_FAIL)
            )

        self.console.print()
        return False

    def _set_mode(self, field: str, args: list[str], allowed: tuple[str, ...]) -> None:
        assert self.session is not None
        if not args or args[0] not in allowed:
            current = getattr(self.config, field)
            self.console.print(
                Text(
                    f"  current: {current}\n  options: {', '.join(allowed)}",
                    style=render.STYLE_DIM,
                )
            )
            return
        self.config = self.config.with_overrides(**{field: args[0]})
        self.session.config = self.config
        self.session.tools.config = self.config
        self.console.print(Text(f"  {field} = {args[0]}", style=render.STYLE_OK))

    async def _show_git_diff(self) -> None:
        from ..tools.shell import run_command

        result = await run_command("git diff --stat && git diff", self.config.cwd)
        if not result.output.strip():
            self.console.print(Text("  no uncommitted changes", style=render.STYLE_DIM))
            return
        self.console.print(render.render_diff(result.output))

    # -- turn execution ----------------------------------------------------

    async def _run_turn(self, text: str) -> None:
        assert self.session is not None
        self.console.print()

        task = asyncio.create_task(self._consume(text))
        try:
            await task
        except asyncio.CancelledError:
            self.session.interrupt()
        except KeyboardInterrupt:
            self.session.interrupt()
            self.console.print(Text("\n  interrupted", style=render.STYLE_FAIL))
        self.console.print()

    async def _consume(self, text: str) -> None:
        assert self.session is not None
        try:
            async for evt in self.session.run_turn(text):
                self._render_event(evt)
        except KeyboardInterrupt:
            self.session.interrupt()
            self.console.print(Text("\n  interrupted", style=render.STYLE_FAIL))

    def _render_event(self, evt: Any) -> None:
        kind, data = evt.kind, evt.data

        if kind == "reasoning_delta":
            self._end_text_stream()
            if not self._streaming_reasoning:
                self.console.print(Text("thinking", style=render.STYLE_DIM))
                self._streaming_reasoning = True
            self.console.print(render.render_reasoning(data["text"]), end="")

        elif kind == "text_delta":
            self._end_reasoning_stream()
            self._streaming_text = True
            self.console.print(Text(data["text"], style=render.STYLE_AGENT), end="")

        elif kind == "message" or kind == "tool_start":
            self._end_streams()

        elif kind == "command_start":
            self.console.print(render.render_command(data["command"], data.get("cwd")))

        elif kind == "command_end":
            result = ExecResult(
                command=[],
                cwd=data.get("cwd", ""),
                exit_code=data.get("exit_code"),
                output=data.get("output", ""),
                duration_ms=data.get("duration_ms", 0),
            )
            self.console.print(render.render_command_result(result))
            self.console.print()

        elif kind == "patch_applied":
            self.console.print(render.render_diff(data.get("diff", "")))
            self.console.print(Text(data.get("summary", ""), style=render.STYLE_OK))
            self.console.print()

        elif kind == "file_read":
            self.console.print(
                Text(
                    f"  read {data['path']} ({data['lines']} lines)",
                    style=render.STYLE_DIM,
                )
            )

        elif kind == "plan_updated":
            self.console.print(render.render_plan(data["plan"]))
            self.console.print()

        elif kind == "tool_end":
            if not data.get("success"):
                self.console.print(
                    Text(f"  {data['name']} failed", style=render.STYLE_FAIL)
                )

        elif kind == "compaction_start":
            self._end_streams()
            self.console.print(Text("  compacting conversation…", style=render.STYLE_DIM))

        elif kind == "compaction_end":
            self.console.print(
                Text(
                    f"  compacted: ~{data['before']} → ~{data['after']} tokens",
                    style=render.STYLE_DIM,
                )
            )
            self.console.print()

        elif kind == "error":
            self._end_streams()
            self.console.print(render.render_error(data["message"]))

        elif kind == "interrupted":
            self._end_streams()
            self.console.print(Text("  interrupted", style=render.STYLE_FAIL))

        elif kind in ("final", "turn_end", "turn_start"):
            self._end_streams()

    def _end_text_stream(self) -> None:
        if self._streaming_text:
            self.console.print()
            self._streaming_text = False

    def _end_reasoning_stream(self) -> None:
        if self._streaming_reasoning:
            self.console.print()
            self.console.print()
            self._streaming_reasoning = False

    def _end_streams(self) -> None:
        self._end_text_stream()
        self._end_reasoning_stream()

    # -- approvals ---------------------------------------------------------

    async def _approve(self, *, title: str, detail: str, reason: str, kind: str) -> str:
        self._end_streams()
        self.console.print()

        if kind == "patch":
            self.console.print(render.render_patch_preview(detail, reason))
        else:
            self.console.print(Text(title, style="bold yellow"))
            self.console.print(render.render_command(detail))
            if reason:
                self.console.print(Text(f"  {reason}", style=render.STYLE_DIM))

        self.console.print(
            Text(
                "  [y] approve   [a] approve for session   [n] reject",
                style=render.STYLE_DIM,
            )
        )

        try:
            with patch_stdout():
                answer = await self.prompt.prompt_async(HTML("<ansiyellow>? </ansiyellow>"))
        except (EOFError, KeyboardInterrupt):
            return "reject"

        choice = answer.strip().lower()
        if choice in ("y", "yes", ""):
            return "approve"
        if choice in ("a", "always", "session"):
            return "approve_session"
        return "reject"


async def run_repl(config: Config, *, resume_path: Path | None = None) -> int:
    session: Session | None = None

    if resume_path is not None:
        from ..rollout import load_messages

        meta, messages = load_messages(resume_path)
        session = Session(
            config,
            approve=lambda **_: "reject",  # replaced by Repl.run
            messages=messages,
            resumed_from=meta,
        )

    return await Repl(config, session=session).run()
