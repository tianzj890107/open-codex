"""Command-line entry point."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from . import __version__
from .config import (
    BUILTIN_PROVIDERS,
    DEFAULT_MODEL_BY_PROVIDER,
    Config,
    config_path,
    home_dir,
    load_config,
    parse_override,
    write_default_config,
)
from .errors import ConfigError, OpenCodexError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="open-codex",
        description="An open-source, Python-based coding agent CLI.",
    )
    parser.add_argument("--version", action="version", version=f"open-codex {__version__}")

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-m", "--model", help="Model id to use.")
    common.add_argument(
        "-p",
        "--provider",
        help=f"Provider name. Built-ins: {', '.join(sorted(BUILTIN_PROVIDERS))}.",
    )
    common.add_argument("--profile", help="Config profile to apply.")
    common.add_argument("-C", "--cd", dest="cwd", help="Workspace directory.")
    common.add_argument(
        "-a",
        "--approval",
        choices=["untrusted", "on-request", "on-failure", "never"],
        help="Approval policy.",
    )
    common.add_argument(
        "-s",
        "--sandbox",
        choices=["read-only", "workspace-write", "danger-full-access"],
        help="Filesystem policy.",
    )
    common.add_argument(
        "-c",
        "--config",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a config value (repeatable).",
    )

    subparsers = parser.add_subparsers(dest="command")

    chat = subparsers.add_parser(
        "chat", parents=[common], help="Interactive session (default)."
    )
    chat.add_argument("prompt", nargs="*", help="Optional first message.")

    execute = subparsers.add_parser(
        "exec", parents=[common], help="Run one prompt non-interactively."
    )
    execute.add_argument("prompt", nargs="*", help="The prompt. Reads stdin when omitted.")
    execute.add_argument(
        "--json", action="store_true", help="Emit JSONL events instead of prose."
    )
    execute.add_argument(
        "--yes",
        action="store_true",
        help="Auto-approve every action. Only use in a workspace you trust.",
    )

    resume = subparsers.add_parser(
        "resume", parents=[common], help="Resume a previous session."
    )
    resume.add_argument("session", nargs="?", help="Session id or prefix. Omit for the latest.")

    sessions = subparsers.add_parser("sessions", help="Manage saved sessions.")
    sessions_sub = sessions.add_subparsers(dest="sessions_command")
    sessions_list = sessions_sub.add_parser("list", help="List sessions.")
    sessions_list.add_argument("-n", "--limit", type=int, default=20)
    sessions_list.add_argument("--here", action="store_true", help="Only this directory.")
    sessions_show = sessions_sub.add_parser("show", help="Print a session transcript.")
    sessions_show.add_argument("session")
    sessions_delete = sessions_sub.add_parser("delete", help="Delete a session.")
    sessions_delete.add_argument("session")

    config_cmd = subparsers.add_parser("config", help="Inspect configuration.")
    config_sub = config_cmd.add_subparsers(dest="config_command")
    config_sub.add_parser("init", help="Write a starter config file.")
    config_sub.add_parser("show", help="Print the resolved configuration.")
    config_sub.add_parser("path", help="Print the config file path.")

    subparsers.add_parser("providers", help="List known model providers.")

    doctor = subparsers.add_parser("doctor", help="Check the local setup.")
    doctor.add_argument("--verbose", action="store_true")

    return parser


def resolve_config(args: argparse.Namespace) -> Config:
    overrides = {}
    for item in getattr(args, "config", []) or []:
        key, value = parse_override(item)
        overrides[key] = value

    return load_config(
        cwd=Path(args.cwd).expanduser() if getattr(args, "cwd", None) else None,
        profile=getattr(args, "profile", None),
        provider_name=getattr(args, "provider", None),
        model=getattr(args, "model", None),
        approval_policy=getattr(args, "approval", None),
        sandbox_mode=getattr(args, "sandbox", None),
        overrides=overrides,
    )


# ------------------------------------------------------------------ commands


async def cmd_chat(args: argparse.Namespace) -> int:
    from .ui.repl import run_repl

    config = resolve_config(args)
    return await run_repl(config)


async def cmd_exec(args: argparse.Namespace) -> int:
    from .agent import Session
    from .tools.mcp import McpClient

    config = resolve_config(args)

    prompt = " ".join(args.prompt).strip()
    if not prompt and not sys.stdin.isatty():
        prompt = sys.stdin.read().strip()
    if not prompt:
        print("No prompt given.", file=sys.stderr)
        return 2

    if config.provider.requires_auth() and not config.provider.resolve_api_key():
        env_key = config.provider.env_key or "an API key"
        print(
            f"No credentials for provider {config.provider.name!r}. Set {env_key}.",
            file=sys.stderr,
        )
        return 1

    auto = args.yes

    async def approve(*, title: str, detail: str, reason: str, kind: str) -> str:
        if auto:
            return "approve"
        if not args.json:
            print(f"[declined without --yes] {title}: {detail}", file=sys.stderr)
        return "reject"

    mcp = McpClient()
    await mcp.start_all(config.mcp_servers)

    session = Session(config, approve=approve)
    session.tools.mcp_tools = mcp.tool_specs
    session.tools.mcp_call = mcp.call

    exit_code = 0
    try:
        async for evt in session.run_turn(prompt):
            if args.json:
                print(json.dumps(_jsonable(evt), ensure_ascii=False), flush=True)
                continue

            if evt.kind == "text_delta":
                print(evt.data["text"], end="", flush=True)
            elif evt.kind == "command_start":
                print(f"\n$ {evt.data['command']}", file=sys.stderr, flush=True)
            elif evt.kind == "patch_applied":
                print(f"\n{evt.data['summary']}", file=sys.stderr, flush=True)
            elif evt.kind == "error":
                print(f"\nerror: {evt.data['message']}", file=sys.stderr, flush=True)
                exit_code = 1
            elif evt.kind == "turn_end":
                print(flush=True)
    finally:
        await mcp.stop_all()

    return exit_code


def _jsonable(evt: object) -> dict[str, object]:
    from dataclasses import asdict, is_dataclass

    data = getattr(evt, "data", {}) or {}
    clean: dict[str, object] = {}
    for key, value in data.items():
        if is_dataclass(value) and not isinstance(value, type):
            clean[key] = asdict(value)
        elif isinstance(value, (str, int, float, bool)) or value is None:
            clean[key] = value
        else:
            clean[key] = str(value)
    return {"type": getattr(evt, "kind", "event"), **clean}


async def cmd_resume(args: argparse.Namespace) -> int:
    from .rollout import find_session, list_sessions
    from .ui.repl import run_repl

    config = resolve_config(args)

    if args.session:
        path = find_session(args.session)
        if path is None:
            print(f"No session matching {args.session!r}.", file=sys.stderr)
            return 1
    else:
        recent = list_sessions(limit=1)
        if not recent:
            print("No saved sessions.", file=sys.stderr)
            return 1
        path = recent[0].path

    return await run_repl(config, resume_path=path)


def cmd_sessions(args: argparse.Namespace) -> int:
    from rich.console import Console
    from rich.table import Table

    from .rollout import delete_session, find_session, list_sessions, load_messages

    console = Console()
    action = args.sessions_command or "list"

    if action == "list":
        cwd = Path.cwd().resolve() if args.here else None
        rows = list_sessions(limit=args.limit, cwd=cwd)
        if not rows:
            console.print("No saved sessions.", style="dim")
            return 0

        table = Table(show_header=True, header_style="bold", box=None, padding=(0, 2))
        table.add_column("id", style="cyan")
        table.add_column("when", style="dim")
        table.add_column("turns", justify="right", style="dim")
        table.add_column("model", style="dim")
        table.add_column("preview")

        for row in rows:
            table.add_row(
                row.id[:8],
                row.created_at[:16].replace("T", " "),
                str(row.turns),
                row.model,
                row.name or row.preview,
            )
        console.print(table)
        return 0

    if action == "show":
        path = find_session(args.session)
        if path is None:
            console.print(f"No session matching {args.session!r}.", style="red")
            return 1
        _meta, messages = load_messages(path)
        for msg in messages:
            if msg.role == "user":
                console.print(f"\nâ€º {msg.content}", style="bold cyan")
            elif msg.role == "assistant" and msg.content:
                console.print(msg.content)
            elif msg.role == "tool":
                console.print(f"  [{msg.name}] {msg.content[:200]}", style="dim")
        return 0

    if action == "delete":
        path = find_session(args.session)
        if path is None:
            console.print(f"No session matching {args.session!r}.", style="red")
            return 1
        delete_session(path)
        console.print(f"Deleted {path.name}", style="dim")
        return 0

    console.print("Usage: open-codex sessions [list|show|delete]", style="dim")
    return 2


def cmd_config(args: argparse.Namespace) -> int:
    from rich.console import Console

    console = Console()
    action = args.config_command or "show"

    if action == "path":
        print(config_path())
        return 0

    if action == "init":
        path = write_default_config()
        console.print(f"Config at {path}", style="green")
        return 0

    try:
        config = load_config()
    except ConfigError as exc:
        console.print(str(exc), style="red")
        return 1

    console.print(f"config file      {config_path()}", style="dim")
    console.print(f"home             {home_dir()}", style="dim")
    console.print(f"provider         {config.provider.name}")
    console.print(f"base_url         {config.provider.base_url}", style="dim")
    console.print(f"wire_api         {config.provider.wire_api}", style="dim")
    console.print(f"model            {config.model}")
    console.print(f"approval_policy  {config.approval_policy}")
    console.print(f"sandbox_mode     {config.sandbox_mode}")
    console.print(f"network_access   {config.network_access}", style="dim")
    console.print(f"context_window   {config.model_context_window}", style="dim")

    key = config.provider.resolve_api_key()
    if config.provider.requires_auth():
        status = "set" if key else f"MISSING ({config.provider.env_key})"
        console.print(f"credentials      {status}", style="green" if key else "red")
    else:
        console.print("credentials      not required", style="dim")

    if config.mcp_servers:
        console.print(f"mcp_servers      {len(config.mcp_servers)}", style="dim")
    return 0


def cmd_providers(_args: argparse.Namespace) -> int:
    from rich.console import Console
    from rich.table import Table

    table = Table(show_header=True, header_style="bold", box=None, padding=(0, 2))
    table.add_column("name", style="cyan")
    table.add_column("wire_api")
    table.add_column("default model", style="dim")
    table.add_column("credential", style="dim")

    for name, provider in sorted(BUILTIN_PROVIDERS.items()):
        has_key = bool(provider.resolve_api_key())
        credential = provider.env_key or "none needed"
        if provider.env_key:
            credential += " âœ“" if has_key else " âœ—"
        table.add_row(
            name,
            provider.wire_api,
            DEFAULT_MODEL_BY_PROVIDER.get(name, "-"),
            credential,
        )

    console = Console()
    console.print(table)
    # markup=False: the TOML table header would otherwise be eaten as Rich markup.
    console.print(
        "\nAdd your own under [model_providers.<name>] in the config file.",
        style="dim",
        markup=False,
    )
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    from rich.console import Console

    console = Console()
    ok = True

    console.print(f"open-codex {__version__}", style="bold")
    console.print(f"python     {sys.version.split()[0]}", style="dim")
    console.print(f"home       {home_dir()}", style="dim")

    cfg_path = config_path()
    console.print(
        f"config     {cfg_path} {'(exists)' if cfg_path.exists() else '(not created)'}",
        style="dim",
    )

    try:
        config = load_config()
    except ConfigError as exc:
        console.print(f"\nconfig error: {exc}", style="red")
        return 1

    console.print(f"\nprovider   {config.provider.name} â†’ {config.provider.base_url}")
    if config.provider.requires_auth():
        if config.provider.resolve_api_key():
            console.print("credential âœ“ present", style="green")
        else:
            console.print(
                f"credential âœ— missing â€” set {config.provider.env_key}", style="red"
            )
            ok = False
    else:
        console.print("credential â€“ not required", style="dim")

    import shutil

    for binary in ("git", "rg"):
        found = shutil.which(binary)
        console.print(
            f"{binary:<10} {'âœ“ ' + found if found else 'â€“ not found (optional)'}",
            style="dim" if found else "yellow",
        )

    if args.verbose:
        from .context import build_system_prompt, discover_agents_files

        files = discover_agents_files(config.cwd)
        console.print(f"\nAGENTS.md  {len(files)} file(s)", style="dim")
        for f in files:
            console.print(f"           {f.path}", style="dim")
        console.print(
            f"prompt     ~{len(build_system_prompt(config))} chars", style="dim"
        )

    return 0 if ok else 1


# ---------------------------------------------------------------------- main


async def _with_drain(coro: object) -> int:
    """Runs a command coroutine, then lets the event loop settle.

    On Windows the Proactor loop can tear down while IOCP still holds handles
    from subprocess and socket transports; the interpreter then faults during
    shutdown *after* the work has completed, turning a successful run into a
    0xC0000005 exit code. Yielding a couple of times lets those transports
    finish closing first. Harmless everywhere else.
    """
    result: int = await coro  # type: ignore[misc]
    for _ in range(3):
        await asyncio.sleep(0)
    if sys.platform == "win32":
        await asyncio.sleep(0.05)
    return result


def run_async(coro: object) -> int:
    return asyncio.run(_with_drain(coro))


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    command = args.command
    if command is None:
        # Bare `open-codex` starts a chat, matching the codex CLI.
        args = parser.parse_args(["chat", *(argv or sys.argv[1:])])
        command = "chat"

    try:
        if command == "chat":
            first = " ".join(getattr(args, "prompt", []) or []).strip()
            if first:
                # A prompt on the command line means one-shot execution.
                args.json = False
                args.yes = False
                return run_async(cmd_exec(args))
            return run_async(cmd_chat(args))
        if command == "exec":
            return run_async(cmd_exec(args))
        if command == "resume":
            return run_async(cmd_resume(args))
        if command == "sessions":
            return cmd_sessions(args)
        if command == "config":
            return cmd_config(args)
        if command == "providers":
            return cmd_providers(args)
        if command == "doctor":
            return cmd_doctor(args)
    except KeyboardInterrupt:
        return 130
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    except OpenCodexError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
