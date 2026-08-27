"""Tool registry: what the model can call, and how each call is executed.

Tools are deliberately few. `codex-rs` exposes a broad surface, but the shell
plus a patch format covers almost everything a coding agent needs, and every
extra tool competes for the model's attention. MCP servers extend the set at
runtime without changing this file.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from ..config import Config
from ..errors import PatchError, SafetyError, ToolError
from ..providers.base import ToolSpec
from ..safety import Decision, assess_command, check_write_allowed, decide
from .apply_patch import apply_patch, summarise
from .plan import PLAN_TOOL_DESCRIPTION, PLAN_TOOL_SCHEMA, Plan, parse_plan
from .shell import DEFAULT_TIMEOUT_MS, ExecResult, render_command, run_command

SHELL_TOOL = "shell"
APPLY_PATCH_TOOL = "apply_patch"
UPDATE_PLAN_TOOL = "update_plan"
READ_FILE_TOOL = "read_file"


class ApprovalCallback(Protocol):
    """Asks the user to approve an action. Returns the decision."""

    async def __call__(
        self, *, title: str, detail: str, reason: str, kind: str
    ) -> str:  # "approve" | "approve_session" | "reject"
        ...


@dataclass
class ToolOutcome:
    """Result of one tool call, plus anything the UI should render."""

    output: str
    success: bool = True
    # Populated when the call produced something worth showing specially.
    diff: str | None = None
    plan: Plan | None = None
    exec_result: ExecResult | None = None


@dataclass
class ToolContext:
    config: Config
    approve: ApprovalCallback
    on_event: Callable[[str, dict[str, Any]], None]
    """Emits UI events: ("command_start", {...}) and so on."""
    session_approvals: set[str] = field(default_factory=set)
    plan: Plan = field(default_factory=Plan)
    mcp_tools: dict[str, Any] = field(default_factory=dict)
    """Tool name -> (server, remote tool name), populated by the MCP client."""
    mcp_call: Callable[[str, dict[str, Any]], Awaitable[str]] | None = None


def builtin_specs(config: Config) -> list[ToolSpec]:
    """The tool schemas advertised to the model."""
    specs = [
        ToolSpec(
            name=SHELL_TOOL,
            description=(
                "Run a shell command in the workspace and return its merged "
                "stdout and stderr with the exit code. Use this to inspect the "
                "repository, run builds, and run tests. Prefer `apply_patch` "
                "over shell redirection for editing files."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The command line to execute.",
                    },
                    "workdir": {
                        "type": "string",
                        "description": "Optional working directory, relative to the workspace root.",
                    },
                    "timeout_ms": {
                        "type": "integer",
                        "description": f"Optional timeout in milliseconds (default {DEFAULT_TIMEOUT_MS}).",
                    },
                    "justification": {
                        "type": "string",
                        "description": "One short sentence on why this command is needed. Shown when asking the user to approve.",
                    },
                },
                "required": ["command"],
                "additionalProperties": False,
            },
        ),
        ToolSpec(
            name=APPLY_PATCH_TOOL,
            description=(
                "Create, modify, delete, or rename files using the patch "
                "envelope below. This is the only supported way to edit files.\n\n"
                "*** Begin Patch\n"
                "*** Add File: path/to/new.py\n"
                "+first line\n"
                "*** Update File: path/to/existing.py\n"
                "*** Move to: path/to/renamed.py\n"
                "@@ def enclosing_function():\n"
                " unchanged context line\n"
                "-removed line\n"
                "+added line\n"
                "*** Delete File: path/to/old.py\n"
                "*** End Patch\n\n"
                "Paths are relative to the workspace root and may never be "
                "absolute. Include three lines of context around each change; "
                "use the @@ header to disambiguate when context repeats."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "patch": {
                        "type": "string",
                        "description": "The complete patch, including the Begin/End Patch envelope.",
                    }
                },
                "required": ["patch"],
                "additionalProperties": False,
            },
        ),
        ToolSpec(
            name=READ_FILE_TOOL,
            description=(
                "Read a UTF-8 text file from the workspace. Prefer this over "
                "`cat` so output is captured cleanly and line numbers are shown."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path relative to the workspace root.",
                    },
                    "offset": {
                        "type": "integer",
                        "description": "1-indexed line to start from.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of lines to return (default 400).",
                    },
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        ),
        ToolSpec(
            name=UPDATE_PLAN_TOOL,
            description=PLAN_TOOL_DESCRIPTION,
            parameters=PLAN_TOOL_SCHEMA,
        ),
    ]
    if config.sandbox_mode == "read-only":
        # Advertising an edit tool that will always be refused wastes turns.
        specs = [s for s in specs if s.name != APPLY_PATCH_TOOL]
    return specs


async def dispatch(name: str, arguments: dict[str, Any], ctx: ToolContext) -> ToolOutcome:
    """Executes one tool call and returns what the model should see."""
    if "__parse_error__" in arguments:
        return ToolOutcome(
            output=(
                "Your tool arguments were not valid JSON and could not be parsed. "
                "Re-send the call with well-formed JSON."
            ),
            success=False,
        )

    try:
        if name == SHELL_TOOL:
            return await _run_shell(arguments, ctx)
        if name == APPLY_PATCH_TOOL:
            return await _run_apply_patch(arguments, ctx)
        if name == READ_FILE_TOOL:
            return _run_read_file(arguments, ctx)
        if name == UPDATE_PLAN_TOOL:
            return _run_update_plan(arguments, ctx)
        if name in ctx.mcp_tools and ctx.mcp_call is not None:
            output = await ctx.mcp_call(name, arguments)
            return ToolOutcome(output=output)
    except SafetyError as exc:
        return ToolOutcome(output=f"Blocked by policy: {exc}", success=False)
    except (ToolError, PatchError) as exc:
        return ToolOutcome(output=f"Error: {exc}", success=False)
    except Exception as exc:  # noqa: BLE001 - a tool crash must not kill the turn
        return ToolOutcome(output=f"Unexpected tool failure: {exc!r}", success=False)

    return ToolOutcome(output=f"Unknown tool: {name}", success=False)


# --------------------------------------------------------------------- shell


async def _run_shell(arguments: dict[str, Any], ctx: ToolContext) -> ToolOutcome:
    command = arguments.get("command")
    if not isinstance(command, str) or not command.strip():
        return ToolOutcome(output="`command` is required.", success=False)

    cwd = ctx.config.cwd
    workdir = arguments.get("workdir")
    if isinstance(workdir, str) and workdir.strip():
        candidate = (cwd / workdir).resolve()
        if not candidate.is_dir():
            return ToolOutcome(output=f"No such directory: {workdir}", success=False)
        cwd = candidate

    timeout_ms = arguments.get("timeout_ms")
    timeout = int(timeout_ms) if isinstance(timeout_ms, int) else DEFAULT_TIMEOUT_MS

    rendered = render_command(command)
    assessment = assess_command(_argv_for_assessment(command))
    verdict, reason = decide(
        assessment,
        ctx.config,
        already_approved=frozenset(ctx.session_approvals),
        command_key=rendered,
    )

    if verdict is Decision.DENY:
        return ToolOutcome(output=f"Refused by policy: {reason}", success=False)

    if verdict is Decision.ASK:
        justification = arguments.get("justification")
        detail = rendered if not workdir else f"{rendered}\n(in {workdir})"
        answer = await ctx.approve(
            title="Run this command?",
            detail=detail,
            reason=str(justification) if justification else reason,
            kind="command",
        )
        if answer == "reject":
            return ToolOutcome(
                output="The user declined to run this command.", success=False
            )
        if answer == "approve_session":
            ctx.session_approvals.add(rendered)

    ctx.on_event("command_start", {"command": rendered, "cwd": str(cwd)})
    result = await run_command(command, cwd, timeout_ms=timeout)
    ctx.on_event(
        "command_end",
        {
            "command": rendered,
            "exit_code": result.exit_code,
            "duration_ms": result.duration_ms,
            "output": result.output,
        },
    )
    return ToolOutcome(
        output=result.to_model_output(),
        success=result.success,
        exec_result=result,
    )


def _argv_for_assessment(command: str) -> list[str]:
    """Best-effort argv for static classification of a shell string."""
    import shlex

    try:
        parts = shlex.split(command, posix=True)
    except ValueError:
        return [command]
    return parts or [command]


# ---------------------------------------------------------------- apply_patch


async def _run_apply_patch(arguments: dict[str, Any], ctx: ToolContext) -> ToolOutcome:
    patch = arguments.get("patch")
    if not isinstance(patch, str) or not patch.strip():
        return ToolOutcome(output="`patch` is required.", success=False)

    if ctx.config.sandbox_mode == "read-only":
        raise SafetyError("Editing is disabled in read-only mode.")

    # Dry-run first so the approval prompt can show a real diff, and so a
    # malformed patch fails before the user is asked anything.
    preview = apply_patch(patch, ctx.config.cwd, dry_run=True)
    for change in preview:
        target = ctx.config.cwd / (change.move_to or change.path)
        check_write_allowed(target, ctx.config)

    diff_text = "\n".join(c.unified_diff for c in preview)

    if ctx.config.approval_policy != "never":
        key = f"apply_patch:{summarise(preview)}"
        if key not in ctx.session_approvals:
            answer = await ctx.approve(
                title="Apply these file changes?",
                detail=summarise(preview),
                reason=diff_text,
                kind="patch",
            )
            if answer == "reject":
                return ToolOutcome(
                    output="The user declined these changes.", success=False
                )
            if answer == "approve_session":
                ctx.session_approvals.add(key)

    applied = apply_patch(patch, ctx.config.cwd)
    ctx.on_event("patch_applied", {"summary": summarise(applied), "diff": diff_text})
    return ToolOutcome(
        output=f"Applied successfully.\n{summarise(applied)}",
        diff=diff_text,
    )


# ------------------------------------------------------------------ read_file


def _run_read_file(arguments: dict[str, Any], ctx: ToolContext) -> ToolOutcome:
    raw_path = arguments.get("path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        return ToolOutcome(output="`path` is required.", success=False)

    target = (ctx.config.cwd / raw_path).resolve()
    root = ctx.config.cwd
    if root != target and root not in target.parents:
        raise SafetyError(f"{raw_path} is outside the workspace.")
    if not target.is_file():
        return ToolOutcome(output=f"No such file: {raw_path}", success=False)

    try:
        text = target.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return ToolOutcome(output=f"{raw_path} is not UTF-8 text.", success=False)

    lines = text.split("\n")
    offset = max(1, int(arguments.get("offset") or 1))
    limit = max(1, int(arguments.get("limit") or 400))
    window = lines[offset - 1 : offset - 1 + limit]

    numbered = "\n".join(f"{offset + i}\t{line}" for i, line in enumerate(window))
    footer = ""
    if offset - 1 + limit < len(lines):
        footer = f"\n\n[file continues to line {len(lines)}]"

    ctx.on_event("file_read", {"path": raw_path, "lines": len(window)})
    return ToolOutcome(output=numbered + footer)


# ---------------------------------------------------------------- update_plan


def _run_update_plan(arguments: dict[str, Any], ctx: ToolContext) -> ToolOutcome:
    plan, warning = parse_plan(arguments)
    ctx.plan = plan
    ctx.on_event("plan_updated", {"plan": plan})
    message = "Plan updated."
    if warning:
        message += f" Note: {warning}"
    return ToolOutcome(output=message, plan=plan)


def workspace_relative(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)
