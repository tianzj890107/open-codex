"""Rendering helpers: diffs, plans, command output, status."""

from __future__ import annotations

from rich.console import Console, Group, RenderableType
from rich.markdown import Markdown
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from ..tools.plan import Plan, StepStatus
from ..tools.shell import ExecResult

# One accent per semantic role, so the eye can skim a long transcript.
STYLE_USER = "bold cyan"
STYLE_AGENT = "white"
STYLE_REASONING = "dim italic"
STYLE_TOOL = "yellow"
STYLE_OK = "green"
STYLE_FAIL = "red"
STYLE_DIM = "dim"


def render_diff(diff: str) -> RenderableType:
    """Colourises a unified diff without a syntax-highlighting round trip."""
    text = Text()
    for line in diff.split("\n"):
        if line.startswith("+++") or line.startswith("---"):
            text.append(line + "\n", style="bold dim")
        elif line.startswith("@@"):
            text.append(line + "\n", style="cyan")
        elif line.startswith("+"):
            text.append(line + "\n", style="green")
        elif line.startswith("-"):
            text.append(line + "\n", style="red")
        else:
            text.append(line + "\n", style="dim")
    return text


def render_plan(plan: Plan) -> RenderableType:
    if plan.is_empty():
        return Text("(no plan)", style=STYLE_DIM)

    table = Table.grid(padding=(0, 1))
    table.add_column(width=2)
    table.add_column()

    for step in plan.steps:
        if step.status is StepStatus.COMPLETED:
            marker, style = Text("✓", style=STYLE_OK), STYLE_DIM
        elif step.status is StepStatus.IN_PROGRESS:
            marker, style = Text("▸", style=STYLE_TOOL), "bold"
        else:
            marker, style = Text("○", style=STYLE_DIM), STYLE_DIM
        table.add_row(marker, Text(step.step, style=style))

    done, total = plan.progress()
    return Panel(
        table,
        title=f"Plan ({done}/{total})",
        title_align="left",
        border_style=STYLE_DIM,
        padding=(0, 1),
    )


def render_command(command: str, cwd: str | None = None) -> RenderableType:
    header = Text("$ ", style=STYLE_TOOL)
    header.append(command, style="bold")
    if cwd:
        header.append(f"  ({cwd})", style=STYLE_DIM)
    return header


def render_command_result(result: ExecResult, *, max_lines: int = 24) -> RenderableType:
    lines = result.output.strip().split("\n") if result.output.strip() else []
    shown = lines[:max_lines]
    elided = len(lines) - len(shown)

    body = Text()
    for line in shown:
        body.append(line + "\n", style=STYLE_DIM)
    if elided > 0:
        body.append(f"[... {elided} more lines ...]\n", style="dim italic")

    if result.timed_out:
        status = Text(f"timed out after {result.duration_ms} ms", style=STYLE_FAIL)
    elif result.success:
        status = Text(f"exit 0 · {result.duration_ms} ms", style=STYLE_OK)
    else:
        status = Text(
            f"exit {result.exit_code} · {result.duration_ms} ms", style=STYLE_FAIL
        )

    if not shown:
        return status
    return Group(body, status)


def render_markdown(text: str) -> RenderableType:
    return Markdown(text, code_theme="ansi_dark")


def render_patch_preview(summary: str, diff: str, *, max_lines: int = 60) -> RenderableType:
    lines = diff.split("\n")
    truncated = "\n".join(lines[:max_lines])
    if len(lines) > max_lines:
        truncated += f"\n[... {len(lines) - max_lines} more diff lines ...]"
    return Group(Text(summary, style="bold"), Text(""), render_diff(truncated))


def render_status(
    *,
    model: str,
    provider: str,
    cwd: str,
    approval: str,
    sandbox: str,
    used_tokens: int,
    context_window: int,
) -> RenderableType:
    percent = (used_tokens / context_window * 100) if context_window else 0
    style = STYLE_FAIL if percent > 85 else STYLE_TOOL if percent > 65 else STYLE_DIM

    text = Text()
    text.append(f"{provider}/{model}", style="bold")
    text.append("  ·  ", style=STYLE_DIM)
    text.append(cwd, style=STYLE_DIM)
    text.append("  ·  ", style=STYLE_DIM)
    text.append(f"{approval}/{sandbox}", style=STYLE_DIM)
    text.append("  ·  ", style=STYLE_DIM)
    text.append(f"context {percent:.0f}%", style=style)
    return text


def render_reasoning(text: str) -> RenderableType:
    return Text(text, style=STYLE_REASONING)


def render_error(message: str) -> RenderableType:
    return Panel(
        Text(message, style=STYLE_FAIL),
        border_style=STYLE_FAIL,
        title="Error",
        title_align="left",
        padding=(0, 1),
    )


def render_code(code: str, language: str = "text") -> RenderableType:
    return Syntax(code, language, theme="ansi_dark", word_wrap=True)


def banner(console: Console, *, version: str, model: str, provider: str, cwd: str) -> None:
    text = Text()
    text.append("open-codex", style="bold cyan")
    text.append(f" v{version}\n", style=STYLE_DIM)
    text.append(f"{provider}/{model}\n", style="bold")
    text.append(str(cwd), style=STYLE_DIM)
    console.print(Panel(text, border_style="cyan", padding=(0, 2)))
    console.print(
        Text(
            "  /help for commands  ·  Ctrl-C interrupts  ·  Ctrl-D exits",
            style=STYLE_DIM,
        )
    )
    console.print()
