"""Command execution.

Output is captured, merged, and truncated from the middle: an agent that runs a
build needs the first lines (what ran) and the last lines (what failed), and
the megabyte in between only burns context.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path

DEFAULT_TIMEOUT_MS = 120_000
MAX_OUTPUT_CHARS = 24_000
HEAD_CHARS = 8_000
TAIL_CHARS = 12_000


@dataclass
class ExecResult:
    command: list[str]
    cwd: str
    exit_code: int | None
    output: str
    duration_ms: int
    timed_out: bool = False

    @property
    def success(self) -> bool:
        return self.exit_code == 0 and not self.timed_out

    def to_model_output(self) -> str:
        """The string handed back to the model as the tool result."""
        header = f"exit_code: {self.exit_code if not self.timed_out else 'timeout'}"
        if self.timed_out:
            header += f" (killed after {self.duration_ms} ms)"
        body = self.output.strip() or "(no output)"
        return f"{header}\n\n{body}"


def truncate_middle(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    head = text[:HEAD_CHARS]
    tail = text[-TAIL_CHARS:]
    dropped = len(text) - len(head) - len(tail)
    return f"{head}\n\n[... {dropped} characters elided ...]\n\n{tail}"


def default_shell() -> list[str]:
    """The shell used when the model supplies a command string, not argv."""
    if os.name == "nt":
        comspec = os.environ.get("COMSPEC")
        if comspec:
            return [comspec, "/d", "/s", "/c"]
        return ["cmd.exe", "/d", "/s", "/c"]
    return [os.environ.get("SHELL", "/bin/bash"), "-lc"]


def normalise_command(command: str | list[str]) -> list[str]:
    """Accepts either argv or a shell string; returns argv to execute.

    A plain string is wrapped in the platform shell rather than naively split,
    because splitting silently breaks quoting, pipes, and redirection.
    """
    if isinstance(command, list):
        return [str(part) for part in command]
    text = command.strip()
    if not text:
        return []
    return [*default_shell(), text]


async def run_command(
    command: str | list[str],
    cwd: Path,
    *,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
    env: dict[str, str] | None = None,
) -> ExecResult:
    """Runs a command, capturing merged stdout/stderr.

    The process is killed on timeout; on POSIX the whole process group goes
    with it, so a spawned server does not outlive the call.
    """
    argv = normalise_command(command)
    if not argv:
        return ExecResult([], str(cwd), 1, "Empty command.", 0)

    loop = asyncio.get_running_loop()
    started = loop.time()

    popen_kwargs: dict[str, object] = {}
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True

    try:
        process = await asyncio.create_subprocess_exec(
            *argv,
            cwd=str(cwd),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env={**os.environ, **(env or {})},
            **popen_kwargs,  # type: ignore[arg-type]
        )
    except FileNotFoundError:
        return ExecResult(
            argv, str(cwd), 127, f"Command not found: {argv[0]}", 0
        )
    except OSError as exc:
        return ExecResult(argv, str(cwd), 1, f"Failed to start process: {exc}", 0)

    timed_out = False
    try:
        stdout, _ = await asyncio.wait_for(
            process.communicate(), timeout=timeout_ms / 1000
        )
    except asyncio.TimeoutError:
        timed_out = True
        _kill_tree(process)
        try:
            stdout, _ = await asyncio.wait_for(process.communicate(), timeout=5)
        except asyncio.TimeoutError:
            stdout = b""

    duration_ms = int((loop.time() - started) * 1000)
    text = stdout.decode("utf-8", errors="replace") if stdout else ""

    return ExecResult(
        command=argv,
        cwd=str(cwd),
        exit_code=None if timed_out else process.returncode,
        output=truncate_middle(text),
        duration_ms=duration_ms,
        timed_out=timed_out,
    )


def _kill_tree(process: asyncio.subprocess.Process) -> None:
    """Best-effort termination of the process and anything it spawned."""
    if os.name == "posix":
        import signal

        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
            return
        except (ProcessLookupError, PermissionError, OSError):
            pass
    else:
        # Windows has no process groups here; taskkill walks the tree.
        import subprocess

        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                capture_output=True,
                timeout=10,
                check=False,
            )
            return
        except (OSError, subprocess.SubprocessError):
            pass

    with contextlib.suppress(ProcessLookupError):
        process.kill()


def render_command(command: str | list[str]) -> str:
    """Human-readable form for approval prompts and transcripts."""
    if isinstance(command, str):
        return command
    if sys.platform == "win32":
        return " ".join(f'"{c}"' if " " in c else c for c in command)
    return shlex.join(command)
