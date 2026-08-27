"""Real subprocess execution.

Deliberately on the default event loop: on Windows only the Proactor loop can
spawn subprocesses, which is why `test_wire_protocol.py` scopes its selector
override to that module rather than setting it globally.
"""

from __future__ import annotations

import sys

import pytest

from open_codex.tools.shell import (
    ExecResult,
    normalise_command,
    render_command,
    run_command,
    truncate_middle,
)

WINDOWS = sys.platform == "win32"


@pytest.mark.asyncio
async def test_successful_command_captures_output(tmp_path):
    result = await run_command("echo hello", tmp_path)
    assert result.success
    assert result.exit_code == 0
    assert "hello" in result.output


@pytest.mark.asyncio
async def test_failing_command_reports_exit_code(tmp_path):
    command = "exit 3" if WINDOWS else "exit 3"
    result = await run_command(command, tmp_path)
    assert not result.success
    assert result.exit_code == 3


@pytest.mark.asyncio
async def test_stderr_is_merged_into_output(tmp_path):
    command = "echo oops 1>&2" if WINDOWS else "echo oops >&2"
    result = await run_command(command, tmp_path)
    assert "oops" in result.output


@pytest.mark.asyncio
async def test_command_runs_in_the_given_directory(tmp_path):
    workdir = tmp_path / "nested"
    workdir.mkdir()
    (workdir / "marker.txt").write_text("x", encoding="utf-8")

    command = "dir /b" if WINDOWS else "ls"
    result = await run_command(command, workdir)
    assert "marker.txt" in result.output


@pytest.mark.asyncio
async def test_timeout_kills_the_process(tmp_path):
    command = "ping -n 20 127.0.0.1 > nul" if WINDOWS else "sleep 20"
    result = await run_command(command, tmp_path, timeout_ms=1500)

    assert result.timed_out
    assert not result.success
    assert result.exit_code is None
    assert "timeout" in result.to_model_output()


@pytest.mark.asyncio
async def test_missing_binary_is_reported_not_raised(tmp_path):
    result = await run_command(
        ["definitely-not-a-real-binary-xyz"], tmp_path, timeout_ms=5000
    )
    assert not result.success
    assert "not found" in result.output.lower() or result.exit_code != 0


@pytest.mark.asyncio
async def test_empty_command(tmp_path):
    result = await run_command("   ", tmp_path)
    assert not result.success


@pytest.mark.asyncio
async def test_model_output_contains_exit_code_and_body(tmp_path):
    result = await run_command("echo marker", tmp_path)
    rendered = result.to_model_output()
    assert rendered.startswith("exit_code: 0")
    assert "marker" in rendered


# ------------------------------------------------------------------ pure bits


def test_argv_is_passed_through():
    assert normalise_command(["ls", "-la"]) == ["ls", "-la"]


def test_string_is_wrapped_in_a_shell():
    """Splitting a string would silently break quoting, pipes, redirection."""
    argv = normalise_command("ls -la | grep x")
    assert len(argv) > 1
    assert argv[-1] == "ls -la | grep x"


def test_empty_string_yields_no_argv():
    assert normalise_command("  ") == []


def test_truncate_middle_keeps_both_ends():
    text = "HEAD" + ("x" * 100_000) + "TAIL"
    out = truncate_middle(text)
    assert out.startswith("HEAD")
    assert out.endswith("TAIL")
    assert "elided" in out
    assert len(out) < len(text)


def test_truncate_middle_leaves_short_text_alone():
    assert truncate_middle("short") == "short"


def test_render_command_roundtrips_a_string():
    assert render_command("echo hi") == "echo hi"


def test_render_command_quotes_spaces():
    rendered = render_command(["git", "commit", "-m", "a message"])
    assert "a message" in rendered


def test_exec_result_success_requires_zero_and_no_timeout():
    assert ExecResult([], "", 0, "", 1).success
    assert not ExecResult([], "", 1, "", 1).success
    assert not ExecResult([], "", 0, "", 1, timed_out=True).success
