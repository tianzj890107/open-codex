from __future__ import annotations

from pathlib import Path

import pytest

from open_codex.config import BUILTIN_PROVIDERS, Config
from open_codex.errors import SafetyError
from open_codex.safety import (
    Decision,
    Risk,
    assess_command,
    check_write_allowed,
    decide,
    is_within,
)


def make_config(tmp_path: Path, **kwargs) -> Config:
    return Config(
        model="test",
        provider=BUILTIN_PROVIDERS["ollama"],
        cwd=tmp_path.resolve(),
        **kwargs,
    )


# ------------------------------------------------------------- classification


@pytest.mark.parametrize(
    "command",
    [
        ["ls", "-la"],
        ["cat", "README.md"],
        ["rg", "TODO"],
        ["git", "status"],
        ["git", "log", "--oneline"],
        ["python", "--version"],
    ],
)
def test_known_read_only_commands(command):
    assert assess_command(command).risk is Risk.SAFE_READ


@pytest.mark.parametrize(
    "command",
    [
        ["rm", "-rf", "build"],
        ["dd", "if=/dev/zero", "of=/dev/sda"],
    ],
)
def test_destructive_commands(command):
    assert assess_command(command).risk is Risk.DESTRUCTIVE


@pytest.mark.parametrize("command", [["curl", "https://x"], ["ssh", "host"], ["pip", "install", "x"]])
def test_network_commands(command):
    assert assess_command(command).risk is Risk.NETWORK


@pytest.mark.parametrize(
    "command",
    [
        ["bash", "-c", "rm -rf /"],
        ["sh", "-c", "echo hi"],
        ["powershell", "-Command", "ls"],
        ["ls", "|", "grep", "x"],
        ["echo", "a && rm -rf b"],
        ["echo", "$(whoami)"],
    ],
)
def test_shell_indirection_is_opaque(command):
    """Anything a shell interprets defeats static analysis."""
    assert assess_command(command).risk is Risk.OPAQUE


def test_git_write_subcommand_is_not_safe():
    assert assess_command(["git", "push"]).risk is Risk.WRITE


def test_python_running_a_script_is_not_safe():
    """A version query is read-only; executing code is not."""
    assert assess_command(["python", "script.py"]).risk is Risk.WRITE


def test_python_inline_code_is_never_read_only():
    """`-c` payloads carry shell metacharacters, so they classify as opaque —
    either way they must not slip through as a safe read."""
    assessment = assess_command(["python", "-c", "import os; os.system('x')"])
    assert assessment.risk is not Risk.SAFE_READ


def test_unknown_command_defaults_to_write():
    assert assess_command(["some-unknown-binary"]).risk is Risk.WRITE


def test_exe_suffix_is_stripped():
    assert assess_command(["ls.exe"]).risk is Risk.SAFE_READ


def test_empty_command():
    assert assess_command([]).risk is Risk.OPAQUE


# ------------------------------------------------------------- decision matrix


def test_never_policy_allows_writes(tmp_path):
    config = make_config(tmp_path, approval_policy="never")
    verdict, _ = decide(assess_command(["make", "build"]), config)
    assert verdict is Decision.ALLOW


def test_never_policy_still_denies_writes_in_read_only(tmp_path):
    """Approvals off plus read-only leaves nothing to fall back on."""
    config = make_config(tmp_path, approval_policy="never", sandbox_mode="read-only")
    verdict, _ = decide(assess_command(["make", "build"]), config)
    assert verdict is Decision.DENY


def test_read_only_sandbox_allows_reads(tmp_path):
    config = make_config(tmp_path, sandbox_mode="read-only")
    verdict, _ = decide(assess_command(["ls"]), config)
    assert verdict is Decision.ALLOW


def test_untrusted_asks_even_for_writes(tmp_path):
    config = make_config(tmp_path, approval_policy="untrusted")
    verdict, _ = decide(assess_command(["make"]), config)
    assert verdict is Decision.ASK


def test_on_failure_runs_optimistically(tmp_path):
    config = make_config(tmp_path, approval_policy="on-failure")
    verdict, _ = decide(assess_command(["make"]), config)
    assert verdict is Decision.ALLOW


def test_on_failure_still_asks_before_destruction(tmp_path):
    """A failed `rm -rf` has already done its damage."""
    config = make_config(tmp_path, approval_policy="on-failure")
    verdict, _ = decide(assess_command(["rm", "-rf", "x"]), config)
    assert verdict is Decision.ASK


def test_network_asks_when_network_disabled(tmp_path):
    config = make_config(tmp_path, network_access=False)
    verdict, reason = decide(assess_command(["curl", "https://x"]), config)
    assert verdict is Decision.ASK
    assert "network" in reason.lower()


def test_session_approval_is_remembered(tmp_path):
    config = make_config(tmp_path)
    verdict, _ = decide(
        assess_command(["make"]),
        config,
        already_approved=frozenset({"make"}),
        command_key="make",
    )
    assert verdict is Decision.ALLOW


# ------------------------------------------------------------ path boundaries


def test_write_inside_workspace_allowed(tmp_path):
    config = make_config(tmp_path)
    check_write_allowed(tmp_path / "src" / "a.py", config)


def test_write_outside_workspace_blocked(tmp_path, monkeypatch):
    # workspace-write also grants the temp directory, and pytest's tmp_path
    # lives there — point the temp vars elsewhere so the boundary is real.
    sealed = tmp_path / "tmpdir"
    sealed.mkdir()
    for var in ("TMPDIR", "TEMP", "TMP"):
        monkeypatch.setenv(var, str(sealed))

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    config = make_config(workspace)

    with pytest.raises(SafetyError, match="outside the writable workspace"):
        check_write_allowed(tmp_path / "elsewhere.py", config)


def test_temp_directory_is_writable_in_workspace_write(tmp_path, monkeypatch):
    """Build tooling needs a scratch directory, so temp is granted by design."""
    sealed = tmp_path / "tmpdir"
    sealed.mkdir()
    for var in ("TMPDIR", "TEMP", "TMP"):
        monkeypatch.setenv(var, str(sealed))

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    check_write_allowed(sealed / "scratch.o", make_config(workspace))


def test_read_only_mode_blocks_all_writes(tmp_path):
    config = make_config(tmp_path, sandbox_mode="read-only")
    with pytest.raises(SafetyError, match="read-only"):
        check_write_allowed(tmp_path / "a.py", config)


def test_full_access_allows_anything(tmp_path):
    config = make_config(tmp_path, sandbox_mode="danger-full-access")
    check_write_allowed(Path("/anywhere/at/all"), config)


def test_extra_writable_roots(tmp_path):
    extra = tmp_path.parent / "extra"
    extra.mkdir(exist_ok=True)
    config = make_config(tmp_path, writable_roots=(extra.resolve(),))
    check_write_allowed(extra / "file.py", config)


def test_is_within_rejects_siblings(tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "ab"
    a.mkdir()
    b.mkdir()
    assert not is_within(b / "x", [a])
