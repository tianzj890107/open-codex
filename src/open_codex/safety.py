"""Command risk classification and the approval decision matrix.

An honest note on what this is and is not. `codex-rs` enforces its sandbox with
platform primitives — Seatbelt on macOS, Landlock/bubblewrap on Linux, and
restricted tokens on Windows — so a command that escapes policy is stopped by
the kernel. Pure Python has no equivalent, and pretending otherwise would be
worse than useless.

What this module provides instead is *defence in depth at the decision point*:

  1. a static classifier that recognises known read-only commands,
  2. detection of the shell metacharacters that make static analysis unsound,
  3. workspace path boundaries checked before any write, and
  4. an approval matrix that routes anything uncertain to a human.

The security boundary is therefore the user's approval, not the OS. Run with
`approval_policy = "never"` only in a workspace you would hand to a stranger.
"""

from __future__ import annotations

import os
import shlex
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from .config import ApprovalPolicy, Config, SandboxMode


class Risk(str, Enum):
    """How dangerous a command looks under static inspection."""

    SAFE_READ = "safe_read"
    """A well-known command that only reads, with no shell indirection."""

    WRITE = "write"
    """Touches the filesystem, or is simply not recognised."""

    NETWORK = "network"
    """Reaches the network."""

    DESTRUCTIVE = "destructive"
    """Recognised as capable of irreversible damage."""

    OPAQUE = "opaque"
    """Contains shell features that defeat static analysis."""


# Commands that only read. Sourced from the same intuition as codex's
# execpolicy: the argv[0] must match and no shell indirection may be present.
READ_ONLY_COMMANDS = frozenset(
    {
        "cat", "head", "tail", "less", "more", "bat",
        "ls", "dir", "tree", "pwd", "realpath", "basename", "dirname",
        "find", "grep", "rg", "ag", "ack", "fd",
        "wc", "sort", "uniq", "cut", "column", "diff", "cmp",
        "file", "stat", "du", "df",
        "echo", "printf", "date", "whoami", "hostname", "uname",
        "which", "where", "type", "env", "printenv",
        "python", "python3", "node", "ruby", "perl",  # only with -c/--version, see below
        "jq", "yq", "xxd", "od", "md5sum", "sha256sum",
        "true", "false",
    }
)

# Git subcommands that only read.
GIT_READ_ONLY_SUBCOMMANDS = frozenset(
    {"status", "log", "diff", "show", "blame", "branch", "remote", "config",
     "describe", "rev-parse", "ls-files", "ls-tree", "shortlog", "tag", "stash"}
)

DESTRUCTIVE_PATTERNS = frozenset(
    {"rm", "rmdir", "del", "rd", "format", "mkfs", "dd", "shred", "fdisk", "diskpart"}
)

NETWORK_COMMANDS = frozenset(
    {"curl", "wget", "ssh", "scp", "rsync", "ftp", "sftp", "telnet", "nc", "ncat"}
)

# Package managers reach the network and mutate the environment.
NETWORK_AND_WRITE_COMMANDS = frozenset(
    {"pip", "pip3", "npm", "pnpm", "yarn", "cargo", "go", "apt", "apt-get",
     "brew", "choco", "winget", "gem", "poetry", "uv"}
)

# Anything here means the command is a shell program, not a simple argv.
SHELL_METACHARACTERS = ("|", "&", ";", ">", "<", "$(", "`", "&&", "||", "\n")

# Interpreters are read-only only when merely reporting their version.
_VERSION_ONLY_FLAGS = frozenset({"--version", "-V", "-v"})
_INTERPRETERS = frozenset({"python", "python3", "node", "ruby", "perl"})


@dataclass(frozen=True)
class CommandAssessment:
    risk: Risk
    reason: str
    """Human-readable justification, shown in the approval prompt."""


def _looks_like_shell_program(command: list[str]) -> bool:
    """True when the argv is really a shell snippet needing interpretation."""
    if len(command) >= 2 and command[0] in ("bash", "sh", "zsh", "cmd", "cmd.exe") and any(
        flag in ("-c", "/c", "/C") for flag in command[1:2]
    ):
        return True
    if len(command) >= 2 and command[0] in ("powershell", "powershell.exe", "pwsh"):
        return True
    return any(any(meta in part for meta in SHELL_METACHARACTERS) for part in command)


def assess_command(command: list[str]) -> CommandAssessment:
    """Classifies a command without running it.

    Deliberately conservative: anything unrecognised is `WRITE`, and anything
    with shell indirection is `OPAQUE`, both of which require approval under
    the default policy.
    """
    if not command:
        return CommandAssessment(Risk.OPAQUE, "Empty command.")

    if _looks_like_shell_program(command):
        return CommandAssessment(
            Risk.OPAQUE,
            "Runs through a shell, so its real effect cannot be determined statically.",
        )

    program = Path(command[0]).name.lower()
    program = program[:-4] if program.endswith(".exe") else program
    args = command[1:]

    if program in DESTRUCTIVE_PATTERNS:
        return CommandAssessment(Risk.DESTRUCTIVE, f"`{program}` can delete data irreversibly.")

    if program in NETWORK_COMMANDS:
        return CommandAssessment(Risk.NETWORK, f"`{program}` accesses the network.")

    if program in NETWORK_AND_WRITE_COMMANDS:
        return CommandAssessment(
            Risk.NETWORK, f"`{program}` downloads and installs, changing the environment."
        )

    if program == "git":
        subcommand = next((a for a in args if not a.startswith("-")), None)
        if subcommand in GIT_READ_ONLY_SUBCOMMANDS:
            return CommandAssessment(Risk.SAFE_READ, f"`git {subcommand}` only reads.")
        return CommandAssessment(Risk.WRITE, f"`git {subcommand or '?'}` can modify the repository.")

    if program in _INTERPRETERS:
        if args and all(a in _VERSION_ONLY_FLAGS for a in args):
            return CommandAssessment(Risk.SAFE_READ, f"`{program}` version query.")
        return CommandAssessment(
            Risk.WRITE, f"`{program}` executes arbitrary code."
        )

    if program in READ_ONLY_COMMANDS:
        return CommandAssessment(Risk.SAFE_READ, f"`{program}` only reads.")

    return CommandAssessment(Risk.WRITE, f"`{program}` is not on the known-read-only list.")


# ------------------------------------------------------------- path boundaries


def writable_roots(config: Config) -> list[Path]:
    """Directories the agent may write to under the current sandbox mode."""
    if config.sandbox_mode == "danger-full-access":
        return []  # empty means "unrestricted"; callers must check the mode first
    roots = [config.cwd, *config.writable_roots]
    # Temp directories are conventionally writable in workspace-write mode,
    # matching codex's behaviour, because build tooling depends on it.
    if config.sandbox_mode == "workspace-write":
        for var in ("TMPDIR", "TEMP", "TMP"):
            value = os.environ.get(var)
            if value:
                roots.append(Path(value).resolve())
    return roots


def is_within(path: Path, roots: list[Path]) -> bool:
    try:
        resolved = path.resolve()
    except OSError:
        return False
    for root in roots:
        if resolved == root:
            return True
        try:
            resolved.relative_to(root)
            return True
        except ValueError:
            continue
    return False


def check_write_allowed(path: Path, config: Config) -> None:
    """Raises `SafetyError` when `path` is outside the writable roots."""
    from .errors import SafetyError

    if config.sandbox_mode == "danger-full-access":
        return
    if config.sandbox_mode == "read-only":
        raise SafetyError(
            f"Writing is disabled in read-only mode (attempted: {path}). "
            f"Restart with --sandbox workspace-write to allow edits."
        )
    roots = writable_roots(config)
    if not is_within(path, roots):
        listed = "\n  ".join(str(r) for r in roots)
        raise SafetyError(
            f"{path} is outside the writable workspace. Allowed roots:\n  {listed}"
        )


# ---------------------------------------------------------- approval decisions


class Decision(str, Enum):
    ALLOW = "allow"
    """Run without asking."""

    ASK = "ask"
    """Prompt the user first."""

    DENY = "deny"
    """Refuse outright; the policy forbids it."""


def decide(
    assessment: CommandAssessment,
    config: Config,
    *,
    already_approved: frozenset[str] = frozenset(),
    command_key: str = "",
) -> tuple[Decision, str]:
    """Applies the approval-policy × sandbox-mode matrix.

    Returns the decision and the reason to show the user.
    """
    policy: ApprovalPolicy = config.approval_policy
    sandbox: SandboxMode = config.sandbox_mode

    if command_key and command_key in already_approved:
        return Decision.ALLOW, "Approved earlier this session."

    if policy == "never":
        if sandbox == "read-only" and assessment.risk is not Risk.SAFE_READ:
            return (
                Decision.DENY,
                "Read-only sandbox with approvals disabled: nothing that writes can run.",
            )
        return Decision.ALLOW, "Approvals are disabled."

    if sandbox == "read-only" and assessment.risk is not Risk.SAFE_READ:
        return Decision.ASK, f"Read-only sandbox. {assessment.reason}"

    if assessment.risk is Risk.SAFE_READ:
        return Decision.ALLOW, assessment.reason

    if assessment.risk is Risk.NETWORK and not config.network_access:
        return Decision.ASK, f"Network access is disabled. {assessment.reason}"

    if policy == "untrusted":
        return Decision.ASK, assessment.reason

    if policy == "on-failure":
        # Optimistic: run first, escalate only if it fails. Destructive commands
        # are the exception, since a failed `rm -rf` has already done its damage.
        if assessment.risk is Risk.DESTRUCTIVE:
            return Decision.ASK, assessment.reason
        return Decision.ALLOW, assessment.reason

    # on-request (default)
    if assessment.risk in (Risk.DESTRUCTIVE, Risk.OPAQUE, Risk.NETWORK):
        return Decision.ASK, assessment.reason
    return Decision.ASK, assessment.reason


def format_command(command: list[str]) -> str:
    """Renders argv the way a user would type it."""
    if os.name == "nt":
        return " ".join(f'"{c}"' if " " in c else c for c in command)
    return shlex.join(command)
