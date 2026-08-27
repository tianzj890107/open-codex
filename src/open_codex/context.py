"""Prompt assembly, AGENTS.md discovery, token accounting, and compaction."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .config import Config
from .providers.base import Message

AGENTS_FILENAMES = ("AGENTS.md", "agents.md", ".agents.md")
MAX_AGENTS_BYTES = 32_000


def _read_prompt(name: str) -> str:
    path = Path(__file__).parent / "prompts" / name
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def base_instructions() -> str:
    return _read_prompt("base_instructions.md")


# ------------------------------------------------------------------ AGENTS.md


@dataclass
class AgentsFile:
    path: Path
    content: str


def discover_agents_files(cwd: Path, *, stop_at_git_root: bool = True) -> list[AgentsFile]:
    """Collects AGENTS.md from the repo root down to `cwd`.

    Ordered outermost-first so that deeper files appear later in the prompt and
    therefore win on conflicts, matching the spec's precedence rule.
    """
    cwd = cwd.resolve()
    ceiling = _git_root(cwd) if stop_at_git_root else None

    chain: list[Path] = []
    current = cwd
    while True:
        chain.append(current)
        if ceiling is not None and current == ceiling:
            break
        if current.parent == current:
            break
        current = current.parent
        if ceiling is None and current == Path.home():
            chain.append(current)
            break

    found: list[AgentsFile] = []
    for directory in reversed(chain):
        for filename in AGENTS_FILENAMES:
            candidate = directory / filename
            if not candidate.is_file():
                continue
            try:
                text = candidate.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            if len(text) > MAX_AGENTS_BYTES:
                text = text[:MAX_AGENTS_BYTES] + "\n\n[... truncated ...]"
            found.append(AgentsFile(path=candidate, content=text))
            break  # one file per directory
    return found


def _git_root(start: Path) -> Path | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=str(start),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    path = out.stdout.strip()
    return Path(path).resolve() if path else None


# -------------------------------------------------------------- environment


def environment_block(config: Config) -> str:
    """A short, stable description of where the agent is running.

    Kept free of timestamps: anything volatile here would sit at the front of
    the prompt and defeat provider-side prompt caching on every request.
    """
    lines = [
        "<environment>",
        f"cwd: {config.cwd}",
        f"platform: {os.name} ({os.sys.platform})",  # type: ignore[attr-defined]
        f"approval_policy: {config.approval_policy}",
        f"sandbox_mode: {config.sandbox_mode}",
        f"network_access: {'enabled' if config.network_access else 'disabled'}",
    ]

    root = _git_root(config.cwd)
    if root is not None:
        lines.append(f"git_repo: {root}")
        branch = _git_branch(config.cwd)
        if branch:
            lines.append(f"git_branch: {branch}")
    else:
        lines.append("git_repo: none")

    lines.append("</environment>")
    return "\n".join(lines)


def _git_branch(cwd: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None if out.returncode == 0 else None


def build_system_prompt(config: Config) -> str:
    """Assembles the full system prompt.

    Order matters for caching: the stable base instructions come first, the
    per-workspace environment and AGENTS.md content after.
    """
    parts = [base_instructions(), environment_block(config)]

    if config.include_agents_md:
        files = discover_agents_files(config.cwd)
        if files:
            sections = [
                f"<agents_md path=\"{f.path}\">\n{f.content.strip()}\n</agents_md>"
                for f in files
            ]
            parts.append(
                "The following AGENTS.md files apply to this workspace. Deeper "
                "files take precedence over shallower ones.\n\n"
                + "\n\n".join(sections)
            )

    if config.instructions:
        parts.append(f"<user_instructions>\n{config.instructions.strip()}\n</user_instructions>")

    return "\n\n".join(p for p in parts if p.strip())


# --------------------------------------------------------------- token budget


def estimate_tokens(text: str) -> int:
    """Cheap character-based estimate.

    Deliberately not a real tokenizer: each provider tokenizes differently, and
    this number is only used to decide when to compact. It errs high on code,
    which is the safe direction.
    """
    if not text:
        return 0
    return max(1, len(text) // 3)


def conversation_tokens(system: str, messages: list[Message]) -> int:
    total = estimate_tokens(system)
    for msg in messages:
        total += estimate_tokens(msg.content) + estimate_tokens(msg.reasoning)
        for call in msg.tool_calls:
            total += estimate_tokens(call.name) + estimate_tokens(call.arguments_json())
        total += 8  # per-message envelope overhead
    return total


def should_compact(system: str, messages: list[Message], config: Config) -> bool:
    limit = config.model_context_window * config.compact_threshold
    return conversation_tokens(system, messages) > limit


COMPACT_INSTRUCTIONS = """\
Summarize the conversation so far so that you can continue working with the summary alone.

Write it for yourself, not the user. Include:
- what the user asked for, in their own terms
- decisions made and why, including approaches rejected
- files created or modified, with what changed in each
- commands run whose results still matter, and what they showed
- what is done, what is verified, and what remains

Omit exploratory dead ends that no longer matter. Be specific: name files, functions, and errors rather than describing them generally. Do not address the user.\
"""


def build_compaction_request(messages: list[Message]) -> list[Message]:
    """History plus a final instruction asking the model to summarise itself."""
    return [*messages, Message(role="user", content=COMPACT_INSTRUCTIONS)]


def apply_compaction(
    messages: list[Message], summary: str, *, keep_recent: int = 4
) -> list[Message]:
    """Replaces old history with a summary, keeping the most recent exchanges.

    Recent turns are preserved verbatim because a summary loses the exact text
    of whatever the user just said, which is usually what the next turn needs.
    """
    tail = _trim_to_valid_start(messages[-keep_recent:] if keep_recent else [])
    header = Message(
        role="user",
        content=(
            "<context_summary>\n"
            "Earlier turns in this session were compacted. This is the summary:\n\n"
            f"{summary.strip()}\n"
            "</context_summary>"
        ),
    )
    return [header, *tail]


def _trim_to_valid_start(messages: list[Message]) -> list[Message]:
    """Drops leading tool results whose originating call was compacted away.

    A `tool` message without its `assistant` tool_call is rejected by every
    provider, so the tail must not begin with one.
    """
    start = 0
    for index, msg in enumerate(messages):
        if msg.role != "tool":
            start = index
            break
    else:
        return []
    return messages[start:]
