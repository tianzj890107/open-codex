"""Session persistence as JSONL "rollouts".

Mirrors codex's layout: one append-only JSONL file per session under
`~/.open-codex/sessions/YYYY/MM/DD/`, with the first line carrying metadata and
every subsequent line one event. Append-only is what makes a session survive a
crash mid-turn — there is no rewrite step that can lose the file.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import sessions_dir
from .providers.base import Message, ToolCall

SCHEMA_VERSION = 1


def new_session_id() -> str:
    return str(uuid.uuid4())


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class SessionMeta:
    id: str
    created_at: str
    cwd: str
    model: str
    provider: str
    cli_version: str
    schema: int = SCHEMA_VERSION
    name: str | None = None
    instructions: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {"type": "session_meta", **asdict(self)}


@dataclass
class RolloutSummary:
    """What `sessions list` shows without reading a whole file."""

    id: str
    path: Path
    created_at: str
    updated_at: str
    cwd: str
    model: str
    provider: str
    name: str | None
    preview: str
    turns: int


class RolloutWriter:
    """Appends events to one session file.

    `append=True` continues an existing session without re-writing its metadata
    line, which is what `resume` and `fork` need.
    """

    def __init__(self, meta: SessionMeta, *, append: bool = False) -> None:
        self.meta = meta
        self.path = _path_for(meta.created_at, meta.id)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not append:
            self._write(meta.to_json())

    def _write(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False)
        # Opened per write so an interrupted process never leaves a partial
        # buffered line, and so the file can be read live from another process.
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def record_message(self, message: Message) -> None:
        self._write(
            {
                "type": "message",
                "at": _utc_now(),
                "role": message.role,
                "content": message.content,
                "reasoning": message.reasoning,
                "tool_call_id": message.tool_call_id,
                "tool_calls": [
                    {"id": c.id, "name": c.name, "arguments": c.arguments}
                    for c in message.tool_calls
                ],
            }
        )

    def record_event(self, kind: str, payload: dict[str, Any]) -> None:
        self._write({"type": "event", "at": _utc_now(), "kind": kind, **payload})

    def set_name(self, name: str) -> None:
        self.meta.name = name
        self._write({"type": "name", "at": _utc_now(), "name": name})


def _path_for(created_at: str, session_id: str) -> Path:
    try:
        stamp = datetime.fromisoformat(created_at)
    except ValueError:
        stamp = datetime.now(timezone.utc)
    root = sessions_dir() / f"{stamp.year:04d}" / f"{stamp.month:02d}" / f"{stamp.day:02d}"
    return root / f"rollout-{stamp.strftime('%H%M%S')}-{session_id}.jsonl"


def _iter_records(path: Path) -> Iterator[dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    # A crash can leave one truncated final line; skip it
                    # rather than discarding the whole session.
                    continue
                if isinstance(record, dict):
                    yield record
    except OSError:
        return


def summarise_file(path: Path) -> RolloutSummary | None:
    meta: dict[str, Any] | None = None
    preview = ""
    turns = 0
    updated_at = ""
    name: str | None = None

    for record in _iter_records(path):
        kind = record.get("type")
        if kind == "session_meta" and meta is None:
            meta = record
            name = record.get("name")
        elif kind == "name":
            name = record.get("name")
        elif kind == "message":
            updated_at = record.get("at", updated_at)
            if record.get("role") == "user":
                turns += 1
                if not preview:
                    preview = (record.get("content") or "").strip().replace("\n", " ")

    if meta is None:
        return None

    return RolloutSummary(
        id=str(meta.get("id", "")),
        path=path,
        created_at=str(meta.get("created_at", "")),
        updated_at=updated_at or str(meta.get("created_at", "")),
        cwd=str(meta.get("cwd", "")),
        model=str(meta.get("model", "")),
        provider=str(meta.get("provider", "")),
        name=name,
        preview=preview[:120] or "(no messages)",
        turns=turns,
    )


def list_sessions(limit: int = 50, *, cwd: Path | None = None) -> list[RolloutSummary]:
    """Newest first. Scans filenames, then reads only as many as requested."""
    root = sessions_dir()
    if not root.is_dir():
        return []

    files = sorted(root.rglob("rollout-*.jsonl"), reverse=True)
    summaries: list[RolloutSummary] = []
    for path in files:
        summary = summarise_file(path)
        if summary is None:
            continue
        if cwd is not None and Path(summary.cwd) != cwd:
            continue
        summaries.append(summary)
        if len(summaries) >= limit:
            break
    return summaries


def find_session(session_id: str) -> Path | None:
    """Resolves a full id or an unambiguous prefix."""
    root = sessions_dir()
    if not root.is_dir():
        return None
    matches = [p for p in root.rglob(f"rollout-*-{session_id}.jsonl")]
    if matches:
        return matches[0]
    prefix = [p for p in root.rglob("rollout-*.jsonl") if session_id in p.name]
    return prefix[0] if len(prefix) == 1 else None


def load_messages(path: Path) -> tuple[SessionMeta | None, list[Message]]:
    """Rebuilds conversation history for `resume` and `fork`."""
    meta: SessionMeta | None = None
    messages: list[Message] = []

    for record in _iter_records(path):
        kind = record.get("type")
        if kind == "session_meta" and meta is None:
            meta = SessionMeta(
                id=str(record.get("id", "")),
                created_at=str(record.get("created_at", "")),
                cwd=str(record.get("cwd", "")),
                model=str(record.get("model", "")),
                provider=str(record.get("provider", "")),
                cli_version=str(record.get("cli_version", "")),
                schema=int(record.get("schema", SCHEMA_VERSION)),
                name=record.get("name"),
                instructions=record.get("instructions"),
            )
        elif kind == "message":
            messages.append(
                Message(
                    role=record.get("role", "user"),
                    content=record.get("content", "") or "",
                    reasoning=record.get("reasoning", "") or "",
                    tool_call_id=record.get("tool_call_id"),
                    tool_calls=[
                        ToolCall(
                            id=c.get("id", ""),
                            name=c.get("name", ""),
                            arguments=c.get("arguments") or {},
                        )
                        for c in record.get("tool_calls") or []
                    ],
                )
            )

    return meta, messages


def delete_session(path: Path) -> None:
    path.unlink(missing_ok=True)


@dataclass
class NullWriter:
    """Used for ephemeral sessions; keeps the agent loop branch-free."""

    meta: SessionMeta | None = None
    path: Path | None = None
    _events: list[dict[str, Any]] = field(default_factory=list)

    def record_message(self, message: Message) -> None:
        return None

    def record_event(self, kind: str, payload: dict[str, Any]) -> None:
        return None

    def set_name(self, name: str) -> None:
        return None
