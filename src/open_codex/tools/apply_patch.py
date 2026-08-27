"""The `apply_patch` patch format: parser and applier.

A faithful port of `codex-rs/apply-patch`. The format is a stripped-down,
file-oriented diff that is easier for a model to emit correctly than a real
unified diff, because hunks are located by *context* rather than by line
numbers:

    *** Begin Patch
    *** Add File: hello.txt
    +Hello world
    *** Update File: src/app.py
    *** Move to: src/main.py
    @@ def greet():
    -print("Hi")
    +print("Hello, world!")
    *** Delete File: obsolete.txt
    *** End Patch

Context matching is deliberately forgiving, in four escalating passes (exact,
right-stripped, fully stripped, Unicode-normalised). That mirrors `git apply`'s
tolerance and is what makes the format survive a model reproducing context with
slightly different whitespace or typographic punctuation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from ..errors import PatchError

BEGIN_PATCH = "*** Begin Patch"
END_PATCH = "*** End Patch"
ADD_FILE = "*** Add File: "
DELETE_FILE = "*** Delete File: "
UPDATE_FILE = "*** Update File: "
MOVE_TO = "*** Move to: "
END_OF_FILE = "*** End of File"
HUNK_MARKER = "@@"


class ChangeKind(str, Enum):
    ADD = "add"
    DELETE = "delete"
    UPDATE = "update"


# Unicode look-alikes that a model may substitute for ASCII when reproducing
# context lines. Normalising these is the last-resort matching pass.
_PUNCTUATION_FOLD = {
    **dict.fromkeys("‐‑‒–—―−", "-"),
    **dict.fromkeys("‘’‚‛", "'"),
    **dict.fromkeys("“”„‟", '"'),
    **dict.fromkeys(
        "            　",
        " ",
    ),
}


def _normalise(line: str) -> str:
    return "".join(_PUNCTUATION_FOLD.get(ch, ch) for ch in line.strip())


@dataclass
class Hunk:
    """One contiguous edit: context to locate, lines to remove, lines to add."""

    header: str | None
    # (marker, text) with marker in {" ", "-", "+"}
    lines: list[tuple[str, str]] = field(default_factory=list)
    is_end_of_file: bool = False

    def context_and_deletions(self) -> list[str]:
        """The lines that must be present in the file, in order."""
        return [text for marker, text in self.lines if marker in (" ", "-")]

    def replacement(self) -> list[str]:
        """What those lines become."""
        return [text for marker, text in self.lines if marker in (" ", "+")]


@dataclass
class FileChange:
    kind: ChangeKind
    path: str
    move_to: str | None = None
    new_content: str | None = None
    hunks: list[Hunk] = field(default_factory=list)


@dataclass
class Patch:
    changes: list[FileChange] = field(default_factory=list)


# --------------------------------------------------------------------- parsing


def _strip_patch_envelope(text: str) -> list[str]:
    lines = text.replace("\r\n", "\n").split("\n")

    # Tolerate leading/trailing blank lines around the envelope.
    while lines and lines[0].strip() == "":
        lines.pop(0)
    while lines and lines[-1].strip() == "":
        lines.pop()

    if not lines:
        raise PatchError("The patch is empty.")
    if lines[0].strip() != BEGIN_PATCH:
        raise PatchError(f"The patch must start with {BEGIN_PATCH!r}.")
    if lines[-1].strip() != END_PATCH:
        raise PatchError(f"The patch must end with {END_PATCH!r}.")
    return lines[1:-1]


def parse_patch(text: str) -> Patch:
    """Parses the envelope into file operations. Raises `PatchError` on any
    structural problem, so a malformed patch never partially applies."""
    body = _strip_patch_envelope(text)
    patch = Patch()

    index = 0
    total = len(body)

    while index < total:
        line = body[index]

        if line.startswith(ADD_FILE):
            path = line[len(ADD_FILE) :].strip()
            _reject_absolute(path)
            index += 1
            content: list[str] = []
            while index < total and not body[index].startswith("*** "):
                current = body[index]
                if not current.startswith("+"):
                    raise PatchError(
                        f"Every line of an added file must start with '+', got: {current!r}"
                    )
                content.append(current[1:])
                index += 1
            patch.changes.append(
                FileChange(
                    kind=ChangeKind.ADD,
                    path=path,
                    # A trailing newline is implied for non-empty files.
                    new_content="\n".join(content) + ("\n" if content else ""),
                )
            )
            continue

        if line.startswith(DELETE_FILE):
            path = line[len(DELETE_FILE) :].strip()
            _reject_absolute(path)
            patch.changes.append(FileChange(kind=ChangeKind.DELETE, path=path))
            index += 1
            continue

        if line.startswith(UPDATE_FILE):
            path = line[len(UPDATE_FILE) :].strip()
            _reject_absolute(path)
            index += 1

            move_to: str | None = None
            if index < total and body[index].startswith(MOVE_TO):
                move_to = body[index][len(MOVE_TO) :].strip()
                _reject_absolute(move_to)
                index += 1

            hunks, index = _parse_hunks(body, index, path)
            patch.changes.append(
                FileChange(
                    kind=ChangeKind.UPDATE, path=path, move_to=move_to, hunks=hunks
                )
            )
            continue

        if line.strip() == "":
            index += 1
            continue

        raise PatchError(
            f"Expected a file operation header (Add/Delete/Update File), got: {line!r}"
        )

    if not patch.changes:
        raise PatchError("The patch contains no file operations.")
    return patch


def _parse_hunks(body: list[str], index: int, path: str) -> tuple[list[Hunk], int]:
    hunks: list[Hunk] = []
    total = len(body)

    while index < total and not body[index].startswith("*** "):
        line = body[index]

        if line.startswith(HUNK_MARKER):
            header = line[len(HUNK_MARKER) :].strip() or None
            hunk = Hunk(header=header)
            index += 1
        elif not hunks:
            # Tolerate a hunk that omits its `@@` marker entirely.
            hunk = Hunk(header=None)
        else:
            hunk = hunks[-1]

        if hunk not in hunks:
            hunks.append(hunk)

        while index < total:
            current = body[index]
            if current.startswith("*** ") or current.startswith(HUNK_MARKER):
                break
            if current.strip() == END_OF_FILE:
                hunk.is_end_of_file = True
                index += 1
                continue
            if current == "":
                # A bare empty line is a context line for an empty source line.
                hunk.lines.append((" ", ""))
                index += 1
                continue
            marker, text = current[0], current[1:]
            if marker not in (" ", "-", "+"):
                raise PatchError(
                    f"In the hunk for {path!r}, lines must start with ' ', '-' or '+', "
                    f"got: {current!r}"
                )
            hunk.lines.append((marker, text))
            index += 1

    if index < total and body[index].strip() == END_OF_FILE:
        if hunks:
            hunks[-1].is_end_of_file = True
        index += 1

    if not hunks:
        raise PatchError(f"`Update File: {path}` has no hunks.")
    return hunks, index


def _reject_absolute(path: str) -> None:
    if not path:
        raise PatchError("A file operation is missing its path.")
    candidate = Path(path)
    if candidate.is_absolute() or (len(path) > 1 and path[1] == ":"):
        raise PatchError(f"Patch paths must be relative, got absolute path: {path!r}")
    if ".." in candidate.parts:
        raise PatchError(f"Patch paths must not escape the workspace: {path!r}")


# -------------------------------------------------------------------- matching


def seek_sequence(
    lines: list[str], pattern: list[str], start: int, eof: bool
) -> int | None:
    """Finds `pattern` in `lines` at or after `start`.

    Four passes of decreasing strictness, matching the Rust implementation:
    exact, right-stripped, fully stripped, then Unicode-punctuation-normalised.
    """
    if not pattern:
        return start
    if len(pattern) > len(lines):
        return None

    # An end-of-file hunk should anchor at the tail when it fits there.
    search_start = start
    if eof:
        tail = len(lines) - len(pattern)
        if tail >= start and lines[tail:] == pattern:
            return tail

    last = len(lines) - len(pattern)
    if last < search_start:
        return None

    def scan(transform) -> int | None:  # type: ignore[no-untyped-def]
        wanted = [transform(p) for p in pattern]
        for i in range(search_start, last + 1):
            if [transform(lines[i + k]) for k in range(len(pattern))] == wanted:
                return i
        return None

    for transform in (
        lambda s: s,
        lambda s: s.rstrip(),
        lambda s: s.strip(),
        _normalise,
    ):
        hit = scan(transform)
        if hit is not None:
            return hit
    return None


# -------------------------------------------------------------------- applying


@dataclass
class AppliedChange:
    kind: ChangeKind
    path: str
    move_to: str | None
    added: int
    removed: int
    unified_diff: str


def _apply_hunks(original: list[str], hunks: list[Hunk], path: str) -> list[str]:
    result: list[str] = []
    cursor = 0

    for number, hunk in enumerate(hunks, start=1):
        pattern = hunk.context_and_deletions()
        located = seek_sequence(original, pattern, cursor, hunk.is_end_of_file)
        if located is None:
            preview = "\n".join(pattern[:6])
            hint = f" (after '@@ {hunk.header}')" if hunk.header else ""
            raise PatchError(
                f"Hunk {number} of {path!r}{hint} does not match the file. "
                f"Could not find this context:\n{preview}"
            )
        if located < cursor:
            raise PatchError(
                f"Hunk {number} of {path!r} overlaps an earlier hunk; hunks must be ordered."
            )

        result.extend(original[cursor:located])
        result.extend(hunk.replacement())
        cursor = located + len(pattern)

    result.extend(original[cursor:])
    return result


def _split_lines(text: str) -> tuple[list[str], bool]:
    """Splits text into lines, reporting whether it ended with a newline.

    A trailing newline is a terminator, not an empty final line — treating it
    as one would inflate diff counts and append a blank line on every write.
    """
    if text == "":
        return [], False
    if text.endswith("\n"):
        return text[:-1].split("\n"), True
    return text.split("\n"), False


def _join_lines(lines: list[str], trailing_newline: bool) -> str:
    if not lines:
        return ""
    return "\n".join(lines) + ("\n" if trailing_newline else "")


def _unified_diff(before: list[str], after: list[str], path: str, move_to: str | None) -> str:
    import difflib

    target = move_to or path
    diff = difflib.unified_diff(
        before, after, fromfile=f"a/{path}", tofile=f"b/{target}", lineterm=""
    )
    return "\n".join(diff)


def apply_patch(
    text: str, root: Path, *, dry_run: bool = False
) -> list[AppliedChange]:
    """Applies a patch beneath `root`.

    Everything is validated and computed in memory first; files are only
    touched once every operation is known to succeed, so a patch either lands
    completely or not at all.
    """
    patch = parse_patch(text)
    root = root.resolve()

    # (change, before_lines, after_lines, trailing_newline)
    planned: list[tuple[FileChange, list[str], list[str], bool]] = []

    for change in patch.changes:
        target = (root / change.path).resolve()
        if root not in target.parents and target != root:
            raise PatchError(f"Refusing to touch a path outside the workspace: {change.path}")

        if change.kind is ChangeKind.ADD:
            if target.exists():
                raise PatchError(f"Cannot add {change.path!r}: the file already exists.")
            after, trailing = _split_lines(change.new_content or "")
            planned.append((change, [], after, trailing))

        elif change.kind is ChangeKind.DELETE:
            if not target.exists():
                raise PatchError(f"Cannot delete {change.path!r}: no such file.")
            before, trailing = _split_lines(target.read_text(encoding="utf-8"))
            planned.append((change, before, [], trailing))

        else:
            if not target.exists():
                raise PatchError(f"Cannot update {change.path!r}: no such file.")
            try:
                content = target.read_text(encoding="utf-8")
            except UnicodeDecodeError as exc:
                raise PatchError(f"{change.path!r} is not UTF-8 text.") from exc
            before, trailing = _split_lines(content)
            after = _apply_hunks(before, change.hunks, change.path)
            planned.append((change, before, after, trailing))

    applied: list[AppliedChange] = []

    for change, before, after, trailing in planned:
        target = (root / change.path).resolve()
        diff = _unified_diff(before, after, change.path, change.move_to)
        plus = sum(
            1 for line in diff.split("\n") if line.startswith("+") and not line.startswith("+++")
        )
        minus = sum(
            1 for line in diff.split("\n") if line.startswith("-") and not line.startswith("---")
        )

        if not dry_run:
            if change.kind is ChangeKind.DELETE:
                target.unlink()
            else:
                destination = (root / (change.move_to or change.path)).resolve()
                destination.parent.mkdir(parents=True, exist_ok=True)
                # New files always get a terminating newline; updates keep
                # whatever the original had.
                ends_with_newline = True if change.kind is ChangeKind.ADD else trailing
                destination.write_text(
                    _join_lines(after, ends_with_newline), encoding="utf-8"
                )
                if change.move_to and destination != target and target.exists():
                    target.unlink()

        applied.append(
            AppliedChange(
                kind=change.kind,
                path=change.path,
                move_to=change.move_to,
                added=plus,
                removed=minus,
                unified_diff=diff,
            )
        )

    return applied


def summarise(changes: list[AppliedChange]) -> str:
    """One-line-per-file summary, suitable for feeding back to the model."""
    if not changes:
        return "No changes."
    parts = []
    for change in changes:
        label = {
            ChangeKind.ADD: "A",
            ChangeKind.DELETE: "D",
            ChangeKind.UPDATE: "M",
        }[change.kind]
        name = change.path if not change.move_to else f"{change.path} -> {change.move_to}"
        parts.append(f"{label} {name} (+{change.added} -{change.removed})")
    return "\n".join(parts)
