from __future__ import annotations

import pytest

from open_codex.errors import PatchError
from open_codex.tools.apply_patch import (
    ChangeKind,
    apply_patch,
    parse_patch,
    seek_sequence,
)


def wrap(*body: str) -> str:
    return "\n".join(["*** Begin Patch", *body, "*** End Patch"]) + "\n"


# ------------------------------------------------------------------- parsing


def test_add_file_roundtrip(tmp_path):
    patch = wrap("*** Add File: hello.txt", "+Hello", "+world")
    changes = apply_patch(patch, tmp_path)

    assert (tmp_path / "hello.txt").read_text(encoding="utf-8") == "Hello\nworld\n"
    assert len(changes) == 1
    assert changes[0].kind is ChangeKind.ADD
    assert changes[0].added == 2


def test_add_file_requires_plus_prefix(tmp_path):
    patch = wrap("*** Add File: hello.txt", "Hello")
    with pytest.raises(PatchError, match="must start with"):
        apply_patch(patch, tmp_path)


def test_delete_file(tmp_path):
    target = tmp_path / "gone.txt"
    target.write_text("bye\n", encoding="utf-8")

    apply_patch(wrap("*** Delete File: gone.txt"), tmp_path)
    assert not target.exists()


def test_update_file_with_context(tmp_path):
    target = tmp_path / "app.py"
    target.write_text("def greet():\n    print('Hi')\n    return 1\n", encoding="utf-8")

    patch = wrap(
        "*** Update File: app.py",
        "@@ def greet():",
        "-    print('Hi')",
        "+    print('Hello, world!')",
    )
    changes = apply_patch(patch, tmp_path)

    assert target.read_text(encoding="utf-8") == (
        "def greet():\n    print('Hello, world!')\n    return 1\n"
    )
    assert changes[0].kind is ChangeKind.UPDATE
    assert changes[0].added == 1
    assert changes[0].removed == 1


def test_update_with_move(tmp_path):
    (tmp_path / "old.py").write_text("x = 1\n", encoding="utf-8")

    patch = wrap(
        "*** Update File: old.py",
        "*** Move to: new.py",
        "@@",
        "-x = 1",
        "+x = 2",
    )
    apply_patch(patch, tmp_path)

    assert not (tmp_path / "old.py").exists()
    assert (tmp_path / "new.py").read_text(encoding="utf-8") == "x = 2\n"


def test_multiple_operations_in_one_patch(tmp_path):
    (tmp_path / "obsolete.txt").write_text("old\n", encoding="utf-8")
    (tmp_path / "app.py").write_text("a\nb\nc\n", encoding="utf-8")

    patch = wrap(
        "*** Add File: hello.txt",
        "+Hello world",
        "*** Update File: app.py",
        "@@",
        " a",
        "-b",
        "+B",
        " c",
        "*** Delete File: obsolete.txt",
    )
    changes = apply_patch(patch, tmp_path)

    assert len(changes) == 3
    assert (tmp_path / "hello.txt").exists()
    assert (tmp_path / "app.py").read_text(encoding="utf-8") == "a\nB\nc\n"
    assert not (tmp_path / "obsolete.txt").exists()


# ------------------------------------------------------------------- safety


def test_absolute_paths_are_rejected(tmp_path):
    with pytest.raises(PatchError, match="relative"):
        parse_patch(wrap("*** Add File: C:\\evil.txt", "+x"))


def test_parent_traversal_is_rejected(tmp_path):
    with pytest.raises(PatchError, match="escape the workspace"):
        parse_patch(wrap("*** Add File: ../evil.txt", "+x"))


def test_missing_envelope_is_rejected():
    with pytest.raises(PatchError, match="must start with"):
        parse_patch("*** Add File: a.txt\n+x\n")


def test_nothing_is_written_when_a_later_operation_fails(tmp_path):
    """A patch either lands completely or not at all."""
    patch = wrap(
        "*** Add File: created.txt",
        "+ok",
        "*** Update File: missing.py",
        "@@",
        "-a",
        "+b",
    )
    with pytest.raises(PatchError, match="no such file"):
        apply_patch(patch, tmp_path)

    assert not (tmp_path / "created.txt").exists()


def test_add_over_existing_file_is_rejected(tmp_path):
    (tmp_path / "there.txt").write_text("x\n", encoding="utf-8")
    with pytest.raises(PatchError, match="already exists"):
        apply_patch(wrap("*** Add File: there.txt", "+y"), tmp_path)


def test_unmatched_context_reports_the_hunk(tmp_path):
    (tmp_path / "app.py").write_text("real content\n", encoding="utf-8")
    patch = wrap("*** Update File: app.py", "@@", "-nonexistent line", "+new")
    with pytest.raises(PatchError, match="does not match"):
        apply_patch(patch, tmp_path)


# ------------------------------------------------------------ fuzzy matching


def test_exact_match():
    lines = ["a", "b", "c"]
    assert seek_sequence(lines, ["b"], 0, False) == 1


def test_trailing_whitespace_tolerance():
    lines = ["def f():   ", "    pass"]
    assert seek_sequence(lines, ["def f():", "    pass"], 0, False) == 0


def test_leading_whitespace_tolerance():
    lines = ["      indented deeply"]
    assert seek_sequence(lines, ["indented deeply"], 0, False) == 0


def test_unicode_punctuation_tolerance():
    """A patch written with ASCII must still match typographic source."""
    lines = ["x = 1  # local import \u2013 avoids top\u2011level dep"]
    pattern = ["x = 1  # local import - avoids top-level dep"]
    assert seek_sequence(lines, pattern, 0, False) == 0


def test_pattern_longer_than_file():
    assert seek_sequence(["a"], ["a", "b"], 0, False) is None


def test_empty_pattern_is_a_noop():
    assert seek_sequence(["a"], [], 3, False) == 3


def test_eof_anchors_at_tail():
    lines = ["x", "end", "x", "end"]
    assert seek_sequence(lines, ["x", "end"], 0, True) == 2


def test_unicode_patch_applies(tmp_path):
    target = tmp_path / "u.py"
    target.write_text(
        "import asyncio  # local import \u2013 avoids top\u2011level dep\n", encoding="utf-8"
    )
    patch = wrap(
        "*** Update File: u.py",
        "@@",
        "-import asyncio  # local import - avoids top-level dep",
        "+import asyncio",
    )
    apply_patch(patch, tmp_path)
    assert target.read_text(encoding="utf-8") == "import asyncio\n"


def test_dry_run_leaves_disk_untouched(tmp_path):
    (tmp_path / "a.txt").write_text("one\n", encoding="utf-8")
    changes = apply_patch(
        wrap("*** Update File: a.txt", "@@", "-one", "+two"), tmp_path, dry_run=True
    )
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "one\n"
    assert changes[0].added == 1
