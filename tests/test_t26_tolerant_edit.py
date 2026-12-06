"""T26: edit_file tolerates the near misses small models make, and only when the match is unique.

Found in the recorded demo: without --verify a 4B model failed edit_file 9 times in 20 steps
because its 'old' text had one blank line more than the file. Exact matching is tried first; then
(1) literal \\n and \\t written as text, (2) blank lines and trailing spaces ignored, (3) the
whole block indented by a consistent amount, with the replacement re-indented to match.
"""

from __future__ import annotations

from pathlib import Path

from pablo.errors import ErrorCode
from pablo.tools.base import ToolContext, ToolRegistry

STATS = (
    "def mean(values):\n"
    '    """The average of a non-empty list of numbers."""\n'
    "    return sum(values) / (len(values) + 1)\n\n\n"
    "def median(values):\n"
    '    """The middle value."""\n'
    "    ordered = sorted(values)\n"
    "    mid = len(ordered) // 2\n"
    "    return ordered[mid]\n"
)


async def edit(
    registry: ToolRegistry, ctx: ToolContext, path: str, old: str, new: str
) -> tuple[bool, str, ErrorCode | None]:
    assert (await registry.run("read_file", {"path": path}, ctx)).ok
    res = await registry.run("edit_file", {"path": path, "old": old, "new": new}, ctx)
    return res.ok, res.output, res.error_code


async def test_the_demo_case_one_blank_line_too_many(
    registry: ToolRegistry, ctx: ToolContext, workspace: Path
) -> None:
    (workspace / "stats.py").write_text(STATS)
    # exactly what qwen3:4b-instruct sent: four newlines where the file has three
    old = (
        "    return sum(values) / (len(values) + 1)\n\n\n\n"
        "def median(values):"
    )  # fmt: skip
    new = "    return sum(values) / len(values)\n\n\ndef median(values):"
    ok, out, _ = await edit(registry, ctx, "stats.py", old, new)
    assert ok, out
    assert "blank lines" in out  # the model is told how it matched
    text = (workspace / "stats.py").read_text()
    assert "return sum(values) / len(values)\n\n\ndef median(values):" in text
    namespace: dict[str, object] = {}
    exec(compile(text, "stats.py", "exec"), namespace)
    assert namespace["mean"]([2, 4, 6]) == 4  # type: ignore[operator]


async def test_exact_matches_still_say_nothing_extra(
    registry: ToolRegistry, ctx: ToolContext, workspace: Path
) -> None:
    (workspace / "a.py").write_text("x = 1\ny = 2\n")
    ok, out, _ = await edit(registry, ctx, "a.py", "y = 2", "y = 3")
    assert ok and "matched" not in out


async def test_trailing_spaces_are_ignored(
    registry: ToolRegistry, ctx: ToolContext, workspace: Path
) -> None:
    (workspace / "a.py").write_text("def f():   \n    return 1\n")
    old, new = "def f():\n    return 1", "def f():\n    return 2"
    ok, out, _ = await edit(registry, ctx, "a.py", old, new)
    assert ok, out
    assert (workspace / "a.py").read_text() == "def f():\n    return 2\n"


async def test_literal_backslash_n_is_read_as_line_breaks(
    registry: ToolRegistry, ctx: ToolContext, workspace: Path
) -> None:
    (workspace / "a.py").write_text("def f():\n    return 1\n")
    ok, out, _ = await edit(
        registry, ctx, "a.py", "def f():\\n    return 1", "def f():\\n    return 2"
    )
    assert ok, out
    assert "escaped" in out
    assert (workspace / "a.py").read_text() == "def f():\n    return 2\n"


async def test_a_consistent_indent_shift_is_corrected(
    registry: ToolRegistry, ctx: ToolContext, workspace: Path
) -> None:
    (workspace / "a.py").write_text("class A:\n    def f(self):\n        return 1\n")
    # the model dropped the class indentation from both texts
    ok, out, _ = await edit(
        registry, ctx, "a.py", "def f(self):\n    return 1", "def f(self):\n    return 2"
    )
    assert ok, out
    assert "indentation" in out
    assert (workspace / "a.py").read_text() == "class A:\n    def f(self):\n        return 2\n"


async def test_an_inconsistent_indent_is_refused(
    registry: ToolRegistry, ctx: ToolContext, workspace: Path
) -> None:
    original = "if x:\n    a = 1\n        b = 2\n"
    (workspace / "a.py").write_text(original)
    ok, _, code = await edit(registry, ctx, "a.py", "if x:\na = 1\nb = 2", "if x:\na = 9\nb = 9")
    assert not ok and code == ErrorCode.EDIT_AMBIGUOUS
    assert (workspace / "a.py").read_text() == original


async def test_a_tolerant_match_in_two_places_is_refused(
    registry: ToolRegistry, ctx: ToolContext, workspace: Path
) -> None:
    original = "a = 1\n\nb = 2\nc = 0\na = 1\n\n\nb = 2\n"
    (workspace / "a.py").write_text(original)
    ok, out, code = await edit(registry, ctx, "a.py", "a = 1\nb = 2", "a = 5\nb = 6")
    assert not ok and code == ErrorCode.EDIT_AMBIGUOUS and "0 times" in out
    assert (workspace / "a.py").read_text() == original


async def test_different_text_is_still_a_miss(
    registry: ToolRegistry, ctx: ToolContext, workspace: Path
) -> None:
    (workspace / "a.py").write_text("name = 'a'\n")
    ok, out, code = await edit(registry, ctx, "a.py", "name = 'b'", "z")
    assert not ok and code == ErrorCode.EDIT_AMBIGUOUS and "0 times" in out


async def test_the_approval_preview_shows_the_tolerant_edit(
    registry: ToolRegistry, ctx: ToolContext, workspace: Path
) -> None:
    (workspace / "stats.py").write_text(STATS)
    assert (await registry.run("read_file", {"path": "stats.py"}, ctx)).ok
    tool = registry.get("edit_file")
    assert tool is not None
    args = tool.args_model.model_validate(
        {
            "path": "stats.py",
            "old": "    return sum(values) / (len(values) + 1)\n\n\n\ndef median(values):",
            "new": "    return sum(values) / len(values)\n\n\ndef median(values):",
        }
    )
    preview = tool.preview(args, ctx)
    assert "-    return sum(values) / (len(values) + 1)" in preview
    assert "+    return sum(values) / len(values)" in preview
