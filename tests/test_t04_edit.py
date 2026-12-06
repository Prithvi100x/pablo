from __future__ import annotations

from pathlib import Path

from pablo.errors import ErrorCode
from pablo.tools.base import ToolContext, ToolRegistry


async def _read(registry: ToolRegistry, ctx: ToolContext, path: str) -> None:
    assert (await registry.run("read_file", {"path": path}, ctx)).ok


async def test_edit_exact_once_and_shows_diff(
    registry: ToolRegistry, ctx: ToolContext, workspace: Path
) -> None:
    (workspace / "a.py").write_text("x = 1\ny = 2\n")
    await _read(registry, ctx, "a.py")
    res = await registry.run("edit_file", {"path": "a.py", "old": "y = 2", "new": "y = 3"}, ctx)
    assert res.ok and "-y = 2" in res.output and "+y = 3" in res.output
    assert (workspace / "a.py").read_text() == "x = 1\ny = 3\n"


async def test_edit_ambiguous_and_missing(
    registry: ToolRegistry, ctx: ToolContext, workspace: Path
) -> None:
    (workspace / "a.py").write_text("v = 1\nv = 1\nname = 'a'\n")
    await _read(registry, ctx, "a.py")
    many = await registry.run("edit_file", {"path": "a.py", "old": "v = 1", "new": "v = 2"}, ctx)
    assert many.error_code == ErrorCode.EDIT_AMBIGUOUS and "2 times" in many.output
    none = await registry.run("edit_file", {"path": "a.py", "old": "name = 'b'", "new": "z"}, ctx)
    assert none.error_code == ErrorCode.EDIT_AMBIGUOUS and "0 times" in none.output
    assert "Closest line is 3" in (none.hint or "")
    assert (workspace / "a.py").read_text() == "v = 1\nv = 1\nname = 'a'\n"


async def test_edit_preserves_crlf_and_bom(
    registry: ToolRegistry, ctx: ToolContext, workspace: Path
) -> None:
    raw = b"\xef\xbb\xbfone\r\ntwo\r\nthree\r\n"
    (workspace / "w.txt").write_bytes(raw)
    await _read(registry, ctx, "w.txt")
    res = await registry.run("edit_file", {"path": "w.txt", "old": "two", "new": "2"}, ctx)
    assert res.ok
    assert (workspace / "w.txt").read_bytes() == b"\xef\xbb\xbfone\r\n2\r\nthree\r\n"


async def test_edit_requires_read_and_detects_stale(
    registry: ToolRegistry, ctx: ToolContext, workspace: Path
) -> None:
    (workspace / "a.txt").write_text("hello\n")
    args = {"path": "a.txt", "old": "hello", "new": "bye"}
    unread = await registry.run("edit_file", args, ctx)
    assert not unread.ok and "read_file" in (unread.hint or "")
    await _read(registry, ctx, "a.txt")
    (workspace / "a.txt").write_text("hello there\n")  # changed behind the agent's back
    stale = await registry.run("edit_file", args, ctx)
    assert not stale.ok and "changed since you read it" in stale.output


async def test_consecutive_edits_work_without_rereading(
    registry: ToolRegistry, ctx: ToolContext, workspace: Path
) -> None:
    (workspace / "a.txt").write_text("a b c\n")
    await _read(registry, ctx, "a.txt")
    assert (await registry.run("edit_file", {"path": "a.txt", "old": "a", "new": "A"}, ctx)).ok
    assert (await registry.run("edit_file", {"path": "a.txt", "old": "c", "new": "C"}, ctx)).ok
    assert (workspace / "a.txt").read_text() == "A b C\n"


async def test_no_temp_files_left_behind(
    registry: ToolRegistry, ctx: ToolContext, workspace: Path
) -> None:
    (workspace / "a.txt").write_text("x\n")
    await _read(registry, ctx, "a.txt")
    await registry.run("edit_file", {"path": "a.txt", "old": "x", "new": "y"}, ctx)
    assert sorted(p.name for p in workspace.iterdir()) == ["a.txt"]


async def test_write_file_new_only(
    registry: ToolRegistry, ctx: ToolContext, workspace: Path
) -> None:
    ok = await registry.run("write_file", {"path": "pkg/new.py", "content": "a\nb\n"}, ctx)
    assert ok.ok and "2 lines" in ok.output and (workspace / "pkg" / "new.py").exists()
    again = await registry.run("write_file", {"path": "pkg/new.py", "content": "z"}, ctx)
    assert not again.ok and "edit_file" in (again.hint or "")
    denied = await registry.run("write_file", {"path": ".env", "content": "K=V"}, ctx)
    assert denied.error_code == ErrorCode.PERMISSION_DENIED
