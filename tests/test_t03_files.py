from __future__ import annotations

from pathlib import Path

from pablo.errors import ErrorCode
from pablo.tools.base import ToolContext, ToolRegistry


async def test_read_file_paginates_with_line_numbers(
    registry: ToolRegistry, ctx: ToolContext, workspace: Path
) -> None:
    (workspace / "big.txt").write_text("\n".join(f"line {i}" for i in range(1, 401)) + "\n")
    first = await registry.run("read_file", {"path": "big.txt"}, ctx)
    assert first.ok and "    1\tline 1" in first.output and "  150\tline 150" in first.output
    assert "line 151" not in first.output and "Use start=151 to continue." in first.output
    last = await registry.run("read_file", {"path": "big.txt", "start": 391}, ctx)
    assert "End of file." in last.output and "  400\tline 400" in last.output


async def test_read_file_not_found_suggests_closest(
    registry: ToolRegistry, ctx: ToolContext, workspace: Path
) -> None:
    (workspace / "app.py").write_text("x = 1\n")
    res = await registry.run("read_file", {"path": "ap.py"}, ctx)
    assert not res.ok and res.error_code == ErrorCode.NOT_FOUND
    assert "app.py" in (res.hint or "")


async def test_read_file_binary_and_outside(
    registry: ToolRegistry, ctx: ToolContext, workspace: Path
) -> None:
    (workspace / "b.bin").write_bytes(b"\x00\x01\x02")
    assert (await registry.run("read_file", {"path": "b.bin"}, ctx)).error_code == (
        ErrorCode.TOOL_FAILED
    )
    res = await registry.run("read_file", {"path": "../x"}, ctx)
    assert res.error_code == ErrorCode.PATH_OUTSIDE_WORKSPACE


async def test_list_dir_respects_gitignore(
    registry: ToolRegistry, ctx: ToolContext, workspace: Path
) -> None:
    (workspace / ".gitignore").write_text("build/\n*.log\n")
    (workspace / "build").mkdir()
    (workspace / "src").mkdir()
    (workspace / "a.log").write_text("x")
    (workspace / "main.py").write_text("x")
    (workspace / ".git").mkdir()
    res = await registry.run("list_dir", {}, ctx)
    lines = res.output.splitlines()
    assert "src/" in lines and "main.py" in lines
    assert "build/" not in lines and "a.log" not in lines and ".git/" not in lines


async def test_registry_unknown_tool_and_bad_args(registry: ToolRegistry, ctx: ToolContext) -> None:
    unknown = await registry.run("readfile", {}, ctx)
    assert unknown.error_code == ErrorCode.UNKNOWN_TOOL and "read_file" in (unknown.hint or "")
    bad = await registry.run("read_file", {"start": 0}, ctx)
    assert bad.error_code == ErrorCode.BAD_ARGS and "path (string, required)" in (bad.hint or "")
    broken = await registry.run("read_file", "{not json", ctx)
    assert broken.error_code == ErrorCode.BAD_ARGS


async def test_registry_accepts_json_string_args(
    registry: ToolRegistry, ctx: ToolContext, workspace: Path
) -> None:
    (workspace / "a.txt").write_text("hi\n")
    res = await registry.run("read_file", '{"path": "a.txt"}', ctx)
    assert res.ok and "hi" in res.output


def test_schemas_are_openai_shaped(registry: ToolRegistry) -> None:
    schemas = registry.schemas(only=["read_file"])
    assert len(schemas) == 1
    assert schemas[0]["function"]["name"] == "read_file"
    assert "path" in schemas[0]["function"]["parameters"]["properties"]
