"""Faults found during the end-to-end audit. Each test pins one fix."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from pablo.cli import app
from pablo.errors import ErrorCode, ModelError
from pablo.models.base import Message, ModelProfile
from pablo.models.openai_compat import OpenAICompatClient
from pablo.platform.shells import POWERSHELL_UTF8, ShellSpec
from pablo.safety.pathjail import JailError, PathJail
from pablo.safety.redact import redact
from pablo.tools.base import ToolContext, ToolRegistry

PROFILE = ModelProfile("t", "http://x/v1", "m")
MSGS = [Message("user", "hi")]


def sse(*chunks: dict[str, object]) -> httpx.Response:
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())


def client_for(handler: object) -> OpenAICompatClient:
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))  # type: ignore[arg-type]
    return OpenAICompatClient(PROFILE, http=http)


async def test_read_file_end_before_start_is_rejected(
    registry: ToolRegistry, ctx: ToolContext, workspace: Path
) -> None:
    (workspace / "a.txt").write_text("1\n2\n3\n")
    res = await registry.run("read_file", {"path": "a.txt", "start": 3, "end": 1}, ctx)
    assert res.error_code == ErrorCode.BAD_ARGS and "before start" in res.output


async def test_edit_detects_overlapping_matches(
    registry: ToolRegistry, ctx: ToolContext, workspace: Path
) -> None:
    (workspace / "o.txt").write_text("aaa\n")
    await registry.run("read_file", {"path": "o.txt"}, ctx)
    res = await registry.run("edit_file", {"path": "o.txt", "old": "aa", "new": "X"}, ctx)
    assert res.error_code == ErrorCode.EDIT_AMBIGUOUS and "2 times" in res.output
    assert (workspace / "o.txt").read_text() == "aaa\n"


@pytest.mark.parametrize("name", [".env.example", ".env.sample", ".env.template", "sub/.env.dist"])
def test_env_templates_are_readable(workspace: Path, name: str) -> None:
    PathJail(workspace).check(name)


@pytest.mark.parametrize("name", [".env", ".env.local", ".env.production"])
def test_real_env_files_still_denied(workspace: Path, name: str) -> None:
    with pytest.raises(JailError):
        PathJail(workspace).check(name)


def test_redaction_leaves_normal_text_alone() -> None:
    assert redact("max_tokens: 4096") == "max_tokens: 4096"
    assert redact("tokens: 5") == "tokens: 5"
    assert redact("GITHUB_TOKEN=abcdefghijklmnop") == "GITHUB_TOKEN=[REDACTED]"
    assert redact("PASSWORD=hunter2") == "PASSWORD=[REDACTED]"
    assert redact("api_key: abc12345") == "api_key:[REDACTED]"


def test_doctor_handles_unexpected_reply(workspace: Path) -> None:
    import http.server
    import threading

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.end_headers()
            self.wfile.write(b"[1, 2]")

        def log_message(self, *args: object) -> None:
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        result = CliRunner().invoke(
            app, ["doctor", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1"]
        )
    finally:
        server.shutdown()
    assert result.exit_code == 1
    assert "not an OpenAI-style model list" in " ".join(result.output.split())


async def test_two_tool_calls_without_index_stay_separate() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        first = {
            "tool_calls": [
                {"id": "a", "function": {"name": "read_file", "arguments": '{"path":"x"}'}}
            ]
        }
        second = {"tool_calls": [{"id": "b", "function": {"name": "list_dir", "arguments": "{}"}}]}
        return sse(
            {"choices": [{"delta": first}]},
            {"choices": [{"delta": second, "finish_reason": "tool_calls"}]},
        )

    resp = await client_for(handler).complete(MSGS)
    assert [(c.id, c.name, c.args) for c in resp.tool_calls] == [
        ("a", "read_file", {"path": "x"}),
        ("b", "list_dir", {}),
    ]


async def test_two_tool_calls_reusing_index_zero_stay_separate() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        def delta(i: str, name: str) -> dict[str, object]:
            return {
                "tool_calls": [{"index": 0, "id": i, "function": {"name": name, "arguments": "{}"}}]
            }

        return sse(
            {"choices": [{"delta": delta("a", "read_file")}]},
            {"choices": [{"delta": delta("b", "list_dir")}]},
        )

    resp = await client_for(handler).complete(MSGS)
    assert [c.name for c in resp.tool_calls] == ["read_file", "list_dir"]


async def test_invalid_json_body_becomes_model_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "application/json"}, content=b"<html>")

    with pytest.raises(ModelError, match="invalid JSON"):
        await client_for(handler).complete(MSGS)


async def test_empty_stream_is_an_error_not_a_blank_answer() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={"content-type": "text/html"}, content=b"<html>proxy</html>"
        )

    with pytest.raises(ModelError, match="no usable data"):
        await client_for(handler).complete(MSGS)


def test_powershell_spec_forces_utf8_and_keeps_command_last() -> None:
    spec = ShellSpec("powershell", ("pwsh", "-Command"), POWERSHELL_UTF8)
    argv = spec.argv("echo hi")
    assert argv[:2] == ["pwsh", "-Command"] and argv[2].endswith("echo hi")
    assert "OutputEncoding" in argv[2]
    assert ShellSpec("bash", ("/bin/bash", "-c")).argv("ls") == ["/bin/bash", "-c", "ls"]
