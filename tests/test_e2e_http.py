"""End-to-end over a real socket: client -> OpenAI-style server -> tools -> client."""

from __future__ import annotations

import http.server
import json
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from pablo.cli import app
from pablo.models.base import Message, ModelProfile
from pablo.models.openai_compat import OpenAICompatClient
from pablo.tools.base import ToolContext, ToolRegistry


class FakeOpenAI(http.server.BaseHTTPRequestHandler):
    chat_requests = 0

    def _send_json(self, status: int, payload: object, extra: dict[str, str] | None = None) -> None:
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path.endswith("/models"):
            self._send_json(200, {"data": [{"id": "fake-7b"}, {"id": "fake-3b"}]})
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        type(self).chat_requests += 1
        if type(self).chat_requests == 1:  # first request is rate limited
            self._send_json(429, {"error": "slow down"}, {"Retry-After": "0"})
            return
        tool_messages = [m for m in body["messages"] if m["role"] == "tool"]
        if tool_messages:
            delta: dict[str, object] = {"content": "The file says: " + tool_messages[-1]["content"]}
        else:
            delta = {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_1",
                        "function": {"name": "read_file", "arguments": '{"path": "hello.txt"}'},
                    }
                ]
            }
        chunks = [
            {"choices": [{"delta": delta, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 5}},
        ]
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        for chunk in chunks:
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def server() -> Iterator[int]:
    FakeOpenAI.chat_requests = 0
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAI)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.server_port
    httpd.shutdown()


def test_doctor_lists_models_from_real_server(server: int) -> None:
    result = CliRunner().invoke(app, ["doctor", "--endpoint", f"http://127.0.0.1:{server}/v1"])
    assert result.exit_code == 0
    assert "fake-7b" in result.output and "fake-3b" in result.output


async def test_model_to_tool_to_model_round_trip(
    server: int, registry: ToolRegistry, ctx: ToolContext, workspace: Path
) -> None:
    (workspace / "hello.txt").write_text("hi there\n")
    profile = ModelProfile("e2e", f"http://127.0.0.1:{server}/v1", "fake-7b")
    client = OpenAICompatClient(profile, base_delay=0.01)
    try:
        messages = [Message("user", "read hello.txt")]
        first = await client.complete(messages, tools=registry.schemas())  # 429 then success
        assert FakeOpenAI.chat_requests == 2
        call = first.tool_calls[0]
        assert call.name == "read_file" and first.finish_reason == "tool_calls"

        result = await registry.run(call.name, call.args, ctx)
        assert result.ok and "hi there" in result.output

        messages += [
            Message("assistant", "", tool_calls=first.tool_calls),
            Message("tool", result.render(), tool_call_id=call.id),
        ]
        second = await client.complete(messages, tools=registry.schemas())
        assert "The file says" in second.text and "hi there" in second.text
        assert second.usage.prompt_tokens == 11
    finally:
        await client.aclose()
