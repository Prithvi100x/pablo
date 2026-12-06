"""`pablo check` as a real subprocess: offline, and against a streaming OpenAI-style server."""

from __future__ import annotations

import http.server
import json
import re
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest


class FakeOllama(http.server.BaseHTTPRequestHandler):
    """Streams answers that satisfy every live check, like a small but competent model."""

    def do_GET(self) -> None:
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"data": [{"id": "live-model:latest"}]}).encode())

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        messages = body["messages"]
        user = messages[-1]["content"]
        delta: dict[str, object]
        if user == "Reply with just the word: pong":
            delta = {"content": "pong"}
        elif "secret code word" in user:
            found = re.search(r"secret code word is (\S+?)\.", user)
            delta = {"content": found.group(1) if found else "unknown"}
        elif user == "Read the file README.md.":
            delta = self._call("read_file", {"path": "README.md"}, "c1")
        elif any(m["role"] == "tool" for m in messages):
            delta = self._call("finish", {"summary": "created hello.txt"}, "c3")
        else:
            delta = self._call("write_file", {"path": "hello.txt", "content": "pablo\n"}, "c2")
        chunks = [
            {"choices": [{"delta": delta, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 4}},
        ]
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        for chunk in chunks:
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")

    @staticmethod
    def _call(name: str, args: dict[str, object], call_id: str) -> dict[str, object]:
        function = {"name": name, "arguments": json.dumps(args)}
        return {"tool_calls": [{"index": 0, "id": call_id, "function": function}]}

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def endpoint() -> Iterator[str]:
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1"
    httpd.shutdown()


def pablo(workspace: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "pablo", *args, "--workspace", str(workspace)],
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_offline_check_in_a_real_process(workspace: Path) -> None:
    done = pablo(workspace, "check")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "Pablo works on this computer" in done.stdout and "0 failed" in done.stdout
    assert "Traceback" not in done.stdout + done.stderr


def test_live_check_against_a_streaming_server_over_http(workspace: Path, endpoint: str) -> None:
    done = pablo(workspace, "check", "--model", "live-model", "--endpoint", endpoint)
    assert done.returncode == 0, done.stdout + done.stderr
    for line in (
        "Model server reachable",
        "Model is installed",
        "Model answers",
        "Real task: create a file",
    ):
        assert line in done.stdout
    assert "0 failed" in done.stdout and "Pablo works on this computer" in done.stdout


def test_real_run_through_http_then_the_context_command(workspace: Path, endpoint: str) -> None:
    """A full `pablo run` through real HTTP with the default (native) protocol."""
    (workspace / "README.md").write_text("# hi\n")
    done = pablo(
        workspace, "run", "make hello.txt", "--model", "live-model", "--endpoint", endpoint,
        "--mode", "auto-edit", "--non-interactive", "--no-snapshots",
    )  # fmt: skip
    assert done.returncode == 0, done.stdout + done.stderr
    assert (workspace / "hello.txt").read_text() == "pablo\n"
    assert (workspace / ".pablo" / "sessions").is_dir()
    context = pablo(workspace, "context", "last")
    assert "Step" in context.stdout and "system" in context.stdout
