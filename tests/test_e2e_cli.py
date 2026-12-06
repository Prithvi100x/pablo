"""The real program, as a subprocess, against a local OpenAI-style server over HTTP."""

from __future__ import annotations

import http.server
import json
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest


class Model(http.server.BaseHTTPRequestHandler):
    hang = False
    got_request = threading.Event()

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        type(self).got_request.set()
        if type(self).hang:
            time.sleep(30)
            return
        tool_results = [m for m in body["messages"] if m["role"] == "tool"]
        if not tool_results:
            call = {"name": "read_file", "arguments": '{"path": "hello.txt"}'}
        else:
            call = {
                "name": "finish",
                "arguments": json.dumps({"summary": "I read: " + tool_results[-1]["content"][:60]}),
            }
        delta = {"tool_calls": [{"index": 0, "id": f"call_{len(tool_results)}", "function": call}]}
        chunks = [{"choices": [{"delta": delta, "finish_reason": "tool_calls"}]}]
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        for chunk in chunks:
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")

    def do_GET(self) -> None:
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"data": [{"id": "scripted-1b"}]}).encode())

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def server() -> Iterator[int]:
    Model.hang = False
    Model.got_request.clear()
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Model)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.server_port
    httpd.shutdown()


def pablo(workspace: Path, port: int, *extra: str) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [
            sys.executable, "-m", "pablo", "run", "read hello.txt and tell me what it says",
            "--model", "scripted-1b", "--endpoint", f"http://127.0.0.1:{port}/v1",
            "--workspace", str(workspace), "--non-interactive", "--no-snapshots", *extra,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )  # fmt: skip


def test_real_process_real_http_full_task(server: int, workspace: Path) -> None:
    (workspace / "hello.txt").write_text("greetings from the file\n")
    proc = pablo(workspace, server)
    out, _ = proc.communicate(timeout=60)
    assert proc.returncode == 0, out
    assert "read_file" in out and "greetings from the file" in out and "done" in out
    transcript = next((workspace / ".pablo" / "sessions").glob("r_*.jsonl")).read_text(
        encoding="utf-8"
    )
    assert '"type": "done"' in transcript and "finished" in transcript


@pytest.mark.skipif(sys.platform == "win32", reason="SIGINT delivery differs on Windows")
def test_real_ctrl_c_while_waiting_for_the_model(server: int, workspace: Path) -> None:
    (workspace / "hello.txt").write_text("x\n")
    Model.hang = True
    proc = pablo(workspace, server)
    assert Model.got_request.wait(timeout=30), "the program never contacted the model"
    proc.send_signal(signal.SIGINT)
    out, _ = proc.communicate(timeout=20)
    assert proc.returncode == 130, out
    assert "Cancelled" in out and "Traceback" not in out
