"""End to end: the real `pablo` program as a subprocess, a local OpenAI-style model server over
HTTP, and a stand-in `claude` CLI. Two subtasks run in parallel; on each, Pablo's loop and
Claude Code work at the same time in separate sandboxes; each subtask is solved by a different
harness, and the overall check passes only because both results were combined."""

from __future__ import annotations

import http.server
import json
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="fake claude uses a shebang")


class Model(http.server.BaseHTTPRequestHandler):
    """Plans two subtasks; as a worker it solves 'a.txt' and stalls on 'b.txt'."""

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        system = body["messages"][0]["content"]
        if "SUBTASK:" not in system:
            plan = {
                "tasks": [
                    {"id": "t1", "title": "create a.txt containing A", "depends_on": []},
                    {"id": "t2", "title": "create b.txt containing B", "depends_on": []},
                ]
            }
            self._send({"content": json.dumps(plan)}, "stop")
            return
        title = system.split("SUBTASK:", 1)[1].splitlines()[0]
        n = sum(m["role"] == "tool" for m in body["messages"])
        if "a.txt" in title and n == 0:
            call = {"name": "write_file", "arguments": '{"path": "a.txt", "content": "A\\n"}'}
        elif "a.txt" in title:
            call = {"name": "finish", "arguments": '{"summary": "wrote a.txt"}'}
        else:  # the small local model cannot do this one: it only looks around
            call = {"name": "list_dir", "arguments": '{"path": "."}'}
        self._send({"tool_calls": [{"index": 0, "id": f"c{n}", "function": call}]}, "tool_calls")

    def _send(self, delta: dict[str, object], reason: str) -> None:
        chunk = {"choices": [{"delta": delta, "finish_reason": reason}]}
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())

    def do_GET(self) -> None:
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"data": [{"id": "scripted-1b"}]}).encode())

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def server() -> Iterator[int]:
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Model)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.server_port
    httpd.shutdown()


def claude_stub(folder: Path) -> Path:
    """Solves only the b.txt subtask; on anything else it fails like a broken CLI."""
    script = folder / "claude"
    script.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "prompt = sys.argv[sys.argv.index('-p') + 1]\n"
        "subtask = prompt.split('SUBTASK:', 1)[1].splitlines()[0]\n"
        "if 'b.txt' not in subtask:\n"
        "    print('rate limited'); sys.exit(1)\n"
        "open('b.txt', 'w').write('B\\n')\n"
        "print(json.dumps({'type': 'result', 'subtype': 'success', 'is_error': False,\n"
        "    'num_turns': 2, 'result': 'created b.txt', 'usage': {'input_tokens': 9,\n"
        "    'output_tokens': 3}}))\n"
    )
    script.chmod(0o755)
    return script


def test_two_harnesses_and_parallel_subtasks_end_to_end(
    server: int, workspace: Path, tmp_path: Path
) -> None:
    env = {"PATH": "/usr/bin:/bin", "PABLO_CLAUDE_BIN": str(claude_stub(tmp_path))}
    proc = subprocess.run(
        [
            sys.executable, "-m", "pablo", "--plain", "run", "create a.txt and b.txt",
            "--model", "scripted-1b", "--endpoint", f"http://127.0.0.1:{server}/v1",
            "--workspace", str(workspace), "--non-interactive", "--no-snapshots",
            "--team", "--parallel", "2", "--engine", "pablo+claude", "--mode", "auto-edit",
            "--max-steps", "4", "--check", "test -f a.txt && test -f b.txt",
        ],
        capture_output=True, text=True, timeout=120, env=env,
    )  # fmt: skip
    out = " ".join(proc.stdout.split())
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (workspace / "a.txt").read_text() == "A\n"  # solved by Pablo's loop
    assert (workspace / "b.txt").read_text() == "B\n"  # solved by Claude Code
    assert "up to 2 at once" in out and "pablo + claude on each" in out
    assert out.count("kept") == 2  # one result kept per subtask
    assert "t1 pablo: + passed" in out and "t1 claude: x error, did not pass" in out
    assert "t2 pablo: x stuck, did not pass" in out and "t2 claude: + passed" in out
    assert "t1 attempt 1: + passed" in out and "t2 attempt 1: + passed" in out
    assert "changed a.txt, b.txt" in out or "changed b.txt, a.txt" in out
    assert "overall check `test -f a.txt && test -f b.txt` passed" in out
    log = (workspace / ".pablo" / "sessions").glob("*.jsonl")
    records = [json.loads(x) for f in log for x in f.read_text().splitlines()]
    chosen = {r["task_id"]: r["engine"] for r in records if r.get("type") == "engine_result"
              and r["chosen"]}  # fmt: skip
    assert chosen == {"t1": "pablo", "t2": "claude"}


def test_missing_claude_cli_is_a_friendly_error(workspace: Path, tmp_path: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable, "-m", "pablo", "--plain", "run", "x", "--model", "m",
            "--workspace", str(workspace), "--engine", "claude",
        ],
        capture_output=True, text=True, timeout=60,
        env={"PATH": "/usr/bin:/bin", "PABLO_CLAUDE_BIN": str(tmp_path / "nope")},
    )  # fmt: skip
    assert proc.returncode == 2
    assert "claude CLI was not found" in proc.stdout and "npm install -g" in proc.stdout
