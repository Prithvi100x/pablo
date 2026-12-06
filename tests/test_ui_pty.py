"""A real chat session in a pseudo-terminal: animated status line, approval prompt, /last, exit.

Unit tests cannot cover what only happens on a real terminal (cursor control, readline, the
animated line). POSIX only; on Windows these are skipped and `pablo check` covers the layouts.
"""

from __future__ import annotations

import contextlib
import os
import re
import select
import signal
import sys
import time
from pathlib import Path

import pytest

pty = pytest.importorskip("pty")
pytestmark = [
    pytest.mark.skipif(os.name != "posix", reason="needs a POSIX pseudo-terminal"),
    # pytest runs other threads; the child immediately execs a fresh interpreter, so this is safe
    pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning"),
]

CHILD = r"""
import sys, time
from pathlib import Path
import pablo.cli as cli
from pablo.models.fake import FakeModelClient, tool_response

ws = Path(sys.argv[1])

def slow(resp):
    def step(messages):
        time.sleep(0.6)  # long enough for the animated line to draw frames
        return resp
    return step

script = [
    slow(tool_response("read_file", {"path": "a.txt"}, "1")),
    slow(tool_response("edit_file", {"path": "a.txt", "old": "one", "new": "two"}, "2")),
    slow(tool_response("finish", {"summary": "changed one to two"}, "3")),
]
cli.make_client = lambda p: FakeModelClient(list(script), p)
sys.argv = ["pablo", "chat", "-m", "m", "--workspace", str(ws)]
cli.entry()
"""
ESC = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


class Session:
    def __init__(self, workspace: Path, extra_env: dict[str, str]) -> None:
        self.out = ""
        self.pid, self.fd = pty.fork()
        if self.pid == 0:  # child
            os.environ.update(
                TERM="xterm-256color", COLUMNS="80", LINES="40", PABLO_NO_HISTORY="1", **extra_env
            )
            os.environ.pop("NO_COLOR", None)
            os.execv(sys.executable, [sys.executable, "-c", CHILD, str(workspace)])

    def pump(self, timeout: float = 0.2) -> bool:
        ready, _, _ = select.select([self.fd], [], [], timeout)
        if ready:
            try:
                data = os.read(self.fd, 65536)
            except OSError:
                return False
            if not data:
                return False
            self.out += data.decode("utf8", "replace")
        return True

    def expect(self, pattern: str, timeout: float = 25.0) -> None:
        end = time.time() + timeout
        while time.time() < end:
            if re.search(pattern, self.out):
                return
            if not self.pump():
                break
        raise AssertionError(
            f"never saw {pattern!r}; last output: {ESC.sub('', self.out)[-400:]!r}"
        )

    def send(self, text: str) -> None:
        time.sleep(0.15)  # let the prompt finish drawing before typing
        os.write(self.fd, text.encode())

    def finish(self) -> None:
        for _ in range(40):
            if not self.pump(0.2):
                break
        with contextlib.suppress(ProcessLookupError):
            os.kill(self.pid, signal.SIGKILL)  # no-op if it already exited
        with contextlib.suppress(ChildProcessError):
            os.waitpid(self.pid, 0)


def run_session(workspace: Path, extra_env: dict[str, str], first_line: str) -> str:
    (workspace / "a.txt").write_text("one\n")
    s = Session(workspace, extra_env)
    try:
        s.expect("pablo> ")
        s.send(first_line)
        s.expect("Commands:")
        s.expect("pablo> ")
        s.send("fix a.txt please\n")
        s.expect(r"Allow\?")
        s.send("y\n")
        s.expect("done")
        s.expect("pablo> ")
        s.send("/last\n")
        s.expect("pablo> ")
        s.send("/exit\n")
    finally:
        s.finish()
    return s.out


def check_session_output(out: str) -> None:
    text = ESC.sub("", out)
    assert "Traceback" not in text
    assert "██╗" in text  # the banner, because this is a real terminal
    assert "approval needed" in text and "MEDIUM" in text and "-one" in text and "+two" in text
    assert "changed one to two" in text and "/undo restores the files" in text
    assert "Edited a.txt" in text  # what /last printed
    assert len(re.findall("[⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏]", out)) >= 5  # the animated line really drew
    hide, show = out.count("\x1b[?25l"), out.count("\x1b[?25h")
    assert hide >= 1 and show >= hide  # the cursor is hidden only while animating, and restored
    assert out.rfind("\x1b[?25h") > out.rfind("\x1b[?25l")
    assert "CPR" not in out


def test_chat_in_a_real_terminal_with_simple_input(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    readline = pytest.importorskip("readline")
    gnu = "libedit" not in (readline.__doc__ or "")
    first = "/he\t\n" if gnu else "/help\n"  # Tab completion is only asserted for GNU readline
    out = run_session(ws, {"PABLO_SIMPLE_INPUT": "1"}, first)
    check_session_output(out)


def test_chat_in_a_real_terminal_with_prompt_toolkit(tmp_path: Path) -> None:
    pytest.importorskip("prompt_toolkit")
    ws = tmp_path / "ws"
    ws.mkdir()
    out = run_session(ws, {}, "/help\n")
    check_session_output(out)
    assert not re.search(
        r"(?:\r?\n){4,}", ESC.sub("", out)
    )  # no screenfuls of reserved blank space
