from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

from pablo.platform.encoding import (
    atomic_write_bytes,
    decode_output,
    encode_text,
    read_text_file,
)
from pablo.platform.procs import run_argv
from pablo.platform.shells import default_shell, describe_environment
from pablo.safety.env import build_child_env

PY = sys.executable


def test_decode_output_strips_ansi_and_bad_bytes() -> None:
    assert decode_output(b"\x1b[31mred\x1b[0m \xff\r\nok") == "red \ufffd\nok"


def test_utf8_bom_and_crlf_round_trip(tmp_path: Path) -> None:
    raw = b"\xef\xbb\xbfh\xc3\xa9llo\r\nworld\r\n"
    path = tmp_path / "f.txt"
    path.write_bytes(raw)
    tf = read_text_file(path)
    assert tf.text == "héllo\nworld\n"
    assert tf.newline == "\r\n" and tf.bom
    assert encode_text(tf.text, tf.newline, tf.bom) == raw


def test_binary_file_rejected(tmp_path: Path) -> None:
    path = tmp_path / "b.bin"
    path.write_bytes(b"abc\x00def")
    with pytest.raises(ValueError):
        read_text_file(path)


def test_atomic_write_leaves_no_temp_files(tmp_path: Path) -> None:
    path = tmp_path / "a.txt"
    atomic_write_bytes(path, b"one")
    atomic_write_bytes(path, b"two")
    assert path.read_bytes() == b"two"
    assert [p.name for p in tmp_path.iterdir()] == ["a.txt"]


def test_run_argv_captures_output(tmp_path: Path) -> None:
    res = run_argv([PY, "-c", "print('héllo')"], cwd=tmp_path, env=build_child_env(), timeout=20)
    assert res.exit_code == 0 and not res.timed_out
    assert "héllo" in res.stdout.decode("utf-8")


def test_stdin_is_closed(tmp_path: Path) -> None:
    res = run_argv(
        [PY, "-c", "import sys; print(repr(sys.stdin.read()))"],
        cwd=tmp_path,
        env=build_child_env(),
        timeout=20,
    )
    assert res.stdout.decode().strip() == "''"


def test_timeout_kills_process(tmp_path: Path) -> None:
    start = time.monotonic()
    res = run_argv(
        [PY, "-c", "import time; time.sleep(60)"], cwd=tmp_path, env=build_child_env(), timeout=1
    )
    assert res.timed_out and res.exit_code is None
    assert time.monotonic() - start < 15


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        state = Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()[0]
        return state != "Z"
    except OSError:
        return True


@pytest.mark.skipif(sys.platform == "win32", reason="pid probe is POSIX-only")
def test_timeout_kills_whole_process_tree(tmp_path: Path) -> None:
    code = (
        "import subprocess, sys, time;"
        "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']);"
        "print(c.pid, flush=True); time.sleep(60)"
    )
    res = run_argv([PY, "-c", code], cwd=tmp_path, env=build_child_env(), timeout=2)
    assert res.timed_out
    child = int(res.stdout.decode().split()[0])
    for _ in range(100):  # up to 10 s: a busy CI machine can be slow to clear a killed process
        if not _alive(child):
            break
        time.sleep(0.1)
    assert not _alive(child)


def test_child_env_has_no_secrets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secretsecretsecretsecret")
    monkeypatch.setenv("MY_PASSWORD", "hunter2")
    env = build_child_env()
    assert "ANTHROPIC_API_KEY" not in env and "MY_PASSWORD" not in env
    assert env["PYTHONUTF8"] == "1"
    res = run_argv(
        [PY, "-c", "import os; print(os.environ.get('ANTHROPIC_API_KEY'))"],
        cwd=tmp_path,
        env=env,
        timeout=20,
    )
    assert res.stdout.decode().strip() == "None"


def test_default_shell_and_description(tmp_path: Path) -> None:
    shell = default_shell()
    assert shell.argv("echo hi")[-1].endswith("echo hi")  # PowerShell adds a UTF-8 prelude
    assert shell.name in describe_environment(tmp_path)


def test_powershell_runs_a_quoted_program_and_keeps_its_exit_code() -> None:
    from pablo.platform.shells import ShellSpec

    ps = ShellSpec("powershell", ("pwsh", "-Command"), "PRELUDE; ")
    quoted = ps.argv('"C:\\Py\\python.exe" -c "exit(3)"')[-1]
    assert quoted.startswith('PRELUDE; & "C:\\Py\\python.exe" -c "exit(3)";')
    assert "exit $LASTEXITCODE" in quoted
    assert ps.argv("Get-ChildItem")[-1] == "PRELUDE; Get-ChildItem"  # plain commands unchanged
    sh = ShellSpec("bash", ("bash", "-c"))
    assert sh.argv('"python3" -c "exit(3)"')[-1] == '"python3" -c "exit(3)"'


def test_a_quoted_program_runs_through_the_real_shell(tmp_path: Path) -> None:
    """On every platform (PowerShell on Windows): a quoted interpreter path runs, and its own
    exit code comes back."""
    import asyncio

    from pablo.runtime.verify import command_check
    from pablo.tools.base import ToolContext

    ctx = ToolContext.create(tmp_path)
    outcome = asyncio.run(command_check(f'"{PY}" -c "import sys; sys.exit(3)"', ctx)())
    assert outcome.exit_code == 3 and not outcome.ok


def test_only_a_real_console_is_a_legacy_windows_console() -> None:
    import io

    from pablo.ui.theme import PabloConsole

    piped = PabloConsole(file=io.StringIO(), legacy_windows=True)
    assert piped.legacy_windows is False  # writing to a pipe or file: no console API, no OEM page
    terminal = PabloConsole(file=io.StringIO(), legacy_windows=True, force_terminal=True)
    assert terminal.legacy_windows is True
