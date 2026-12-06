"""Run subprocesses with hard timeouts and whole-process-tree kill."""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ProcResult:
    exit_code: int | None
    stdout: bytes
    stderr: bytes
    timed_out: bool
    duration_s: float
    cancelled: bool = False


def kill_tree(proc: subprocess.Popen[bytes]) -> None:
    """Kill the process and every child it started."""
    if sys.platform == "win32":  # WINDOWS-VERIFY
        subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
            capture_output=True,
            check=False,
        )
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()


def run_argv(
    argv: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    timeout: float,
    max_bytes: int = 2_000_000,
    cancel: threading.Event | None = None,
) -> ProcResult:
    """Run argv with stdin closed. On timeout or cancel, kill the whole tree."""
    start = time.monotonic()
    if sys.platform == "win32":  # WINDOWS-VERIFY
        proc = subprocess.Popen(
            list(argv),
            cwd=cwd,
            env=dict(env),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )
    else:
        proc = subprocess.Popen(
            list(argv),
            cwd=cwd,
            env=dict(env),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
    deadline = start + timeout
    timed_out = cancelled = False
    while True:
        remaining = deadline - time.monotonic()
        if cancel is not None and cancel.is_set():
            cancelled = True
        elif remaining <= 0:
            timed_out = True
        if cancelled or timed_out:
            kill_tree(proc)
            try:
                out, err = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                out, err = b"", b""
            break
        try:  # retrying communicate after a timeout does not lose output
            out, err = proc.communicate(timeout=min(0.2, remaining))
            break
        except subprocess.TimeoutExpired:
            continue
    return ProcResult(
        exit_code=None if (timed_out or cancelled) else proc.returncode,
        stdout=out[:max_bytes],
        stderr=err[:max_bytes],
        timed_out=timed_out,
        duration_s=time.monotonic() - start,
        cancelled=cancelled,
    )


async def run_argv_async(
    argv: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    timeout: float,
    max_bytes: int = 2_000_000,
) -> ProcResult:
    """Async wrapper. If the awaiting task is cancelled (Ctrl+C), the process tree is killed."""
    cancel = threading.Event()
    try:
        return await asyncio.to_thread(
            run_argv, argv, cwd=cwd, env=env, timeout=timeout, max_bytes=max_bytes, cancel=cancel
        )
    except asyncio.CancelledError:
        cancel.set()
        raise
