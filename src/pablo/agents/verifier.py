"""Verifier: decides whether a subtask is really done by running its check command."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from pablo.agents.worker import WorkerResult
from pablo.memory.ledger import LedgerTask
from pablo.platform.encoding import decode_output
from pablo.platform.procs import run_argv_async
from pablo.safety.redact import redact
from pablo.tools.base import ToolContext

TAIL_CHARS = 1500
# True: run it. False: refused. None: nobody can be asked, and the person's own overall check
# will decide at the end, so the subtask is accepted without proof (and labelled so).
CheckApprover = Callable[[str, bool], Awaitable[bool | None]]


@dataclass
class Verdict:
    passed: bool
    verified: bool  # True only when a command actually confirmed it
    command: str | None
    exit_code: int | None
    output_tail: str
    reason: str


async def run_check(
    cmd: str, expect_exit: int, ctx: ToolContext, timeout: int = 180
) -> tuple[bool, int | None, str]:
    result = await run_argv_async(
        ctx.shell.argv(cmd), cwd=ctx.workspace, env=ctx.env, timeout=timeout
    )
    text = redact(decode_output(result.stdout) + decode_output(result.stderr))
    if result.timed_out:
        return False, None, text[-TAIL_CHARS:] + f"\n[check timed out after {timeout}s]"
    return result.exit_code == expect_exit, result.exit_code, text[-TAIL_CHARS:]


async def verify(
    task: LedgerTask, worker: WorkerResult, ctx: ToolContext, approve: CheckApprover | None = None
) -> Verdict:
    contract = task.contract
    cmd = contract["cmd"] if contract else None
    if worker.status != "finished":
        return Verdict(
            False,
            False,
            cmd,
            None,
            "",
            f"the worker did not finish ({worker.status}): {worker.summary}",
        )
    if not contract:
        return Verdict(
            True, False, None, None, "", "no check command; accepted on the worker's word"
        )
    trusted = bool(contract.get("trusted"))
    answer = await approve(contract["cmd"], trusted) if approve is not None else True
    if answer is None:
        return Verdict(
            True,
            False,
            cmd,
            None,
            "",
            "check skipped (nobody to approve it); the overall --check decides",
        )
    if not answer:
        return Verdict(
            False,
            False,
            cmd,
            None,
            "",
            "the check command was not approved, so nothing was verified",
        )
    passed, code, tail = await run_check(contract["cmd"], int(contract.get("expect_exit", 0)), ctx)
    reason = "check passed" if passed else f"check failed (exit {code}): {contract['cmd']}"
    return Verdict(passed, passed, cmd, code, tail, reason)
