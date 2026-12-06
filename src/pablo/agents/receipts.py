"""Proof receipts: saved evidence for every verified (or failed) subtask, and an audit that
re-runs the checks later to see whether the proof still holds."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pablo.agents.verifier import Verdict, run_check
from pablo.agents.worker import WorkerResult
from pablo.memory.ledger import LedgerTask
from pablo.memory.state import ensure_state_dir
from pablo.safety.redact import redact
from pablo.tools.base import ToolContext


def receipts_dir(state_dir: Path) -> Path:
    return state_dir / "receipts"


def write_receipt(
    state_dir: Path,
    *,
    run_id: str,
    goal: str,
    task: LedgerTask,
    attempt: int,
    verdict: Verdict,
    worker: WorkerResult,
    model: str,
    diff_stat: str = "",
) -> Path:
    folder = receipts_dir(state_dir)
    ensure_state_dir(state_dir)
    folder.mkdir(exist_ok=True)
    record: dict[str, Any] = {
        "run_id": run_id,
        "task_id": task.id,
        "title": task.title,
        "goal": goal,
        "attempt": attempt,
        "contract": {k: task.contract[k] for k in ("cmd", "expect_exit")}
        if task.contract
        else None,
        "verdict": {
            "passed": verdict.passed,
            "verified": verdict.verified,
            "exit_code": verdict.exit_code,
            "output_tail": verdict.output_tail,
            "reason": verdict.reason,
        },
        "files_touched": worker.files,
        "diff_stat": diff_stat,
        "model": model,
        "steps": worker.steps,
        "tokens": worker.usage.prompt_tokens + worker.usage.completion_tokens,
        "worker_summary": worker.summary,
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    record = json.loads(redact(json.dumps(record)))
    stem = f"{run_id}-{task.id}-a{attempt}"
    path = folder / f"{stem}.json"
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    state = "PASSED" if verdict.passed else "FAILED"
    proof = "verified by a command" if verdict.verified else "NOT verified by a command"
    check = f"`{task.contract['cmd']}`" if task.contract else "none"
    (folder / f"{stem}.md").write_text(
        f"# Receipt: {task.title}\n\n"
        f"- Result: **{state}** ({proof})\n- Task: {task.id} (attempt {attempt}), run {run_id}\n"
        f"- Goal: {goal}\n- Check command: {check}\n- Exit code: {verdict.exit_code}\n"
        f"- Files touched: {', '.join(worker.files) or 'none'}\n- Model: {model}; "
        f"{worker.steps} steps, {record['tokens']} tokens\n- Time: {record['timestamp']}\n\n"
        f"## Worker summary\n{worker.summary}\n\n## Check output (tail)\n```\n"
        f"{verdict.output_tail}\n```\n\n## Changes\n```\n{diff_stat}\n```\n",
        encoding="utf-8",
    )
    return path


def load_receipts(state_dir: Path) -> list[dict[str, Any]]:
    folder = receipts_dir(state_dir)
    if not folder.is_dir():
        return []
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))]


@dataclass
class AuditRow:
    receipt: str
    status: str  # ok | regressed | unverified | failed-earlier | files-missing
    detail: str


async def audit(state_dir: Path, ctx: ToolContext) -> list[AuditRow]:
    """Re-run every passed receipt's check and confirm the touched files still exist."""
    rows: list[AuditRow] = []
    for receipt in load_receipts(state_dir):
        name = f"{receipt['run_id']}/{receipt['task_id']}#{receipt['attempt']}"
        verdict = receipt["verdict"]
        if not verdict["passed"]:
            rows.append(AuditRow(name, "failed-earlier", verdict["reason"]))
            continue
        contract = receipt.get("contract")
        if not contract or not verdict["verified"]:
            rows.append(AuditRow(name, "unverified", "no command ever confirmed this task"))
            continue
        ok, code, _ = await run_check(contract["cmd"], int(contract["expect_exit"]), ctx)
        if not ok:
            rows.append(AuditRow(name, "regressed", f"`{contract['cmd']}` now exits {code}"))
            continue
        missing = [f for f in receipt.get("files_touched", []) if not (ctx.workspace / f).exists()]
        if missing:
            rows.append(AuditRow(name, "files-missing", ", ".join(missing)))
        else:
            rows.append(AuditRow(name, "ok", f"`{contract['cmd']}` still passes"))
    return rows
