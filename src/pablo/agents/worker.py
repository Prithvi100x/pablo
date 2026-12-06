"""Worker: runs one subtask in a fresh, small context and hands back a short summary."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from pablo.context.repomap import RepoMap
from pablo.harness import HarnessOptions, make_loop
from pablo.memory.ledger import LedgerTask
from pablo.models.base import ModelClient, Usage
from pablo.runtime.budget import Budget
from pablo.runtime.loop import Approver, Event, Observer, Snapshotter
from pablo.safety.permissions import PermissionEngine
from pablo.tools.base import ToolContext

MAX_HANDOFF_CHARS = 700


@dataclass
class Handoff:
    """What one finished subtask tells the next ones. Short on purpose."""

    task_id: str
    title: str
    summary: str
    files: list[str] = field(default_factory=list)


@dataclass
class WorkerResult:
    status: str  # finished | budget | stuck | error | cancelled
    summary: str
    steps: int
    usage: Usage
    files: list[str]
    next_step: int


def format_handoffs(handoffs: list[Handoff]) -> str:
    lines = []
    for h in handoffs:
        files = f" (files: {', '.join(h.files[:6])})" if h.files else ""
        lines.append(f"- {h.task_id} {h.title}: {h.summary[:300]}{files}")
    return "\n".join(lines)[: MAX_HANDOFF_CHARS * 3]


def worker_prompt(task: LedgerTask, handoffs: list[Handoff]) -> str:
    done_when = (
        f"the command `{task.contract['cmd']}` succeeds"
        if task.contract
        else "the subtask is complete"
    )
    lines = [
        "YOUR JOB: you are a worker. Do exactly ONE subtask, then call finish(summary).",
        f"SUBTASK: {task.title}",
        f"DONE WHEN: {done_when}",
    ]
    if handoffs:
        lines += ["EARLIER SUBTASKS (already done, do not redo):", format_handoffs(handoffs)]
    return "\n".join(lines)


async def run_worker(
    client: ModelClient,
    ctx: ToolContext,
    task: LedgerTask,
    handoffs: list[Handoff],
    *,
    failure: str,
    options: HarnessOptions,
    observers: list[Observer],
    approver: Approver | None,
    snapshots: Snapshotter | None,
    permissions: PermissionEngine,
    repo: RepoMap | None,
    run_id: str,
    first_step: int,
    step_budget: int,
) -> WorkerResult:
    touched: list[str] = []

    def watch(event: Event) -> None:
        if event.kind == "step":
            for call in event.data["tool_calls"]:
                path = call["args"].get("path")
                writes = call["ok"] and call["name"] in ("write_file", "edit_file")
                if writes and path and path not in touched:
                    touched.append(path)

    # the subtask's own contract is its check; the whole project's tests are not
    options = replace(options, auto_check=False, failures_first=False, draft_first=False)
    loop = make_loop(
        client,
        ctx,
        options=options,
        observers=[*observers, watch],
        approver=approver,
        snapshots=snapshots,
        permissions=permissions,
        repo=repo,
        run_id=run_id,
        role="worker",
        task_id=task.id,
        text_reply_finishes=False,
        extra_prompt=worker_prompt(task, handoffs),
        budget=Budget(max_steps=step_budget),
        first_step=first_step,
    )
    request = f"Subtask {task.id}: {task.title}"
    if failure:
        request += f"\n\nYour previous attempt failed:\n{failure}\nTry a different approach."
    result = await loop.run(request)
    return WorkerResult(
        result.status, result.summary, result.steps, result.usage, touched, loop.next_step
    )
