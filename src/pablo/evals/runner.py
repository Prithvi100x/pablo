"""Run eval tasks several times each, grade the outcome, and collect the numbers."""

from __future__ import annotations

import asyncio
import json
import re
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pablo.agents.claude_code import ClaudeSettings
from pablo.agents.orchestrator import Orchestrator, parse_engines
from pablo.evals.tasks import EvalTask, materialize, run_checks
from pablo.harness import HarnessOptions, make_loop
from pablo.models.base import Message, ModelClient, ModelProfile
from pablo.runtime.loop import ApprovalRequest, Event
from pablo.safety.permissions import Mode, PermissionEngine
from pablo.tools.base import ToolContext

MakeClient = Callable[[ModelProfile], ModelClient]


@dataclass
class RunRecord:
    task_id: str
    tier: str
    run: int
    passed: bool
    status: str  # finished | budget | stuck | error | timeout | failed (team)
    steps: int
    tokens: int
    seconds: float
    repairs: int
    summary: str
    failed_checks: list[str] = field(default_factory=list)


@dataclass
class SuiteResult:
    model: str
    config: dict[str, Any]
    records: list[RunRecord]
    started: str


async def auto_yes(request: ApprovalRequest) -> Literal["yes", "no", "always"]:
    """Evals run in a throwaway folder, so every action is approved."""
    return "yes"


SINGLE_SHOT_SYSTEM = (
    "You change files to reach a goal. You cannot run anything. Reply with ONLY a JSON object: "
    '{"files": {"<path>": "<full new content>"}, "delete": ["<path>"]}. '
    "List only files you create or change."
)
MAX_SHOT_CHARS = 12000


def single_shot_prompt(goal: str, workspace: Path) -> str:
    """The goal and every small text file of the starting folder, for a one-reply attempt."""
    parts = [f"GOAL: {goal}", "", "FILES:"]
    used = 0
    for path in sorted(p for p in workspace.rglob("*") if p.is_file()):
        rel = path.relative_to(workspace).as_posix()
        if rel.startswith(".pablo/"):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        block = f"--- {rel}\n{text}"
        if used + len(block) > MAX_SHOT_CHARS:
            parts.append(f"--- {rel} (not shown: too long)")
            continue
        parts.append(block)
        used += len(block)
    return "\n".join(parts)


def apply_single_shot(text: str, workspace: Path) -> tuple[str, str]:
    """Apply the JSON reply inside the workspace only. Returns (status, summary)."""
    match = re.search(r"\{.*\}", text, re.S)
    if match is None:
        return "error", "the reply had no JSON object"
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        return "error", f"the reply was not valid JSON ({exc.msg})"
    if not isinstance(data, dict):
        return "error", "the reply was not a JSON object"
    root = workspace.resolve()
    changed = 0
    raw_files, raw_deletes = data.get("files"), data.get("delete")
    files: dict[str, Any] = raw_files if isinstance(raw_files, dict) else {}
    deletes: list[Any] = raw_deletes if isinstance(raw_deletes, list) else []
    for rel, content in files.items():
        target = (root / str(rel)).resolve()
        if root not in target.parents or not isinstance(content, str):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8", newline="\n")
        changed += 1
    for rel in deletes:
        target = (root / str(rel)).resolve()
        if root in target.parents and target.is_file():
            target.unlink()
            changed += 1
    return "finished", f"one reply, {changed} file change(s)"


async def run_once(
    task: EvalTask,
    make_client: MakeClient,
    profile: ModelProfile,
    options: HarnessOptions,
    *,
    run_index: int = 1,
    orchestrate: bool = False,
    timeout: float = 900.0,
) -> RunRecord:
    started = time.monotonic()
    repairs = 0

    def watch(event: Event) -> None:
        nonlocal repairs
        if event.kind == "repair":
            repairs += 1

    status, summary, steps, tokens = "error", "", 0, 0
    with tempfile.TemporaryDirectory(prefix="pablo-eval-") as tmp:
        workspace = Path(tmp) / "ws"
        materialize(task, workspace)
        ctx = ToolContext.create(workspace)
        client = make_client(profile)
        opts = replace(options, mode=Mode.AUTO_EDIT, max_steps=task.max_steps)
        engines = parse_engines(opts.engines)
        try:
            if not opts.tools:  # the LLM on its own: one reply, applied as given
                reply = await asyncio.wait_for(
                    client.complete(
                        [
                            Message("system", SINGLE_SHOT_SYSTEM),
                            Message("user", single_shot_prompt(task.goal, workspace)),
                        ]
                    ),
                    timeout,
                )
                status, summary = apply_single_shot(reply.text, workspace)
                steps = 1
                tokens = reply.usage.prompt_tokens + reply.usage.completion_tokens
            elif orchestrate or engines != ("pablo",):
                perms = PermissionEngine(Mode.AUTO_EDIT, ctx.jail, ctx.shell.name)
                orch = Orchestrator(
                    client, ctx, options=opts, permissions=perms, observers=[watch],
                    approver=auto_yes, state_dir=workspace / ".pablo", task_steps=task.max_steps,
                    total_steps=task.max_steps * 3, max_attempts=2, max_replans=0,
                    parallel=opts.parallel, engines=engines, plan=orchestrate, prefer=opts.prefer,
                    claude=ClaudeSettings(
                        model=opts.claude_model,
                        endpoint=opts.claude_endpoint,
                        timeout=min(timeout, 900.0),
                    ),
                )  # fmt: skip
                team = await asyncio.wait_for(orch.run(task.goal), timeout)
                status = "finished" if team.status == "finished" else "failed"
                summary, steps = team.summary, team.steps
                tokens = team.usage.prompt_tokens + team.usage.completion_tokens
            else:
                loop = make_loop(client, ctx, options=opts, observers=[watch], approver=auto_yes)
                run = await asyncio.wait_for(loop.run(task.goal), timeout)
                status, summary, steps = run.status, run.summary, run.steps
                tokens = run.usage.prompt_tokens + run.usage.completion_tokens
        except TimeoutError:
            status, summary = "timeout", f"no answer within {timeout:.0f}s"
        except Exception as exc:  # a model or server problem is a result, not a crash
            status, summary = "error", f"{type(exc).__name__}: {exc}"[:200]
        finally:
            aclose = getattr(client, "aclose", None)
            if aclose is not None:
                await aclose()
        graded = run_checks(task, workspace)
    failed = [f"{c.label()}: {why}" for c, ok, why in graded if not ok]
    if status == "timeout":  # right files from a run that never answered still do not count
        failed.append("timeout: the run did not finish in time")
    return RunRecord(
        task.id, task.tier, run_index, not failed, status, steps, tokens,
        round(time.monotonic() - started, 2), repairs, summary[:300], failed,
    )  # fmt: skip


async def run_suite(
    tasks: list[EvalTask],
    make_client: MakeClient,
    profile: ModelProfile,
    *,
    runs: int = 3,
    options: HarnessOptions | None = None,
    orchestrate: bool = False,
    timeout: float = 900.0,
    progress: Callable[[str], None] | None = None,
) -> SuiteResult:
    opts = options or HarnessOptions()
    say = progress or (lambda _m: None)
    records: list[RunRecord] = []
    for index in range(1, runs + 1):
        for task in tasks:
            record = await run_once(
                task,
                make_client,
                profile,
                opts,
                run_index=index,
                orchestrate=orchestrate,
                timeout=timeout,
            )
            records.append(record)
            say(
                f"run {index}/{runs} {task.id}: "
                f"{'PASS' if record.passed else 'fail'} ({record.steps} steps)"
            )
    config = {**asdict(opts), "orchestrate": orchestrate, "runs": runs}
    config["mode"] = str(opts.mode)
    return SuiteResult(
        profile.name, config, records, datetime.now(UTC).isoformat(timespec="seconds")
    )


def comparison_configs(
    base: HarnessOptions, *, claude: bool, parallel: int = 3
) -> list[tuple[str, HarnessOptions, bool]]:
    """The LLM on its own, then each layer of harness added; Claude Code rows when installed."""
    configs = [
        ("LLM only (one reply, no tools)", replace(base, tools=False), False),
        (
            "bare tool loop",
            replace(base, context_builder=False, repair=False, notes=False, repo_map=False),
            False,
        ),
        ("Pablo harness", base, False),
        ("Pablo team, parallel", replace(base, parallel=parallel), True),
    ]
    if claude:
        configs += [
            ("Claude Code only", replace(base, engines="claude"), False),
            ("Pablo + Claude Code", replace(base, engines="pablo+claude"), False),
            (
                "Pablo + Claude Code team, parallel",
                replace(base, engines="pablo+claude", parallel=parallel),
                True,
            ),
        ]
    return configs


def standard_ablations(base: HarnessOptions) -> list[tuple[str, HarnessOptions, bool]]:
    """Full harness, then each major feature switched off, one at a time."""
    return [
        ("full harness", base, False),
        ("no context builder", replace(base, context_builder=False), False),
        ("no repair loop", replace(base, repair=False), False),
        ("no notes or repo map", replace(base, notes=False, repo_map=False), False),
    ]


async def run_ablation(
    tasks: list[EvalTask],
    make_client: MakeClient,
    profile: ModelProfile,
    configs: list[tuple[str, HarnessOptions, bool]],
    *,
    runs: int = 3,
    timeout: float = 900.0,
    progress: Callable[[str], None] | None = None,
) -> dict[str, SuiteResult]:
    results: dict[str, SuiteResult] = {}
    for name, options, orchestrate in configs:
        if progress:
            progress(f"== {name} ==")
        results[name] = await run_suite(
            tasks, make_client, profile, runs=runs, options=options, orchestrate=orchestrate,
            timeout=timeout, progress=progress,
        )  # fmt: skip
    return results
