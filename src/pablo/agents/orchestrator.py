"""Orchestrator: plain code (not a model) that plans, schedules workers, verifies, retries,
re-plans once, and writes proof receipts.

Scheduling: independent subtasks (no unfinished dependency) run at the same time, up to `parallel`
of them. `parallel=1` keeps the old one-after-another behaviour, which suits a laptop serving one
small model.

Engines: each attempt runs on Pablo's own loop ("pablo"), on Claude Code ("claude"), or on both at
once. With more than one engine every engine works in its own sandbox copy, each result is checked
by Pablo's verifier, and the best one (verified first, then finished) is applied to the workspace
through the normal permission check. A subtask then passes when either harness solves it.

Parallel Pablo workers (`parallel > 1`) also work in sandboxes, so that the regression guard below
covers them and a failed worker never leaves half its edits beside other workers' files. A result
whose files another subtask changed meanwhile is not applied; the subtask is redone once on the
current files without using up an attempt.

Safety net: with the person's own `--check`, the run is scored at the start and at the end. If it
ends worse (fewer passing, more broken), every file the run wrote is put back as it was at the
start. Files the run never wrote are left alone."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, Protocol

from pablo.agents.claude_code import ClaudeSettings, run_claude_worker
from pablo.agents.planner import make_plan
from pablo.agents.progress import Score, broken_python, score_output
from pablo.agents.receipts import write_receipt
from pablo.agents.sandbox import Sandbox, restore_files
from pablo.agents.verifier import CheckApprover, Verdict, run_check, verify
from pablo.agents.worker import Handoff, WorkerResult, run_worker
from pablo.context.repomap import RepoMap
from pablo.harness import HarnessOptions
from pablo.memory.ledger import Ledger, LedgerTask
from pablo.models.base import ModelClient, Usage
from pablo.runtime.loop import ApprovalRequest, Approver, Event, Observer
from pablo.safety.permissions import Mode, PermissionEngine
from pablo.tools.base import ToolContext
from pablo.tools.shell import RunCommand, RunCommandArgs


class TeamSnapshots(Protocol):
    def take(self, label: str) -> str | None: ...
    def restore(self, ref: str) -> bool: ...
    def diff_stat(self, ref: str) -> str: ...


ENGINES = ("pablo", "claude")


def default_preference(claude: ClaudeSettings) -> str:
    """Which engine wins a tie. Claude Code on Anthropic's models is the stronger agent; on a
    local model (an endpoint) both run the same small model, and Pablo's harness measured better
    with it (16/16 vs 13/16 on the built-in tasks with qwen3:4b-instruct)."""
    return "pablo" if claude.endpoint else "claude"


def parse_engines(text: str) -> tuple[str, ...]:
    """'pablo', 'claude', 'pablo+claude' (or comma separated) -> a tuple of engine names."""
    names = tuple(dict.fromkeys(x.strip().lower() for x in text.replace(",", "+").split("+")))
    names = tuple(n for n in names if n)
    bad = [n for n in names if n not in ENGINES]
    if bad or not names:
        raise ValueError(f"--engine must be pablo, claude or pablo+claude (got {text!r})")
    return names


@dataclass
class Candidate:
    engine: str
    worker: WorkerResult
    verdict: Verdict
    sandbox: Sandbox
    score: Score | None = None  # the person's --check run in this candidate's sandbox


@dataclass
class OrchestrationResult:
    status: Literal["finished", "failed", "budget"]
    summary: str
    tasks: list[LedgerTask]
    steps: int
    usage: Usage


class Orchestrator:
    def __init__(
        self,
        client: ModelClient,
        ctx: ToolContext,
        *,
        options: HarnessOptions,
        permissions: PermissionEngine,
        observers: list[Observer] | None = None,
        approver: Approver | None = None,
        snapshots: TeamSnapshots | None = None,
        repo: RepoMap | None = None,
        planner_client: ModelClient | None = None,
        state_dir: Path | None = None,
        run_id: str = "r_team",
        first_step: int = 1,
        max_attempts: int = 3,
        max_replans: int = 1,
        task_steps: int = 15,
        total_steps: int = 80,
        global_check: str | None = None,
        clean_retry: bool = False,
        vary_temperature: bool = False,
        parallel: int = 1,
        engines: Sequence[str] = ("pablo",),
        claude: ClaudeSettings | None = None,
        plan: bool = True,
        prefer: str | None = None,
    ) -> None:
        unknown = [e for e in engines if e not in ENGINES]
        if unknown or not engines:
            raise ValueError(f"unknown engines {unknown}; choose from {', '.join(ENGINES)}")
        self.client = client
        self.planner_client = planner_client or client
        self.ctx = ctx
        self.options = options
        self.permissions = permissions
        self.observers = observers or []
        self.approver = approver
        self.snapshots = snapshots
        self.repo = repo
        self.state_dir = state_dir
        self.run_id = run_id
        self.next_step = first_step
        self.max_attempts = max_attempts
        self.max_replans = max_replans
        self.task_steps = task_steps
        self.total_steps = total_steps
        self.global_check = global_check
        self.clean_retry = clean_retry
        self.vary_temperature = vary_temperature
        self.steps_used = 0
        self.usage = Usage(0, 0)
        self.first_baseline: str | None = None
        self._goal = ""
        self.parallel = max(1, parallel)
        self.engines = tuple(dict.fromkeys(engines))
        # parallel Pablo workers get sandboxes too, so the guard covers them and none can leave
        # half-done edits beside another's work. One after another stays in place.
        self.sandboxed = self.engines != ("pablo",) or (self.parallel > 1 and plan)
        self.claude = claude or ClaudeSettings()
        self.prefer = prefer or default_preference(self.claude)
        if self.prefer not in ENGINES:
            raise ValueError(f"prefer must be one of {', '.join(ENGINES)}")
        self.plan = plan
        self._cursor = first_step  # next free block of step ids for parallel workers
        self._active = 0  # subtasks running right now
        self._approve_lock = asyncio.Lock()
        self._snap_lock = asyncio.Lock()
        self._user_approver = approver
        self.approver = self._serialized_approver if approver is not None else None
        self._scores: dict[str, asyncio.Future[Score | None]] = {}  # workspace state -> score
        self._touched: set[str] = set()  # every file this run wrote to the real workspace

    # ----- helpers -----
    def _emit(self, kind: str, **data: Any) -> None:
        event = Event(kind, data)
        for observer in self.observers:
            observer(event)

    async def _serialized_approver(
        self, request: ApprovalRequest
    ) -> Literal["yes", "no", "always"]:
        """Parallel workers may ask at the same moment; the person answers one prompt at a time."""
        assert self._user_approver is not None
        async with self._approve_lock:
            return await self._user_approver(request)

    async def _snap(self, method: str, arg: str) -> Any:
        """Shadow-git calls must not overlap (one index), so they take turns."""
        assert self.snapshots is not None
        async with self._snap_lock:
            return await asyncio.to_thread(getattr(self.snapshots, method), arg)

    def _add_usage(self, usage: Usage) -> None:
        self.usage.prompt_tokens += usage.prompt_tokens
        self.usage.completion_tokens += usage.completion_tokens

    async def _approve_check(self, cmd: str, trusted: bool) -> bool | None:
        """A check command proposed by the planner gets the same scrutiny as any command."""
        if trusted:
            return True
        decision = self.permissions.check(RunCommand(), RunCommandArgs(command=cmd))
        if decision.kind == "allow":
            return True
        if decision.kind == "deny":
            return False
        if self.approver is None:
            # unattended: with the person's own --check the end is still proven; without it, fail
            return None if self.global_check else False
        choice = await self.approver(
            ApprovalRequest(
                "check command",
                f"run check: {cmd}",
                cmd,
                "the planner proposed this command to verify a subtask",
                "exec",
                decision.always_key is not None,
            )
        )
        if choice == "always" and decision.always_key:
            self.permissions.always_allow(decision.always_key)
        return choice in ("yes", "always")

    def _summary(self, ledger: Ledger) -> str:
        lines = []
        for t in ledger.tasks:
            mark = {"done": "✓", "failed": "✗"}.get(t.status, "·")
            proof = (
                " (verified)"
                if t.verified
                else " (not verified by a command)"
                if t.status == "done"
                else ""
            )
            lines.append(f"{mark} {t.id} {t.title}{proof if t.status == 'done' else ''}")
        return "\n".join(lines)

    # ----- the run -----
    async def _initial_plan(self, goal: str, repo_text: str) -> tuple[list[LedgerTask], bool]:
        if not self.plan:  # one task: the whole goal (used by evals and `--no-plan`)
            contract = (
                {"cmd": self.global_check, "expect_exit": 0, "trusted": True}
                if self.global_check
                else None
            )
            return [LedgerTask("t1", goal, contract=contract)], False
        tasks, fallback, usage = await make_plan(
            self.planner_client, goal, repo_text, global_check=self.global_check
        )
        self._add_usage(usage)
        return tasks, fallback

    async def run(self, goal: str) -> OrchestrationResult:
        start = await self._keep_start()
        try:
            result = await self._run(goal)
            if start is not None:
                result = await self._safety_net(*start, result)
        finally:
            if start is not None:
                await asyncio.to_thread(start[0].cleanup)
        self._emit("orch_done", status=result.status, summary=result.summary)
        return result

    async def _keep_start(self) -> tuple[Sandbox, Score] | None:
        """A pristine copy of the start and its score on the person's --check."""
        if not self.global_check:
            return None
        pristine = await asyncio.to_thread(Sandbox.create, self.ctx.workspace, "start")
        score = await self._state_score(pristine)
        if score is None:
            await asyncio.to_thread(pristine.cleanup)
            return None
        return pristine, score

    async def _safety_net(
        self, pristine: Sandbox, before: Score, result: OrchestrationResult
    ) -> OrchestrationResult:
        """If the run left the --check worse than it found it, put back what the run wrote."""
        end = await asyncio.to_thread(Sandbox.create, self.ctx.workspace, "end")
        try:
            after = await self._state_score(end)
        finally:
            await asyncio.to_thread(end.cleanup)
        if after is None or not after < before:
            return result
        files = await asyncio.to_thread(restore_files, pristine, self.ctx, sorted(self._touched))
        self._emit(
            "run_restored", command=self.global_check, before=before.describe(),
            after=after.describe(), files=files,
        )  # fmt: skip
        why = (
            f"the run made `{self.global_check}` worse ({before.describe()} -> "
            f"{after.describe()}), so {len(files)} file{'s' if len(files) != 1 else ''} "
            "it wrote were put back as they were at the start"
        )
        return replace(result, status="failed", summary=f"{why}\n{result.summary}")

    async def _run(self, goal: str) -> OrchestrationResult:
        self._goal = goal
        path = self.state_dir / "ledger.json" if self.state_dir else None
        ledger = Ledger(path)
        repo_text = self.repo.render(goal, 600, self.client.count_tokens) if self.repo else ""
        tasks, fallback = await self._initial_plan(goal, repo_text)
        for task in tasks:
            task.max_attempts = self.max_attempts
        ledger.tasks = tasks
        ledger.save()
        self._emit(
            "plan",
            tasks=[{"id": t.id, "title": t.title, "depends_on": t.depends_on} for t in tasks],
            fallback=fallback,
            parallel=self.parallel,
            engines=list(self.engines),
            sandboxed=self.sandboxed,
        )
        handoffs: dict[str, Handoff] = {}
        replans = 0
        running: dict[str, asyncio.Task[bool]] = {}
        try:
            while True:
                failed = await self._schedule(ledger, handoffs, running)
                if failed is None:
                    if ledger.ready() and self.steps_used >= self.total_steps:
                        return self._finish(
                            ledger, "budget", f"step limit reached ({self.total_steps})"
                        )
                    break
                if replans >= self.max_replans:
                    return self._finish(
                        ledger, "failed", f"task {failed.id} failed: {failed.failure[:300]}"
                    )
                replans += 1
                new, _, usage = await make_plan(
                    self.planner_client,
                    goal,
                    repo_text,
                    done=[t for t in ledger.tasks if t.status == "done"],
                    failure_note=f"{failed.title}: {failed.failure}",
                    global_check=self.global_check,
                    id_prefix=f"r{replans}_",
                )
                self._add_usage(usage)
                for t in new:
                    t.max_attempts = self.max_attempts
                ledger.replace_remaining(new)
                self._emit("replan", tasks=[{"id": t.id, "title": t.title} for t in new])
            if not ledger.all_done():
                return self._finish(ledger, "failed", "some tasks are blocked by earlier failures")
            if self.global_check and self.plan:
                fix = await self._final_check(ledger, handoffs)
                if fix is not None:
                    return self._finish(ledger, "failed", fix)
            return self._finish(ledger, "finished", "all tasks done")
        except asyncio.CancelledError:
            for job in running.values():
                job.cancel()
            await asyncio.gather(*running.values(), return_exceptions=True)
            for t in ledger.tasks:
                if t.status == "running":
                    t.status = "pending"
            ledger.save()
            raise
        finally:
            self.next_step = max(self.next_step, self._cursor)

    async def _schedule(
        self, ledger: Ledger, handoffs: dict[str, Handoff], running: dict[str, asyncio.Task[bool]]
    ) -> LedgerTask | None:
        """Run ready tasks, up to `parallel` at once, until none is left or one fails.

        Returns the first task that failed (after the others still running have finished), or None.
        """
        failed: LedgerTask | None = None
        try:
            while True:
                while failed is None and len(running) < self.parallel:
                    if self.steps_used >= self.total_steps:
                        break
                    ready = [t for t in ledger.ready() if t.id not in running]
                    if not ready:
                        break
                    task = ready[0]
                    task.status = "running"  # so it is not picked twice
                    running[task.id] = asyncio.create_task(self._run_task(task, ledger, handoffs))
                if not running:
                    return failed
                finished, _ = await asyncio.wait(
                    running.values(), return_when=asyncio.FIRST_COMPLETED
                )
                for task_id, job in list(running.items()):
                    if job in finished:
                        del running[task_id]
                        if not job.result() and failed is None:
                            failed = ledger.get(task_id)
        except BaseException:
            for job in running.values():
                job.cancel()
            await asyncio.gather(*running.values(), return_exceptions=True)
            running.clear()
            raise

    def _finish(
        self, ledger: Ledger, status: Literal["finished", "failed", "budget"], why: str
    ) -> OrchestrationResult:
        ledger.save()
        summary = f"{why}\n{self._summary(ledger)}"
        return OrchestrationResult(status, summary, ledger.tasks, self.steps_used, self.usage)

    async def _final_check(self, ledger: Ledger, handoffs: dict[str, Handoff]) -> str | None:
        """Run the user's overall check; if it fails, give one fix task a go. None means OK."""
        assert self.global_check is not None
        ok, code, tail = await run_check(self.global_check, 0, self.ctx)
        self._emit("final_check", ok=ok, command=self.global_check, exit_code=code)
        if ok:
            return None
        fix = LedgerTask(
            "fix1",
            f"The overall check `{self.global_check}` fails. Fix it.\n{tail[-700:]}",
            depends_on=[t.id for t in ledger.tasks],
            max_attempts=self.max_attempts,
            contract={"cmd": self.global_check, "expect_exit": 0, "trusted": True},
        )
        ledger.tasks.append(fix)
        if await self._run_task(fix, ledger, handoffs):
            return None
        return f"the overall check still fails: {self.global_check}"

    async def _run_task(
        self, task: LedgerTask, ledger: Ledger, handoffs: dict[str, Handoff]
    ) -> bool:
        self._active += 1
        try:
            return await self._run_task_inner(task, ledger, handoffs)
        finally:
            self._active -= 1

    async def _run_task_inner(
        self, task: LedgerTask, ledger: Ledger, handoffs: dict[str, Handoff]
    ) -> bool:
        task.status = "running"
        ledger.save()
        self._emit("task_start", task_id=task.id, title=task.title)
        baseline = None
        if self.snapshots is not None:
            baseline = await self._snap("take", f"before task {task.id}")
            self._emit(
                "snapshot", label=f"before task {task.id}", hash=baseline, step=self.next_step
            )
            if self.first_baseline is None:
                self.first_baseline = baseline
        failure = ""
        attempt = 0
        redone = False
        while attempt < task.max_attempts:
            attempt += 1
            task.attempts = attempt
            conflicts: list[str] = []
            # a clean restore would wipe the work of tasks running beside this one
            alone = self._active == 1
            if attempt > 1 and self.clean_retry and baseline and alone and not self.sandboxed:
                await self._snap("restore", baseline)
            if self.sandboxed:
                worker, verdict, conflicts = await self._attempt_sandboxed(
                    task, handoffs, failure, attempt
                )
            else:
                worker = await self._attempt_in_place(task, handoffs, failure, attempt)
                verdict = await verify(task, worker, self.ctx, self._approve_check)
            diff_stat = ""
            if self.snapshots is not None and baseline:
                diff_stat = await self._snap("diff_stat", baseline)
            if self.state_dir is not None:
                write_receipt(
                    self.state_dir,
                    run_id=self.run_id,
                    goal=self._goal,
                    task=task,
                    attempt=attempt,
                    verdict=verdict,
                    worker=worker,
                    model=self.client.profile.name,
                    diff_stat=diff_stat,
                )
            self._emit(
                "verdict", task_id=task.id, attempt=attempt, passed=verdict.passed,
                verified=verdict.verified, reason=verdict.reason,
            )  # fmt: skip
            if verdict.passed:
                task.status = "done"
                task.result_summary = worker.summary
                task.files_touched = worker.files
                task.verified = verdict.verified
                handoffs[task.id] = Handoff(task.id, task.title, worker.summary, worker.files)
                ledger.save()
                return True
            failure = f"{verdict.reason}\n{verdict.output_tail}"[:1500]
            if conflicts and not redone and not verdict.passed:
                # not the worker's fault: another subtask got there first. Redo it once on the
                # current files, without using up an attempt.
                redone = True
                attempt -= 1
                failure = (
                    f"While you worked, another subtask changed {', '.join(conflicts[:6])}. "
                    "Nothing of your result was applied. Do this subtask again on the current "
                    "files, keeping the other subtask's changes."
                )
            if self.steps_used >= self.total_steps:
                break
        task.status = "failed"
        task.failure = failure
        ledger.save()
        return False

    def _first_step(self) -> int:
        """Step ids for a worker. In parallel each worker gets its own block, so ids never clash."""
        if self.parallel == 1:
            return self.next_step
        start = max(self._cursor, self.next_step)
        self._cursor = start + self.task_steps
        return start

    def _attempt_client(self, attempt: int) -> tuple[ModelClient, bool]:
        """The client for one attempt, warmer on retries. Returns (client, mutated_shared)."""
        if not (self.vary_temperature and attempt > 1):
            return self.client, False
        base = self.client.profile
        temp = min(1.0, base.temperature + 0.2 * (attempt - 1))
        if self.parallel == 1:  # nobody else is using the client: change it and put it back
            self.client.profile = replace(base, temperature=temp)
            return self.client, True
        clone = copy.copy(self.client)  # parallel: never change a client another worker uses
        clone.profile = replace(base, temperature=temp)
        return clone, False

    async def _attempt_in_place(
        self, task: LedgerTask, handoffs: dict[str, Handoff], failure: str, attempt: int
    ) -> WorkerResult:
        base_profile = self.client.profile
        client, mutated = self._attempt_client(attempt)
        # parallel workers each track their own reads, so one cannot edit what only another read
        ctx = self.ctx if self.parallel == 1 else replace(self.ctx, read_hashes={})
        try:
            worker = await self._worker(task, handoffs, failure, client=client, ctx=ctx)
        finally:
            if mutated:
                self.client.profile = base_profile
        self.steps_used += worker.steps
        self._add_usage(worker.usage)
        self.next_step = max(self.next_step, worker.next_step)
        self._touched.update(worker.files)
        return worker

    async def _attempt_sandboxed(
        self, task: LedgerTask, handoffs: dict[str, Handoff], failure: str, attempt: int
    ) -> tuple[WorkerResult, Verdict, list[str]]:
        """Every engine works on its own copy at the same time; the best result is applied.

        Returns the worker, the verdict, and the files another subtask changed meanwhile (then
        nothing was applied)."""
        # one copy of the workspace; the others are copies of it, so all start identical even
        # if another subtask applies its result while they are being made
        first = await asyncio.to_thread(
            Sandbox.create, self.ctx.workspace, f"{task.id}-{self.engines[0]}"
        )
        boxes = [first]
        for e in self.engines[1:]:
            box = await asyncio.to_thread(Sandbox.create, first.root, f"{task.id}-{e}")
            box.baseline = dict(first.baseline)  # conflicts are judged against the real files
            boxes.append(box)
        answers: dict[str, asyncio.Future[bool | None]] = {}

        async def approve_once(cmd: str, trusted: bool) -> bool | None:
            """Both engines verify with the same command: ask the person once per attempt."""
            if cmd not in answers:
                answers[cmd] = asyncio.ensure_future(self._approve_check(cmd, trusted))
            return await answers[cmd]

        try:
            baseline = await self._state_score(first)
            results = await asyncio.gather(
                *(
                    self._run_engine(
                        engine, box, task, handoffs, failure, attempt, approve_once, baseline
                    )
                    for engine, box in zip(self.engines, boxes, strict=True)
                )
            )
            candidates = list(results)
            ranked = sorted(candidates, key=self._rank)
            best = ranked[0]
            applied = None
            if best.verdict.passed:
                applied = await best.sandbox.apply_to(
                    self.ctx, self.permissions, self.approver,
                    why=f"{best.engine} solved subtask {task.id} in a sandbox",
                )  # fmt: skip
                self._touched.update(applied.applied)
            for cand in candidates:  # what each harness achieved, for the screen and the log
                self._emit(
                    "engine_result", task_id=task.id, attempt=attempt, engine=cand.engine,
                    status=cand.worker.status, passed=cand.verdict.passed,
                    verified=cand.verdict.verified, files=cand.worker.files,
                    chosen=cand is best and applied is not None and applied.ok,
                    check=cand.score.describe() if cand.score else None,
                    reason=cand.verdict.reason,
                )  # fmt: skip
            if applied is None:
                reasons = "; ".join(f"{c.engine}: {c.verdict.reason}" for c in candidates)
                tail = best.verdict.output_tail
                failed = Verdict(False, False, best.verdict.command, None, tail, reasons)
                return best.worker, failed, []
            if not applied.ok:
                parts = []
                if applied.conflicts:
                    parts.append(
                        "changed meanwhile by another task: " + ", ".join(applied.conflicts)
                    )
                if applied.refused:
                    parts.append("not approved: " + ", ".join(applied.refused))
                reason = f"{best.engine}'s changes were not applied ({'; '.join(parts)})"
                refused = Verdict(False, False, best.verdict.command, None, "", reason)
                return best.worker, refused, applied.conflicts
            worker = replace(best.worker, summary=f"[{best.engine}] {best.worker.summary}")
            if task.contract:  # the proof must hold in the real workspace, not only in the copy
                final = await verify(task, worker, self.ctx, approve_once)
                return worker, final, []
            return worker, best.verdict, []
        finally:
            for box in boxes:
                await asyncio.to_thread(box.cleanup)

    def _rank(self, c: Candidate) -> tuple[int, ...]:
        changed = 0 if c.worker.files else 1
        s = c.score or Score(0, 0, 0, 0)
        return (
            0 if c.verdict.verified else 1,
            0 if c.verdict.passed else 1,
            -s.ok, -s.neg_errors, -s.neg_failed, -s.passed,  # more of the overall check passes
            changed,
            0 if c.engine == self.prefer else 1,
        )  # fmt: skip

    async def _state_score(self, like: Sandbox) -> Score | None:
        """The --check on the files `like` started from, run in a copy of its own so nothing it
        leaves behind (a bytecode cache, a test database) leaks anywhere. Computed once per
        workspace state: parallel workers and attempts on unchanged files share one result."""
        if not self.global_check:
            return None
        key = _state_key(like.baseline)
        if key not in self._scores:
            self._scores[key] = asyncio.ensure_future(self._score_copy(like))
        return await asyncio.shield(self._scores[key])

    async def _score_copy(self, like: Sandbox) -> Score | None:
        box = await asyncio.to_thread(Sandbox.create, like.root, "baseline")
        try:
            return await self._score(box)
        finally:
            await asyncio.to_thread(box.cleanup)

    async def _score(self, box: Sandbox) -> Score | None:
        """The person's own --check (trusted) in a sandbox, as a comparable score."""
        if not self.global_check:
            return None
        _, code, tail = await run_check(self.global_check, 0, box.ctx)
        return score_output(code, tail)

    async def _run_engine(
        self,
        engine: str,
        box: Sandbox,
        task: LedgerTask,
        handoffs: dict[str, Handoff],
        failure: str,
        attempt: int,
        approve: CheckApprover,
        baseline: Score | None = None,
    ) -> Candidate:
        deps = [handoffs[d] for d in task.depends_on if d in handoffs]
        started = time.monotonic()
        if engine == "claude":
            worker = await run_claude_worker(self.claude, box.root, task, deps, failure=failure)
        else:
            base_profile = self.client.profile
            client, mutated = self._attempt_client(attempt)
            # writes stay inside the copy, so they need no prompt there; they are approved when
            # applied. Commands still follow the person's mode (they can reach outside the copy).
            mode = Mode.PLAN if self.permissions.mode == Mode.PLAN else Mode.AUTO_EDIT
            perms = self.permissions.derive(mode, box.ctx.jail)
            try:
                worker = await self._worker(
                    task, handoffs, failure, client=client, ctx=box.ctx, permissions=perms,
                    snapshots=False, emit_done=False, repo=None,
                )  # fmt: skip
            finally:
                if mutated:
                    self.client.profile = base_profile
            self.steps_used += worker.steps
            self.next_step = max(self.next_step, worker.next_step)
        self._add_usage(worker.usage)
        changes = await asyncio.to_thread(box.changes)
        worker = replace(worker, files=[c.path for c in changes])
        verdict = await verify(task, worker, box.ctx, approve)
        score = await self._score(box) if changes else baseline
        broken = broken_python(changes)
        if broken:  # never apply code that does not even compile
            why = f"changed Python that does not compile: {', '.join(broken[:4])}"
            verdict = Verdict(False, False, verdict.command, None, "", why)
        elif baseline is not None and score is not None and score < baseline:
            why = f"made `{self.global_check}` worse ({baseline.describe()} -> {score.describe()})"
            verdict = Verdict(False, False, verdict.command, None, "", why)
        self._emit(
            "worker_done", task_id=task.id, status=worker.status, engine=engine,
            seconds=round(time.monotonic() - started, 1),
        )  # fmt: skip
        return Candidate(engine, worker, verdict, box, score)

    async def _worker(
        self,
        task: LedgerTask,
        handoffs: dict[str, Handoff],
        failure: str,
        *,
        client: ModelClient | None = None,
        ctx: ToolContext | None = None,
        permissions: PermissionEngine | None = None,
        snapshots: bool = True,
        emit_done: bool = True,
        repo: RepoMap | None | Literal["default"] = "default",
    ) -> WorkerResult:
        started = time.monotonic()
        deps = [handoffs[d] for d in task.depends_on if d in handoffs]
        result = await run_worker(
            client or self.client, ctx or self.ctx, task, deps, failure=failure,
            options=self.options, observers=self.observers, approver=self.approver,
            snapshots=self.snapshots if snapshots else None,
            permissions=permissions or self.permissions,
            repo=self.repo if repo == "default" else repo,
            run_id=self.run_id, first_step=self._first_step(), step_budget=self.task_steps,
        )  # fmt: skip
        if emit_done:
            self._emit(
                "worker_done",
                task_id=task.id,
                status=result.status,
                seconds=round(time.monotonic() - started, 1),
            )
        return result


def _state_key(hashes: dict[str, str]) -> str:
    """One string for a whole set of file contents."""
    digest = hashlib.sha256()
    for rel in sorted(hashes):
        digest.update(f"{rel}\0{hashes[rel]}\n".encode())
    return digest.hexdigest()
