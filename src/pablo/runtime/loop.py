"""The single-agent loop: ask the model, parse, check permissions, run tools, repeat.

Design rules (see AGENTS.md): tools never raise into the loop; a tool call is always stored
together with its result; a reply that cannot be parsed gets up to two repair attempts; the run
stops on budget, on being stuck, or when the model finishes.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal, Protocol

from pydantic import ValidationError

from pablo.context.builder import ContextBuilder
from pablo.context.compaction import Compactor
from pablo.errors import ErrorCode, ModelError
from pablo.models.base import Message, ModelClient, ModelResponse, ToolCall, Usage
from pablo.runtime.budget import Budget, BudgetTracker
from pablo.runtime.schema import build_action_schema
from pablo.runtime.state import AgentState
from pablo.runtime.stuck import StuckDetector
from pablo.runtime.toolcall import (
    ParsedAction,
    ParseFailure,
    PlainText,
    parse_response,
    repair_message,
)
from pablo.safety.permissions import Decision, PermissionEngine
from pablo.tools.base import ToolContext, ToolRegistry, ToolResult

MAX_REPAIRS = 2
MAX_ASSISTANT_TEXT = 2000


@dataclass
class Event:
    """Something the UI or recorder may want to show or save.

    kinds: user, repair, tool_call, tool_result, turn, step, finish, done,
    context (prompt manifest), summary (rolling summary updated), snapshot (taken)
    """

    kind: str
    data: dict[str, Any] = field(default_factory=dict)


Observer = Callable[[Event], None]


@dataclass
class ApprovalRequest:
    tool_name: str
    summary: str
    preview: str
    reason: str
    risk: str
    can_always: bool


Approver = Callable[[ApprovalRequest], Awaitable[Literal["yes", "no", "always"]]]


@dataclass
class CheckOutcome:
    ok: bool
    command: str
    exit_code: int | None
    output_tail: str


# Runs the person's check command; a "finish" is accepted only when it passes.
FinishCheck = Callable[[], Awaitable[CheckOutcome]]


class Snapshotter(Protocol):
    def take(self, label: str) -> str | None: ...


class Prelude(Protocol):
    """Runs once at the start of a run, before the first step (see runtime/verify.py).
    Returns a summary when the task is already done, otherwise None."""

    async def run(self, loop: AgentLoop, tracker: BudgetTracker) -> str | None: ...


@dataclass
class RunResult:
    status: Literal["finished", "budget", "stuck", "error", "cancelled"]
    summary: str
    steps: int
    usage: Usage
    error_code: ErrorCode | None = None


class AgentLoop:
    def __init__(
        self,
        client: ModelClient,
        registry: ToolRegistry,
        ctx: ToolContext,
        *,
        system_prompt: str,
        state: AgentState | None = None,
        budget: Budget | None = None,
        permissions: PermissionEngine | None = None,
        approver: Approver | None = None,
        observers: list[Observer] | None = None,
        snapshots: Snapshotter | None = None,
        run_id: str = "r_local",
        role: str = "worker",
        task_id: str | None = None,
        text_reply_finishes: bool = True,
        builder: ContextBuilder | None = None,
        compactor: Compactor | None = None,
        max_repairs: int = MAX_REPAIRS,
        first_step: int = 1,
        finish_check: FinishCheck | None = None,
        max_check_rounds: int = 3,
        prelude: Prelude | None = None,
    ) -> None:
        self.client = client
        self.registry = registry
        self.ctx = ctx
        self.system_prompt = system_prompt
        self.state = state or AgentState()
        self.budget = budget or Budget()
        self.permissions = permissions
        self.approver = approver
        self.observers = observers or []
        self.snapshots = snapshots
        self.run_id = run_id
        self.role = role
        self.task_id = task_id
        self.text_reply_finishes = text_reply_finishes
        self.builder = builder
        self.compactor = compactor
        self.max_repairs = max_repairs
        self.finish_check = finish_check
        self.max_check_rounds = max_check_rounds
        self.prelude = prelude
        self.next_step = first_step
        self._step = first_step
        self.protocol = client.profile.tool_protocol
        self.action_schema = build_action_schema(registry) if self.protocol == "json" else None
        self._usage = Usage(0, 0)
        self._task = ""
        self._baseline_taken = False

    # ----- events -----
    def _emit(self, kind: str, **data: Any) -> None:
        if self.task_id is not None:
            data["task_id"] = self.task_id
        event = Event(kind, data)
        for observer in self.observers:
            observer(event)

    def _commit(self, messages: list[Message]) -> None:
        self.state.add_group(messages, self._step)
        self._emit("turn", messages=messages, step=self._step)

    def _done(
        self,
        status: Literal["finished", "budget", "stuck", "error", "cancelled"],
        summary: str,
        tracker: BudgetTracker,
        code: ErrorCode | None = None,
    ) -> RunResult:
        result = RunResult(status, summary, tracker.steps, self._usage, code)
        self._emit("done", status=status, summary=summary, steps=tracker.steps)
        return result

    # ----- used by a prelude -----
    @property
    def task_text(self) -> str:
        return self._task

    def add_to_task(self, note: str) -> None:
        """Append a note to the current request, so it stays pinned with it in every prompt."""
        idx = self.state.task_index()
        if idx is None:
            self.state.add_user(note)
            return
        first = self.state.history[idx][0]
        self.state.history[idx][0] = Message("user", f"{first.content}\n\n{note}")
        self._emit("user", text=note)

    def add_usage(self, tracker: BudgetTracker, usage: Usage) -> None:
        tracker.add_usage(usage)
        self._usage.prompt_tokens += usage.prompt_tokens
        self._usage.completion_tokens += usage.completion_tokens

    async def before_change(self) -> None:
        """One 'before' snapshot per run, taken just before the first change."""
        if self.snapshots is None or self._baseline_taken:
            return
        self._baseline_taken = True
        self.state.baseline_snapshot = await asyncio.to_thread(
            self.snapshots.take, f"before: {self._task[:50]}"
        )
        self._emit(
            "snapshot",
            label=f"before: {self._task[:50]}",
            hash=self.state.baseline_snapshot,
            step=self._step,
        )

    def after_change(self, step_id: int) -> None:
        self._step = step_id

    # ----- the loop -----
    async def run(self, task: str) -> RunResult:
        self._usage = Usage(0, 0)
        self.state.add_user(task)
        self._emit("user", text=task)
        self._task = task
        self._baseline_taken = False
        self.state.baseline_snapshot = None  # set just before the first change in this run
        tracker = BudgetTracker(self.budget)
        stuck = StuckDetector()
        check_rounds = 0
        nudged = False
        if self.prelude is not None:
            done = await self.prelude.run(self, tracker)
            if done is not None:
                self._emit("finish", summary=done)
                return self._done("finished", done, tracker)
        while True:
            reason = tracker.check()
            if reason:
                return self._done("budget", reason, tracker, ErrorCode.BUDGET_EXCEEDED)
            tracker.steps += 1
            step_id = self.next_step
            self.next_step += 1
            self._step = step_id
            started = time.monotonic()
            step_usage = Usage(0, 0)
            if self.compactor is not None and await self.compactor.maybe_compact(self.state):
                self._emit("summary", text=self.state.summary, upto=self.state.summarized_upto)
            try:
                resp, parsed, repairs = await self._ask_model(tracker, step_usage, step_id)
            except ModelError as exc:
                return self._done("error", f"model error: {exc}", tracker)

            if isinstance(parsed, PlainText):
                self._commit([Message("assistant", parsed.text)])
                self._step_event(step_id, step_usage, started, [], repairs, None)
                verdict = await self._check_finish(check_rounds)
                if verdict == "retry":
                    check_rounds += 1
                    continue
                if verdict == "gave_up":
                    return self._done("stuck", self._gave_up_reason(), tracker, ErrorCode.STUCK)
                self._emit("finish", summary=parsed.text)
                return self._done("finished", parsed.text, tracker)

            if isinstance(parsed, ParseFailure):
                self._commit(
                    [
                        Message("assistant", resp.text or "(no usable reply)"),
                        Message(
                            "user",
                            repair_message(parsed.error, self.protocol, self.registry.names()),
                        ),
                    ]
                )
                stuck.record("<reply>", {}, ErrorCode.PARSE_ERROR.value)
                self._step_event(step_id, step_usage, started, [], repairs, None)
                reason = stuck.reason()
                if reason:
                    return self._done("stuck", reason, tracker, ErrorCode.STUCK)
                continue

            results, summary, mutated = await self._execute(resp, parsed, step_id)
            snapshot = None
            if mutated and self.snapshots is not None:
                snapshot = await asyncio.to_thread(self.snapshots.take, f"step {step_id}")
                self._emit("snapshot", label=f"step {step_id}", hash=snapshot, step=step_id)
            calls = [
                {
                    "name": a.name,
                    "args": a.args,
                    "ok": r.ok,
                    "error_code": r.error_code.value if r.error_code else None,
                    "truncated": r.truncated,
                }
                for a, r in results
            ]
            self._step_event(step_id, step_usage, started, calls, repairs, snapshot)
            if summary is not None:
                verdict = await self._check_finish(check_rounds)
                if verdict == "retry":
                    check_rounds += 1
                    continue
                if verdict == "gave_up":
                    return self._done("stuck", self._gave_up_reason(), tracker, ErrorCode.STUCK)
                self._emit("finish", summary=summary)
                return self._done("finished", summary, tracker)
            for action, res in results:
                stuck.record(
                    action.name, action.args, res.error_code.value if res.error_code else None
                )
            if stuck.circling():
                if nudged:
                    return self._done(
                        "stuck", "kept re-reading the same files without changing anything",
                        tracker, ErrorCode.STUCK,
                    )  # fmt: skip
                nudged = True
                stuck.reset_circle()
                note = (
                    "You have read the same few files over and over without changing anything. "
                    "You already have what you need: make the change now with edit_file or "
                    "write_file, run a command to test it, or finish."
                )
                self.state.add_user(note)
                self._emit("user", text=note)
            reason = stuck.reason()
            if reason:
                return self._done("stuck", reason, tracker, ErrorCode.STUCK)

    async def _check_finish(self, rounds: int) -> Literal["ok", "retry", "gave_up"]:
        """Run the check before accepting "finish". A failure goes back to the model."""
        if self.finish_check is None:
            return "ok"
        outcome = await self.finish_check()
        self._last_check = outcome
        self._emit(
            "final_check", ok=outcome.ok, command=outcome.command, exit_code=outcome.exit_code
        )
        if outcome.ok:
            return "ok"
        if rounds + 1 >= self.max_check_rounds:
            return "gave_up"
        note = (
            f"You said the task is done, but the check `{outcome.command}` failed "
            f"(exit {outcome.exit_code}). The task is NOT done. Output:\n"
            f"{outcome.output_tail[-1500:]}\nFix the cause, then finish again."
        )
        self.state.add_user(note)
        self._emit("user", text=note)
        return "retry"

    def _gave_up_reason(self) -> str:
        check = getattr(self, "_last_check", None)
        cmd = check.command if check else "the check"
        return f"the check `{cmd}` still fails after {self.max_check_rounds} tries to finish"

    def _step_event(
        self,
        step_id: int,
        usage: Usage,
        started: float,
        calls: list[dict[str, Any]],
        repairs: int,
        snapshot: str | None,
    ) -> None:
        self._emit(
            "step",
            step_id=step_id,
            run_id=self.run_id,
            role=self.role,
            model=self.client.profile.name,
            request_tokens=usage.prompt_tokens,
            response_tokens=usage.completion_tokens,
            latency_ms=int((time.monotonic() - started) * 1000),
            tool_calls=calls,
            repairs=repairs,
            snapshot=snapshot,
            ts=datetime.now(UTC).isoformat(timespec="seconds"),
        )

    # ----- model step with repair -----
    def _prompt(self, step_id: int) -> list[Message]:
        """The messages for this step: rebuilt from state within the token budget."""
        if self.builder is not None:
            messages, manifest = self.builder.build(self.state, step_id)
            self._emit("context", manifest=manifest)
            return messages
        return [Message("system", self.system_prompt), *self.state.messages()]

    async def _ask_model(
        self, tracker: BudgetTracker, step_usage: Usage, step_id: int
    ) -> tuple[ModelResponse, list[ParsedAction] | PlainText | ParseFailure, int]:
        tools = self.registry.schemas() if self.protocol == "native" else None
        names = self.registry.names()
        base = self._prompt(step_id)
        extra: list[Message] = []
        repairs = 0
        while True:
            resp = await self.client.complete(
                [*base, *extra], tools=tools, json_schema=self.action_schema
            )
            tracker.add_usage(resp.usage)
            for total in (self._usage, step_usage):
                total.prompt_tokens += resp.usage.prompt_tokens
                total.completion_tokens += resp.usage.completion_tokens
            parsed = parse_response(resp, names)
            if isinstance(parsed, PlainText) and not (self.text_reply_finishes and parsed.text):
                why = "the reply was empty" if not parsed.text else "you did not call a tool"
                parsed = ParseFailure(f"{why}; call finish(summary) when the task is done")
            if isinstance(parsed, ParseFailure) and repairs < self.max_repairs:
                repairs += 1
                self._emit("repair", error=parsed.error, attempt=repairs)
                extra += [
                    Message("assistant", resp.text or "(invalid tool call)"),
                    Message("user", repair_message(parsed.error, self.protocol, names)),
                ]
                continue
            return resp, parsed, repairs

    # ----- executing tools -----
    async def _execute(
        self, resp: ModelResponse, actions: list[ParsedAction], step_id: int
    ) -> tuple[list[tuple[ParsedAction, ToolResult]], str | None, bool]:
        limit = max(1, self.client.profile.max_parallel_tools)
        results: list[tuple[ParsedAction, ToolResult]] = []
        summary: str | None = None
        mutated = False
        try:
            for i, action in enumerate(actions):
                if summary is not None or i >= limit:
                    result = ToolResult(
                        False,
                        "not executed: only one tool call is handled per reply",
                        ErrorCode.TOOL_FAILED,
                        "Call it again in your next reply.",
                    )
                else:
                    result, changed = await self._run_one(action)
                    mutated = mutated or changed
                    if action.name == "finish" and result.ok:
                        summary = result.output
                results.append((action, result))
        except asyncio.CancelledError:
            for action in actions[len(results) :]:
                results.append(
                    (action, ToolResult(False, "cancelled by the user", ErrorCode.TOOL_FAILED))
                )
            self._commit(self._turn_messages(resp, results))
            raise
        self._commit(self._turn_messages(resp, results))
        return results, summary, mutated

    def _turn_messages(
        self, resp: ModelResponse, results: list[tuple[ParsedAction, ToolResult]]
    ) -> list[Message]:
        """Assistant message plus one result per call, kept together as one unit."""
        text = resp.text[:MAX_ASSISTANT_TEXT]
        if self.protocol == "native":
            calls = [ToolCall(a.call_id, a.name, a.args) for a, _ in results]
            messages = [Message("assistant", text if resp.tool_calls else "", tool_calls=calls)]
            messages += [Message("tool", r.render(), tool_call_id=a.call_id) for a, r in results]
            return messages
        messages = [Message("assistant", text)]
        for action, result in results:
            messages.append(Message("user", f"Result of {action.name}:\n{result.render()}"))
        return messages

    async def _run_one(self, action: ParsedAction) -> tuple[ToolResult, bool]:
        tool = self.registry.get(action.name)
        assert tool is not None  # names were resolved by the parser
        self._emit("tool_call", name=action.name, args=action.args)
        decision: Decision | None = None
        try:
            args = tool.args_model.model_validate(action.args)
        except ValidationError:
            args = None  # the registry reports BAD_ARGS with a useful hint
        if args is not None:
            early = self._safe(lambda: tool.precheck(args, self.ctx))
            if early is not None:
                self._emit("tool_result", name=action.name, ok=False, output=early.render())
                return early, False
            if self.permissions is not None:
                decision = self.permissions.check(tool, args)
                denied = await self._resolve_permission(tool.name, tool.risk, args, decision)
                if denied is not None:
                    self._emit("tool_result", name=action.name, ok=False, output=denied.render())
                    return denied, False
                decision = self.permissions.check(tool, args)  # 'always' may have changed it
        read_only = decision is not None and decision.kind == "allow" and decision.read_only
        mutating = tool.risk == "write" or (tool.risk == "exec" and not read_only)
        if mutating:
            await self.before_change()
        result = await self.registry.run(action.name, action.args, self.ctx)
        self._emit(
            "tool_result",
            name=action.name,
            ok=result.ok,
            output=result.render(),
            error_code=result.error_code.value if result.error_code else None,
        )
        return result, mutating and result.error_code != ErrorCode.PERMISSION_DENIED

    @staticmethod
    def _safe(fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except Exception:
            return None

    async def _resolve_permission(
        self, name: str, risk: str, args: Any, decision: Decision
    ) -> ToolResult | None:
        """None means 'go ahead'; otherwise the result to hand back to the model."""
        if decision.kind == "allow":
            return None
        if decision.kind == "deny":
            return ToolResult(
                False,
                decision.reason,
                ErrorCode.PERMISSION_DENIED,
                "Choose a different approach that fits the current permission mode.",
            )
        if self.approver is None:
            return ToolResult(
                False,
                f"approval is needed but no approver is available ({decision.reason})",
                ErrorCode.PERMISSION_DENIED,
                "Use a read-only approach, or ask the user to run pablo interactively.",
            )
        tool = self.registry.get(name)
        preview = self._safe(lambda: tool.preview(args, self.ctx)) if tool else ""
        choice = await self.approver(
            ApprovalRequest(
                name,
                decision.summary,
                preview or "",
                decision.reason,
                risk,
                decision.always_key is not None,
            )
        )
        if choice == "no":
            return ToolResult(
                False,
                "the user declined this action",
                ErrorCode.PERMISSION_DENIED,
                "Do not retry it. Explain what you wanted to do, or try a different approach.",
            )
        if choice == "always" and decision.always_key and self.permissions is not None:
            self.permissions.always_allow(decision.always_key)
        return None
