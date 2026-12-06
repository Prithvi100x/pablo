"""ConsoleUI: turns loop events into what you see. It only ever reports things that happened."""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from rich.console import Console
from rich.prompt import Prompt
from rich.text import Text

from pablo.runtime.loop import ApprovalRequest, Event
from pablo.ui.errors import FriendlyError, error_block, explain_stop
from pablo.ui.live import LiveStatus
from pablo.ui.panels import (
    RunSummary,
    approval_panel,
    check_found_line,
    draft_line,
    engine_result_line,
    restored_line,
    stats_line,
    summary_body,
    summary_card,
    tool_header,
    tool_result_lines,
)
from pablo.ui.status import StatusTracker
from pablo.ui.theme import config_of, ensure_theme, glyphs_for
from pablo.ui.threads import run_in_daemon_thread
from pablo.ui.widgets import card, fmt_duration, short

WRITE_TOOLS = {"write_file", "edit_file"}


@dataclass
class ToolRecord:
    name: str
    args: dict[str, Any]
    output: str
    ok: bool
    seconds: float
    error_code: str | None = None


@dataclass
class TaskRow:
    id: str
    title: str
    depends_on: list[str] = field(default_factory=list)
    status: str = "pending"  # pending, running, passed, failed
    attempts: int = 0
    seconds: float | None = None
    verified: bool = False


class ConsoleUI:
    """The observer the loop and the orchestrator call with every event."""

    def __init__(
        self,
        console: Console,
        *,
        max_steps: int | None = None,
        in_chat: bool = False,
        snapshots: bool = False,
    ) -> None:
        ensure_theme(console)
        self.console = console
        self.max_steps = max_steps
        self.in_chat = in_chat  # chat has /last and /undo; one-shot runs do not
        self.snapshots = snapshots
        self.team = False
        self.session_id: str | None = None
        self.tracker: StatusTracker | None = None
        self.live: LiveStatus | None = None
        self.last_tool: ToolRecord | None = None
        self.tasks: dict[str, TaskRow] = {}
        self._pending: tuple[str, dict[str, Any], float, float] | None = None
        self._approval_wait = (
            0.0  # seconds spent waiting for the person, never counted as tool time
        )
        self._display_errors = 0
        self._reset()

    def _reset(self) -> None:
        self.started = time.monotonic()
        self.tokens = 0
        self.steps = 0
        self.changed: list[str] = []
        self.ctx: tuple[int, int] | None = None
        self.verified_tasks = 0
        self.final_check: bool | None = None
        self.tasks = {}
        self._task_index = 0
        self.parallel = 1
        self.sandboxed = False

    # ----- run lifecycle (called by the session, not by events) -----
    def begin_run(
        self,
        *,
        team: bool = False,
        first_step: int = 1,
        session_id: str | None = None,
    ) -> None:
        self.end_run()
        self._reset()
        self.team = team
        self.session_id = session_id
        self.tracker = StatusTracker(
            max_steps=None if team else self.max_steps, first_step=first_step, started=self.started
        )
        self.live = LiveStatus(self.console, self.tracker)
        self.live.start()

    def end_run(self) -> None:
        """Always safe to call; stops the animated line and restores the cursor."""
        if self.live is not None:
            self.live.stop()
        self.live = None
        self.tracker = None

    # ----- observer -----
    def __call__(self, event: Event) -> None:
        if self.tracker is not None:
            self.tracker.feed(event)
        handler: Callable[[dict[str, Any]], None] | None = getattr(self, f"_on_{event.kind}", None)
        if handler is None:
            return
        try:
            handler(event.data)
        except Exception as exc:  # a display bug must never stop the agent's work
            if config_of(self.console).debug:
                raise
            self._display_errors += 1
            if self._display_errors == 1:
                self._say(
                    Text(
                        f"(display problem: {type(exc).__name__}; use --debug for details)",
                        style="pablo.faint",
                    )
                )

    def _say(self, *items: Any) -> None:
        for item in items:
            self.console.print(item)

    @property
    def _g(self) -> Any:
        return glyphs_for(self.console)

    # ----- single agent events -----
    def _on_turn(self, data: dict[str, Any]) -> None:
        first = data["messages"][0]
        if first.role == "assistant" and first.content and first.tool_calls:
            self._say(Text(short(first.content, 300, self._g.ellipsis), style="pablo.note"))

    def _on_tool_call(self, data: dict[str, Any]) -> None:
        if data["name"] == "finish":
            return  # its summary is shown once, in the done card
        self._pending = (data["name"], data["args"], time.monotonic(), self._approval_wait)
        label = data.get("task_id") if self.team and self.parallel > 1 else None
        self._say(tool_header(self.console, data["name"], data["args"], label))

    def _on_finish(self, data: dict[str, Any]) -> None:
        if self.team:  # a worker's summary is not in a done card, so keep one line of it
            line = Text(f"  {self._g.ok} worker finished: ", style="pablo.muted")
            line.append(short(data["summary"], 160, self._g.ellipsis), style="pablo.text")
            self._say(line)

    def _on_tool_result(self, data: dict[str, Any]) -> None:
        if data["name"] == "finish":
            return
        name, args, began, waited = self._pending or (
            data["name"],
            {},
            time.monotonic(),
            self._approval_wait,
        )
        self._pending = None
        # the time the tool took, not the time the person spent deciding whether to allow it
        seconds = max(0.0, time.monotonic() - began - (self._approval_wait - waited))
        self.last_tool = ToolRecord(
            name, args, data["output"], data["ok"], seconds, data.get("error_code")
        )
        path = args.get("path")
        if (
            data["ok"]
            and not self.sandboxed  # sandbox writes count only once applied (engine_result)
            and name in WRITE_TOOLS
            and isinstance(path, str)
            and path not in self.changed
        ):
            self.changed.append(path)
        for line in tool_result_lines(
            self.console, name, data["output"], data["ok"], seconds=seconds,
            error_code=data.get("error_code"), expand_hint=self.in_chat,
        ):  # fmt: skip
            self._say(line)

    def _on_repair(self, data: dict[str, Any]) -> None:
        self._say(
            Text(
                f"{self._g.retry} unusable reply, asking again "
                f"({data['attempt']}): {data['error']}",
                style="pablo.warn",
            )
        )

    def _on_step(self, data: dict[str, Any]) -> None:
        self.tokens += data["request_tokens"] + data["response_tokens"]
        self.steps += 1

    def _on_context(self, data: dict[str, Any]) -> None:
        manifest = data["manifest"]
        self.ctx = (manifest.total_tokens, manifest.usable)

    def _on_summary(self, data: dict[str, Any]) -> None:
        if data.get("text"):
            self._say(
                Text(
                    f"{self._g.retry} older steps were folded into a summary to make room",
                    style="pablo.faint",
                )
            )

    def _on_done(self, data: dict[str, Any]) -> None:
        status, summary = data["status"], data["summary"]
        if self.team:
            if status != "finished":  # the orchestrator's verdict line reports the outcome
                self._say(
                    Text(
                        f"  {self._g.fail} worker stopped: {short(summary, 200, self._g.ellipsis)}",
                        style="pablo.warn",
                    )
                )
            return
        seconds = time.monotonic() - self.started
        self.steps = data.get("steps", self.steps)
        run = RunSummary(
            status=status, summary=summary, steps=self.steps, seconds=seconds, tokens=self.tokens,
            changed=list(self.changed), ctx_used=self.ctx[0] if self.ctx else None,
            ctx_cap=self.ctx[1] if self.ctx else None, session_id=self.session_id,
            can_undo=self.in_chat and self.snapshots,
            verified="the check passed" if self.final_check else None,
        )  # fmt: skip
        if status == "finished":
            self._say(summary_card(self.console, run))
        else:
            self._stop_block(run, explain_stop(status, summary, chat=self.in_chat))

    def _stop_block(self, run: RunSummary, err: FriendlyError | None) -> None:
        if err is not None:
            for line in error_block(self.console, err):
                self._say(line)
        self._say(stats_line(self.console, run))

    # ----- team events (only what the orchestrator really reports) -----
    def _on_plan(self, data: dict[str, Any]) -> None:
        g = self._g
        self.tasks = {
            t["id"]: TaskRow(t["id"], t["title"], list(t["depends_on"])) for t in data["tasks"]
        }
        n = len(data["tasks"])
        self.parallel = int(data.get("parallel", 1))
        engines = list(data.get("engines", ["pablo"]))
        self.sandboxed = bool(data.get("sandboxed", engines != ["pablo"]))
        at_once = min(self.parallel, n)  # never claim more parallelism than there is work
        order = "run one after another" if at_once <= 1 else f"up to {at_once} at once"
        head = Text("PLAN", style="pablo.title")
        head.append(f"  {n} task{'s' if n != 1 else ''} {g.sep} {order}", style="pablo.muted")
        if len(engines) > 1:
            head.append(
                f" {g.sep} {' + '.join(engines)} on each, the best checked result is used",
                style="pablo.muted",
            )
        elif engines != ["pablo"]:
            head.append(f" {g.sep} engine: {engines[0]}", style="pablo.muted")
        self._say(head)
        if data["fallback"]:
            note = "  (the model's plan was unusable, so one task covers the goal)"
            self._say(Text(note, style="pablo.warn"))
        for t in data["tasks"]:
            after = f"  after {', '.join(t['depends_on'])}" if t["depends_on"] else ""
            row = Text(f"  {t['id']}  ", style="pablo.accent")
            row.append(t["title"], style="pablo.text")
            row.append(after, style="pablo.muted")
            self._say(row)

    def _on_replan(self, data: dict[str, Any]) -> None:
        self._say(Text("REPLAN: new tasks for the remaining work", style="pablo.title"))
        for t in data["tasks"]:
            self.tasks.setdefault(t["id"], TaskRow(t["id"], t["title"]))
            row = Text(f"  {t['id']}  ", style="pablo.accent")
            row.append(t["title"], style="pablo.text")
            self._say(row)

    def _on_task_start(self, data: dict[str, Any]) -> None:
        self._task_index += 1
        row = self.tasks.setdefault(data["task_id"], TaskRow(data["task_id"], data["title"]))
        row.status = "running"
        total = max(len(self.tasks), self._task_index)
        head = Text(f"{self._g.rule * 2} ", style="pablo.faint")
        head.append(
            f"{data['task_id']} ({self._task_index}/{total}): {data['title']}", style="pablo.title"
        )
        self._say(head)

    def _on_verdict(self, data: dict[str, Any]) -> None:
        g = self._g
        ok = data["passed"]
        row = self.tasks.get(data.get("task_id", ""))
        if row is not None:
            row.attempts = data["attempt"]
            row.status = "passed" if ok else "failed"
            row.verified = bool(data["verified"]) and ok
        if ok and data["verified"]:
            self.verified_tasks += 1
        proof = "verified" if data["verified"] else "not verified by a command"
        reason = short(data["reason"], max(self.console.width - 24, 30), g.ellipsis)
        mark = f"{g.ok} passed ({proof})" if ok else f"{g.fail} failed: {reason}"
        who = f"{data.get('task_id', '')} " if self.parallel > 1 else ""
        self._say(
            Text(
                f"  {who}attempt {data['attempt']}: {mark}",
                style="pablo.ok" if ok else "pablo.err",
            )
        )

    def _on_engine_result(self, data: dict[str, Any]) -> None:
        label = data.get("task_id") if self.parallel > 1 else None
        self._say(engine_result_line(self.console, data, label))
        if data.get("chosen"):  # these files were applied to the real workspace
            for path in data.get("files") or []:
                if path not in self.changed:
                    self.changed.append(path)

    def _on_auto_check(self, data: dict[str, Any]) -> None:
        self._say(check_found_line(self.console, data))

    def _on_draft(self, data: dict[str, Any]) -> None:
        self._say(draft_line(self.console, data))
        if data.get("status") in ("passed", "kept"):  # applied to the real workspace
            for path in data.get("files") or []:
                if path not in self.changed:
                    self.changed.append(path)

    def _on_run_restored(self, data: dict[str, Any]) -> None:
        self._say(restored_line(self.console, data))
        put_back = set(data.get("files") or [])
        self.changed = [p for p in self.changed if p not in put_back]

    def _on_worker_done(self, data: dict[str, Any]) -> None:
        row = self.tasks.get(data["task_id"])
        if row is not None:
            row.seconds = data["seconds"]

    def _on_final_check(self, data: dict[str, Any]) -> None:
        self.final_check = bool(data["ok"])
        word = "passed" if data["ok"] else f"failed (exit {data['exit_code']})"
        self._say(
            Text(
                f"overall check `{data['command']}` {word}",
                style="pablo.ok" if data["ok"] else "pablo.err",
            )
        )

    def _on_orch_done(self, data: dict[str, Any]) -> None:
        ok = data["status"] == "finished"
        total = len(self.tasks)
        verified: str | None = None
        if self.final_check:
            verified = "the overall check passed"
        elif self.verified_tasks:
            verified = f"{self.verified_tasks} of {total} tasks passed a command check"
        run = RunSummary(
            status=data["status"], summary=data["summary"], steps=self.steps,
            seconds=time.monotonic() - self.started, tokens=self.tokens, changed=list(self.changed),
            ctx_used=self.ctx[0] if self.ctx else None, ctx_cap=self.ctx[1] if self.ctx else None,
            session_id=self.session_id, can_undo=self.in_chat and self.snapshots,
            verified=verified, team=True,
        )  # fmt: skip
        if ok:
            self._say(summary_card(self.console, run))
        else:
            g = self._g
            body_title = Text(f"{g.fail} team: {data['status']}", style="pablo.err")
            self._say(
                card(self.console, summary_body(self.console, run), title=body_title, level="err")
            )

    # ----- asking the user -----
    async def approve(self, req: ApprovalRequest) -> Literal["yes", "no", "always"]:
        previous = self.tracker.phase if self.tracker is not None else None
        if self.tracker is not None:
            self.tracker.phase = "approval"
        pause = self.live.paused() if self.live is not None else contextlib.nullcontext()
        asked_at = time.monotonic()
        try:
            with pause:
                self.console.print(approval_panel(self.console, req))
                choices = ["y", "n", "a"] if req.can_always else ["y", "n"]
                label = (
                    "y = yes, n = no, a = always for this command"
                    if req.can_always
                    else "y = yes, n = no"
                )
                question = Text(
                    f"Allow? ({label})"
                )  # plain text: square brackets would be read as styles
                answer = await run_in_daemon_thread(
                    lambda: Prompt.ask(question, choices=choices, default="n", console=self.console)
                )
        finally:
            self._approval_wait += time.monotonic() - asked_at
            if self.tracker is not None and previous is not None:
                self.tracker.phase = previous
        return {"y": "yes", "a": "always"}.get(answer, "no")  # type: ignore[return-value]

    # ----- chat helpers -----
    def show_last_tool(self) -> None:
        """`/last`: the full output of the most recent tool call."""
        rec = self.last_tool
        if rec is None:
            self._say(Text("no tool has run yet", style="pablo.muted"))
            return
        self._say(tool_header(self.console, rec.name, rec.args))
        self._say(Text(rec.output if rec.output.strip() else "(no output)"))
        took = f" {self._g.sep} {fmt_duration(rec.seconds)}" if rec.seconds >= 0.5 else ""
        self._say(
            Text(("ok" if rec.ok else f"failed: {rec.error_code}") + took, style="pablo.muted")
        )
