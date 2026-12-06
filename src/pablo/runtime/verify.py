"""Verify first: find the project's tests, show their failures up front, and try a one-reply draft.

Found with the hard10 benchmark: on a 4B model one raw reply (every file in, every changed file
out) often solves a task in 15 s, while the tool loop spent minutes and sometimes said "Fixed"
without running anything. This module puts the two together, with Pablo's checks around them:

1. The check: the person's `--check` (trusted, they typed it) or, with `auto_check`, the project's
   own tests (`detect_test_command`). A detected command is not trusted: it goes through the
   PermissionEngine (and the approval prompt) like any command a model proposes. Once chosen, a
   "finish" is accepted only when it passes.
2. `failures_first`: the check runs before the first step and its output is added to the request.
3. `draft_first`: one raw-style reply is applied to a sandbox copy and scored with the check.
   Passing or better: applied through the normal permission check (a diff prompt in ask mode),
   then re-checked in the real workspace; passing there ends the run. Worse, unusable or broken
   Python: thrown away; the workspace is untouched.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pablo.agents.progress import Score, broken_python, score_output
from pablo.agents.sandbox import SKIP_DIRS, Sandbox
from pablo.errors import ModelError
from pablo.models.base import Message, Usage
from pablo.platform.encoding import decode_output
from pablo.platform.procs import run_argv_async
from pablo.runtime.loop import ApprovalRequest, CheckOutcome, FinishCheck
from pablo.safety.redact import redact
from pablo.tools.base import ToolContext
from pablo.tools.shell import RunCommand, RunCommandArgs

if TYPE_CHECKING:
    from pablo.runtime.budget import BudgetTracker
    from pablo.runtime.loop import AgentLoop

# A request about tests, failures or fixes must end with the check passing; any other request
# (a question, a docstring) only must not leave the project's tests worse than it found them.
_PASSING = re.compile(
    r"\b(tests?|pass(es|ing)?|fail(s|ing|ed|ures?)?|fix(es|ed|ing)?|bugs?|broken|errors?|build)\b",
    re.IGNORECASE,
)
MAX_SCAN_FILES = 3000
MAX_DEPTH = 4
NPM_PLACEHOLDER = "no test specified"


def wants_passing(request: str) -> bool:
    """Does the request ask for the tests to pass (or a fix), rather than something else?"""
    return _PASSING.search(request) is not None


def not_worse(check: FinishCheck, passed_before: bool, before: Score) -> FinishCheck:
    """A finish check for requests that are not about the tests: they may still fail as they did
    at the start, but not fail more (and if they passed, they must still pass)."""

    async def run() -> CheckOutcome:
        outcome = await check()
        now = score_output(outcome.exit_code, outcome.output_tail)
        if outcome.ok or (not passed_before and not now < before):
            return CheckOutcome(True, outcome.command, outcome.exit_code, outcome.output_tail)
        why = (
            f"Before you started the check gave: {before.describe()}. Now: {now.describe()}. "
            "Your changes made it worse.\n"
        )
        return CheckOutcome(False, outcome.command, outcome.exit_code, why + outcome.output_tail)

    return run


def command_check(command: str, ctx: ToolContext, timeout: float = 300) -> FinishCheck:
    """A finish check that runs `command` in `ctx`'s workspace with its environment."""

    async def run() -> CheckOutcome:
        result = await run_argv_async(
            ctx.shell.argv(command), cwd=ctx.workspace, env=ctx.env, timeout=timeout
        )
        text = redact(decode_output(result.stdout) + decode_output(result.stderr))
        if result.timed_out:
            return CheckOutcome(
                False, command, None, text[-1500:] + f"\n[timed out after {timeout:.0f}s]"
            )
        return CheckOutcome(result.exit_code == 0, command, result.exit_code, text[-1500:])

    return run


# ------------------------------------------------------------------ finding the tests
def _python_tests(root: Path) -> list[Path]:
    found: list[Path] = []
    seen = 0
    for dirpath, dirnames, filenames in os.walk(root):
        depth = len(Path(dirpath).relative_to(root).parts)
        keep = depth < MAX_DEPTH
        dirnames[:] = [d for d in dirnames if keep and d not in SKIP_DIRS and not d.startswith(".")]
        for name in filenames:
            seen += 1
            if name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py")):
                found.append(Path(dirpath) / name)
        if seen > MAX_SCAN_FILES:
            break
    return found


def _wants_pytest(root: Path, tests: list[Path]) -> bool:
    if (root / "conftest.py").exists() or (root / "pytest.ini").exists():
        return True
    pyproject = root / "pyproject.toml"
    try:
        if pyproject.exists() and "[tool.pytest" in pyproject.read_text(encoding="utf-8"):
            return True
    except OSError:
        pass
    for path in tests[:50]:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if "unittest" not in text:  # plain test functions: only pytest runs them
            return True
    return False


def detect_test_command(root: Path) -> str | None:
    """The command that runs this project's tests, or None when there are none to find.

    Python tests (test_*.py, *_test.py) run with this interpreter: unittest when every test file
    uses it, otherwise pytest if it is installed. Then npm (a real "test" script), Cargo, Go."""
    tests = _python_tests(root)
    if tests:
        exe = f'"{sys.executable}"'
        has_pytest = importlib.util.find_spec("pytest") is not None
        if has_pytest and _wants_pytest(root, tests):
            return f"{exe} -m pytest -q"
        return f"{exe} -m unittest -q"
    package = root / "package.json"
    if package.exists():
        try:
            script = json.loads(package.read_text(encoding="utf-8")).get("scripts", {}).get("test")
        except (OSError, ValueError, AttributeError):
            script = None
        if isinstance(script, str) and script.strip() and NPM_PLACEHOLDER not in script:
            return "npm test"
    if (root / "Cargo.toml").exists():
        return "cargo test"
    if (root / "go.mod").exists():
        return "go test ./..."
    return None


# ------------------------------------------------------------------ the prelude
DraftStatus = Literal["passed", "kept", "discarded", "unusable", "refused"]


@dataclass
class VerifyFirst:
    """Runs once at the start of a run (see AgentLoop.prelude). Returns a summary when the task
    is already done (a passing draft), otherwise None and the loop starts as usual."""

    given: str | None = None  # the person's --check
    auto: bool = False  # find the project's tests when there is no --check
    failures_first: bool = False
    draft: bool = False
    timeout: float = 300

    async def run(self, loop: AgentLoop, tracker: BudgetTracker) -> str | None:
        found = await self._command(loop)
        if found is None:
            return None
        command, source = found
        check = command_check(command, loop.ctx, self.timeout)
        strict = source == "given" or wants_passing(loop.task_text)
        if strict and not (self.failures_first or self.draft):
            loop.finish_check = check
            loop._emit("auto_check", command=command, source=source)
            return None
        before = await check()
        start = score_output(before.exit_code, before.output_tail)
        loop._emit(
            "auto_check", command=command, source=source, ok=before.ok,
            exit_code=before.exit_code, score=start.describe(),
        )  # fmt: skip
        if not strict:  # not a request about the tests: no draft, only "do not make them worse"
            loop.finish_check = not_worse(check, before.ok, start)
            return None
        loop.finish_check = check
        if before.ok:
            if self.failures_first:
                loop.add_to_task(
                    f"Before you started, Pablo ran `{command}` and it passed. "
                    "Keep it passing; Pablo runs it again when you finish."
                )
            return None
        latest, notes = before, []
        if self.draft:
            done, latest, note = await self._draft(loop, tracker, command, check, before, start)
            if done is not None:
                return done
            notes.append(note)
        if self.failures_first:
            notes.append(
                f"Before you started, Pablo ran `{command}` (exit {latest.exit_code}). "
                f"It fails; this is the end of its output:\n{latest.output_tail[-1500:]}\n"
                "Fix the cause. Pablo runs it again when you finish and only accepts a finish "
                "when it passes."
            )
        if notes:
            loop.add_to_task("\n\n".join(n for n in notes if n))
        return None

    async def _command(self, loop: AgentLoop) -> tuple[str, str] | None:
        if self.given:
            return self.given, "given"
        if not self.auto:
            return None
        command = await asyncio.to_thread(detect_test_command, loop.ctx.workspace)
        if command is None or loop.permissions is None:
            return None
        decision = loop.permissions.check(RunCommand(), RunCommandArgs(command=command))
        if decision.kind == "deny":
            return None
        if decision.kind == "ask":
            if loop.approver is None:
                return None
            choice = await loop.approver(
                ApprovalRequest(
                    "run_command",
                    f"run the project's tests: {command}",
                    command,
                    "Pablo found tests here and wants to run them to check the work before "
                    "accepting that it is done",
                    "exec",
                    decision.always_key is not None,
                )
            )
            if choice == "always" and decision.always_key:
                loop.permissions.always_allow(decision.always_key)
            if choice not in ("yes", "always"):
                return None
        return command, "detected"

    async def _draft(
        self,
        loop: AgentLoop,
        tracker: BudgetTracker,
        command: str,
        check: FinishCheck,
        fresh: CheckOutcome,
        start: Score,
    ) -> tuple[str | None, CheckOutcome, str]:
        """Returns (summary when done, the latest real check, a note for the request)."""
        from pablo.evals.runner import (  # here: evals imports the harness, which imports this
            SINGLE_SHOT_SYSTEM,
            apply_single_shot,
            single_shot_prompt,
        )

        box = await asyncio.to_thread(Sandbox.create, loop.ctx.workspace, "draft")
        try:
            step_id = loop.next_step
            loop.next_step += 1
            tracker.steps += 1
            started = time.monotonic()
            usage = Usage(0, 0)
            prompt = single_shot_prompt(loop.task_text, box.root)
            try:
                resp = await loop.client.complete(
                    [Message("system", SINGLE_SHOT_SYSTEM), Message("user", prompt)]
                )
                text = resp.text
                usage = resp.usage
            except ModelError:
                text = ""
            loop.add_usage(tracker, usage)
            loop._step_event(step_id, usage, started, [], 0, None)
            status, _ = apply_single_shot(text, box.root) if text else ("error", "")
            changes = await asyncio.to_thread(box.changes) if status == "finished" else []
            if not changes:
                note = (
                    "Pablo first asked for a first draft (one reply) of the whole change; the "
                    "reply was not usable, so the files are unchanged."
                )
                return self._end(loop, "unusable", [], start, None, command, fresh, note)
            files = [c.path for c in changes]
            after_box = await command_check(command, box.ctx, self.timeout)()
            after = score_output(after_box.exit_code, after_box.output_tail)
            broken = broken_python(changes)
            if broken or not (after_box.ok or after > start):
                why = (
                    f"changed Python that does not compile ({', '.join(broken[:3])})"
                    if broken
                    else f"was no better ({start.describe()} -> {after.describe()})"
                )
                note = (
                    f"Pablo first tried a first draft (one reply) of the whole change. It {why}, "
                    "so it was thrown away; the files are unchanged. Take a different approach."
                )
                return self._end(loop, "discarded", files, start, after, command, fresh, note)
            originals = {
                c.path: (loop.ctx.workspace / c.path).read_bytes()
                if (loop.ctx.workspace / c.path).is_file()
                else None
                for c in changes
            }
            await loop.before_change()
            if loop.permissions is None:
                return self._end(loop, "refused", files, start, after, command, fresh, "")
            applied = await box.apply_to(
                loop.ctx, loop.permissions, loop.approver, changes,
                why=f"a first draft, checked in a copy: `{command}` {start.describe()} -> "
                f"{after.describe()}",
            )  # fmt: skip
            if not applied.ok:  # all or nothing: put back what was written
                await asyncio.to_thread(_put_back, loop.ctx, applied.applied, originals)
                note = (
                    "Pablo first tried a first draft (one reply) of the whole change, but its "
                    "changes were not approved; the files are unchanged."
                )
                return self._end(loop, "refused", files, start, after, command, fresh, note)
            loop.after_change(step_id)
            real = await check()
            if real.ok:
                self._emit_draft(loop, "passed", files, start, after, command)
                loop._emit("final_check", ok=True, command=command, exit_code=real.exit_code)
                return (
                    f"The first draft (one reply) passed `{command}`. Changed: {', '.join(files)}.",
                    real,
                    "",
                )
            self._emit_draft(loop, "kept", files, start, after, command)
            return (
                None,
                real,
                (
                    f"Pablo first applied a first draft (one reply) that improved `{command}` "
                    f"({start.describe()} -> {after.describe()}); it changed {', '.join(files)}. "
                    "Continue from these files."
                ),
            )
        finally:
            await asyncio.to_thread(box.cleanup)

    def _end(
        self,
        loop: AgentLoop,
        status: DraftStatus,
        files: list[str],
        before: Score,
        after: Score | None,
        command: str,
        latest: CheckOutcome,
        note: str,
    ) -> tuple[None, CheckOutcome, str]:
        self._emit_draft(loop, status, files, before, after, command)
        return None, latest, note

    @staticmethod
    def _emit_draft(
        loop: AgentLoop,
        status: DraftStatus,
        files: list[str],
        before: Score,
        after: Score | None,
        command: str,
    ) -> None:
        loop._emit(
            "draft", status=status, files=files, before=before.describe(),
            after=after.describe() if after else None, command=command,
        )  # fmt: skip


def _put_back(ctx: ToolContext, paths: list[str], originals: dict[str, bytes | None]) -> None:
    for rel in paths:
        target = ctx.workspace / rel
        old = originals.get(rel)
        if old is None:
            target.unlink(missing_ok=True)
        else:
            target.write_bytes(old)
        ctx.read_hashes.pop(target.resolve(), None)
