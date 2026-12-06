"""T25: verify first. Found by the hard10 baseline: Pablo said "Fixed" without running the tests
(0 of 3 passing) while the raw model's one reply got 2 of 3.

- auto_check: with no --check, Pablo finds the project's tests and, once allowed by the
  PermissionEngine, accepts "finish" only when they pass.
- failures_first: the test output is in the first prompt, so no steps go into finding it.
- draft_first: one raw-style reply with every file, tried in a sandbox copy and scored with the
  tests. Passing: applied, done. Better: applied, the loop goes on from it. Worse: thrown away.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Literal

import pytest

from pablo.harness import HarnessOptions, make_loop
from pablo.models.base import Message, ModelResponse
from pablo.models.fake import FakeModelClient, text_response, tool_response
from pablo.runtime.loop import ApprovalRequest, Event
from pablo.runtime.verify import detect_test_command
from pablo.safety.permissions import Mode
from pablo.tools.base import ToolContext

BUGGY = "def add(a, b):\n    return a - b\n\n\ndef mul(a, b):\n    return a + b\n"
FIXED = "def add(a, b):\n    return a + b\n\n\ndef mul(a, b):\n    return a * b\n"
HALF = "def add(a, b):\n    return a + b\n\n\ndef mul(a, b):\n    return a + b\n"
TESTS = (
    "import unittest\nfrom calc import add, mul\n\n\n"
    "class T(unittest.TestCase):\n"
    "    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n\n"
    "    def test_mul(self):\n        self.assertEqual(mul(2, 3), 6)\n"
)
ALL_ON = HarnessOptions(mode=Mode.AUTO_EDIT, auto_check=True, failures_first=True, draft_first=True)


def project(ctx: ToolContext, calc: str = BUGGY) -> None:
    (ctx.workspace / "calc.py").write_text(calc)
    (ctx.workspace / "test_calc.py").write_text(TESTS)


def draft(files: dict[str, str]) -> ModelResponse:
    return text_response(json.dumps({"files": files}))


def fix(old: str, new: str) -> list[ModelResponse]:
    """Read calc.py, then edit it (edit_file needs a read first)."""
    return [
        tool_response("read_file", {"path": "calc.py"}, "r"),
        tool_response("edit_file", {"path": "calc.py", "old": old, "new": new}, "e"),
    ]


def finish(summary: str, cid: str = "f") -> ModelResponse:
    return tool_response("finish", {"summary": summary}, cid)


async def yes(req: ApprovalRequest) -> Literal["yes", "no", "always"]:
    return "yes"


def kinds(events: list[Event], kind: str) -> list[dict[str, Any]]:
    return [e.data for e in events if e.kind == kind]


def loop_for(
    ctx: ToolContext, script: list[Any], events: list[Event], options: HarnessOptions = ALL_ON,
    **kw: Any,
) -> tuple[Any, FakeModelClient]:  # fmt: skip
    client = FakeModelClient(script)
    loop = make_loop(
        client, ctx, options=options, observers=[events.append], approver=kw.pop("approver", yes),
        **kw,
    )  # fmt: skip
    return loop, client


# ---------------------------------------------------------------- finding the tests
def test_detects_python_tests(tmp_path: Path) -> None:
    assert detect_test_command(tmp_path) is None
    (tmp_path / "calc.py").write_text("x = 1\n")
    assert detect_test_command(tmp_path) is None
    (tmp_path / "test_calc.py").write_text(TESTS)
    cmd = detect_test_command(tmp_path)
    assert cmd is not None and sys.executable in cmd
    assert re.search(r"-m (pytest|unittest)", cmd)


def test_detects_tests_in_a_tests_folder_and_skips_bulky_folders(tmp_path: Path) -> None:
    (tmp_path / "node_modules" / "x").mkdir(parents=True)
    (tmp_path / "node_modules" / "x" / "test_x.py").write_text("")
    assert detect_test_command(tmp_path) is None
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_a.py").write_text("def test_a():\n    assert True\n")
    assert detect_test_command(tmp_path) is not None


def test_detects_npm_test_but_not_the_placeholder(tmp_path: Path) -> None:
    pkg = tmp_path / "package.json"
    pkg.write_text(json.dumps({"scripts": {"test": 'echo "Error: no test specified" && exit 1'}}))
    assert detect_test_command(tmp_path) is None
    pkg.write_text(json.dumps({"scripts": {"test": "jest"}}))
    assert detect_test_command(tmp_path) == "npm test"
    pkg.write_text("{not json")
    assert detect_test_command(tmp_path) is None


# ---------------------------------------------------------------- auto check
async def test_finish_is_refused_until_the_detected_tests_pass(ctx: ToolContext) -> None:
    project(ctx)
    opts = HarnessOptions(mode=Mode.AUTO_EDIT, auto_check=True)
    script = [
        finish("Fixed"),  # the false "done" the baseline showed
        *fix(BUGGY, FIXED),
        finish("now fixed", "f2"),
    ]
    events: list[Event] = []
    loop, _ = loop_for(ctx, script, events, opts)
    result = await loop.run("fix calc.py")
    assert result.status == "finished" and result.summary == "now fixed"
    assert [d["ok"] for d in kinds(events, "final_check")] == [False, True]
    assert kinds(events, "auto_check")[0]["source"] == "detected"
    assert (ctx.workspace / "calc.py").read_text() == FIXED


async def test_auto_check_asks_first_and_a_no_means_no_check(ctx: ToolContext) -> None:
    project(ctx)
    asked: list[ApprovalRequest] = []

    async def no(req: ApprovalRequest) -> Literal["yes", "no", "always"]:
        asked.append(req)
        return "no"

    events: list[Event] = []
    opts = HarnessOptions(mode=Mode.ASK, auto_check=True, failures_first=True, draft_first=True)
    loop, client = loop_for(ctx, [finish("done")], events, opts, approver=no)
    result = await loop.run("fix calc.py")
    assert result.status == "finished"  # as before: nothing to check with
    assert asked and "test" in asked[0].summary.lower() and sys.executable in asked[0].preview
    assert not kinds(events, "final_check") and not kinds(events, "draft")
    assert len(client.calls) == 1  # no draft request either


async def test_unattended_without_permission_skips_the_check(ctx: ToolContext) -> None:
    project(ctx)
    opts = HarnessOptions(mode=Mode.ASK, auto_check=True, draft_first=True)
    events: list[Event] = []
    loop, client = loop_for(ctx, [finish("done")], events, opts, approver=None)
    assert (await loop.run("fix")).status == "finished"
    assert not kinds(events, "auto_check") and len(client.calls) == 1


async def test_no_tests_no_extra_work(ctx: ToolContext) -> None:
    (ctx.workspace / "notes.txt").write_text("hello\n")
    events: list[Event] = []
    loop, client = loop_for(ctx, [finish("done")], events)
    assert (await loop.run("say hi")).status == "finished"
    assert len(client.calls) == 1 and not kinds(events, "draft")


# ---------------------------------------------------------------- failures first
async def test_the_first_prompt_shows_the_failing_tests(ctx: ToolContext) -> None:
    project(ctx)
    opts = HarnessOptions(mode=Mode.AUTO_EDIT, auto_check=True, failures_first=True)
    script = [*fix(BUGGY, FIXED), finish("fixed")]
    events: list[Event] = []
    loop, client = loop_for(ctx, script, events, opts)
    assert (await loop.run("fix calc.py")).status == "finished"
    first = "\n".join(m.content for m in client.calls[0])
    assert "Ran 2 tests" in first and "FAILED" in first
    assert "Before you started" in first


# ---------------------------------------------------------------- draft first
async def test_a_draft_that_passes_finishes_in_one_reply(ctx: ToolContext) -> None:
    project(ctx)
    events: list[Event] = []
    loop, client = loop_for(ctx, [draft({"calc.py": FIXED})], events)
    result = await loop.run("make the tests pass")
    assert result.status == "finished" and result.steps == 1
    assert len(client.calls) == 1
    assert (ctx.workspace / "calc.py").read_text() == FIXED
    d = kinds(events, "draft")[0]
    assert d["status"] == "passed" and d["files"] == ["calc.py"]
    assert d["before"] == "0 passed, 2 failed" and d["after"] == "2 passed, 0 failed"
    assert kinds(events, "final_check")[-1]["ok"] is True
    assert "first draft" in result.summary.lower()
    # the draft request is the raw one: every file in it
    sent = "\n".join(m.content for m in client.calls[0])
    assert BUGGY in sent and TESTS in sent


async def test_a_better_draft_is_kept_and_the_loop_goes_on_from_it(ctx: ToolContext) -> None:
    project(ctx)

    def fix_mul(messages: list[Message]) -> ModelResponse:
        text = (ctx.workspace / "calc.py").read_text()
        new = text[: text.rindex("a + b")] + "a * b\n"
        (ctx.workspace / "calc.py").write_text(new)  # stands in for an edit the model makes
        return finish("fixed mul")

    events: list[Event] = []
    loop, _ = loop_for(ctx, [draft({"calc.py": HALF}), fix_mul], events)
    result = await loop.run("make the tests pass")
    assert result.status == "finished"
    d = kinds(events, "draft")[0]
    assert d["status"] == "kept" and d["after"] == "1 passed, 1 failed"
    assert (ctx.workspace / "calc.py").read_text() == FIXED


async def test_a_worse_draft_is_thrown_away(ctx: ToolContext) -> None:
    project(ctx, calc=HALF)  # 1 of 2 passing at the start
    broken = "def add(a, b):\n    return a +\n"
    script = [
        draft({"calc.py": broken, "new_file.py": "x = 1\n"}),
        *fix(HALF, FIXED),
        finish("fixed"),
    ]
    events: list[Event] = []
    loop, client = loop_for(ctx, script, events)
    result = await loop.run("make the tests pass")
    assert result.status == "finished"
    d = kinds(events, "draft")[0]
    assert d["status"] == "discarded"
    assert not (ctx.workspace / "new_file.py").exists()
    later = "\n".join(m.content for m in client.calls[1])
    assert "first draft" in later.lower() and "unchanged" in later.lower()


async def test_an_unusable_draft_reply_changes_nothing(ctx: ToolContext) -> None:
    project(ctx)
    script = [
        text_response("I would change the minus to a plus."),
        *fix(BUGGY, FIXED),
        finish("fixed"),
    ]
    events: list[Event] = []
    loop, _ = loop_for(ctx, script, events)
    assert (await loop.run("fix")).status == "finished"
    assert kinds(events, "draft")[0]["status"] == "unusable"
    assert (ctx.workspace / "calc.py").read_text() == FIXED


async def test_a_draft_cannot_write_outside_or_edit_the_tests_unseen(ctx: ToolContext) -> None:
    project(ctx)
    evil = {"../escape.txt": "x", "calc.py": FIXED}
    events: list[Event] = []
    loop, _ = loop_for(ctx, [draft(evil)], events)
    await loop.run("fix")
    assert not (ctx.workspace.parent / "escape.txt").exists()


async def test_in_ask_mode_the_draft_is_shown_as_a_diff_and_can_be_refused(
    ctx: ToolContext,
) -> None:
    project(ctx)
    asked: list[ApprovalRequest] = []

    async def tests_yes_writes_no(req: ApprovalRequest) -> Literal["yes", "no", "always"]:
        asked.append(req)
        return "yes" if req.risk == "exec" else "no"

    opts = HarnessOptions(mode=Mode.ASK, auto_check=True, draft_first=True)
    script = [draft({"calc.py": FIXED}), *(finish("gave up", f"f{i}") for i in range(3))]
    events: list[Event] = []
    loop, _ = loop_for(ctx, script, events, opts, approver=tests_yes_writes_no)
    result = await loop.run("fix")
    assert result.status == "stuck"  # the tests never passed, so no finish was accepted
    assert (ctx.workspace / "calc.py").read_text() == BUGGY
    writes = [r for r in asked if r.risk == "write"]
    assert writes and "+    return a + b" in writes[0].preview
    assert kinds(events, "draft")[0]["status"] == "refused"


async def test_an_explicit_check_is_used_for_the_draft(ctx: ToolContext) -> None:
    (ctx.workspace / "out.txt").write_text("no\n")
    check = f"\"{sys.executable}\" -c \"import sys; sys.exit(open('out.txt').read() != 'yes\\n')\""
    events: list[Event] = []
    opts = HarnessOptions(mode=Mode.AUTO_EDIT, draft_first=True)
    loop, client = loop_for(ctx, [draft({"out.txt": "yes\n"})], events, opts, check=check)
    result = await loop.run("make out.txt say yes")
    assert result.status == "finished" and len(client.calls) == 1
    assert kinds(events, "auto_check")[0]["source"] == "given"


# ---------------------------------------------------------------- the switches stay off by default
async def test_defaults_are_unchanged(ctx: ToolContext) -> None:
    project(ctx)
    events: list[Event] = []
    loop, client = loop_for(ctx, [finish("done")], events, HarnessOptions(mode=Mode.AUTO_EDIT))
    assert (await loop.run("fix")).status == "finished"
    assert len(client.calls) == 1 and not kinds(events, "final_check")


@pytest.mark.parametrize("plain", [True, False])
def test_the_draft_and_check_lines_are_shown(plain: bool) -> None:
    from pablo.ui.observer import ConsoleUI
    from pablo.ui.selftest import make_test_console

    console, out = make_test_console(100, "dark", plain)
    ui = ConsoleUI(console)
    ui(Event("auto_check", {"command": "python -m unittest -q [x]", "source": "detected"}))
    data = {
        "status": "kept", "files": ["calc.py"], "before": "0 passed, 2 failed",
        "after": "1 passed, 1 failed", "command": "python -m unittest -q",
    }  # fmt: skip
    ui(Event("draft", data))
    text = " ".join(re.sub(r"\x1b\[[0-9;]*m", "", out.getvalue()).split())
    assert "python -m unittest -q [x]" in text
    assert "first draft" in text and "0 passed, 2 failed" in text and "1 passed, 1 failed" in text
    assert "calc.py" in text


# ---------------------------------------------------------------- requests not about the tests
def test_which_requests_must_make_the_tests_pass() -> None:
    from pablo.runtime.verify import wants_passing

    for text in ("fix calc.py", "make the tests pass", "the build fails", "fix the bug in x"):
        assert wants_passing(text), text
    for text in ("explain calc.py", "add a docstring to add()", "what does this project do"):
        assert not wants_passing(text), text


async def test_a_question_can_finish_while_old_failures_remain(ctx: ToolContext) -> None:
    project(ctx)
    events: list[Event] = []
    loop, client = loop_for(ctx, [finish("add() subtracts; mul() adds.")], events)
    result = await loop.run("explain calc.py")
    assert result.status == "finished"
    assert len(client.calls) == 1 and not kinds(events, "draft")  # no draft for a question
    assert kinds(events, "final_check")[-1]["ok"] is True  # not worse than at the start


async def test_but_it_may_not_make_them_worse(ctx: ToolContext) -> None:
    project(ctx, calc=HALF)  # 1 of 2 passing
    script = [*fix(HALF, BUGGY), finish("added a docstring", "f1"), *fix(BUGGY, HALF),
              finish("put it back", "f2")]  # fmt: skip
    events: list[Event] = []
    loop, _ = loop_for(ctx, script, events)
    result = await loop.run("add a docstring to add()")
    assert result.status == "finished" and result.summary == "put it back"
    assert [d["ok"] for d in kinds(events, "final_check")] == [False, True]


@pytest.mark.parametrize("verify", [True, False])
def test_the_cli_switch_sets_all_three(verify: bool, workspace: Path) -> None:
    import pablo.cli as cli

    session = cli.build_session(
        workspace=workspace, model="m", endpoint="http://127.0.0.1:9/v1", profile=None,
        profiles_file=None, context=8192, mode=Mode.AUTO_EDIT, max_steps=10, interactive=False,
        snapshots=False, resume=None, verify=verify,
    )  # fmt: skip
    opts = session.options
    assert opts.auto_check is opts.failures_first is opts.draft_first is verify
