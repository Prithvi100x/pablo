"""`pablo check`: confirms your installation works, and optionally that your real model does.

The offline checks run the real tools, loop, context engine, sessions, snapshots and team mode
against a scripted fake model, so they need no AI model and no network.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

import httpx

from pablo.agents.orchestrator import Orchestrator
from pablo.agents.receipts import load_receipts
from pablo.calibrate.probes import TOOL_CASES, needle_probe, tool_probe
from pablo.evals.runner import auto_yes
from pablo.harness import HarnessOptions, make_loop
from pablo.memory.session import SessionStore, load_events, restore_state
from pablo.memory.snapshots import SnapshotStore
from pablo.models.base import ModelClient, ModelProfile
from pablo.models.fake import FakeModelClient, Step, text_response, tool_response
from pablo.platform.procs import run_argv
from pablo.runtime.loop import Event
from pablo.safety.env import build_child_env
from pablo.safety.permissions import Mode, PermissionEngine
from pablo.tools.base import ToolContext
from pablo.tools.defaults import build_default_registry

OK, FAIL, SKIP, WARN = "ok", "fail", "skip", "warn"


@dataclass
class CheckResult:
    name: str
    status: str  # ok | fail | skip | warn
    detail: str = ""
    tip: str = ""


class Skip(Exception):
    pass


class Warn(Exception):
    pass


Check = Callable[[Path], Awaitable[str]]


def _expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _fake(profile_window: int = 8192) -> ModelProfile:
    return ModelProfile("selfcheck", "http://fake/v1", "fake", context_window=profile_window)


# ------------------------------------------------------------------ offline checks
async def check_python(tmp: Path) -> str:
    _expect(sys.version_info >= (3, 11), f"Python {sys.version.split()[0]} is too old; need 3.11+")
    return f"Python {sys.version.split()[0]} on {sys.platform}"


async def check_tools(tmp: Path) -> str:
    ctx, reg = ToolContext.create(tmp), build_default_registry()
    made = await reg.run("write_file", {"path": "notes/a.txt", "content": "hello\nworld\n"}, ctx)
    _expect(made.ok, made.render())
    read = await reg.run("read_file", {"path": "notes/a.txt"}, ctx)
    _expect(read.ok and "world" in read.output, "read_file did not return the file")
    edit = await reg.run("edit_file", {"path": "notes/a.txt", "old": "world", "new": "pablo"}, ctx)
    _expect(edit.ok and (tmp / "notes" / "a.txt").read_text() == "hello\npablo\n", edit.render())
    listing = await reg.run("list_dir", {"path": "notes"}, ctx)
    _expect("a.txt" in listing.output, "list_dir did not show the file")
    return "write, read, edit and list files"


async def check_jail(tmp: Path) -> str:
    ctx, reg = ToolContext.create(tmp), build_default_registry()
    escape = await reg.run("read_file", {"path": "../outside.txt"}, ctx)
    _expect(
        escape.error_code is not None and "OUTSIDE" in escape.error_code.value, "escape allowed"
    )
    secret = await reg.run("read_file", {"path": ".env"}, ctx)
    _expect(
        secret.error_code is not None and "PERMISSION" in secret.error_code.value, ".env readable"
    )
    return "'..' escapes and secret files are blocked"


async def check_permissions(tmp: Path) -> str:
    ctx, reg = ToolContext.create(tmp), build_default_registry()
    engine = PermissionEngine(Mode.ASK, ctx.jail, ctx.shell.name)
    from pablo.tools.shell import RunCommand, RunCommandArgs

    def verdict(cmd: str) -> str:
        return engine.check(RunCommand(), RunCommandArgs(command=cmd)).kind

    _expect(verdict("git status") == "allow", "git status should be automatic")
    _expect(verdict("ls && rm x") == "ask", "chained delete should need approval")
    _expect(verdict("sudo ls") == "deny", "sudo should be refused")
    write = reg.get("write_file")
    _expect(write is not None, "write_file missing")
    return "reads automatic, changes need approval, dangerous commands refused"


async def check_process(tmp: Path) -> str:
    started = time.monotonic()
    result = run_argv(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        cwd=tmp, env=build_child_env(), timeout=1,
    )  # fmt: skip
    took = time.monotonic() - started
    _expect(result.timed_out and took < 10, "a hung command was not stopped")
    return f"a hung command was stopped after {took:.1f}s"


async def check_shell(tmp: Path) -> str:
    ctx, reg = ToolContext.create(tmp), build_default_registry()
    out = await reg.run("run_command", {"command": "echo pablo-ok"}, ctx)
    _expect(out.ok and "pablo-ok" in out.output, out.render())
    leak = await reg.run(
        "run_command", {"command": "echo sk-ant-abcdefghijklmnopqrstuvwxyz1234"}, ctx
    )
    _expect(
        "[REDACTED]" in leak.output and "abcdefghijklmnop" not in leak.output, "secret not redacted"
    )
    return f"{ctx.shell.name} runs commands; key-shaped secrets are redacted"


async def check_loop(tmp: Path) -> str:
    (tmp / "a.txt").write_text("one\n")
    script: list[Step] = [
        tool_response("read_file", {"path": "a.txt"}, "c1"),
        tool_response("edit_file", {"path": "a.txt", "old": "one", "new": "two"}, "c2"),
        tool_response("finish", {"summary": "changed one to two"}, "c3"),
    ]
    loop = make_loop(
        FakeModelClient(script, _fake()),
        ToolContext.create(tmp),
        options=HarnessOptions(mode=Mode.AUTO_EDIT),
    )
    result = await loop.run("change one to two in a.txt")
    _expect(result.status == "finished" and (tmp / "a.txt").read_text() == "two\n", result.summary)
    return f"agent loop finished a 3-step task in {result.steps} steps"


async def check_context(tmp: Path) -> str:
    for i in range(30):
        (tmp / f"f{i}.txt").write_text("a line of text\n" * 60)
    script: list[Step] = [
        tool_response("read_file", {"path": f"f{i}.txt"}, f"c{i}") for i in range(29)
    ]
    script.append(tool_response("finish", {"summary": "ok"}, "f"))
    events: list[Event] = []
    loop = make_loop(
        FakeModelClient(script, _fake(4096)),
        ToolContext.create(tmp),
        options=HarnessOptions(max_steps=60),
        observers=[events.append],
    )
    result = await loop.run("read every file")
    sizes = [e.data["manifest"] for e in events if e.kind == "context"]
    _expect(result.status == "finished", result.summary)
    _expect(all(m.total_tokens <= m.usable for m in sizes), "prompt exceeded the budget")
    _expect(loop.state.summarized_upto > 0, "old steps were never summarized")
    return f"30 steps stayed inside a 4096-token window (peak {max(m.total_tokens for m in sizes)})"


async def check_session(tmp: Path) -> str:
    store = SessionStore(tmp / ".pablo")
    loop = make_loop(
        FakeModelClient([text_response("hello there")], _fake()),
        ToolContext.create(tmp),
        observers=[store],
    )
    await loop.run("say hello")
    restored = restore_state(load_events(store.path))
    _expect([m.content for m in restored.messages()] == [m.content for m in loop.state.messages()],
            "restored conversation differs")  # fmt: skip
    return "conversation saved to disk and restored identically"


async def check_snapshots(tmp: Path) -> str:
    if shutil.which("git") is None:
        raise Skip("git is not installed")
    (tmp / "a.txt").write_text("original\n")
    snaps = SnapshotStore(tmp)
    ref = snaps.take("start")
    _expect(ref is not None, f"snapshot failed: {snaps.last_error}")
    (tmp / "a.txt").write_text("changed\n")
    (tmp / "new.txt").write_text("x\n")
    _expect(bool(ref) and snaps.restore(ref or ""), "restore failed")
    _expect(
        (tmp / "a.txt").read_text() == "original\n" and not (tmp / "new.txt").exists(), "not undone"
    )
    return "undo restored a changed file and removed a new one"


async def check_team(tmp: Path) -> str:
    ctx = ToolContext.create(tmp)
    script: list[Step] = [
        text_response("this is not a plan"),  # a bad plan falls back to one task
        tool_response("write_file", {"path": "out.txt", "content": "done\n"}, "w"),
        tool_response("finish", {"summary": "wrote out.txt"}, "f"),
    ]
    orch = Orchestrator(
        FakeModelClient(script, _fake()),
        ctx,
        options=HarnessOptions(mode=Mode.AUTO_EDIT),
        permissions=PermissionEngine(Mode.AUTO_EDIT, ctx.jail, ctx.shell.name),
        approver=auto_yes,
        state_dir=tmp / ".pablo",
        run_id="r_check",
        global_check="exit 0",
    )
    result = await orch.run("write out.txt")
    _expect(result.status == "finished", result.summary)
    receipts = load_receipts(tmp / ".pablo")
    _expect(bool(receipts) and receipts[0]["verdict"]["verified"], "no verified receipt written")
    return "planner fallback, worker, command-verified check and proof receipt"


async def check_parallel(tmp: Path) -> str:
    """Two independent subtasks at once, then both engines' sandbox path with Pablo alone."""
    import json

    from pablo.agents.sandbox import Sandbox
    from pablo.models.base import Message, ModelResponse

    ctx = ToolContext.create(tmp)
    plan = {
        "tasks": [
            {"id": "t1", "title": "make a.txt", "depends_on": []},
            {"id": "t2", "title": "make b.txt", "depends_on": []},
        ]
    }

    def route(messages: list[Message]) -> ModelResponse:
        title = messages[0].content.split("SUBTASK: make ", 1)[1].split()[0]
        if any(m.role == "tool" for m in messages):
            return tool_response("finish", {"summary": f"wrote {title}"}, f"f-{title}")
        return tool_response("write_file", {"path": title, "content": "x\n"}, f"w-{title}")

    script: list[Step] = [text_response(json.dumps(plan)), route, route, route, route]
    orch = Orchestrator(
        FakeModelClient(script, _fake()), ctx, options=HarnessOptions(mode=Mode.AUTO_EDIT),
        permissions=PermissionEngine(Mode.AUTO_EDIT, ctx.jail, ctx.shell.name),
        approver=auto_yes, parallel=2,
    )  # fmt: skip
    result = await orch.run("make two files")
    _expect(result.status == "finished", result.summary)
    _expect((tmp / "a.txt").exists() and (tmp / "b.txt").exists(), "parallel files missing")
    box = Sandbox.create(tmp, "check")
    (box.root / "a.txt").write_text("changed\n")
    applied = await box.apply_to(ctx, orch.permissions, None)
    box.cleanup()
    _expect(applied.applied == ["a.txt"], f"sandbox apply: {applied}")
    _expect((tmp / "a.txt").read_text() == "changed\n", "sandbox change not applied")
    return "2 independent subtasks scheduled together; sandbox changes applied via permissions"


async def check_ui(tmp: Path) -> str:
    from pablo.ui.selftest import render_matrix

    count, problems = render_matrix()
    _expect(not problems, "; ".join(problems[:3]))
    enc = (getattr(sys.stdout, "encoding", None) or "unknown").lower()
    return (
        f"{count} screen layouts fit (60/80/120 columns; dark, light, mono, plain); terminal {enc}"
    )


OFFLINE: list[tuple[str, Check]] = [
    ("Python version", check_python),
    ("Tools: write, read, edit, list", check_tools),
    ("Path jail and secret-file protection", check_jail),
    ("Permission rules", check_permissions),
    ("Hung commands are stopped", check_process),
    ("Shell commands and secret redaction", check_shell),
    ("Agent loop completes a task", check_loop),
    ("Context engine in a small window", check_context),
    ("Sessions save and restore", check_session),
    ("Undo snapshots (needs git)", check_snapshots),
    ("Team mode with proof receipt", check_team),
    ("Parallel subtasks and sandboxes", check_parallel),
    ("Terminal screens fit every width and theme", check_ui),
]


async def run_offline_checks() -> list[CheckResult]:
    results = []
    for name, fn in OFFLINE:
        with tempfile.TemporaryDirectory(prefix="pablo-check-") as raw:
            workspace = Path(raw).resolve() / "ws"
            workspace.mkdir()
            results.append(await _run(name, fn, workspace))
    return results


async def _run(name: str, fn: Check, workspace: Path) -> CheckResult:
    try:
        return CheckResult(name, OK, await fn(workspace))
    except Skip as exc:
        return CheckResult(name, SKIP, str(exc))
    except Warn as exc:
        return CheckResult(name, WARN, str(exc))
    except Exception as exc:
        return CheckResult(name, FAIL, f"{type(exc).__name__}: {exc}"[:300])


# ------------------------------------------------------------------ live checks
OLLAMA_CONTEXT_TIP = (
    "Ollama defaults to a small context window. In the Ollama app set Settings > Context length "
    "to 16384 or more, or start it with: OLLAMA_CONTEXT_LENGTH=16384 ollama serve"
)


async def run_live_checks(
    profile: ModelProfile, make_client: Callable[[ModelProfile], ModelClient]
) -> list[CheckResult]:
    results: list[CheckResult] = []
    names: list[str] = []
    url = profile.endpoint.rstrip("/") + "/models"
    try:
        async with httpx.AsyncClient(timeout=4.0) as http:
            resp = await http.get(url)
            resp.raise_for_status()
            names = [m.get("id", "") for m in resp.json().get("data", []) if isinstance(m, dict)]
        results.append(CheckResult("Model server reachable", OK, profile.endpoint))
    except (httpx.HTTPError, ValueError, AttributeError) as exc:
        results.append(
            CheckResult(
                "Model server reachable",
                FAIL,
                f"{type(exc).__name__} at {profile.endpoint}",
                "Open the Ollama app (or run: ollama serve), then run this check again.",
            )  # fmt: skip
        )
        return results
    installed = profile.model in names or f"{profile.model}:latest" in names
    results.append(
        CheckResult(
            "Model is installed",
            OK if installed else FAIL,
            profile.model
            if installed
            else f"'{profile.model}' not found; installed: {', '.join(names) or 'none'}",
            "" if installed else f"Run: ollama pull {profile.model}",
        )
    )
    if not installed:
        return results

    client = make_client(profile)
    try:
        started = time.monotonic()
        from pablo.models.base import Message

        reply = await client.complete([Message("user", "Reply with just the word: pong")])
        took = time.monotonic() - started
        results.append(
            CheckResult(
                "Model answers",
                OK if reply.text.strip() else FAIL,
                f"replied in {took:.1f}s ({reply.usage.completion_tokens} tokens)",
                "The first reply is slow while the model loads; run the check again."
                if took > 20
                else "",
            )
        )
        proto = profile.tool_protocol
        good, _, why = await tool_probe(client, proto, TOOL_CASES[1])
        results.append(
            CheckResult(
                f"Tool calling ({proto} mode)",
                OK if good else FAIL,
                "called read_file correctly" if good else why,
                ""
                if good
                else f"Try: --protocol json  (or run: pablo calibrate --model {profile.model})",
            )
        )
        import random

        fits = await needle_probe(client, 3500, 0.1, random.Random(3))
        results.append(
            CheckResult(
                "Context window (3.5k tokens)",
                OK if fits else WARN,
                "the model remembered a fact from the start of a long prompt"
                if fits
                else "the model lost a fact: the server is probably cutting the prompt short",
                "" if fits else OLLAMA_CONTEXT_TIP,
            )
        )
        results.append(await _live_task(client, profile))
    except Exception as exc:
        results.append(CheckResult("Live checks", FAIL, f"{type(exc).__name__}: {exc}"[:300]))
    finally:
        aclose = getattr(client, "aclose", None)
        if aclose is not None:
            await aclose()
    return results


async def _live_task(client: ModelClient, profile: ModelProfile) -> CheckResult:
    name = "Real task: create a file"
    with tempfile.TemporaryDirectory(prefix="pablo-check-") as raw:
        workspace = Path(raw).resolve() / "ws"
        workspace.mkdir()
        loop = make_loop(
            client,
            ToolContext.create(workspace),
            options=HarnessOptions(mode=Mode.AUTO_EDIT, max_steps=8),
            approver=auto_yes,
        )
        started = time.monotonic()
        result = await loop.run("Create a file named hello.txt containing exactly the word: pablo")
        took = time.monotonic() - started
        target = workspace / "hello.txt"
        content = target.read_text(encoding="utf-8").strip().lower() if target.exists() else ""
    if content == "pablo":
        return CheckResult(name, OK, f"done in {result.steps} steps, {took:.0f}s")
    return CheckResult(
        name, FAIL,
        f"{result.status} after {result.steps} steps; hello.txt contained {content!r}",
        f"Run: pablo calibrate --model {profile.model}  (finds the settings this model needs)",
    )  # fmt: skip
