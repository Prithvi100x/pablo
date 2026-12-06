from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from pablo.memory.session import (
    SessionStore,
    find_session,
    list_sessions,
    load_events,
    message_to_dict,
    restore_state,
)
from pablo.memory.snapshots import SnapshotStore
from pablo.models.base import ModelProfile
from pablo.models.fake import FakeModelClient, Step, text_response, tool_response
from pablo.runtime.loop import AgentLoop
from pablo.safety.permissions import Mode, PermissionEngine
from pablo.tools.base import ToolContext
from pablo.tools.defaults import build_default_registry

HAS_GIT = shutil.which("git") is not None
needs_git = pytest.mark.skipif(not HAS_GIT, reason="git not installed")


def loop_with(
    ctx: ToolContext, script: list[Step], store: SessionStore | None = None, **kwargs: object
) -> tuple[AgentLoop, FakeModelClient]:
    client = FakeModelClient(script, ModelProfile("fake", "http://fake/v1", "fake"))
    loop = AgentLoop(
        client,
        build_default_registry(),
        ctx,
        system_prompt="SYSTEM",
        observers=[store] if store else [],
        **kwargs,  # type: ignore[arg-type]
    )
    return loop, client


def finish() -> object:
    return tool_response("finish", {"summary": "done"}, "f")


# ---------- sessions ----------
async def test_transcript_has_all_record_types(ctx: ToolContext, workspace: Path) -> None:
    (workspace / "a.txt").write_text("hi\n")
    store = SessionStore(workspace / ".pablo")
    store.write_meta(model="fake", mode="ask")
    loop, _ = loop_with(
        ctx,
        [tool_response("read_file", {"path": "a.txt"}, "c1"), finish()],
        store,  # type: ignore[list-item]
    )
    await loop.run("look at a.txt")
    records = [json.loads(line) for line in store.path.read_text(encoding="utf-8").splitlines()]
    kinds = [r["type"] for r in records]
    assert kinds[0] == "meta" and kinds[1] == "user" and kinds[-1] == "done"
    assert kinds.count("step") == 2 and kinds.count("turn") == 2
    step = next(r for r in records if r["type"] == "step")
    for key in (
        "step_id",
        "run_id",
        "role",
        "model",
        "request_tokens",
        "latency_ms",
        "tool_calls",
        "ts",
    ):
        assert key in step
    assert records[-1]["status"] == "finished"


async def test_resume_rebuilds_identical_history(ctx: ToolContext, workspace: Path) -> None:
    (workspace / "a.txt").write_text("hi\n")
    store = SessionStore(workspace / ".pablo")
    loop, _ = loop_with(
        ctx,
        [tool_response("read_file", {"path": "a.txt"}, "c1"), finish()],
        store,  # type: ignore[list-item]
    )
    await loop.run("look at a.txt")
    restored = restore_state(load_events(store.path))
    assert [message_to_dict(m) for m in restored.messages()] == [
        message_to_dict(m) for m in loop.state.messages()
    ]


async def test_resumed_run_sees_old_history(ctx: ToolContext, workspace: Path) -> None:
    store = SessionStore(workspace / ".pablo")
    loop, _ = loop_with(ctx, [text_response("first answer")], store)
    await loop.run("first question")

    state = restore_state(load_events(store.path))
    loop2, client2 = loop_with(ctx, [text_response("second answer")], state=state)
    await loop2.run("second question")
    seen = [m.content for m in client2.calls[0]]
    assert "first question" in seen and "first answer" in seen and "second question" in seen


async def test_transcript_redacts_secrets(ctx: ToolContext, workspace: Path) -> None:
    store = SessionStore(workspace / ".pablo")
    loop, _ = loop_with(ctx, [text_response("ok")], store)
    await loop.run("my key is sk-ant-abcdefghijklmnopqrstuvwxyz123456")
    text = store.path.read_text(encoding="utf-8")
    assert "abcdefghijklmnop" not in text and "[REDACTED]" in text


def test_partial_last_line_is_ignored(tmp_path: Path) -> None:
    path = tmp_path / "s.jsonl"
    path.write_text('{"type": "user", "text": "hi"}\n{"type": "tu', encoding="utf-8")
    assert load_events(path) == [{"type": "user", "text": "hi"}]


async def test_list_and_find_sessions(ctx: ToolContext, workspace: Path) -> None:
    state_dir = workspace / ".pablo"
    first = SessionStore(state_dir, "r_20260101_000000_aaaa")
    second = SessionStore(state_dir, "r_20260102_000000_bbbb")
    for store, text in ((first, "older task"), (second, "newer task")):
        loop, _ = loop_with(ctx, [text_response("ok")], store)
        await loop.run(text)
    infos = list_sessions(state_dir)
    assert [i.run_id for i in infos] == [second.run_id, first.run_id]
    assert infos[0].first_task == "newer task" and infos[0].status == "finished"
    assert find_session(state_dir, "last") == second.path
    assert find_session(state_dir, "r_20260101") == first.path
    assert find_session(state_dir, "r_2026") is None  # ambiguous
    assert find_session(state_dir, "nope") is None
    assert find_session(workspace / "empty", "last") is None


# ---------- snapshots ----------
@needs_git
def test_snapshot_restore_reverts_changes_deletions_and_new_files(workspace: Path) -> None:
    (workspace / ".gitignore").write_text("build/\n")
    (workspace / "a.txt").write_text("original\n")
    (workspace / "b.txt").write_text("keep me\n")
    (workspace / "build").mkdir()
    (workspace / "build" / "out.bin").write_text("ignored output")
    snaps = SnapshotStore(workspace)
    first = snaps.take("start")
    assert first

    (workspace / "a.txt").write_text("changed\n")
    (workspace / "b.txt").unlink()
    (workspace / "c.txt").write_text("brand new\n")
    (workspace / "sub").mkdir()
    (workspace / "sub" / "d.txt").write_text("nested\n")
    (workspace / "build" / "out.bin").write_text("modified ignored output")
    second = snaps.take("after changes")
    assert second and second != first

    assert snaps.restore(first)
    assert (workspace / "a.txt").read_text() == "original\n"
    assert (workspace / "b.txt").read_text() == "keep me\n"
    assert not (workspace / "c.txt").exists() and not (workspace / "sub").exists()
    assert (workspace / "build" / "out.bin").read_text() == "modified ignored output"  # untouched
    assert (workspace / ".pablo").exists()  # state dir survives

    assert snaps.restore(second)  # can also go forward again
    assert (workspace / "c.txt").read_text() == "brand new\n"
    assert not (workspace / "b.txt").exists()


@needs_git
def test_snapshot_diff_and_user_repo_untouched(workspace: Path) -> None:
    import subprocess

    subprocess.run(["git", "init", "-q"], cwd=workspace, check=True)
    (workspace / "a.txt").write_text("one\n")
    snaps = SnapshotStore(workspace)
    ref = snaps.take("base")
    assert ref
    (workspace / "a.txt").write_text("two\n")
    patch = snaps.diff(ref)
    assert "-one" in patch and "+two" in patch
    log = subprocess.run(["git", "log"], cwd=workspace, capture_output=True, text=True)
    assert "pablo" not in log.stdout  # the user's own repo has no pablo commits
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=workspace, capture_output=True, text=True
    )
    assert ".pablo" not in status.stdout  # state folder ignores itself; nothing staged
    assert "A " not in status.stdout


@needs_git
def test_snapshot_rejects_bad_refs(workspace: Path) -> None:
    snaps = SnapshotStore(workspace)
    snaps.take("x")
    assert snaps.restore("--help") is False and snaps.restore("zzzz") is False
    assert snaps.diff("; rm -rf /") == ""


def test_snapshots_degrade_without_git(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None)
    snaps = SnapshotStore(workspace)
    assert snaps.available is False
    assert (
        snaps.take("x") is None
        and snaps.restore("abcd1234") is False
        and snaps.diff("abcd1234") == ""
    )


@needs_git
async def test_loop_snapshots_allow_undoing_an_edit(ctx: ToolContext, workspace: Path) -> None:
    (workspace / "a.txt").write_text("one\n")
    snaps = SnapshotStore(workspace)
    script: list[Step] = [
        tool_response("read_file", {"path": "a.txt"}, "c1"),
        tool_response("edit_file", {"path": "a.txt", "old": "one", "new": "two"}, "c2"),
        tool_response("write_file", {"path": "new.txt", "content": "x\n"}, "c3"),
        finish(),  # type: ignore[list-item]
    ]
    loop, _ = loop_with(
        ctx,
        script,
        permissions=PermissionEngine(Mode.AUTO_EDIT, ctx.jail, ctx.shell.name),
        snapshots=snaps,
    )
    await loop.run("change things")
    assert (workspace / "a.txt").read_text() == "two\n" and (workspace / "new.txt").exists()
    baseline = loop.state.baseline_snapshot
    assert baseline
    assert snaps.restore(baseline)  # this is what /undo does
    assert (workspace / "a.txt").read_text() == "one\n" and not (workspace / "new.txt").exists()


async def test_state_folder_ignores_itself_so_transcripts_are_never_committed(
    ctx: ToolContext, workspace: Path
) -> None:
    store = SessionStore(workspace / ".pablo")
    loop, _ = loop_with(ctx, [text_response("ok")], store)
    await loop.run("task")
    marker = workspace / ".pablo" / ".gitignore"
    assert marker.read_text(encoding="utf-8").splitlines()[-1] == "*"


@needs_git
def test_user_repo_does_not_see_pablo_state(workspace: Path) -> None:
    import subprocess

    subprocess.run(["git", "init", "-q"], cwd=workspace, check=True)
    (workspace / "a.txt").write_text("x\n")
    SnapshotStore(workspace).take("base")
    SessionStore(workspace / ".pablo").append({"type": "user", "text": "secret-ish"})
    status = subprocess.run(
        ["git", "status", "--porcelain", "-uall"], cwd=workspace, capture_output=True, text=True
    ).stdout
    assert "a.txt" in status and ".pablo" not in status
