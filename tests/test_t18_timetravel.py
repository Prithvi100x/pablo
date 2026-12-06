from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest

from pablo.harness import HarnessOptions, make_loop
from pablo.memory.session import SessionStore, load_events, restore_state
from pablo.memory.snapshots import SnapshotStore
from pablo.memory.timetravel import (
    cut_events,
    diff_runs,
    fork_transcript,
    snapshot_for_step,
    step_rows,
)
from pablo.models.base import ModelProfile
from pablo.models.fake import FakeModelClient, Step, tool_response
from pablo.safety.permissions import Mode
from pablo.tools.base import ToolContext

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def edit(old: str, new: str, cid: str) -> object:
    return tool_response("edit_file", {"path": "a.txt", "old": old, "new": new}, cid)


async def two_task_run(workspace: Path, snapshots: bool = True) -> tuple[SessionStore, Any]:
    """Task 1 is steps 1-3 (read, edit one->two, finish); task 2 is steps 4-5 (edit, finish)."""
    (workspace / "a.txt").write_text("one\n")
    store = SessionStore(workspace / ".pablo", "r_20260101_000000_aaaa")
    script: list[Step] = [
        tool_response("read_file", {"path": "a.txt"}, "c1"),
        edit("one", "two", "c2"),  # type: ignore[list-item]
        tool_response("finish", {"summary": "first done"}, "c3"),
        edit("two", "three", "c4"),  # type: ignore[list-item]
        tool_response("finish", {"summary": "second done"}, "c5"),
    ]
    loop = make_loop(
        FakeModelClient(script, ModelProfile("fake", "http://x/v1", "m", context_window=8192)),
        ToolContext.create(workspace),
        options=HarnessOptions(mode=Mode.AUTO_EDIT),
        observers=[store],
        snapshots=SnapshotStore(workspace) if snapshots else None,
        run_id=store.run_id,
    )
    await loop.run("change one to two")
    await loop.run("now change two to three")
    return store, loop


def synthetic() -> list[dict[str, Any]]:
    return [
        {"type": "meta"},
        {"type": "user", "text": "t1"},
        {"type": "turn", "step": 1, "messages": []},
        {"type": "step", "step_id": 1},
        {"type": "snapshot", "label": "before: t1", "hash": "base111", "step": 2},
        {"type": "turn", "step": 2, "messages": []},
        {"type": "snapshot", "label": "step 2", "hash": "aaaa222", "step": 2},
        {"type": "step", "step_id": 2},
        {"type": "done", "status": "finished"},
        {"type": "user", "text": "t2"},
        {"type": "summary", "text": "s", "upto": 1},
        {"type": "turn", "step": 3, "messages": []},
        {"type": "snapshot", "label": "step 3", "hash": "bbbb333", "step": 3},
        {"type": "step", "step_id": 3},
    ]


def test_cut_events_drops_the_next_requests_beginning() -> None:
    kept = cut_events(synthetic(), 2)
    assert [e["type"] for e in kept][-1] == "done"  # no dangling user or summary
    assert not any(e.get("step", 0) > 2 or e.get("step_id", 0) > 2 for e in kept)
    mid = cut_events(synthetic(), 1)
    assert [e["type"] for e in mid][-1] == "step" and len(mid) == 4
    assert len(cut_events(synthetic(), 99)) == len(synthetic())


def test_snapshot_for_step_rules() -> None:
    events = synthetic()
    assert snapshot_for_step(events, 1) == "base111"  # before the first change
    assert snapshot_for_step(events, 2) == "aaaa222"
    assert snapshot_for_step(events, 2.5) == "aaaa222"  # type: ignore[arg-type]
    assert snapshot_for_step(events, 3) == "bbbb333"
    assert snapshot_for_step([{"type": "user", "text": "x"}], 1) is None


async def test_restore_state_up_to_a_step(workspace: Path) -> None:
    store, loop = await two_task_run(workspace, snapshots=False)
    events = load_events(store.path)
    full = restore_state(events)
    assert len(full.history) == len(loop.state.history)
    first = restore_state(events, upto_step=3)
    assert [m.content for m in first.messages() if m.role == "user"][0] == "change one to two"
    assert "now change two to three" not in [m.content for m in first.messages()]
    assert first.steps[-1] == 3
    mid = restore_state(events, upto_step=2)
    assert mid.steps[-1] == 2 and len(mid.history) < len(first.history)
    assert [r.step for r in step_rows(events)] == [1, 2, 3, 4, 5]


@needs_git
async def test_rewind_workspace_to_any_step(workspace: Path) -> None:
    store, _ = await two_task_run(workspace)
    events = load_events(store.path)
    snaps = SnapshotStore(workspace)
    assert (workspace / "a.txt").read_text() == "three\n"
    for step, expected in ((1, "one\n"), (3, "two\n"), (5, "three\n"), (2, "two\n")):
        ref = snapshot_for_step(events, step)
        assert ref and snaps.restore(ref)
        assert (workspace / "a.txt").read_text() == expected, step


@needs_git
async def test_fork_continues_from_a_step_with_a_new_model(workspace: Path) -> None:
    store, _ = await two_task_run(workspace)
    events = load_events(store.path)
    forked = fork_transcript(
        workspace / ".pablo",
        events,
        store.run_id,
        3,
        note="try again",
        new_run_id="r_20260102_000000_bbbb",
    )
    new_events = load_events(forked.path)
    assert new_events[0]["forked_from"] == store.run_id and new_events[0]["forked_at_step"] == 3
    assert not any(e["type"] == "done" for e in new_events)
    state = restore_state(new_events)
    assert [m.content for m in state.messages() if m.role == "user"] == ["change one to two"]

    ref = snapshot_for_step(events, 3)
    assert ref and SnapshotStore(workspace).restore(ref)  # workspace goes back as well
    script: list[Step] = [
        edit("two", "FORK", "k1"),
        tool_response("finish", {"summary": "alt"}, "k2"),
    ]  # type: ignore[list-item]
    loop = make_loop(
        FakeModelClient(
            script, ModelProfile("other-model", "http://x/v1", "m", context_window=8192)
        ),
        ToolContext.create(workspace),
        options=HarnessOptions(mode=Mode.AUTO_EDIT),
        observers=[forked],
        state=state,
        run_id=forked.run_id,
        first_step=4,
    )
    ctx_read = tool_response("read_file", {"path": "a.txt"}, "k0")
    loop.client._script.insert(0, ctx_read)  # type: ignore[attr-defined]
    result = await loop.run("do the second change differently")
    assert result.status == "finished" and (workspace / "a.txt").read_text() == "FORK\n"
    assert load_events(forked.path)[-1]["status"] == "finished"
    assert [r.step for r in step_rows(load_events(forked.path))][:4] == [1, 2, 3, 4]


async def test_diff_runs_finds_where_two_runs_diverge(workspace: Path) -> None:
    a, _ = await two_task_run(workspace, snapshots=False)
    (workspace / "a.txt").write_text("one\n")
    b_store = SessionStore(workspace / ".pablo", "r_20260101_000000_bbbb")
    script: list[Step] = [
        tool_response("read_file", {"path": "a.txt"}, "c1"),
        edit("one", "UNO", "c2"),  # type: ignore[list-item]
        tool_response("finish", {"summary": "first done"}, "c3"),
    ]
    loop = make_loop(
        FakeModelClient(script, ModelProfile("other", "http://x/v1", "m", context_window=8192)),
        ToolContext.create(workspace),
        options=HarnessOptions(mode=Mode.AUTO_EDIT),
        observers=[b_store],
        run_id=b_store.run_id,
    )
    await loop.run("change one to two")
    rows, first = diff_runs(load_events(a.path), load_events(b_store.path))
    assert first == 2 and [r.same for r in rows][:3] == [True, False, True]
    assert rows[3].b == "(run ended)" and not rows[3].same
    same_rows, none = diff_runs(load_events(a.path), load_events(a.path))
    assert none is None and all(r.same for r in same_rows)
