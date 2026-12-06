from __future__ import annotations

import json
from pathlib import Path

import pytest
from helpers import assert_pairs_valid

from pablo.context.builder import ContextBuilder, ContextManifest
from pablo.context.compaction import Compactor, describe_group, extractive_summary
from pablo.context.repomap import RepoMap
from pablo.context.truncate import fit_tokens
from pablo.harness import HarnessOptions, make_loop
from pablo.memory.notes import NotesStore
from pablo.memory.session import SessionStore, load_events, restore_state
from pablo.models.base import Message, ModelProfile, ToolCall
from pablo.models.fake import FakeModelClient, Step, text_response, tool_response
from pablo.runtime.loop import Event
from pablo.runtime.state import AgentState
from pablo.safety.permissions import Mode
from pablo.tools.base import ToolContext, ToolRegistry

count = lambda text: max(1, len(text) // 4)  # noqa: E731


def profile(window: int = 4096) -> ModelProfile:
    return ModelProfile("small", "http://x/v1", "m", context_window=window)


def builder(window: int = 4096, **kwargs: object) -> ContextBuilder:
    return ContextBuilder(profile(window), count, "You are PABLO. " * 20, [], **kwargs)  # type: ignore[arg-type]


def add_turn(state: AgentState, step: int, size: int = 200, name: str = "read_file") -> None:
    call = ToolCall(f"c{step}", name, {"path": f"f{step}.txt"})
    state.add_group(
        [
            Message("assistant", "", tool_calls=[call]),
            Message("tool", f"result {step}\n" + "x" * size, tool_call_id=call.id),
        ],
        step,
    )


# ---------- builder ----------
def test_fresh_state_has_system_and_task() -> None:
    state = AgentState()
    state.add_user("fix the bug")
    messages, manifest = builder().build(state, 1)
    assert [m.role for m in messages] == ["system", "user"]
    assert {i.slot for i in manifest.items} >= {"system", "task"}
    assert manifest.total_tokens <= manifest.usable and not manifest.over_budget


def test_tool_calls_are_never_split_from_results_under_pressure() -> None:
    state = AgentState()
    state.add_user("task")
    for step in range(1, 40):
        add_turn(state, step, size=900)
    messages, manifest = builder(4096).build(state, 40)
    assert_pairs_valid(messages)
    assert messages[1].role == "user"
    assert manifest.dropped and manifest.total_tokens <= manifest.usable


@pytest.mark.parametrize("window", [4096, 8192, 16384, 32768])
def test_budget_is_respected_for_any_window(window: int) -> None:
    state = AgentState()
    state.add_user("do the thing " * 50)
    for step in range(1, 60):
        add_turn(state, step, size=3000)
    _, manifest = builder(window).build(state, 60)
    assert manifest.total_tokens <= manifest.usable, (window, manifest.total_tokens)


def test_old_results_are_masked_but_newest_kept_fuller() -> None:
    state = AgentState()
    state.add_user("task")
    for step in range(1, 7):
        add_turn(state, step, size=6000)
    messages, _ = builder(32768).build(state, 7)
    results = [m.content for m in messages if m.role == "tool"]
    assert len(results[0]) < len(results[-1])  # oldest trimmed harder than the newest
    assert all("trimmed" in r for r in results[:3])


def test_task_is_always_kept_even_when_summarized_away() -> None:
    state = AgentState()
    state.add_user("original request")
    for step in range(1, 10):
        add_turn(state, step)
    state.summary, state.summarized_upto = "- did things", 8
    messages, _ = builder().build(state, 10)
    assert messages[1].content == "original request"
    assert "EARLIER STEPS" in messages[0].content and "did things" in messages[0].content


def test_newest_group_is_kept_even_if_huge() -> None:
    state = AgentState()
    state.add_user("task")
    add_turn(state, 1, size=400_000)
    messages, manifest = builder(4096).build(state, 2)
    assert any(m.role == "tool" for m in messages) and manifest.total_tokens <= manifest.usable


def test_notes_repo_and_pins_reach_the_system_message(workspace: Path) -> None:
    notes = NotesStore(workspace / ".pablo")
    notes.add("tests run with pytest -x")
    notes.add("never touch vendor/", pinned=True)
    (workspace / "app.py").write_text("def login_user():\n    pass\n")
    state = AgentState()
    state.add_user("fix login_user in app.py")
    messages, manifest = builder(8192, notes=notes, repo=RepoMap(workspace)).build(state, 1)
    system = messages[0].content
    assert "never touch vendor/" in system and "pytest -x" in system
    assert system.index("never touch vendor/") < system.index("pytest -x")  # pinned first
    assert "app.py" in system and "def login_user" in system
    assert {"notes", "repo"} <= {i.slot for i in manifest.items}


def test_manifest_round_trips_through_json() -> None:
    state = AgentState()
    state.add_user("task")
    add_turn(state, 1)
    _, manifest = builder().build(state, 2)
    again = ContextManifest.from_dict(json.loads(json.dumps(manifest.to_dict())))
    assert again.total_tokens == manifest.total_tokens and len(again.items) == len(manifest.items)
    assert again.by_slot() == manifest.by_slot()


def test_fit_tokens() -> None:
    text = "word " * 1000
    short = fit_tokens(text, 100, count)
    assert count(short) < 150 and "trimmed" in short
    assert fit_tokens("tiny", 100, count) == "tiny" and fit_tokens("x", 0, count) == ""
    assert fit_tokens(text + "END", 100, count, keep="tail").endswith("END")


# ---------- compaction ----------
async def test_compactor_folds_old_groups_into_a_summary() -> None:
    state = AgentState()
    state.add_user("big task")
    for step in range(1, 30):
        add_turn(state, step, size=1200)
    b = builder(4096)
    assert b.overflow_upto(state) > 0
    changed = await Compactor(b).maybe_compact(state)
    assert changed and state.summarized_upto > 0 and "read_file" in state.summary
    _, manifest = b.build(state, 30)
    assert manifest.total_tokens <= manifest.usable
    assert await Compactor(b).maybe_compact(state) is False  # nothing more to fold


async def test_model_summarizer_with_fallback() -> None:
    state = AgentState()
    state.add_user("task")
    for step in range(1, 25):
        add_turn(state, step, size=1500)
    good = FakeModelClient([text_response("- tried reading files\n- nothing failed\nnoise")])
    await Compactor(builder(4096), good).maybe_compact(state)
    assert state.summary == "- tried reading files\n- nothing failed"

    state2 = AgentState()
    state2.add_user("task")
    for step in range(1, 25):
        add_turn(state2, step, size=1500)
    junk = FakeModelClient([text_response("I cannot help with that")])
    await Compactor(builder(4096), junk).maybe_compact(state2)
    assert "read_file" in state2.summary  # fell back to the extractive summary


def test_describe_group_covers_native_and_text_protocols() -> None:
    call = ToolCall("c1", "edit_file", {"path": "a.py", "old": "x", "new": "y"})
    native = [
        Message("assistant", "", tool_calls=[call]),
        Message("tool", "ERROR EDIT_AMBIGUOUS: 'old' matched 2 times", tool_call_id="c1"),
    ]
    assert (
        "edit_file" in describe_group("turn", native)[0]
        and "ERROR" in describe_group("turn", native)[0]
    )
    text = [Message("assistant", "ACTION: x"), Message("user", "Result of read_file:\nline 1")]
    assert any("read_file -> ok" in line for line in describe_group("turn", text))
    state = AgentState()
    state.add_user("hello")
    assert extractive_summary(state, 0, 1, "").startswith("- user asked: hello")


# ---------- repo map ----------
def test_repo_map_ranks_by_task_and_reads_symbols(workspace: Path) -> None:
    (workspace / "billing.py").write_text(
        "class Invoice:\n    def total(self): ...\n    def pay(self): ...\n"
    )
    (workspace / "other.py").write_text("def helper(): ...\n")
    (workspace / "web.ts").write_text("export function renderPage() {}\nclass Page {}\n")
    rm = RepoMap(workspace)
    text = rm.render("fix the invoice total", 500, count)
    assert text.splitlines()[0] == "billing.py"
    assert "class Invoice: total, pay" in text and "def helper" in text
    assert "function" not in text and "renderPage" in text


def test_repo_map_respects_gitignore_budget_and_edits(workspace: Path) -> None:
    (workspace / ".gitignore").write_text("secret_dir/\n*.log\n")
    (workspace / "secret_dir").mkdir()
    (workspace / "secret_dir" / "x.py").write_text("def hidden(): ...\n")
    (workspace / "node_modules").mkdir()
    (workspace / "node_modules" / "y.js").write_text("function lib() {}\n")
    (workspace / "keep.py").write_text("def one(): ...\n")
    rm = RepoMap(workspace)
    text = rm.render("task", 500, count)
    assert "keep.py" in text and "secret_dir" not in text and "node_modules" not in text
    (workspace / "keep.py").write_text("def two(): ...\n")  # cache must notice the change
    assert "def two" in rm.render("task", 500, count)
    for i in range(50):
        (workspace / f"m{i}.py").write_text("def f(): ...\n")
    small = rm.render("task", 40, count)
    assert "more files not shown" in small and count(small) < 80
    assert rm.render("task", 0, count) == ""


def test_repo_map_survives_broken_files(workspace: Path) -> None:
    (workspace / "bad.py").write_text("def broken(:\n")
    (workspace / "bin.py").write_bytes(b"\xff\xfe\x00\x01")
    assert "bad.py" in RepoMap(workspace).render("x", 300, count)


# ---------- notes ----------
def test_notes_store(workspace: Path) -> None:
    store = NotesStore(workspace / ".pablo")
    assert store.add("use pytest -x") and not store.add("use pytest -x") and not store.add("   ")
    assert store.add("key sk-ant-abcdefghijklmnopqrstuvwxyz123456 here")
    texts = [n.text for n in store.all()]
    assert "abcdefghijklmnop" not in " ".join(texts)
    assert store.add("keep forever", pinned=True) and store.all()[-1].pinned
    assert store.remove(1) and not store.remove(99)
    for i in range(80):
        store.add(f"fact {i}")
    notes = store.all()
    assert len(notes) <= 60 and any(n.pinned for n in notes)  # pinned notes survive the cap
    store.clear()
    assert store.all() == []


async def test_note_tool(registry: ToolRegistry, ctx: ToolContext) -> None:
    from pablo.tools.defaults import build_default_registry

    full = build_default_registry()
    assert "note" in full.names() and len(full.names()) == 7
    first = await full.run("note", {"text": "deploy with make ship"}, ctx)
    assert first.ok and first.output == "saved"
    assert (
        "already saved" in (await full.run("note", {"text": "deploy with make ship"}, ctx)).output
    )
    assert ctx.notes is not None and ctx.notes.all()[0].text == "deploy with make ship"


# ---------- whole loop ----------
async def test_forty_step_task_stays_inside_a_small_window(workspace: Path) -> None:
    for i in range(40):
        (workspace / f"f{i}.txt").write_text("line of text\n" * 80)
    script: list[Step] = [tool_response("note", {"text": "config lives in settings.py"}, "n0")]
    script += [tool_response("read_file", {"path": f"f{i}.txt"}, f"c{i}") for i in range(38)]
    script.append(tool_response("finish", {"summary": "read them all"}, "f"))
    client = FakeModelClient(script, profile(4096))
    events: list[Event] = []
    loop = make_loop(
        client,
        ToolContext.create(workspace),
        options=HarnessOptions(mode=Mode.ASK, max_steps=60),
        observers=[events.append],
    )
    result = await loop.run("read every file")
    assert result.status == "finished" and result.steps == 40
    manifests = [e.data["manifest"] for e in events if e.kind == "context"]
    assert len(manifests) == 40
    assert all(m.total_tokens <= m.usable for m in manifests)
    assert any("settings.py" in i.text for i in manifests[-1].items if i.slot == "notes")
    assert loop.state.summarized_upto > 0 and "read_file" in loop.state.summary
    for messages in client.calls:
        assert_pairs_valid(messages)
        assert messages[1].role == "user"


async def test_manifests_and_summaries_are_saved_and_restored(workspace: Path) -> None:
    for i in range(30):
        (workspace / f"f{i}.txt").write_text("line of text\n" * 60)
    script: list[Step] = [
        tool_response("read_file", {"path": f"f{i}.txt"}, f"c{i}") for i in range(29)
    ]
    script.append(tool_response("finish", {"summary": "done"}, "f"))
    store = SessionStore(workspace / ".pablo")
    loop = make_loop(
        FakeModelClient(script, profile(4096)),
        ToolContext.create(workspace),
        options=HarnessOptions(max_steps=60),
        observers=[store],
    )
    await loop.run("read all")
    events = load_events(store.path)
    steps = [e for e in events if e["type"] == "step"]
    assert all(e["manifest_ref"] for e in steps)
    saved = json.loads((store.dir / steps[3]["manifest_ref"]).read_text(encoding="utf-8"))
    assert saved["step_id"] == steps[3]["step_id"] and saved["items"][0]["slot"] == "system"
    assert any(e["type"] == "summary" for e in events)
    restored = restore_state(events)
    assert (
        restored.summary == loop.state.summary
        and restored.summarized_upto == loop.state.summarized_upto
    )
    assert [m.content for m in restored.messages()] == [m.content for m in loop.state.messages()]


async def test_repo_map_helps_without_reading_files(workspace: Path) -> None:
    (workspace / "payments.py").write_text("def refund(order_id): ...\n")
    client = FakeModelClient([text_response("ok")], profile(8192))
    loop = make_loop(client, ToolContext.create(workspace))
    await loop.run("fix refund in payments")
    assert (
        "payments.py" in client.calls[0][0].content and "def refund" in client.calls[0][0].content
    )


def test_repo_map_rereads_a_same_size_edit_with_an_unchanged_timestamp(workspace: Path) -> None:
    """Coarse clocks (Windows) can leave mtime and size equal after an edit."""
    import os

    path = workspace / "keep.py"
    path.write_text("def one(): ...\n")
    stamp = path.stat().st_mtime_ns
    rm = RepoMap(workspace)
    assert "def one" in rm.render("task", 500, count)
    path.write_text("def two(): ...\n")
    os.utime(path, ns=(stamp, stamp))  # same size, same timestamp: only the content changed
    assert "def two" in rm.render("task", 500, count)
