"""Append-only JSONL transcripts that can be resumed."""

from __future__ import annotations

import json
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pablo.memory.state import ensure_state_dir
from pablo.models.base import Message, ToolCall
from pablo.runtime.loop import Event
from pablo.runtime.state import AgentState
from pablo.safety.redact import redact


def message_to_dict(message: Message) -> dict[str, Any]:
    data: dict[str, Any] = {"role": message.role, "content": message.content}
    if message.tool_calls:
        data["tool_calls"] = [
            {"id": c.id, "name": c.name, "args": c.args} for c in message.tool_calls
        ]
    if message.tool_call_id:
        data["tool_call_id"] = message.tool_call_id
    return data


def message_from_dict(data: dict[str, Any]) -> Message:
    calls = [ToolCall(c["id"], c["name"], c["args"]) for c in data.get("tool_calls", [])]
    return Message(data["role"], data["content"], calls, data.get("tool_call_id"))


def new_run_id(now: datetime | None = None) -> str:
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%d_%H%M%S")
    return f"r_{stamp}_{secrets.token_hex(2)}"


def _redact_obj(value: Any) -> Any:
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, list):
        return [_redact_obj(v) for v in value]
    if isinstance(value, dict):
        return {k: _redact_obj(v) for k, v in value.items()}
    return value


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class SessionStore:
    """Writes one JSONL file per run under <state_dir>/sessions/. Use it as a loop observer."""

    def __init__(self, state_dir: Path, run_id: str | None = None) -> None:
        self.run_id = run_id or new_run_id()
        self.dir = state_dir / "sessions"
        self.path = self.dir / f"{self.run_id}.jsonl"
        self._manifest_ref: str | None = None

    def append(self, record: dict[str, Any]) -> None:
        ensure_state_dir(self.dir.parent)
        self.dir.mkdir(exist_ok=True)
        line = json.dumps(_redact_obj(record), ensure_ascii=False)
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line + "\n")

    def write_meta(self, **info: Any) -> None:
        self.append({"type": "meta", "run_id": self.run_id, "started": _now(), **info})

    def save_manifest(self, manifest: Any) -> str:
        """Save exactly what the model was shown at one step. Returns the reference."""
        folder = self.dir / self.run_id / "manifests"
        ensure_state_dir(self.dir.parent)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{manifest.step_id}.json"
        path.write_text(
            json.dumps(_redact_obj(manifest.to_dict()), ensure_ascii=False), encoding="utf-8"
        )
        return f"{self.run_id}/manifests/{manifest.step_id}.json"

    def __call__(self, event: Event) -> None:
        data = event.data
        extra = {"task_id": data["task_id"]} if "task_id" in data else {}
        if event.kind == "user":
            self.append({"type": "user", "text": data["text"], "ts": _now(), **extra})
        elif event.kind == "turn":
            self.append(
                {
                    "type": "turn",
                    "step": data.get("step", 0),
                    "messages": [message_to_dict(m) for m in data["messages"]],
                    **extra,
                }
            )
        elif event.kind == "context":
            self._manifest_ref = self.save_manifest(data["manifest"])
        elif event.kind == "snapshot":
            self.append(
                {
                    "type": "snapshot",
                    "label": data["label"],
                    "hash": data["hash"],
                    "step": data["step"],
                }
            )
        elif event.kind == "engine_result":  # which harness did what on a sandboxed attempt
            self.append({"type": "engine_result", "ts": _now(), **data})
        elif event.kind in ("draft", "auto_check"):  # verify first: the check and the draft
            self.append({"type": event.kind, "ts": _now(), **data})
        elif event.kind == "run_restored":  # the run made the check worse; its files went back
            self.append({"type": "run_restored", "ts": _now(), **data})
        elif event.kind == "summary":
            self.append({"type": "summary", "text": data["text"], "upto": data["upto"]})
        elif event.kind == "step":
            record = dict(data)
            record["manifest_ref"] = self._manifest_ref
            self._manifest_ref = None
            self.append({"type": "step", **record})
        elif event.kind == "done":
            self.append({"type": "done", **data, "ts": _now()})


def load_events(path: Path) -> list[dict[str, Any]]:
    """Read a transcript. A partial last line (crash mid-write) is ignored."""
    events: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            events.append(record)
    return events


def _event_step(event: dict[str, Any]) -> int | None:
    kind = event.get("type")
    if kind in ("turn", "snapshot"):
        return int(event.get("step", 0))
    if kind == "step":
        return int(event.get("step_id", 0))
    return None


def cut_events(events: list[dict[str, Any]], upto_step: int) -> list[dict[str, Any]]:
    """Events up to and including step N. A request or summary that belongs to the next step
    (it is recorded just before that step's first event) is left out."""
    kept: list[dict[str, Any]] = []
    for event in events:
        step = _event_step(event)
        if step is not None and step > upto_step:
            break
        kept.append(event)
    while kept and kept[-1].get("type") in ("user", "summary"):
        kept.pop()
    return kept


def restore_state(events: list[dict[str, Any]], upto_step: int | None = None) -> AgentState:
    """Rebuild the conversation. With upto_step, stop after that step (used by rewind and fork).

    Records written by team workers (they carry a task_id) are skipped: a team run is not a chat.
    """
    if upto_step is not None:
        events = cut_events(events, upto_step)
    state = AgentState()
    for record in events:
        if "task_id" in record:
            continue
        kind = record.get("type")
        if kind == "user":
            state.add_user(record["text"])
        elif kind == "turn":
            messages = [message_from_dict(m) for m in record["messages"]]
            state.add_group(messages, record.get("step", 0))
        elif kind == "summary":
            state.summary = record["text"]
            state.summarized_upto = min(record["upto"], len(state.history))
    return state


def last_step(events: list[dict[str, Any]]) -> int:
    """Highest step number in a transcript (0 if none)."""
    return max((e.get("step_id", 0) for e in events if e.get("type") == "step"), default=0)


@dataclass
class SessionInfo:
    run_id: str
    path: Path
    first_task: str
    steps: int
    status: str


def list_sessions(state_dir: Path) -> list[SessionInfo]:
    """Newest first."""
    folder = state_dir / "sessions"
    if not folder.is_dir():
        return []
    infos = []
    for path in sorted(folder.glob("r_*.jsonl"), reverse=True):
        events = load_events(path)
        first = next((e["text"] for e in events if e.get("type") == "user"), "")
        steps = sum(1 for e in events if e.get("type") == "step")
        done = [e for e in events if e.get("type") == "done"]
        infos.append(
            SessionInfo(path.stem, path, first, steps, done[-1]["status"] if done else "-")
        )
    return infos


def find_session(state_dir: Path, ref: str) -> Path | None:
    """'last', an exact run id, or a unique prefix."""
    sessions = list_sessions(state_dir)
    if not sessions:
        return None
    if ref == "last":
        return sessions[0].path
    matches = [s for s in sessions if s.run_id == ref or s.run_id.startswith(ref)]
    return matches[0].path if len(matches) == 1 else None
