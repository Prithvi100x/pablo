"""Time travel: rewind to any step, fork a run from there, and compare two runs step by step."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pablo.memory.session import SessionStore, cut_events


def snapshot_for_step(events: list[dict[str, Any]], step: int) -> str | None:
    """The workspace snapshot that matches the state after a step (or before the first change)."""
    snapshots = [e for e in events if e.get("type") == "snapshot" and e.get("hash")]
    after = [e for e in snapshots if str(e["label"]).startswith("step ") and e["step"] <= step]
    if after:
        return str(after[-1]["hash"])
    return str(snapshots[0]["hash"]) if snapshots else None


def fork_transcript(
    state_dir: Path,
    events: list[dict[str, Any]],
    source_run: str,
    upto_step: int,
    note: str = "",
    new_run_id: str | None = None,
) -> SessionStore:
    """Start a new transcript that holds everything up to a step. Continue it as a normal run."""
    store = SessionStore(state_dir, new_run_id)
    store.append(
        {
            "type": "meta",
            "run_id": store.run_id,
            "started": datetime.now(UTC).isoformat(timespec="seconds"),
            "forked_from": source_run,
            "forked_at_step": upto_step,
            "note": note,
        }
    )
    for event in cut_events(events, upto_step):
        if event.get("type") not in ("meta", "done"):
            store.append(event)
    return store


@dataclass
class StepRow:
    step: int
    calls: list[str]
    ok: bool
    repairs: int
    snapshot: str | None
    manifest_ref: str | None


def describe_call(call: dict[str, Any]) -> str:
    args = call.get("args", {})
    key = next((f"{k}={str(v)[:30]!r}" for k, v in args.items()), "")
    mark = "" if call.get("ok", True) else f" ✗{call.get('error_code') or ''}"
    return f"{call['name']}({key}){mark}"


def step_rows(events: list[dict[str, Any]]) -> list[StepRow]:
    rows = []
    for e in events:
        if e.get("type") != "step":
            continue
        calls = e.get("tool_calls", [])
        rows.append(
            StepRow(
                e["step_id"],
                [describe_call(c) for c in calls] or ["(reply)"],
                all(c.get("ok", True) for c in calls),
                e.get("repairs", 0),
                e.get("snapshot"),
                e.get("manifest_ref"),
            )
        )
    return rows


@dataclass
class RunDiffRow:
    index: int
    a: str
    b: str
    same: bool


def _signature(event: dict[str, Any] | None) -> str:
    if event is None:
        return "(run ended)"
    calls = event.get("tool_calls", [])
    return "; ".join(describe_call(c) for c in calls) or "(reply)"


def diff_runs(
    a: list[dict[str, Any]], b: list[dict[str, Any]]
) -> tuple[list[RunDiffRow], int | None]:
    """Line the two runs up step by step. Returns the rows and the first step where they differ."""
    steps_a = [e for e in a if e.get("type") == "step"]
    steps_b = [e for e in b if e.get("type") == "step"]
    rows: list[RunDiffRow] = []
    first: int | None = None
    for i in range(max(len(steps_a), len(steps_b))):
        ea = steps_a[i] if i < len(steps_a) else None
        eb = steps_b[i] if i < len(steps_b) else None
        sa, sb = _signature(ea), _signature(eb)
        same = (
            ea is not None
            and eb is not None
            and [(c["name"], c.get("args")) for c in ea.get("tool_calls", [])]
            == [(c["name"], c.get("args")) for c in eb.get("tool_calls", [])]
        )
        if not same and first is None:
            first = i + 1
        rows.append(RunDiffRow(i + 1, sa, sb, same))
    return rows, first
