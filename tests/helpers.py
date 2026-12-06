from __future__ import annotations

import os
from pathlib import Path

from pablo.models.base import Message


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        state = Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()[0]
        return state != "Z"
    except OSError:
        return True


def assert_pairs_valid(messages: list[Message]) -> None:
    """Every assistant tool call has exactly one matching tool result right after it."""
    pending: set[str] = set()
    for message in messages:
        if message.role == "tool":
            assert message.tool_call_id in pending, f"orphan tool result {message.tool_call_id}"
            pending.discard(message.tool_call_id or "")
        else:
            assert not pending, f"tool calls without results: {pending}"
            if message.role == "assistant" and message.tool_calls:
                pending = {tc.id for tc in message.tool_calls}
    assert not pending, f"tool calls without results at the end: {pending}"
