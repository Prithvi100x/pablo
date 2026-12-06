"""What Pablo is doing right now, derived only from real loop events (nothing is guessed)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal

from rich.text import Text

from pablo.runtime.loop import Event
from pablo.ui.theme import Glyphs
from pablo.ui.widgets import context_level, fmt_duration, fmt_tokens

Phase = Literal["thinking", "tool", "repair", "approval"]


@dataclass
class StatusTracker:
    max_steps: int | None = None  # steps allowed for this run (None in team mode: it is per task)
    first_step: int = 1  # id of the first step of this run, so the counter starts at 1
    phase: Phase = "thinking"
    tool: str | None = None
    task_id: str | None = None
    repair_attempt: int = 0
    current_step: int = 0
    steps_done: int = 0
    tokens: int = 0
    ctx_pct: int | None = None
    started: float = field(default_factory=time.monotonic)

    def __post_init__(self) -> None:
        self.current_step = self.first_step

    def feed(self, event: Event) -> None:
        data = event.data
        kind = event.kind
        if kind == "context":
            manifest = data["manifest"]
            self.current_step = manifest.step_id
            self.ctx_pct = round(100 * manifest.total_tokens / max(manifest.usable, 1))
            self.phase, self.tool = "thinking", None
        elif kind == "tool_call":
            self.phase, self.tool = "tool", data["name"]
        elif kind == "tool_result":
            self.phase, self.tool = "thinking", None
        elif kind == "repair":
            self.phase, self.repair_attempt = "repair", data["attempt"]
        elif kind == "step":
            self.tokens += data["request_tokens"] + data["response_tokens"]
            self.steps_done += 1
            self.current_step = data["step_id"] + 1
            self.phase, self.tool = "thinking", None
        elif kind == "task_start":
            self.task_id = data["task_id"]
            self.phase, self.tool = "thinking", None

    # ----- rendering -----
    @property
    def step_number(self) -> int:
        return max(self.current_step - self.first_step + 1, 1)

    def label(self) -> str:
        task = f"{self.task_id} " if self.task_id else ""
        if self.phase == "tool":
            return f"{task}Running {self.tool}"
        if self.phase == "repair":
            return f"{task}Repairing reply ({self.repair_attempt})"
        if self.phase == "approval":
            return f"{task}Waiting for your answer"
        return f"{task}Thinking"

    def segments(self, now: float, g: Glyphs) -> list[tuple[str, str]]:
        """(text, style) pairs in priority order: narrow terminals keep only the first few."""
        step = f"Step {self.step_number}" + (f"/{self.max_steps}" if self.max_steps else "")
        parts = [
            (self.label(), "pablo.title"),
            (step, "pablo.text"),
            (fmt_duration(now - self.started), "pablo.text"),
            (f"{fmt_tokens(self.tokens)} tokens", "pablo.muted"),
        ]
        if self.ctx_pct is not None:
            parts.append((f"ctx {self.ctx_pct}%", f"pablo.{context_level(self.ctx_pct)}"))
        if self.phase != "approval":
            parts.append(("Ctrl+C to stop", "pablo.muted"))
        return parts

    def render(self, now: float, g: Glyphs, width: int, *, frame: int = 0) -> Text:
        """`⠹ Thinking · Step 3/30 · 12s · 2.1k tokens · Ctrl+C to stop`, trimmed to fit `width`."""
        spin = g.spinner[frame % len(g.spinner)]
        line = Text(no_wrap=True, overflow="crop")
        line.append(f"{spin} ", style="pablo.accent")
        used = 2
        for i, (text, style) in enumerate(self.segments(now, g)):
            sep = f" {g.sep} " if i else ""
            if i and used + len(sep) + len(text) > width:
                break
            line.append(sep, style="pablo.faint")
            line.append(text, style=style)
            used += len(sep) + len(text)
        return line
