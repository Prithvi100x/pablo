"""Notes the agent (or you) pin for later. Stored in .pablo/notes.md and re-sent every step,
so important facts survive context compaction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pablo.memory.state import ensure_state_dir
from pablo.safety.redact import redact

MAX_NOTES = 60
MAX_NOTE_CHARS = 400
PIN = "[pinned] "


@dataclass
class NoteLine:
    text: str
    pinned: bool = False


class NotesStore:
    def __init__(self, state_dir: Path) -> None:
        self.state_dir = state_dir
        self.path = state_dir / "notes.md"

    def all(self) -> list[NoteLine]:
        if not self.path.is_file():
            return []
        notes = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.startswith("- "):
                continue
            body = line[2:]
            pinned = body.startswith(PIN)
            notes.append(NoteLine(body[len(PIN) :] if pinned else body, pinned))
        return notes

    def _save(self, notes: list[NoteLine]) -> None:
        ensure_state_dir(self.state_dir)
        lines = [f"- {PIN if n.pinned else ''}{n.text}" for n in notes]
        self.path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    def add(self, text: str, pinned: bool = False) -> bool:
        """Save a note. False if it is empty or already saved."""
        clean = redact(" ".join(text.split()))[:MAX_NOTE_CHARS]
        if not clean:
            return False
        notes = self.all()
        if any(n.text == clean for n in notes):
            return False
        notes.append(NoteLine(clean, pinned))
        while len(notes) > MAX_NOTES:  # drop the oldest note that is not pinned
            victim = next((i for i, n in enumerate(notes) if not n.pinned), None)
            if victim is None:
                break
            del notes[victim]
        self._save(notes)
        return True

    def remove(self, number: int) -> bool:
        """Remove note number (1-based, as shown by list)."""
        notes = self.all()
        if not 1 <= number <= len(notes):
            return False
        del notes[number - 1]
        self._save(notes)
        return True

    def clear(self) -> None:
        if self.path.exists():
            self.path.unlink()
