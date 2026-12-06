"""The per-project state folder (.pablo/): sessions, snapshots, saved command output."""

from __future__ import annotations

from pathlib import Path


def ensure_state_dir(state_dir: Path) -> Path:
    """Create .pablo/ and a .gitignore inside it so transcripts are never committed by accident."""
    state_dir.mkdir(parents=True, exist_ok=True)
    marker = state_dir / ".gitignore"
    if not marker.exists():
        marker.write_text(
            "# Pablo state: transcripts and snapshots. Not for version control.\n*\n",
            encoding="utf-8",
        )
    return state_dir
