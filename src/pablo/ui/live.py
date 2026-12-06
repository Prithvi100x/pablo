"""The animated status line. It only runs on a real terminal and always stops cleanly."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager

from rich.console import Console, ConsoleOptions, RenderResult
from rich.live import Live

from pablo.ui.status import StatusTracker
from pablo.ui.theme import config_of, glyphs_for


def live_allowed(console: Console) -> bool:
    """No animation in pipes, logs, dumb terminals, old Windows consoles or --plain."""
    cfg = config_of(console)
    return (
        cfg.live
        and not cfg.plain
        and console.is_terminal
        and not console.is_dumb_terminal
        and not console.legacy_windows
    )


class LiveStatus:
    def __init__(self, console: Console, tracker: StatusTracker) -> None:
        self.console = console
        self.tracker = tracker
        self.enabled = live_allowed(console)
        self._live: Live | None = None

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        now = time.monotonic()
        yield self.tracker.render(now, glyphs_for(console), options.max_width, frame=int(now * 10))

    def start(self) -> None:
        if not self.enabled or self._live is not None:
            return
        self._live = Live(
            self, console=self.console, refresh_per_second=10, transient=True, auto_refresh=True
        )
        self._live.start()

    def stop(self) -> None:
        live, self._live = self._live, None
        if live is not None:
            live.stop()  # transient: the status line disappears and leaves the scrollback clean

    @contextmanager
    def paused(self) -> Iterator[None]:
        """Stop the animation while something else needs the cursor (a question to the user)."""
        was_running = self._live is not None
        self.stop()
        try:
            yield
        finally:
            if was_running:
                self.start()
