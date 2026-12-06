"""Pablo's terminal interface.

`pablo.ui` used to be one module; it is now a package that still exports the same names, so
`from pablo.ui import ConsoleUI, is_interactive, render_manifest, render_item` keeps working.
"""

from __future__ import annotations

import sys

from pablo.ui.context_view import BAR_WIDTH, render_item, render_manifest
from pablo.ui.observer import ConsoleUI
from pablo.ui.theme import (
    PabloConsole,
    UIConfig,
    make_console,
    resolve_config,
)
from pablo.ui.threads import run_in_daemon_thread


def is_interactive() -> bool:
    return sys.stdin is not None and sys.stdin.isatty()


__all__ = [
    "BAR_WIDTH",
    "ConsoleUI",
    "PabloConsole",
    "UIConfig",
    "is_interactive",
    "make_console",
    "render_item",
    "render_manifest",
    "resolve_config",
    "run_in_daemon_thread",
]
