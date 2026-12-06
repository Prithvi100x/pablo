"""Build a scrubbed environment for child processes so keys never reach commands."""

from __future__ import annotations

import os
from collections.abc import Mapping

_ALLOW = {
    "PATH", "HOME", "USER", "LOGNAME", "LANG", "LANGUAGE", "TMPDIR", "TEMP", "TMP", "SHELL",
    "SYSTEMROOT", "SYSTEMDRIVE", "COMSPEC", "PATHEXT", "WINDIR", "USERPROFILE", "USERNAME",
    "APPDATA", "LOCALAPPDATA", "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMDATA",
    "HOMEDRIVE", "HOMEPATH", "COMPUTERNAME", "OS", "PROCESSOR_ARCHITECTURE",
    "NUMBER_OF_PROCESSORS", "TZ", "XDG_RUNTIME_DIR",
}  # fmt: skip
_ALLOW_PREFIXES = ("LC_",)

NON_INTERACTIVE = {
    "GIT_TERMINAL_PROMPT": "0",
    "PAGER": "cat",
    "GIT_PAGER": "cat",
    "PYTHONUTF8": "1",
    "PYTHONIOENCODING": "utf-8",
    # a same-size edit within one second can otherwise be hidden by a stale .pyc
    "PYTHONDONTWRITEBYTECODE": "1",
    "NO_COLOR": "1",
    "TERM": "dumb",
    "CI": "1",
}


def build_child_env(
    parent: Mapping[str, str] | None = None,
    extra: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Allowlist-only environment plus non-interactive defaults."""
    source = os.environ if parent is None else parent
    env = {
        key: value
        for key, value in source.items()
        if key.upper() in _ALLOW or key.upper().startswith(_ALLOW_PREFIXES)
    }
    env.update(NON_INTERACTIVE)
    if extra:
        env.update(extra)
    return env
