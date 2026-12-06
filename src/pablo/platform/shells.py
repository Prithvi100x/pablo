"""Pick the right shell per OS and describe the environment to the model."""

from __future__ import annotations

import os
import platform
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ShellSpec:
    name: str
    argv_prefix: tuple[str, ...]
    prelude: str = ""

    def argv(self, command: str) -> list[str]:
        return [*self.argv_prefix, self.prelude + self._invocable(command)]

    def _invocable(self, command: str) -> str:
        """PowerShell reads a command that starts with a quoted path ("C:\\x\\python.exe" -c ...)
        as a string to print, not a program to run: it needs the call operator `&`. With
        -Command the exit code is then only 0 or 1, so the program's own code is passed on."""
        if self.name != "powershell" or command.lstrip()[:1] not in ("'", '"'):
            return command
        return f"& {command.lstrip()}; if ($null -ne $LASTEXITCODE) {{ exit $LASTEXITCODE }}"


# Windows PowerShell defaults to the OEM code page; force UTF-8 so output decodes correctly.
# The try/catch avoids an error when no console is attached. WINDOWS-VERIFY
POWERSHELL_UTF8 = (
    "try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}; "
    "$OutputEncoding = [System.Text.Encoding]::UTF8; "
)


def default_shell() -> ShellSpec:
    if sys.platform == "win32":  # WINDOWS-VERIFY
        exe = shutil.which("pwsh") or shutil.which("powershell") or "powershell.exe"
        return ShellSpec(
            "powershell",
            (exe, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command"),
            POWERSHELL_UTF8,
        )
    candidates = [
        os.environ.get("SHELL", ""),
        shutil.which("zsh") or "",
        shutil.which("bash") or "",
    ]
    for cand in candidates:
        if cand and Path(cand).name in {"zsh", "bash"} and Path(cand).exists():
            return ShellSpec(Path(cand).name, (cand, "-c"))
    return ShellSpec("sh", ("/bin/sh", "-c"))


def describe_environment(workspace: Path) -> str:
    """One short block for the system prompt, so the model writes the right syntax."""
    shell = default_shell()
    return (
        f"OS: {platform.system()} {platform.release()} ({platform.machine()}). "
        f"Shell: {shell.name}. Path separator: '{os.sep}'. Workspace: {workspace}."
    )
