"""Find a Chromium-family browser on this computer (Chrome, Chromium, Brave, Edge).

The browse tool drives it headless with a throwaway profile, so the person's own browser
profile, cookies and sign-ins are never read or changed.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

_MAC_APPS = ("Google Chrome", "Chromium", "Brave Browser", "Microsoft Edge", "Google Chrome Canary")
_MAC_BIN = {"Google Chrome Canary": "Google Chrome Canary"}
_LINUX_NAMES = (
    "google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "brave-browser",
    "microsoft-edge", "microsoft-edge-stable",
)  # fmt: skip
_WINDOWS_PATHS = (  # WINDOWS-VERIFY
    r"Google\Chrome\Application\chrome.exe",
    r"Chromium\Application\chrome.exe",
    r"BraveSoftware\Brave-Browser\Application\brave.exe",
    r"Microsoft\Edge\Application\msedge.exe",
)


def find_browser() -> str | None:
    """Path of a headless-capable browser, or None. $PABLO_BROWSER wins when it is set."""
    wanted = os.environ.get("PABLO_BROWSER")
    if wanted:
        return shutil.which(wanted) or (wanted if Path(wanted).is_file() else None)
    if sys.platform == "darwin":
        for root in (Path("/Applications"), Path.home() / "Applications"):
            for app in _MAC_APPS:
                binary = root / f"{app}.app" / "Contents" / "MacOS" / _MAC_BIN.get(app, app)
                if binary.is_file():
                    return str(binary)
    if sys.platform == "win32":  # WINDOWS-VERIFY
        bases = [os.environ.get(k) for k in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA")]
        for base in filter(None, bases):
            for rel in _WINDOWS_PATHS:
                candidate = Path(base) / rel
                if candidate.is_file():
                    return str(candidate)
    for name in _LINUX_NAMES:
        found = shutil.which(name)
        if found:
            return found
    return None


def headless_argv(browser: str, url: str, profile_dir: Path, wait_ms: int) -> list[str]:
    """Load the page, let its scripts run for up to `wait_ms`, and print the final DOM."""
    return [
        browser, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
        "--disable-extensions", "--disable-sync", "--mute-audio", "--hide-scrollbars",
        f"--user-data-dir={profile_dir}", f"--virtual-time-budget={wait_ms}", "--dump-dom", url,
    ]  # fmt: skip
