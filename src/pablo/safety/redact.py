"""Redact key-shaped strings from text that goes to the model, logs or disk."""

from __future__ import annotations

import re

_TOKENS = [
    re.compile(p)
    for p in (
        r"sk-[A-Za-z0-9_\-]{16,}",
        r"gh[pousr]_[A-Za-z0-9]{20,}",
        r"AKIA[0-9A-Z]{16}",
        r"xox[baprs]-[A-Za-z0-9\-]{10,}",
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----",
    )
]
_ASSIGN = re.compile(
    r"(?i)\b([A-Z0-9_]*(?:API_?KEY|TOKEN|SECRET|PASSWORD|PASSWD)[A-Z0-9_]*)\s*([=:])\s*([^\s'\"]+)"
)
REDACTED = "[REDACTED]"


_STRONG_NAME = re.compile(r"(?i)API_?KEY|SECRET|PASSWORD|PASSWD|PRIVATE_?KEY")


def _assignment(match: re.Match[str]) -> str:
    name, sep, value = match.group(1), match.group(2), match.group(3)
    if _STRONG_NAME.search(name):
        sensitive = len(value) >= 4
    else:  # names that only mention TOKEN: skip numbers like max_tokens=4096
        sensitive = len(value) >= 12 and not value.isdigit()
    return f"{name}{sep}{REDACTED}" if sensitive else match.group(0)


def redact(text: str) -> str:
    for pattern in _TOKENS:
        text = pattern.sub(REDACTED, text)
    return _ASSIGN.sub(_assignment, text)
