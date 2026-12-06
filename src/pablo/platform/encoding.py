"""UTF-8 handling, newline preservation, ANSI stripping and atomic writes."""

from __future__ import annotations

import codecs
import contextlib
import hashlib
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")


def strip_ansi(text: str) -> str:
    return _ANSI.sub("", text)


def decode_output(data: bytes) -> str:
    """Decode subprocess output: UTF-8 with replacement, no ANSI codes, LF newlines."""
    return strip_ansi(data.decode("utf-8", errors="replace")).replace("\r\n", "\n")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class TextFile:
    text: str  # always LF-normalised
    newline: str  # '\n' or '\r\n' as found on disk
    bom: bool
    sha256: str  # hash of the raw bytes on disk


def read_text_file(path: Path) -> TextFile:
    """Read a UTF-8 text file. Raises ValueError for binary or non-UTF-8 content."""
    raw = path.read_bytes()
    data = raw
    bom = data.startswith(codecs.BOM_UTF8)
    if bom:
        data = data[len(codecs.BOM_UTF8) :]
    if b"\x00" in data[:8192]:
        raise ValueError("file looks binary")
    text = data.decode("utf-8")  # UnicodeDecodeError is a ValueError
    newline = "\r\n" if "\r\n" in text else "\n"
    return TextFile(text.replace("\r\n", "\n"), newline, bom, sha256_bytes(raw))


def encode_text(text: str, newline: str = "\n", bom: bool = False) -> bytes:
    if newline == "\r\n":
        text = text.replace("\n", "\r\n")
    data = text.encode("utf-8")
    return codecs.BOM_UTF8 + data if bom else data


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write via a temp file in the same directory, then os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".pablo-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if path.exists():
            shutil.copymode(path, tmp)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
