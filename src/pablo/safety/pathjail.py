"""Workspace path jail. Resolve first, check the resolved path, use the resolved path."""

from __future__ import annotations

import fnmatch
import os
from pathlib import Path

from pablo.errors import ErrorCode

DENY_FILE_PATTERNS = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "id_rsa*",
    "id_ed25519*",
    ".netrc",
)
DENY_DIR_NAMES = frozenset({".ssh", ".aws", ".gnupg"})
# Template files hold no secrets and are normally safe to read.
ALLOW_FILE_NAMES = frozenset({".env.example", ".env.sample", ".env.template", ".env.dist"})


class JailError(Exception):
    def __init__(self, message: str, code: ErrorCode, hint: str) -> None:
        super().__init__(message)
        self.code = code
        self.hint = hint


class PathJail:
    def __init__(
        self,
        workspace: Path,
        deny_file_patterns: tuple[str, ...] = DENY_FILE_PATTERNS,
        deny_dir_names: frozenset[str] = DENY_DIR_NAMES,
    ) -> None:
        self.root = workspace.resolve()
        self._deny_files = deny_file_patterns
        self._deny_dirs = deny_dir_names

    def _inside(self, resolved: Path) -> bool:
        if resolved == self.root or resolved.is_relative_to(self.root):
            return True
        # Case-insensitive filesystems (macOS default, Windows): fall back to samefile.
        for ancestor in resolved.parents:
            try:
                if os.path.samefile(ancestor, self.root):
                    return True
            except OSError:
                continue
        return False

    def _denied(self, resolved: Path) -> bool:
        rel_parts = (
            resolved.parts[len(self.root.parts) :]
            if resolved.is_relative_to(self.root)
            else resolved.parts
        )
        if any(part in self._deny_dirs for part in rel_parts):
            return True
        name = resolved.name.lower()
        if name in ALLOW_FILE_NAMES:
            return False
        return any(fnmatch.fnmatch(name, pat) for pat in self._deny_files)

    def check(self, target: str | Path) -> Path:
        """Return the resolved absolute path, or raise JailError."""
        text = str(target)
        if "\x00" in text:
            raise JailError("path contains a null byte", ErrorCode.BAD_ARGS, "Use a plain path.")
        path = Path(text)
        if not path.is_absolute():
            path = self.root / path
        resolved = path.resolve()  # follows symlinks and '..'
        if not self._inside(resolved):
            raise JailError(
                f"{text} resolves outside the workspace",
                ErrorCode.PATH_OUTSIDE_WORKSPACE,
                f"Use a path under {self.root}. Relative paths are resolved from there.",
            )
        if self._denied(resolved):
            raise JailError(
                f"{text} is a protected file",
                ErrorCode.PERMISSION_DENIED,
                "Secrets and credential files are never readable or writable by the agent.",
            )
        return resolved

    def relative(self, path: Path) -> str:
        try:
            return path.relative_to(self.root).as_posix() or "."
        except ValueError:
            return str(path)
