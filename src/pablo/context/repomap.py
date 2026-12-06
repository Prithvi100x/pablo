"""A compact outline of the project (file paths plus function and class names), ranked by how
well it matches the current task. Lets a small model find its way without reading whole files."""

from __future__ import annotations

import ast
import os
import re
import time
from collections.abc import Callable
from pathlib import Path

import pathspec

RACY_NS = 2_000_000_000  # trust a file's cached symbols only once it is 2 s old

SKIP_DIRS = {
    ".git", ".pablo", ".venv", "venv", "env", "node_modules", "__pycache__", "dist", "build",
    "target", ".mypy_cache", ".ruff_cache", ".pytest_cache", ".idea", ".vscode", ".tox",
}  # fmt: skip
LISTED_SUFFIXES = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".java", ".rs", ".c", ".h", ".cpp", ".rb", ".php",
    ".cs", ".kt", ".swift", ".sh", ".md", ".toml", ".json", ".yml", ".yaml", ".txt", ".html",
    ".css",
}  # fmt: skip
STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "into", "file", "files", "make", "please",
    "all", "any", "are", "you", "can", "use", "new", "add", "fix", "change", "update", "write",
}  # fmt: skip
_JS = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function\s+(\w+)|class\s+(\w+)"
    r"|const\s+(\w+)\s*=\s*(?:async\s*)?\()",
    re.M,
)
_GO = re.compile(r"^func\s+(?:\([^)]*\)\s*)?(\w+)", re.M)
_GENERIC = re.compile(
    r"^\s*(?:public\s+|private\s+|static\s+|pub\s+)*(?:fn|def|class|struct)\s+(\w+)", re.M
)


def _python_symbols(source: str) -> list[str]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
    out: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            methods = [
                n.name for n in node.body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)
            ]
            shown = ", ".join(methods[:8]) + (", ..." if len(methods) > 8 else "")
            out.append(f"class {node.name}" + (f": {shown}" if shown else ""))
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            out.append(f"def {node.name}")
    return out


def _other_symbols(path: Path, source: str) -> list[str]:
    if path.suffix == ".go":
        return [f"func {m}" for m in _GO.findall(source)]
    if path.suffix in {".js", ".ts", ".tsx", ".jsx"}:
        return [next(g for g in groups if g) for groups in _JS.findall(source)]
    if path.suffix in {".rs", ".java", ".kt", ".cs", ".php", ".rb", ".c", ".cpp", ".h", ".swift"}:
        return _GENERIC.findall(source)
    return []


class RepoMap:
    def __init__(
        self, workspace: Path, max_files: int = 1500, max_file_bytes: int = 200_000
    ) -> None:
        self.workspace = workspace.resolve()
        self.max_files = max_files
        self.max_file_bytes = max_file_bytes
        self._cache: dict[Path, tuple[int, int, list[str]]] = {}

    def _ignore_spec(self) -> pathspec.GitIgnoreSpec:
        gi = self.workspace / ".gitignore"
        lines = (
            gi.read_text(encoding="utf-8", errors="replace").splitlines() if gi.is_file() else []
        )
        return pathspec.GitIgnoreSpec.from_lines(lines)

    def files(self) -> list[Path]:
        spec = self._ignore_spec()
        found: list[Path] = []
        for root, dirs, names in os.walk(self.workspace):
            rel_root = Path(root).relative_to(self.workspace)
            dirs[:] = sorted(
                d
                for d in dirs
                if d not in SKIP_DIRS and not spec.match_file((rel_root / d).as_posix() + "/")
            )
            for name in sorted(names):
                rel = rel_root / name
                if Path(name).suffix.lower() not in LISTED_SUFFIXES or spec.match_file(
                    rel.as_posix()
                ):
                    continue
                found.append(Path(root) / name)
                if len(found) >= self.max_files:
                    return found
        return found

    def symbols(self, path: Path) -> list[str]:
        try:
            stat = path.stat()
        except OSError:
            return []
        cached = self._cache.get(path)
        # A same-size edit within the clock's resolution keeps mtime and size equal (Windows
        # timestamps are coarse), so a file changed in the last moments is always read again.
        settled = time.time_ns() - stat.st_mtime_ns > RACY_NS
        if cached and settled and cached[0] == stat.st_mtime_ns and cached[1] == stat.st_size:
            return cached[2]
        symbols: list[str] = []
        if stat.st_size <= self.max_file_bytes and path.suffix in LISTED_SUFFIXES - {".md", ".txt"}:
            try:
                source = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                source = ""
            symbols = (
                _python_symbols(source) if path.suffix == ".py" else _other_symbols(path, source)
            )
        self._cache[path] = (stat.st_mtime_ns, stat.st_size, symbols)
        return symbols

    def render(self, task: str, max_tokens: int, count: Callable[[str], int]) -> str:
        """Most relevant files first, cut to the token budget."""
        if max_tokens <= 0:
            return ""
        words = {w for w in re.findall(r"[a-z0-9_]{3,}", task.lower()) if w not in STOPWORDS}
        entries: list[tuple[int, str, list[str]]] = []
        for path in self.files():
            rel = path.relative_to(self.workspace).as_posix()
            symbols = self.symbols(path)
            haystack = " ".join(symbols).lower()
            score = sum(3 for w in words if w in rel.lower()) + sum(
                1 for w in words if w in haystack
            )
            entries.append((score, rel, symbols))
        if not entries:
            return ""
        entries.sort(key=lambda e: (-e[0], e[1]))
        lines: list[str] = []
        used = 0
        for _, rel, symbols in entries:
            block = [rel] + [f"  {s}" for s in symbols[:12]]
            cost = count("\n".join(block)) + 1
            if used + cost > max_tokens:
                break
            lines.extend(block)
            used += cost
        omitted = len(entries) - sum(1 for line in lines if not line.startswith(" "))
        if omitted > 0:
            lines.append(f"[... {omitted} more files not shown ...]")
        return "\n".join(lines)
