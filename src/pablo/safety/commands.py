"""Parse a shell command and decide whether it is read-only. Conservative by design:
anything unclear is NOT read-only and therefore needs approval. This is a convenience filter,
not a security boundary (see docs/THREAT_MODEL.md once written; use a sandbox for isolation)."""

from __future__ import annotations

import shlex
import sys
from dataclasses import dataclass, field

from pablo.safety.pathjail import JailError, PathJail

SEPARATORS = {";", "&&", "||", "|", "|&"}
SHELLS = {"sh", "bash", "zsh", "dash", "fish", "powershell", "pwsh", "cmd", "iex"}
HARD_DENY = {
    "sudo", "su", "doas", "mkfs", "shutdown", "reboot", "halt", "poweroff", "diskpart", "format",
}  # fmt: skip
SAFE_SIMPLE = {
    "ls", "dir", "pwd", "cat", "head", "tail", "wc", "echo", "which", "where", "type", "whoami",
    "uname", "file", "stat", "du", "df", "tree", "sort", "uniq", "diff", "cmp", "grep", "egrep",
    "fgrep", "rg", "cut", "basename", "dirname", "realpath", "readlink", "find",
    "get-childitem", "get-content", "get-location", "select-string", "get-item",
    "measure-object", "findstr",
}  # fmt: skip
GIT_READONLY = {
    "status", "diff", "log", "show", "rev-parse", "ls-files", "blame", "describe", "shortlog",
}  # fmt: skip
FIND_UNSAFE = {
    "-exec", "-execdir", "-ok", "-okdir", "-delete", "-fprint", "-fprint0", "-fprintf", "-fls",
}  # fmt: skip
ALWAYS_KEY_TWO_WORDS = {"git", "npm", "pip", "cargo", "uv", "pnpm", "yarn", "docker", "make"}


@dataclass
class CommandAnalysis:
    segments: list[list[str]] = field(default_factory=list)
    unsafe_reason: str | None = None  # why it cannot be auto-approved
    hard_deny: str | None = None  # refuse outright
    read_only: bool = False

    def always_key(self) -> str | None:
        """Prefix the user may approve for the whole session ('pytest', 'git commit')."""
        if self.hard_deny or len(self.segments) != 1 or not self.segments[0]:
            return None
        if self.unsafe_reason and self.unsafe_reason.startswith(("shell syntax", "redirect")):
            return None
        seg = self.segments[0]
        name = _base(seg[0])
        if name in ALWAYS_KEY_TWO_WORDS and len(seg) > 1 and not seg[1].startswith("-"):
            return f"{name} {seg[1]}"
        return name


def _base(token: str) -> str:
    name = token.replace("\\", "/").rsplit("/", 1)[-1].lower()
    return name[:-4] if name.endswith(".exe") else name


def _tokenize(command: str, posix: bool) -> list[str] | None:
    try:
        lex = shlex.shlex(command, posix=posix, punctuation_chars=True)
        lex.whitespace_split = True
        return list(lex)
    except ValueError:
        return None


def _path_args_inside(args: list[str], jail: PathJail) -> str | None:
    """None if every path-like argument stays inside the workspace; else the reason."""
    for tok in args:
        cand = tok
        if tok.startswith("-"):
            if "=" in tok:
                cand = tok.split("=", 1)[1]
            elif "/" in tok or "\\" in tok:
                cand = tok[min(i for i in (tok.find("/"), tok.find("\\")) if i >= 0) :]
            else:
                continue
        if not cand:
            continue
        if any(ch in cand for ch in "$`%") or cand.startswith("~"):
            return f"argument '{tok}' uses variable or home expansion"
        try:
            jail.check(cand)
        except JailError:
            return f"argument '{tok}' is outside the workspace or protected"
    return None


GREP_FAMILY = {"grep", "egrep", "fgrep"}
RG_HIDDEN_LONG = {"--hidden", "--unrestricted", "--no-ignore", "--no-ignore-vcs", "--no-ignore-dot"}


def _is_recursive_grep(args: list[str]) -> bool:
    for tok in args:
        if tok in {"--recursive", "--dereference-recursive"}:
            return True
        if tok.startswith("-") and not tok.startswith("--") and any(c in "rR" for c in tok[1:]):
            return True
    return False


def _hidden_file_risk(name: str, args: list[str], jail: PathJail) -> str | None:
    """Reasons an otherwise read-only command could read secret dotfiles such as .env."""
    for tok in args:
        if any(c in tok for c in "*?[") and (tok.startswith(".") or "/." in tok):
            return f"glob '{tok}' may match hidden files such as .env"
    if name == "rg" and any(
        tok in RG_HIDDEN_LONG
        or (tok.startswith("-") and not tok.startswith("--") and any(c in "u." for c in tok[1:]))
        for tok in args
    ):
        return "rg option that searches hidden or ignored files"
    if name in GREP_FAMILY and _is_recursive_grep(args):
        operands = [a for a in args if not a.startswith("-")]
        pattern_given_by_flag = any(a in {"-e", "-f"} for a in args)
        paths = operands if pattern_given_by_flag else operands[1:]
        if not paths:
            return "recursive grep of the whole workspace may read hidden files such as .env"
        for path in paths:
            try:
                if jail.check(path) == jail.root:
                    return "recursive grep of the workspace root may read hidden files such as .env"
            except JailError:
                return f"argument '{path}' is outside the workspace or protected"
    return None


def _segment_problem(seg: list[str], jail: PathJail) -> str | None:
    """None if the segment is a known read-only command; else why it is not."""
    if not seg:
        return "empty command segment"
    first = seg[0]
    if "=" in first and not first.startswith("-"):
        return "environment assignment before the command"
    if "/" in first or "\\" in first:
        return f"'{first}' is run by path"
    name = _base(first)
    args = seg[1:]
    if name == "git":
        sub = next((a for a in args if not a.startswith("-")), "")
        if sub not in GIT_READONLY:
            return f"git {sub or '(no subcommand)'} is not on the read-only list"
        if any(a.startswith(("--output", "--ext-diff", "--textconv")) for a in args):
            return "git option can write files or run programs"
    elif name in SAFE_SIMPLE:
        if name == "find" and any(a in FIND_UNSAFE for a in args):
            return "find with an action flag"
        if name == "sort" and any(a in {"-o"} or a.startswith("--output") for a in args):
            return "sort writes to a file"
        if name == "tree" and "-o" in args:
            return "tree writes to a file"
        if name == "rg" and any(a.startswith("--pre") for a in args):
            return "rg --pre runs a program"
        hidden = _hidden_file_risk(name, args, jail)
        if hidden:
            return hidden
    else:
        return f"'{name}' is not on the read-only allowlist"
    return _path_args_inside(args, jail)


def analyze(command: str, shell_name: str, jail: PathJail) -> CommandAnalysis:
    result = CommandAnalysis()
    if "\n" in command or "\r" in command:
        result.unsafe_reason = "shell syntax: multi-line command"
    elif any(marker in command for marker in ("$(", "`", "<(", ">(")):
        result.unsafe_reason = "shell syntax: command substitution"
    tokens = _tokenize(command, posix=shell_name != "powershell")
    if tokens is None:
        result.unsafe_reason = result.unsafe_reason or "shell syntax: unbalanced quotes"
        return result
    current: list[str] = []
    seps: list[str] = []
    for tok in tokens:
        if tok in SEPARATORS:
            result.segments.append(current)
            seps.append(tok)
            current = []
        elif tok in {"(", ")", "&"}:
            result.unsafe_reason = result.unsafe_reason or "shell syntax: grouping or background"
            current.append(tok)
        elif set(tok) <= set("<>&|;") and any(c in tok for c in "<>"):
            result.unsafe_reason = result.unsafe_reason or "redirect: output or input redirection"
            current.append(tok)
        else:
            current.append(tok)
    result.segments.append(current)

    for i, seg in enumerate(result.segments):
        if not seg:
            continue
        name = _base(seg[0])
        if name in HARD_DENY:
            result.hard_deny = f"'{name}' is not allowed"
        if name == "rm" and any(a in {"/", "/*", "~", "~/", "~/*"} for a in seg[1:]):
            result.hard_deny = "refusing to delete the filesystem root or home directory"
        if i > 0 and seps[i - 1] in {"|", "|&"} and name in SHELLS:
            prev = _base(result.segments[i - 1][0]) if result.segments[i - 1] else ""
            if prev in {"curl", "wget", "invoke-webrequest", "iwr"}:
                result.hard_deny = "piping a download into a shell is not allowed"
    if result.hard_deny or result.unsafe_reason:
        return result
    for seg in result.segments:
        problem = _segment_problem(seg, jail)
        if problem:
            result.unsafe_reason = problem
            return result
    result.read_only = True
    return result


def current_shell_name() -> str:
    return "powershell" if sys.platform == "win32" else "sh"
