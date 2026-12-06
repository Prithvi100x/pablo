"""Reading what the user types: slash-command help and completion, history, and a fallback chain.

Order of preference: prompt_toolkit (install `pablo[ui]`), then readline (macOS and Linux, history
and Tab completion with no extra install), then plain input. Anything that is not a real terminal
(pipes, tests) always uses plain input so scripted sessions behave exactly as before.
"""

from __future__ import annotations

import contextlib
import difflib
import importlib
import os
import re
import sys
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.text import Text

from pablo.ui.theme import config_of

# (what you type, what it does). The single source for /help, Tab completion and "did you mean".
SLASH_COMMANDS: tuple[tuple[str, str], ...] = (
    ("/help", "show this help"),
    ("/mode [name]", "show or set the mode: plan, ask, auto-edit"),
    ("/model", "show the model in use"),
    ("/cost", "tokens used in this session"),
    ("/context", "what the model saw at the last step (Context Glass)"),
    ("/why <number>", "read one item from /context"),
    ("/last", "show the full output of the last tool call"),
    ("/notes", "list saved notes; /pin <text> saves one, /drop <number> removes one"),
    ("/team <goal>", "plan, split into subtasks and verify each"),
    ("/rewind <step>", "go back to just after that step (starts a new session)"),
    ("/diff", "show what the last task changed"),
    ("/undo", "restore the workspace to before the last task"),
    ("/clear", "forget the conversation"),
    ("/exit", "leave"),
)
EXTRA_NAMES = ("/pin", "/drop", "/quit")  # work, but are described under another command


def help_text() -> str:
    rows = [f"  {usage:<16} {what}" for usage, what in SLASH_COMMANDS]
    return "Commands:\n" + "\n".join(rows)


def command_names() -> list[str]:
    names = [usage.split()[0] for usage, _ in SLASH_COMMANDS]
    return sorted({*names, *EXTRA_NAMES})


def slash_candidates(prefix: str) -> list[str]:
    return [name for name in command_names() if name.startswith(prefix)]


def suggest_command(typed: str) -> str | None:
    """'Did you mean /context?' for a mistyped command."""
    close = difflib.get_close_matches(typed, command_names(), n=1, cutoff=0.6)
    return close[0] if close else None


def history_file() -> Path | None:
    """Where chat history is kept, or None if the user switched it off (PABLO_NO_HISTORY=1)."""
    if _truthy_env("PABLO_NO_HISTORY"):
        return None
    from platformdirs import user_data_dir

    return Path(user_data_dir("pablo")) / "chat_history"


def _private(path: Path) -> None:
    """History can contain pasted secrets, so keep it readable by this user only (POSIX)."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(exist_ok=True)
        if os.name == "posix":
            path.chmod(0o600)
    except OSError:
        pass


def _truthy_env(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _can_enhance() -> bool:
    return sys.stdin is not None and sys.stdin.isatty() and sys.stdout.isatty()


class LineReader:
    """`read()` returns one line. Raises EOFError / KeyboardInterrupt like input() does."""

    def __init__(
        self, console: Console, *, history: Path | None = None, enhance: bool | None = None
    ):
        self.console = console
        self.history = history
        self._pt: Any = None
        self._readline: Any = None
        if enhance if enhance is not None else _can_enhance():
            self._setup()

    # ----- setup -----
    def _setup(self) -> None:
        if self.history is not None:
            _private(self.history)
        if not _truthy_env("PABLO_SIMPLE_INPUT"):  # an escape hatch if a terminal misbehaves
            try:
                self._pt = self._make_prompt_toolkit()
                return
            except ImportError:
                pass
        try:
            # loaded untyped: readline does not exist on Windows (unless pyreadline3 provides it),
            # so its type stubs are empty there and mypy on Windows rejects every call
            readline: Any = importlib.import_module("readline")

            self._readline = readline
            readline.set_completer_delims(" \t\n")
            readline.set_completer(self._complete)
            # macOS Python is linked against libedit, which spells the binding differently
            if "libedit" in (readline.__doc__ or ""):
                readline.parse_and_bind("bind ^I rl_complete")  # MAC-VERIFY
            else:
                readline.parse_and_bind("tab: complete")
            readline.set_history_length(500)
            if self.history is not None and self.history.exists():
                readline.read_history_file(str(self.history))
        except (ImportError, OSError):
            self._readline = None

    @staticmethod
    def _complete(text: str, state: int) -> str | None:
        options = slash_candidates(text) if text.startswith("/") else []
        return options[state] if state < len(options) else None

    def _make_prompt_toolkit(self) -> Any:
        # Do not ask the terminal where the cursor is: some terminals never answer, and
        # prompt_toolkit then prints a warning. We do not need it (no reserved menu space).
        os.environ.setdefault("PROMPT_TOOLKIT_NO_CPR", "1")
        from prompt_toolkit import PromptSession
        from prompt_toolkit.completion import WordCompleter
        from prompt_toolkit.history import FileHistory, InMemoryHistory

        # WORD=True treats "/he" as one word (the slash is not a word character otherwise)
        completer = WordCompleter(command_names(), ignore_case=True, WORD=True)
        hist = FileHistory(str(self.history)) if self.history is not None else InMemoryHistory()
        return PromptSession(
            history=hist,
            completer=completer,
            complete_while_typing=True,
            reserve_space_for_menu=0,  # the default pushes 8 blank lines into the scrollback
        )

    # ----- reading -----
    def _prompt_text(self, label: str) -> Text:
        return Text(label, style="pablo.accent")

    def read(self, label: str = "pablo> ") -> str:
        if self._pt is not None:
            accent = "bold " + (config_of(self.console).palette.accent or "")
            return str(self._pt.prompt([(accent.strip(), label)]))
        if self._readline is None:
            return self.console.input(self._prompt_text(label))
        # readline must be told which characters take no width, or editing a long line
        # (history, Home, wrap) can overwrite the prompt.
        with self.console.capture() as captured:
            self.console.print(self._prompt_text(label), end="")
        ansi = re.sub(r"(\x1b\[[0-9;]*m)", "\x01\\1\x02", captured.get())
        return input(ansi)

    def close(self) -> None:
        if self._readline is not None and self.history is not None:
            with contextlib.suppress(OSError):
                self._readline.write_history_file(str(self.history))
