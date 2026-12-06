"""Friendly errors: what happened, why, and what to do next. No tracebacks unless --debug."""

from __future__ import annotations

import traceback
from dataclasses import dataclass, field

import httpx
from rich.console import Console
from rich.text import Text

from pablo.errors import ModelError
from pablo.ui.theme import config_of, glyphs_for


@dataclass(frozen=True)
class FriendlyError:
    what: str
    why: str | None = None
    next_steps: tuple[str, ...] = field(default_factory=tuple)


def explain_model_error(message: str) -> FriendlyError:
    """Turn the text of a ModelError into advice. The patterns match what openai_compat raises."""
    low = message.lower()
    if "connection error" in low or "connect" in low and "refused" in low:
        return FriendlyError(
            "Can't reach the model server",
            message,
            (
                "Start Ollama ('ollama serve' or open the Ollama app), then run: pablo doctor",
                "Using another server? Pass --endpoint http://HOST:PORT/v1",
            ),
        )
    if "http 404" in low or "not found" in low:
        return FriendlyError(
            "The server does not have that model",
            message,
            ("See what is installed: pablo doctor", "Install one with: ollama pull <model-name>"),
        )
    if ("context" in low or "too long" in low) and (
        "exceed" in low or "length" in low or "long" in low
    ):
        return FriendlyError(
            "The prompt did not fit the model's context window",
            message,
            (
                "Raise both: set OLLAMA_CONTEXT_LENGTH and pass --context to the same number",
                "Or pick a smaller task; 'pablo context' shows what filled the window",
            ),
        )
    if "http 5" in low:
        return FriendlyError(
            "The model server hit an error",
            message,
            ("Look at the server's own log", "Try again; if it repeats, restart the server"),
        )
    if "invalid json" in low or "unexpected reply" in low or "no content" in low:
        return FriendlyError(
            "The server's reply was not what Pablo expects",
            message,
            (
                "Check the endpoint ends with /v1 (Ollama: http://localhost:11434/v1)",
                "Run: pablo doctor",
            ),
        )
    return FriendlyError("The model request failed", message, ("Run: pablo doctor",))


def explain_stop(status: str, summary: str, *, chat: bool = False) -> FriendlyError | None:
    """Advice for a run that did not finish. None means it finished and needs no explanation."""
    if status == "finished":
        return None
    if status == "budget":
        which = summary.split(" reached")[0] if " reached" in summary else "limit"
        advice = (
            "Give a smaller task, or raise --max-steps.",
            "Let Pablo split the work: " + ("/team <goal>" if chat else "run with --team"),
            "See what the model was shown: pablo context",
        )
        return FriendlyError(f"Stopped: the {which} was reached", summary, advice)
    if status == "stuck":
        steps = [
            "Name the exact file or command in your task.",
            "pablo calibrate -m <model> finds the tool format your model handles best.",
        ]
        if chat:
            steps.append("/undo restores your files if something was half changed.")
        return FriendlyError("Stopped: the model was going in circles", summary, tuple(steps))
    if status == "error":
        body = summary.removeprefix("model error: ")
        err = explain_model_error(body)
        return FriendlyError(
            f"Stopped: {err.what[0].lower()}{err.what[1:]}", err.why, err.next_steps
        )
    if status == "cancelled":
        return FriendlyError("Cancelled", None, ())
    return FriendlyError(f"Stopped ({status})", summary, ())


def explain_exception(exc: BaseException) -> FriendlyError:
    if isinstance(exc, ModelError):
        return explain_model_error(str(exc))
    if isinstance(exc, httpx.ConnectError | httpx.ConnectTimeout):
        return explain_model_error(f"connection error: {exc}")
    if isinstance(exc, PermissionError):
        return FriendlyError(
            "Pablo was not allowed to use a file or folder",
            str(exc),
            ("Check the folder's permissions, or choose another with --workspace",),
        )
    if isinstance(exc, FileNotFoundError):
        return FriendlyError(
            "A file or folder was not found", str(exc), ("Check the path and try again",)
        )
    return FriendlyError(
        f"Something went wrong ({type(exc).__name__})",
        str(exc) or None,
        (
            "Run the same command again with --debug to see the full details",
            "If it keeps happening, send me that output and I will fix it",
        ),
    )


def error_block(console: Console, err: FriendlyError, *, level: str = "err") -> list[Text]:
    """The lines to print: a red headline, then Why and Next."""
    g = glyphs_for(console)
    lines: list[Text] = []
    head = Text()
    head.append(f"{g.fail} ", style=f"pablo.{level}")
    head.append(err.what, style=f"pablo.{level}")
    lines.append(head)
    if err.why:
        why = Text("  Why  ", style="pablo.muted")
        why.append(err.why.strip()[:400], style="pablo.text")
        lines.append(why)
    for i, step in enumerate(err.next_steps):
        row = Text("  Next " if i == 0 else "       ", style="pablo.muted")
        row.append(f"{g.arrow} ", style="pablo.accent")
        row.append(step, style="pablo.text")
        lines.append(row)
    return lines


def render_error(console: Console, err: FriendlyError, *, exc: BaseException | None = None) -> None:
    for line in error_block(console, err):
        console.print(line)
    if exc is not None and config_of(console).debug:
        console.print(Text("".join(traceback.format_exception(exc)), style="pablo.muted"))
