"""Things Pablo shows: the welcome screen, tool cards, the approval panel and the run summary."""

from __future__ import annotations

import platform
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from rich.console import Console, Group, RenderableType
from rich.table import Table
from rich.text import Text

from pablo.runtime.loop import ApprovalRequest
from pablo.ui.banner import banner
from pablo.ui.theme import glyphs_for
from pablo.ui.widgets import (
    card,
    context_bar,
    fit_line,
    fmt_duration,
    fmt_tokens,
    risk_badge,
    short,
)

# ----------------------------------------------------------------------------- welcome
DEFAULT_ENDPOINT = "http://localhost:11434/v1"


def probe_models(endpoint: str, timeout: float = 1.0) -> list[str] | None:
    """Ask the model server which models it has. None means it could not be reached."""
    try:
        resp = httpx.get(endpoint.rstrip("/") + "/models", timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
    except (httpx.HTTPError, ValueError):
        return None
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        return None
    return [str(m.get("id", "?")) for m in payload["data"] if isinstance(m, dict)]


@dataclass
class WelcomeState:
    workspace: Path
    endpoint: str
    models: list[str] | None  # None: server not reachable
    git: bool
    sessions: int
    last_session: str | None
    os_name: str = field(default_factory=lambda: f"{platform.system()} {platform.machine()}")
    python: str = field(default_factory=lambda: sys.version.split()[0])


def gather_welcome_state(
    workspace: Path,
    endpoint: str = DEFAULT_ENDPOINT,
    *,
    probe: Callable[[str], list[str] | None] = probe_models,
) -> WelcomeState:
    """Look at the real situation: server, git, saved sessions. Nothing here is assumed."""
    from pablo.memory.session import list_sessions

    try:
        found = list_sessions(workspace / ".pablo")
    except OSError:
        found = []
    return WelcomeState(
        workspace=workspace,
        endpoint=endpoint,
        models=probe(endpoint),
        git=shutil.which("git") is not None,
        sessions=len(found),
        last_session=found[0].run_id if found else None,
    )


def _row(table: Table, key: str, value: Text) -> None:
    table.add_row(Text(key, style="pablo.muted"), value)


def welcome_screen(
    console: Console, state: WelcomeState, *, show_banner: bool = True
) -> RenderableType:
    g = glyphs_for(console)
    table = Table.grid(padding=(0, 2))
    table.add_column(no_wrap=True)
    table.add_column(overflow="fold")

    server = Text()
    if state.models is None:
        server.append(f"{g.fail} not reachable", style="pablo.warn")
        server.append("  start Ollama, then run: pablo doctor", style="pablo.muted")
    else:
        server.append(f"{g.dot} reachable", style="pablo.ok")
        names = ", ".join(state.models[:3]) + (
            f" +{len(state.models) - 3}" if len(state.models) > 3 else ""
        )
        count = f"{len(state.models)} model{'s' if len(state.models) != 1 else ''}"
        server.append(
            f" {g.sep} {count}"
            + (f" ({names})" if state.models else " (pull one: ollama pull <model>)"),
            style="pablo.text",
        )
    _row(table, "Model server", server)
    _row(table, "Workspace", Text(str(state.workspace), style="pablo.text"))
    git = Text()
    if state.git:
        git.append(f"{g.dot} found", style="pablo.ok")
        git.append(f" {g.sep} snapshots and undo available", style="pablo.muted")
    else:
        git.append(f"{g.fail} not found", style="pablo.warn")
        git.append(f" {g.sep} snapshots and undo are off", style="pablo.muted")
    _row(table, "Git", git)
    if state.sessions:
        sessions = Text(f"{state.sessions} saved here", style="pablo.text")
        sessions.append(f" {g.sep} last {state.last_session}", style="pablo.muted")
    else:
        sessions = Text("none yet", style="pablo.muted")
    _row(table, "Sessions", sessions)
    _row(
        table,
        "Agents",
        Text("one agent; /team plans, works and verifies in turn", style="pablo.text"),
    )

    model = state.models[0] if state.models else "<model>"
    tips = Table.grid(padding=(0, 2))
    tips.add_column(no_wrap=True)
    tips.add_column(overflow="fold")
    for command, what in (
        (f"pablo chat -m {model}", "talk to it; type /help inside"),
        ('pablo run "add a test"', "do one task, then exit"),
        ("pablo check", "test Pablo on this computer"),
        (f"pablo calibrate -m {model}", "find the best settings for your model"),
        ("pablo --help", "every command"),
    ):
        tips.add_row(Text(command, style="pablo.tool"), Text(what, style="pablo.muted"))

    parts: list[RenderableType] = []
    if show_banner:
        parts += [banner(console), Text("")]
    parts += [
        card(console, table, title=Text("Ready", style="pablo.title")),
        Text(""),
        Text("Try", style="pablo.title"),
        tips,
    ]
    return Group(*parts)


# ----------------------------------------------------------------------------- tool cards
READ_ONLY_TOOLS = {"read_file", "list_dir", "note", "finish"}
BULKY_ARGS = {"content", "new_text", "old_text", "text"}
SHOW_MORE = {"run_command": 6}  # a command's output is the point, so show more of it
PREVIEW_OK = 2
PREVIEW_FAIL = 6


def describe_args(args: dict[str, Any], limit: int = 70) -> str:
    parts = []
    for key, value in args.items():
        if key in BULKY_ARGS and isinstance(value, str):
            n = len(value.splitlines()) or 1
            parts.append(f"{key}=<{n} line{'s' if n != 1 else ''}>")
        else:
            parts.append(f"{key}={short(value, limit)}")
    return "  ".join(parts)


def tool_header(
    console: Console, name: str, args: dict[str, Any], task_id: str | None = None
) -> Text:
    """One tool call. `task_id` labels it when several subtasks run at the same time."""
    g = glyphs_for(console)
    style = "pablo.tool" if name in READ_ONLY_TOOLS else "pablo.accent"
    line = Text()
    if task_id:
        line.append(f"{task_id} ", style="pablo.muted")
    line.append(f"{g.play} ", style=style)
    start = len(line)
    line.append(name, style=style)
    line.stylize("bold", start, len(line))
    detail = describe_args(args)
    if detail:
        line.append(f"  {detail}", style="pablo.muted")
    return fit_line(console, line)


def tool_result_lines(
    console: Console,
    name: str,
    output: str,
    ok: bool,
    *,
    seconds: float | None = None,
    error_code: str | None = None,
    expand_hint: bool = False,
) -> list[Text]:
    """A collapsed result: one status line, a few preview lines, and how to see the rest."""
    g = glyphs_for(console)
    lines = output.splitlines() or [""]
    status = Text("  ")
    if ok:
        status.append(g.ok, style="pablo.ok")
        status.append(
            " no output"
            if not output.strip()
            else f" {len(lines)} line{'s' if len(lines) != 1 else ''}",
            style="pablo.muted",
        )
    else:
        status.append(f"{g.fail} {error_code or 'failed'}", style="pablo.err")
    if seconds is not None and seconds >= 0.5:
        status.append(f" {g.sep} {fmt_duration(seconds)}", style="pablo.muted")
    out = [status]
    if not output.strip():
        return out
    limit = PREVIEW_FAIL if not ok else SHOW_MORE.get(name, PREVIEW_OK)
    for line in lines[:limit]:
        out.append(
            Text("    " + short(line, 160, g.ellipsis), style="pablo.muted" if ok else "pablo.err")
        )
    if len(lines) > limit:
        hidden = len(lines) - limit
        more = Text(
            f"    {g.ellipsis} {hidden} more line{'s' if hidden != 1 else ''}", style="pablo.faint"
        )
        if expand_hint:
            more.append(f" {g.sep} /last to expand", style="pablo.faint")
        out.append(more)
    return out


# ----------------------------------------------------------------------------- approval
def diff_text(preview: str) -> Text:
    """Colour a diff by line, using the theme (no external highlighter, so every theme matches)."""
    text = Text()
    for line in preview.splitlines():
        if line.startswith("+") and not line.startswith("+++"):
            style = "pablo.ok"
        elif line.startswith("-") and not line.startswith("---"):
            style = "pablo.err"
        elif line.startswith(("@@", "---", "+++", "new file")):
            style = "pablo.tool"
        else:
            style = "pablo.muted"
        text.append(line + "\n", style=style)
    text.rstrip()
    return text


def approval_panel(console: Console, req: ApprovalRequest) -> RenderableType:
    body: list[RenderableType] = [
        risk_badge(console, req.risk),
        Text(req.summary, style="bold"),
        Text(f"Why: {req.reason}", style="pablo.muted"),
    ]
    if req.preview and req.preview.strip() != req.summary.removeprefix("run: ").strip():
        looks_like_diff = req.preview.lstrip().startswith(("---", "new file", "@@"))
        body.append(Text(""))
        body.append(diff_text(req.preview) if looks_like_diff else Text(req.preview))
    return card(
        console, Group(*body), title=Text("approval needed", style="pablo.warn"), level="warn"
    )


# ----------------------------------------------------------------------------- summaries
@dataclass
class RunSummary:
    status: str
    summary: str
    steps: int
    seconds: float
    tokens: int
    changed: list[str]
    ctx_used: int | None = None
    ctx_cap: int | None = None
    session_id: str | None = None
    can_undo: bool = False
    verified: str | None = None  # a sentence, only when something really verified the work
    team: bool = False


def stats_line(console: Console, s: RunSummary) -> Text:
    g = glyphs_for(console)
    line = Text(f"{s.steps} step{'s' if s.steps != 1 else ''}", style="pablo.text")
    line.append(
        f" {g.sep} {fmt_duration(s.seconds)} {g.sep} {fmt_tokens(s.tokens)} tokens",
        style="pablo.muted",
    )
    return line


def summary_body(console: Console, s: RunSummary) -> RenderableType:
    g = glyphs_for(console)
    rows = Table.grid(padding=(0, 2))
    rows.add_column(no_wrap=True)
    rows.add_column(overflow="fold")
    stats = stats_line(console, s)
    if s.ctx_used is not None and s.ctx_cap:
        stats.append("   ctx ", style="pablo.muted")
        stats.append_text(context_bar(console, s.ctx_used, s.ctx_cap, width=12))
    if s.changed:
        shown = ", ".join(s.changed[:5]) + (
            f" +{len(s.changed) - 5} more" if len(s.changed) > 5 else ""
        )
        rows.add_row(Text("changed", style="pablo.muted"), Text(shown, style="pablo.text"))
    if s.verified:
        rows.add_row(Text("verified", style="pablo.muted"), Text(s.verified, style="pablo.ok"))
    elif s.changed and not s.team:
        rows.add_row(
            Text("verified", style="pablo.muted"),
            Text(
                'not checked. Add --team --check "<cmd>" to verify',
                style="pablo.muted",
            ),
        )
    tail = []
    if s.can_undo and s.changed:
        tail.append("/undo restores the files")
    if s.session_id:
        tail.append(f"session {s.session_id}")
    if tail:
        rows.add_row(Text(""), Text(f" {g.sep} ".join(tail), style="pablo.faint"))
    parts: list[RenderableType] = [Text(s.summary.strip(), style="pablo.text"), Text(""), stats]
    if rows.row_count:
        parts += [Text(""), rows]
    return Group(*parts)


def summary_card(console: Console, s: RunSummary) -> RenderableType:
    g = glyphs_for(console)
    title = Text()
    title.append(f"{g.ok} ", style="pablo.ok")
    title.append("team: finished" if s.team else "done", style="pablo.ok")
    return card(console, summary_body(console, s), title=title, level="ok")


def engine_result_line(console: Console, data: dict[str, Any], task_id: str | None = None) -> Text:
    """What one harness achieved on one attempt of a subtask (from the `engine_result` event)."""
    g = glyphs_for(console)
    passed = bool(data["passed"])
    line = Text("  ")
    if task_id:
        line.append(f"{task_id} ", style="pablo.muted")
    line.append(f"{data['engine']}: ", style="pablo.accent")
    if passed:
        proof = "verified" if data["verified"] else "not verified by a command"
        line.append(f"{g.ok} passed ({proof})", style="pablo.ok")
    else:
        reason = str(data.get("reason") or "")
        guard = reason.startswith(("made ", "changed Python"))
        why = short(reason, 70, g.ellipsis) if guard else f"{data['status']}, did not pass"
        line.append(f"{g.fail} {why}", style="pablo.err")
    files = data.get("files") or []
    if files:
        line.append(
            f" {g.sep} {len(files)} file{'s' if len(files) != 1 else ''}", style="pablo.muted"
        )
    if data.get("chosen"):  # before the check result, so a narrow screen never cuts it
        line.append(f" {g.sep} kept", style="pablo.ok")
    if data.get("check"):
        line.append(f" {g.sep} check: {data['check']}", style="pablo.muted")
    return fit_line(console, line)


def restored_line(console: Console, data: dict[str, Any]) -> Text:
    """The run made the person's check worse, so the files it wrote were put back."""
    g = glyphs_for(console)
    files = list(data.get("files") or [])
    line = Text(f"{g.retry} the run made ", style="pablo.warn")
    line.append(f"`{data['command']}`", style="pablo.accent")
    line.append(f" worse ({data['before']} {g.arrow} {data['after']}); ", style="pablo.warn")
    count = f"{len(files)} file{'s' if len(files) != 1 else ''}"
    line.append(f"put back {count} it wrote", style="pablo.warn")
    if files:
        line.append(f" {g.sep} {', '.join(files[:4])}", style="pablo.muted")
        if len(files) > 4:
            line.append(f" +{len(files) - 4}", style="pablo.muted")
    return line


def check_found_line(console: Console, data: dict[str, Any]) -> Text:
    """Which command Pablo will check the work with (the `auto_check` event)."""
    g = glyphs_for(console)
    where = "your --check" if data.get("source") == "given" else "found in the project"
    line = Text(f"{g.dot} check: ", style="pablo.muted")
    line.append(str(data["command"]), style="pablo.accent")
    line.append(f" ({where})", style="pablo.muted")
    if data.get("score"):
        state = "passes" if data.get("ok") else str(data["score"])
        line.append(f" {g.sep} at the start: {state}", style="pablo.muted")
    return fit_line(console, line)


DRAFT_WORDS = {
    "passed": ("passed", "pablo.ok"),
    "kept": ("kept (better)", "pablo.ok"),
    "discarded": ("thrown away", "pablo.warn"),
    "unusable": ("not usable", "pablo.warn"),
    "refused": ("not approved", "pablo.warn"),
}


def draft_line(console: Console, data: dict[str, Any]) -> Text:
    """The one-reply first draft and what became of it (the `draft` event)."""
    g = glyphs_for(console)
    status = str(data.get("status"))
    words, style = DRAFT_WORDS.get(status, (status, "pablo.muted"))
    mark = g.ok if status in ("passed", "kept") else g.fail
    line = Text(f"{mark} first draft (one reply): ", style=style)
    line.append(words, style=style)
    if data.get("after"):
        line.append(f" {g.sep} {data['before']} {g.arrow} {data['after']}", style="pablo.muted")
    files = list(data.get("files") or [])
    if files and status in ("passed", "kept"):
        line.append(f" {g.sep} {', '.join(files[:4])}", style="pablo.muted")
        if len(files) > 4:
            line.append(f" +{len(files) - 4}", style="pablo.muted")
    return fit_line(console, line)
