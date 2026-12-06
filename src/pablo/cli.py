"""Command line entry point: doctor, run, chat, sessions (more commands live in cli_extra)."""

from __future__ import annotations

import asyncio
import contextlib
import platform
import shutil
import sys
from collections.abc import Coroutine
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, TypeVar

import httpx
import typer
from rich.markup import escape
from rich.table import Table
from rich.text import Text

from pablo import __version__
from pablo.agents.claude_code import ClaudeSettings, find_claude
from pablo.agents.orchestrator import OrchestrationResult, Orchestrator, parse_engines
from pablo.config import ConfigError, resolve_profile
from pablo.context.builder import ContextManifest
from pablo.context.repomap import RepoMap
from pablo.harness import HarnessOptions, make_loop
from pablo.memory.session import (
    SessionStore,
    find_session,
    last_step,
    list_sessions,
    load_events,
    restore_state,
)
from pablo.memory.snapshots import SnapshotStore
from pablo.memory.timetravel import fork_transcript, snapshot_for_step
from pablo.models.base import Message, ModelClient, ModelProfile, Usage
from pablo.models.openai_compat import OpenAICompatClient
from pablo.platform.browsers import find_browser
from pablo.platform.shells import default_shell
from pablo.runtime.loop import Approver, Event, RunResult
from pablo.runtime.state import AgentState
from pablo.safety.permissions import Mode, PermissionEngine
from pablo.tools.base import ToolContext
from pablo.ui import (
    ConsoleUI,
    PabloConsole,
    UIConfig,
    is_interactive,
    render_item,
    render_manifest,
    resolve_config,
)
from pablo.ui.banner import banner
from pablo.ui.errors import FriendlyError, explain_exception, render_error
from pablo.ui.panels import diff_text, gather_welcome_state, welcome_screen
from pablo.ui.prompts import LineReader, help_text, history_file, suggest_command
from pablo.ui.theme import config_of

app = typer.Typer(
    name="pablo",
    help="Pablo: a cross-platform multi-agent CLI harness built for small local models.",
    add_completion=False,
    pretty_exceptions_enable=False,  # friendly errors: pablo.ui.errors; --debug adds detail
)


def _initial_config() -> UIConfig | None:
    try:
        return resolve_config()
    except ValueError:  # a bad PABLO_THEME is reported properly by the callback
        return None


console = PabloConsole(_initial_config())
T = TypeVar("T")
PROTOCOLS = ("native", "json", "text")


def make_client(profile: ModelProfile) -> ModelClient:
    """Create the model client. Tests replace this with a scripted fake."""
    return OpenAICompatClient(profile)


def _version(value: bool) -> None:
    if value:
        typer.echo(f"pablo {__version__}")
        raise typer.Exit()


def _utf8_output() -> None:
    """On Windows, redirected output defaults to the ANSI code page (cp1252), which cannot hold
    Pablo's symbols; write UTF-8 there instead, replacing anything unencodable. WINDOWS-VERIFY"""
    if sys.platform != "win32":
        return
    for stream in (sys.stdout, sys.stderr):
        encoding = (getattr(stream, "encoding", None) or "").lower().replace("-", "")
        reconfigure = getattr(stream, "reconfigure", None)
        if encoding != "utf8" and reconfigure is not None:
            with contextlib.suppress(OSError, ValueError):
                reconfigure(encoding="utf-8", errors="replace")


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    version: bool = typer.Option(
        False, "--version", callback=_version, is_eager=True, help="Show version and exit."
    ),
    theme: str | None = typer.Option(
        None, "--theme", help="dark, light, mono or auto (also: PABLO_THEME)."
    ),
    plain: bool = typer.Option(
        False, "--plain", help="No colour, boxes, banner or animation: for logs and screen readers."
    ),
    no_banner: bool = typer.Option(False, "--no-banner", help="Do not print the PABLO banner."),
    debug: bool = typer.Option(
        False, "--debug", help="Show full error details (also: PABLO_DEBUG)."
    ),
) -> None:
    """Pablo."""
    _utf8_output()
    try:
        console.configure(
            resolve_config(theme, plain=plain or None, no_banner=no_banner, debug=debug)
        )
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    if ctx.invoked_subcommand is None:
        _welcome()
        raise typer.Exit()


def _welcome() -> None:
    state = gather_welcome_state(Path.cwd())
    console.print(welcome_screen(console, state, show_banner=config_of(console).banner))


@app.command()
def welcome() -> None:
    """Show the welcome screen: what is ready on this computer, and what to try."""
    _welcome()


# ---------------------------------------------------------------- doctor
@app.command()
def doctor(
    endpoint: str = typer.Option(
        "http://localhost:11434/v1", help="OpenAI-compatible endpoint to check."
    ),
) -> None:
    """Check your setup: OS, shell, git, and whether a local model server is reachable."""
    shell = default_shell()
    console.print(f"[bold]pablo[/bold] {__version__}")
    console.print(escape(f"OS: {platform.system()} {platform.release()} ({platform.machine()})"))
    console.print(f"Python: {sys.version.split()[0]}")
    console.print(f"Shell: {shell.name}")
    if shutil.which("git"):
        console.print("git: found (undo and snapshots available)")
    else:
        console.print("[yellow]git: not found (undo and snapshots disabled)[/yellow]")
    console.print(f"Workspace: {escape(str(Path.cwd()))}")
    claude_bin = find_claude()
    if claude_bin:
        console.print(Text(f"claude: found at {claude_bin} (--engine claude or pablo+claude)"))
    else:
        console.print(
            Text(
                "claude: not found (optional; npm install -g @anthropic-ai/claude-code, "
                "then run `claude` once to sign in)",
                style="pablo.muted",
            )
        )
    browser_bin = find_browser()
    if browser_bin:
        console.print(Text(f"browser: {browser_bin} (--browser gives agents browse_web)"))
    else:
        console.print(
            Text("browser: none found (browse_web falls back to plain HTTP)", style="pablo.muted")
        )
    url = endpoint.rstrip("/") + "/models"
    try:
        resp = httpx.get(url, timeout=3.0)
        resp.raise_for_status()
        payload = resp.json()
    except (httpx.HTTPError, ValueError) as exc:
        console.print(
            f"[red]Model server not reachable at {escape(endpoint)}[/red] ({type(exc).__name__})"
        )
        console.print("Start Ollama with 'ollama serve' (or open the Ollama app), then retry.")
        raise typer.Exit(code=1) from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        console.print(
            f"[red]Reached {escape(url)} but the reply is not an OpenAI-style model list.[/red]"
        )
        console.print("Check that the endpoint ends with /v1 (Ollama: http://localhost:11434/v1).")
        raise typer.Exit(code=1)
    names = [m.get("id", "?") for m in payload["data"] if isinstance(m, dict)]
    console.print(f"[green]Model server reachable at {escape(endpoint)}[/green]")
    if names:
        console.print("Models: " + escape(", ".join(names)))
    else:
        console.print("No models installed yet. Try: ollama pull <model-name>")


# ---------------------------------------------------------------- session
@dataclass
class Session:
    workspace: Path
    profile: ModelProfile
    permissions: PermissionEngine
    ctx: ToolContext
    snapshots: SnapshotStore | None
    store: SessionStore
    ui: ConsoleUI
    options: HarnessOptions
    approver: Approver | None
    repo: RepoMap
    state: AgentState = field(default_factory=AgentState)
    usage: Usage = field(default_factory=lambda: Usage(0, 0))
    next_step: int = 1
    last_manifest: ContextManifest | None = None

    def _watch(self, event: Event) -> None:
        if event.kind == "context":
            self.last_manifest = event.data["manifest"]

    def _observers(self) -> list[Any]:
        return [self.ui, self.store, self._watch]

    async def run_task(self, task: str, *, check: str | None = None) -> RunResult:
        client = make_client(self.profile)
        loop = make_loop(
            client,
            self.ctx,
            options=self.options,
            state=self.state,
            observers=self._observers(),
            approver=self.approver,
            snapshots=self.snapshots,
            permissions=self.permissions,
            repo=self.repo,
            run_id=self.store.run_id,
            first_step=self.next_step,
            check=check,
        )
        self.ui.begin_run(first_step=self.next_step, session_id=self.store.run_id)
        try:
            result = await loop.run(task)
        finally:
            self.ui.end_run()
            self.next_step = loop.next_step
            await _close(client)
        self.usage.prompt_tokens += result.usage.prompt_tokens
        self.usage.completion_tokens += result.usage.completion_tokens
        return result

    async def run_team(
        self,
        goal: str,
        *,
        check: str | None = None,
        planner_model: str | None = None,
        best_of: int | None = None,
        plan: bool = True,
    ) -> OrchestrationResult:
        client = make_client(self.profile)
        planner = None
        if planner_model:
            planner = make_client(replace(self.profile, name=planner_model, model=planner_model))
        orch = Orchestrator(
            client,
            self.ctx,
            options=self.options,
            permissions=self.permissions,
            observers=self._observers(),
            approver=self.approver,
            snapshots=self.snapshots,
            repo=self.repo,
            planner_client=planner,
            state_dir=self.workspace / ".pablo",
            run_id=self.store.run_id,
            first_step=self.next_step,
            global_check=check,
            max_attempts=best_of or 3,
            clean_retry=bool(best_of) and self.snapshots is not None,
            vary_temperature=bool(best_of),
            parallel=self.options.parallel,
            prefer=self.options.prefer,
            engines=parse_engines(self.options.engines),
            claude=ClaudeSettings(
                model=self.options.claude_model, endpoint=self.options.claude_endpoint
            ),
            plan=plan,
        )
        self.ui.begin_run(team=True, first_step=self.next_step, session_id=self.store.run_id)
        try:
            result = await orch.run(goal)
        finally:
            self.ui.end_run()
            self.next_step = orch.next_step
            await _close(client)
            if planner is not None:
                await _close(planner)
        self.usage.prompt_tokens += result.usage.prompt_tokens
        self.usage.completion_tokens += result.usage.completion_tokens
        self.state.baseline_snapshot = orch.first_baseline
        # keep the conversation useful for follow-up chat: the goal and what happened
        summary = Message("assistant", result.summary)
        self.state.add_user(goal)
        self.state.add_group([summary], self.next_step - 1)
        self.store(Event("user", {"text": goal}))
        self.store(Event("turn", {"messages": [summary], "step": self.next_step - 1}))
        return result


async def _close(client: ModelClient) -> None:
    aclose = getattr(client, "aclose", None)
    if aclose is not None:
        await aclose()


def _fail(message: str, *next_steps: str) -> typer.Exit:
    err = FriendlyError(f"Error: {message}", None, tuple(next_steps))
    render_error(console, err)
    return typer.Exit(code=2)


def build_session(
    *,
    workspace: Path,
    model: str | None,
    endpoint: str | None,
    profile: str | None,
    profiles_file: Path | None,
    context: int | None,
    mode: Mode,
    max_steps: int,
    interactive: bool | None,
    snapshots: bool,
    resume: str | None,
    protocol: str | None = None,
    store: SessionStore | None = None,
    in_chat: bool = False,
    browser: bool = False,
    parallel: int = 1,
    engine: str = "pablo",
    claude_model: str | None = None,
    claude_endpoint: str | None = None,
    prefer: str | None = None,
    verify: bool = False,
) -> Session:
    workspace = workspace.resolve()
    try:
        engines = parse_engines(engine)
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    if "claude" in engines and find_claude() is None:
        raise _fail(
            "the claude CLI was not found, so --engine claude cannot run",
            "Install it: npm install -g @anthropic-ai/claude-code",
            "Run `claude` once to sign in (it opens your browser), then try again.",
            "Or point PABLO_CLAUDE_BIN at it.",
        )
    if not workspace.is_dir():
        raise _fail(f"workspace '{workspace}' is not a folder")
    try:
        chosen = resolve_profile(
            workspace=workspace,
            profile=profile,
            profiles_file=profiles_file,
            model=model,
            endpoint=endpoint,
            context=context,
        )
    except ConfigError as exc:
        raise _fail(str(exc)) from exc
    if protocol:
        if protocol not in PROTOCOLS:
            raise _fail(f"--protocol must be one of: {', '.join(PROTOCOLS)}")
        chosen = replace(chosen, tool_protocol=protocol)
    state_dir = workspace / ".pablo"
    state = AgentState()
    run_id: str | None = None
    next_step = 1
    if resume:
        found = find_session(state_dir, resume)
        if found is None:
            raise _fail(f"no single saved session matches '{resume}' (see: pablo sessions)")
        events = load_events(found)
        state = restore_state(events)
        run_id = found.stem
        next_step = last_step(events) + 1
    ctx = ToolContext.create(workspace)
    session_store = store or SessionStore(state_dir, run_id)
    session_store.write_meta(
        model=chosen.name, endpoint=chosen.endpoint, mode=mode.value, resumed=bool(resume),
        protocol=chosen.tool_protocol,
    )  # fmt: skip
    snaps = SnapshotStore(workspace) if snapshots else None
    if snaps is not None and not snaps.available:
        console.print("[yellow]git not found: snapshots and /undo are disabled.[/yellow]")
        snaps = None
    ask = interactive if interactive is not None else is_interactive()
    ui = ConsoleUI(console, max_steps=max_steps, in_chat=in_chat, snapshots=snaps is not None)
    return Session(
        workspace=workspace,
        profile=chosen,
        permissions=PermissionEngine(mode, ctx.jail, ctx.shell.name),
        ctx=ctx,
        snapshots=snaps,
        store=session_store,
        ui=ui,
        options=HarnessOptions(
            mode=mode,
            max_steps=max_steps,
            browser=browser,
            parallel=parallel,
            engines="+".join(engines),
            claude_endpoint=claude_endpoint,
            prefer=prefer,
            # on a local server Claude Code runs the same model unless told otherwise
            claude_model=claude_model or (chosen.model if claude_endpoint else None),
            auto_check=verify,
            failures_first=verify,
            draft_first=verify,
        ),
        approver=ui.approve if ask else None,
        repo=RepoMap(workspace),
        state=state,
        next_step=next_step,
    )


def run_blocking(coro: Coroutine[Any, Any, T]) -> T:
    try:
        return asyncio.run(coro)
    except KeyboardInterrupt:
        console.print("[yellow]Cancelled.[/yellow] Nothing further was run.")
        raise typer.Exit(code=130) from None


# shared options
WorkspaceOpt = typer.Option(Path("."), "--workspace", "-w", help="Folder the agent may work in.")
ModelOpt = typer.Option(
    None, "--model", "-m", help="Model name on your server (see 'pablo doctor')."
)
EndpointOpt = typer.Option(None, "--endpoint", help="OpenAI-compatible URL (default: Ollama).")
ProfileOpt = typer.Option(None, "--profile", "-p", help="Named profile from profiles.toml.")
ProfilesFileOpt = typer.Option(None, "--profiles-file", help="Path to a profiles.toml.")
ContextOpt = typer.Option(
    None, "--context", help="Context window in tokens (default 4096, like Ollama; raise both)."
)
ProtocolOpt = typer.Option(
    None, "--protocol", help="How tools are called: native, json (constrained), or text."
)
ModeOpt = typer.Option(
    Mode.ASK,
    "--mode",
    help="plan = read-only, ask = approve changes (default), auto-edit = edit files freely.",
    case_sensitive=False,
)
StepsOpt = typer.Option(30, "--max-steps", help="Stop after this many model steps.")
InteractiveOpt = typer.Option(
    None,
    "--interactive/--non-interactive",
    help="Ask for approval in the terminal (auto-detected).",
)
SnapshotsOpt = typer.Option(True, "--snapshots/--no-snapshots", help="Take undo snapshots.")
ResumeOpt = typer.Option(None, "--resume", help="Continue a saved session: 'last' or a run id.")
BrowserOpt = typer.Option(
    False, "--browser", help="Let agents open web pages (headless browser, asks per site)."
)
EngineOpt = typer.Option(
    "pablo",
    "--engine",
    help="Harness for the work: pablo, claude (Claude Code), or pablo+claude (both, best kept).",
)
ClaudeModelOpt = typer.Option(None, "--claude-model", help="Model for Claude Code (e.g. sonnet).")
PreferOpt = typer.Option(
    None, "--prefer", help="With two engines: which wins a tie (pablo or claude)."
)
ClaudeEndpointOpt = typer.Option(
    None,
    "--claude-endpoint",
    help="Run Claude Code on a local server, e.g. http://localhost:11434 (Ollama).",
)
VerifyOpt = typer.Option(
    False,
    "--verify/--no-verify",
    help="Run the project's tests (asks first), show failures up front, try a checked first draft.",
)


def _header(session: Session, middle: str) -> Text:
    """`pablo · model · tools · mode · folder` as one styled line."""
    line = Text()
    line.append("pablo", style="bold")
    line.append(" · ", style="pablo.faint")
    line.append(session.profile.name, style="pablo.accent")
    line.append(f" · {middle} · ", style="pablo.muted")
    line.append(str(session.workspace), style="pablo.muted")
    return line


@app.command()
def run(
    task: str = typer.Argument(..., help="What you want done, in plain English."),
    workspace: Path = WorkspaceOpt,
    model: str | None = ModelOpt,
    endpoint: str | None = EndpointOpt,
    profile: str | None = ProfileOpt,
    profiles_file: Path | None = ProfilesFileOpt,
    context: int | None = ContextOpt,
    protocol: str | None = ProtocolOpt,
    mode: Mode = ModeOpt,
    max_steps: int = StepsOpt,
    interactive: bool | None = InteractiveOpt,
    snapshots: bool = SnapshotsOpt,
    resume: str | None = ResumeOpt,
    team: bool = typer.Option(False, "--team", help="Plan, split into subtasks, verify each."),
    check: str | None = typer.Option(
        None, "--check", help="Command that must pass before the task counts as done."
    ),
    planner_model: str | None = typer.Option(
        None, "--planner-model", help="With --team: bigger model for planning."
    ),
    best_of: int | None = typer.Option(
        None, "--best-of", min=2, max=6, help="With --team: clean retries per subtask."
    ),
    parallel: int = typer.Option(
        3, "--parallel", min=1, max=8, help="With --team: subtasks that may run at the same time."
    ),
    engine: str = EngineOpt,
    claude_model: str | None = ClaudeModelOpt,
    claude_endpoint: str | None = ClaudeEndpointOpt,
    prefer: str | None = PreferOpt,
    browser: bool = BrowserOpt,
    verify: bool = VerifyOpt,
) -> None:
    """Run one task and exit."""
    session = build_session(
        workspace=workspace, model=model, endpoint=endpoint, profile=profile,
        profiles_file=profiles_file, context=context, mode=mode, max_steps=max_steps,
        interactive=interactive, snapshots=snapshots, resume=resume, protocol=protocol,
        browser=browser, parallel=parallel, engine=engine, claude_model=claude_model,
        claude_endpoint=claude_endpoint, prefer=prefer, verify=verify,
    )  # fmt: skip
    if session.options.engines != "pablo" and not team:
        # another harness takes part: run the goal as one sandboxed task, checked by Pablo
        outcome = run_blocking(session.run_team(task, check=check, best_of=best_of, plan=False))
        if outcome.status != "finished":
            raise typer.Exit(code=1)
        return
    console.print(_header(session, f"{session.profile.tool_protocol} · mode {mode.value}"))
    if team:
        if session.approver is None and mode == Mode.ASK:
            console.print(
                "[yellow]Team mode asks for approval of each change. For unattended runs use "
                "--mode auto-edit and --check to give it a verification command.[/yellow]"
            )
        outcome = run_blocking(
            session.run_team(task, check=check, planner_model=planner_model, best_of=best_of)
        )
        ok = outcome.status == "finished"
    else:
        result = run_blocking(session.run_task(task, check=check))
        ok = result.status == "finished"
    if not ok:
        raise typer.Exit(code=1)


CHAT_HELP = help_text()


@app.command()
def chat(
    workspace: Path = WorkspaceOpt,
    model: str | None = ModelOpt,
    endpoint: str | None = EndpointOpt,
    profile: str | None = ProfileOpt,
    profiles_file: Path | None = ProfilesFileOpt,
    context: int | None = ContextOpt,
    protocol: str | None = ProtocolOpt,
    mode: Mode = ModeOpt,
    max_steps: int = StepsOpt,
    interactive: bool | None = InteractiveOpt,
    snapshots: bool = SnapshotsOpt,
    resume: str | None = ResumeOpt,
    browser: bool = BrowserOpt,
    parallel: int = typer.Option(3, "--parallel", min=1, max=8, help="Parallel subtasks in /team."),
    engine: str = EngineOpt,
    claude_model: str | None = ClaudeModelOpt,
    claude_endpoint: str | None = ClaudeEndpointOpt,
    prefer: str | None = PreferOpt,
    verify: bool = VerifyOpt,
) -> None:
    """Chat with the agent. Type /help for commands."""
    session = build_session(
        workspace=workspace, model=model, endpoint=endpoint, profile=profile,
        profiles_file=profiles_file, context=context, mode=mode, max_steps=max_steps,
        interactive=interactive, snapshots=snapshots, resume=resume, protocol=protocol,
        in_chat=True, browser=browser, parallel=parallel, engine=engine,
        claude_model=claude_model, claude_endpoint=claude_endpoint, prefer=prefer,
        verify=verify,
    )  # fmt: skip
    if config_of(console).banner and console.is_terminal:
        console.print(banner(console))
        console.print()
    console.print(_header(session, f"mode {session.permissions.mode.value}"))
    console.print(
        Text(
            "Type a task, or /help (Tab completes commands). Ctrl+C stops a running task.",
            style="pablo.muted",
        )
    )
    reader = LineReader(console, history=history_file())
    try:
        while True:
            try:
                line = reader.read().strip()
            except (EOFError, KeyboardInterrupt):
                console.print()
                break
            if not line:
                continue
            if line.startswith("/"):
                if _slash(session, line):
                    break
                continue
            try:
                if session.options.engines != "pablo":  # both harnesses, best result applied
                    asyncio.run(session.run_team(line, plan=False))
                else:
                    asyncio.run(session.run_task(line))
            except KeyboardInterrupt:
                console.print("[yellow]Cancelled.[/yellow] You can keep chatting or /undo.")
    finally:
        reader.close()


def _slash(session: Session, line: str) -> bool:
    """Handle a slash command. Returns True to leave the chat."""
    command, _, rest = line.partition(" ")
    rest = rest.strip()
    if command in ("/exit", "/quit"):
        return True
    if command == "/help":
        console.print(Text(CHAT_HELP))
    elif command == "/mode":
        if not rest:
            console.print(f"mode: {session.permissions.mode.value}")
        else:
            try:
                session.permissions.mode = Mode(rest)
                console.print(f"mode set to {escape(rest)}")
            except ValueError:
                console.print("modes: plan, ask, auto-edit")
    elif command == "/model":
        p = session.profile
        console.print(
            escape(
                f"{p.model} at {p.endpoint} · tools: {p.tool_protocol} · context {p.context_window}"
            )
        )
    elif command == "/cost":
        u = session.usage
        console.print(f"prompt {u.prompt_tokens} + completion {u.completion_tokens} tokens")
    elif command == "/clear":
        session.state.clear()
        console.print("conversation cleared")
    elif command in ("/diff", "/undo"):
        _diff_or_undo(session, command)
    elif command in ("/context", "/why"):
        _context_command(session, command, rest)
    elif command in ("/notes", "/pin", "/drop"):
        _notes_command(session, command, rest)
    elif command == "/rewind":
        _rewind_command(session, rest)
    elif command == "/team":
        _team_command(session, rest)
    elif command == "/last":
        session.ui.show_last_tool()
    else:
        close = suggest_command(command)
        advice = f"Did you mean {close}?" if close else "Try /help"
        console.print(Text(f"unknown command {command}. {advice}"))
    return False


def _context_command(session: Session, command: str, rest: str) -> None:
    manifest = session.last_manifest
    if manifest is None:
        console.print("nothing to show yet: run a task first")
    elif command == "/context":
        render_manifest(console, manifest)
    elif rest.isdigit():
        render_item(console, manifest, int(rest))
    else:
        console.print("usage: /why <number from /context>")


def _notes_command(session: Session, command: str, rest: str) -> None:
    notes = session.ctx.notes
    if notes is None:
        console.print("notes are turned off")
    elif command == "/pin":
        if rest and notes.add(rest, pinned=True):
            console.print("pinned: it will be in every prompt")
        else:
            console.print("usage: /pin <text to remember> (it may already be saved)")
    elif command == "/drop":
        ok = rest.isdigit() and notes.remove(int(rest))
        console.print("removed" if ok else "usage: /drop <note number from /notes>")
    else:
        items = notes.all()
        if not items:
            console.print("no notes yet. The agent saves some itself, or use /pin <text>")
        for i, n in enumerate(items, 1):
            console.print(Text(f"{i:2}. {'[pinned] ' if n.pinned else ''}{n.text}"))


def _rewind_command(session: Session, rest: str) -> None:
    if not rest.isdigit():
        console.print("usage: /rewind <step number> (see the steps with: pablo context)")
        return
    step = int(rest)
    events = load_events(session.store.path)
    ref = snapshot_for_step(events, step)
    if ref and session.snapshots is not None:
        console.print(
            "workspace restored" if session.snapshots.restore(ref) else "[red]restore failed[/red]"
        )
    else:
        console.print("[yellow]no snapshot for that step: files were left as they are[/yellow]")
    forked = fork_transcript(
        session.workspace / ".pablo", events, session.store.run_id, step, note="rewind in chat"
    )
    session.state = restore_state(load_events(forked.path))
    session.store = forked
    session.next_step = step + 1
    console.print(
        f"back at step {step}. Continuing in new session {forked.run_id} (the old one is kept)."
    )


def _team_command(session: Session, goal: str) -> None:
    if not goal:
        console.print("usage: /team <goal>")
        return
    try:
        asyncio.run(session.run_team(goal))
    except KeyboardInterrupt:
        console.print("[yellow]Cancelled.[/yellow]")


def _diff_or_undo(session: Session, command: str) -> None:
    base = session.state.baseline_snapshot
    if session.snapshots is None:
        console.print("snapshots are off (git is missing or --no-snapshots was used)")
        return
    if base is None:
        console.print("nothing to undo: the last task did not change any files")
        return
    patch = session.snapshots.diff(base)
    if not patch.strip():
        console.print("nothing has changed since before the last task")
        return
    console.print(diff_text(patch))
    if command == "/undo":
        answer = (
            console.input("Restore the workspace to before the last task? (y/N) ").strip().lower()
        )
        if answer == "y":
            ok = session.snapshots.restore(base)
            console.print("restored" if ok else "[red]restore failed[/red]")
        else:
            console.print("left as is")


@app.command()
def sessions(workspace: Path = WorkspaceOpt) -> None:
    """List saved sessions for a workspace (use with --resume)."""
    infos = list_sessions(workspace.resolve() / ".pablo")
    if not infos:
        console.print("no saved sessions here")
        return
    table = Table("run id", "steps", "status", "first task")
    for info in infos[:20]:
        table.add_row(
            Text(info.run_id), Text(str(info.steps)), Text(info.status), Text(info.first_task[:60])
        )
    console.print(table)


import pablo.cli_extra  # noqa: E402,F401  (registers calibrate, eval, check, context, ...)


def entry() -> None:
    """The `pablo` command: like app(), but a crash becomes advice instead of a traceback."""
    try:
        app()
    except KeyboardInterrupt:
        console.print("[yellow]Cancelled.[/yellow]")
        sys.exit(130)
    except Exception as exc:
        render_error(console, explain_exception(exc), exc=exc)
        sys.exit(1)
