# Architecture (T00 to T20)

```
cli.py                      commands: doctor, run, chat, sessions; slash commands; Ctrl+C
config.py                   profile resolution (--profile or --model)
ui/                         terminal UI package (see docs/UI.md); reads events, never changes the loop
  theme.py                  palettes, glyph sets, config precedence, PabloConsole
  banner.py welcome via panels.py   banner and the welcome screen built from real state
  widgets.py panels.py      tool cards, approval panel, summary card, context bar
  status.py live.py         status state machine and the animated line (terminal only)
  observer.py               ConsoleUI: event handlers, approval prompt (daemon-thread input)
  prompts.py errors.py      slash commands, Tab completion, history; friendly errors
  selftest.py               every screen at 60/80/120 columns in four looks (pablo check)
errors.py                   ErrorCode enum, ModelError
platform/                   the only place with OS-specific code
  encoding.py               UTF-8, BOM, CRLF preservation, ANSI strip, atomic writes
  shells.py                 PowerShell on Windows, zsh/bash/sh elsewhere
  procs.py                  timeouts and whole-process-tree kill
safety/
  pathjail.py               resolve first, check resolved path, deny secret files
  env.py                    allowlisted child environment
  redact.py                 key-shaped strings -> [REDACTED]
context/truncate.py         head and tail truncation with a marker
runtime/
  toolcall.py               tolerant parsing: native, text protocol, JSON-in-text, name fuzzing
  loop.py                   the agent loop: repair, permissions, tools, events, snapshots
  budget.py  stuck.py       step/token/time budgets; repeated call and error detection
  state.py                  history stored in groups so a tool call never loses its result
  prompts.py                short system prompts (native and text protocol)
memory/
  session.py                JSONL transcripts, redacted, resumable
  snapshots.py              shadow-git snapshots, restore and diff
  state.py                  .pablo/ folder that ignores itself in git
safety/commands.py          shell command parsing and the read-only allowlist
safety/permissions.py       plan / ask / auto-edit decisions
tools/
  base.py                   Tool, ToolResult, ToolContext, ToolRegistry (never raises)
  files.py                  read_file (paginated), list_dir (.gitignore aware)
  edit.py                   write_file (new only), edit_file (exact once, read first, diff)
  shell.py                  run_command (timeout, redaction, truncate and spill to file)
models/
  base.py                   Message, ToolCall, ModelResponse, ModelClient, ModelProfile
  openai_compat.py          streaming SSE client, retries with backoff and Retry-After
  fake.py                   scripted client for tests
  profiles.py               TOML profile loader
```

## Dependencies

| Package | Reason |
| --- | --- |
| typer, rich | CLI and terminal output |
| pydantic | Tool argument validation and JSON schemas |
| httpx | Async HTTP with streaming for model endpoints |
| platformdirs | Per-OS data and config locations (used from T11) |
| pathspec | Correct .gitignore matching in list_dir |
| pytest, pytest-asyncio, ruff, mypy | Dev only |

## Assumptions made while building (see DEVLOG)

- `Tool` is an abstract generic class instead of a Protocol, so each tool can declare its own
  argument model while staying type-safe under `mypy --strict`.
- Stale or unread files in `edit_file` use `TOOL_FAILED` with a specific hint rather than new codes.

## Event flow of one task

```
user text -> AgentState -> model (native or text protocol)
          -> parse (repair up to 2 times) -> permission check -> [approval + diff preview]
          -> baseline snapshot (before the first change) -> tool -> result stored with its call
          -> step event (JSONL) -> budget / stuck check -> next step or finish
```

## Deviations from the plan doc (recorded on purpose)
- `Tool` is an abstract generic class, not a Protocol.
- A step record holds a `tool_calls` list instead of a single `tool_call`.
- The baseline snapshot is taken lazily, just before the first change of a run.

## Added in T12 to T20

```
context/builder.py        rebuilds the prompt each step within a token budget; manifest of every item
context/compaction.py     rolling summary (extractive by default, or by the model) of old steps
context/repomap.py        ranked outline of the project (paths, classes, functions), cached
memory/notes.py           notes the agent or you pin; re-sent every step; survive compaction
memory/ledger.py          task graph for team mode (.pablo/ledger.json)
memory/timetravel.py      cut, fork and compare transcripts; find the snapshot for a step
runtime/schema.py         JSON schema of a valid tool action, for constrained decoding
harness.py                one place that wires client, tools, permissions and context into a loop
agents/planner.py         goal -> subtasks; falls back to one task if the model's plan is unusable
agents/worker.py          one subtask in a fresh context; short handoff to the next
agents/verifier.py        runs the check command; proof comes from commands, not from the model
agents/orchestrator.py    plain code: schedule, verify, retry, re-plan once, write receipts
agents/receipts.py        proof receipts and the audit that re-runs them
calibrate/                probes (needle recall, tool-call validity), selection, profile writer
evals/                    tasks (TOML), runner, ablations, reports
selfcheck.py              `pablo check`
cli_extra.py              check, calibrate, eval, context, rewind, fork, diff-run, audit
```

## Prompt layout (per step)
System message = stable instructions first (so server prefix caching works), then NOTES, PROJECT
FILES and EARLIER STEPS. Then the history: the current request is always included, the newest steps
are kept whole, older tool results are shortened, and anything that does not fit is folded into the
summary. Budget slots: task 7%, notes 10%, project map 25%, recent steps 25%, summary 5%, 10%
reserved for the reply; unused room flows to recent steps.

## Added in v0.4.0
```
agents/sandbox.py         throwaway workspace copy; changes applied back through PermissionEngine
agents/claude_code.py     Claude Code (`claude -p`) as a second engine, file tools only
platform/browsers.py      find Chrome/Brave/Edge/Chromium; headless argv with a fresh profile
tools/browser.py          browse_web (risk "network", opt-in with --browser)
```
The orchestrator schedules ready tasks concurrently (`parallel`), serialises approvals and
shadow-git calls, gives each parallel worker its own block of step ids and its own read-hashes,
and, with more than one engine, races them in sandboxes and keeps the best verified result.
With `parallel > 1` Pablo's own workers also run in sandboxes, so the regression guard
(`agents/progress.py`) covers them. A result is applied all or nothing; on a conflict with another
subtask it is redone once on the current files without using up an attempt. The `--check` score of
each workspace state is computed once and shared. With a `--check` the run is scored at the start
and the end, and a worse end puts back every file the run wrote (`sandbox.restore_files`).
Events: `engine_result` (one per engine per sandboxed attempt), `run_restored` (the safety net
fired); `plan` has `parallel`, `engines` and `sandboxed` fields.

Verify first (`runtime/verify.py`, `HarnessOptions.auto_check / failures_first / draft_first`,
`pablo run --verify`): an optional `prelude` the AgentLoop runs once before the first step. It
picks the check (the person's `--check`, or the project's tests found by `detect_test_command`
and allowed by the PermissionEngine), installs it as the finish check, puts its output in the
request, and tries a one-reply draft in a sandbox, applied only when it scores better. Events:
`auto_check`, `draft`.

## Team mode
```
goal -> planner (JSON, falls back to 1 task) -> ledger
     -> ready tasks, up to --parallel at once: worker(s) (fresh context; in sandboxes when there
        are two engines or more than one at once) -> verifier (check command) -> best result applied -> receipt
     -> failed: retry with the failure shown (optionally a clean restore and a higher temperature)
     -> still failing: one re-plan -> optional overall check -> done
```
Check commands proposed by the planner need the same approval as any command. Commands you pass
with `--check` are trusted.
