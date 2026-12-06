# AGENTS.md

Instructions for AI coding agents working on this repo. The full spec is section 17 of the
project plan (a Claude doc originally titled "AgentCLI: End-to-End Implementation Plan"; the project is now called Pablo). Key rules:

1. Work on one task ID (T00 to T20) at a time. Write the test first.
2. Python 3.11+, full type hints. `ruff check`, `mypy src` and `pytest` must pass.
3. Use `pathlib.Path`. No OS-specific code outside `src/pablo/platform/`.
4. Tools never raise into the loop; they return `ToolResult` with an `ErrorCode` and a hint.
5. Tests never need a real model or the network; use `FakeModelClient` and `httpx.MockTransport`.
6. Mark Windows-only code `# WINDOWS-VERIFY`. Do not claim Windows support until CI is green.
7. After each task append to `DEVLOG.md`.

## Interface notes

- `Tool` (tools/base.py) is an abstract generic class `Tool[Args]`, not a Protocol, so each tool can
  declare its own pydantic argument model under `mypy --strict`. Register instances in a `ToolRegistry`.
- The tool-call accumulator in `models/openai_compat.py` separates calls by id, because some servers
  omit or reuse `index`. Keep that behaviour when changing streaming code.
- History is stored as groups (`AgentState.history`): a user message or one assistant reply with all
  its tool results. Compaction must drop or summarise whole groups, never part of one.
- Everything printed with Rich must be escaped or built with `Text`; paths and model text can contain `[`.
- Tests that need a model use `FakeModelClient`; end-to-end tests use a local HTTP server and a subprocess.
- The prompt is rebuilt from `AgentState` each step by `ContextBuilder`; never append raw history.
  Respect the budget: `tests/test_t12_context.py` checks it for windows from 4k to 32k.
- Add a feature switch to `HarnessOptions` if it should appear in the ablation table.
- Anything a model proposes to run goes through `PermissionEngine`, including team check commands.
- New eval tasks need a reference solution; `tests/test_t16_evals.py` proves the task is fair.
- Run `pablo check` before declaring work done; CI runs it on Linux, macOS and Windows.

## Terminal UI rules (`src/pablo/ui/`, spec in `docs/UI.md`)

- All terminal output goes through `pablo.ui`. No bare `print` or ad-hoc Rich markup elsewhere.
- Dynamic text is a `Text`, never interpolated into a markup string.
- Use semantic styles (`pablo.accent`, `pablo.ok`, `pablo.warn`, `pablo.err`, `pablo.muted`, ...) and
  `glyphs_for(console)`. Never hardcode a colour or a Unicode symbol.
- Do not add or rename harness events for the UI's sake. The UI observes; it never changes the loop.
- Never show a claim the harness did not make: "verified" only when a check ran.
- A new screen needs a sample in `ui/selftest.py` so it is checked at 60, 80 and 120 columns in
  dark, light, mono and plain. Run `pablo check` and `tests/test_ui_*.py`.
