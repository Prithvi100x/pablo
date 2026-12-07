# DEVLOG

## T00 to T06 (first build session)

**Built:** project skeleton, `pablo --version` and `pablo doctor`, platform layer,
path jail, tool base and registry, read_file, list_dir, write_file, edit_file, run_command,
scrubbed child environment, secret redaction, OpenAI-compatible streaming client with retries,
fake model client, TOML profile loader, CI matrix (ubuntu, macos, windows x py3.11, 3.12).

**Tested:** 73 tests pass on Linux (Python 3.12), `ruff` and `mypy --strict` clean (see audit below).
**Not yet tested:** macOS and Windows. Code paths marked `# WINDOWS-VERIFY` need a green
`windows-latest` CI run and one real Windows run.

**Assumptions**
- `Tool` is an ABC with a generic argument model (mypy-friendly) instead of a Protocol.
- `edit_file` stale and not-read errors use `TOOL_FAILED` plus a specific hint.
- Token counting is a rough `len/3.2` estimate until T12 adds tokenizer support.

**Known limits**
- `run_argv` buffers up to 2 MB of output in memory before truncating.
- Ctrl+C cancelling a running command is handled in T10, not yet.
- `list_dir` reads only the workspace-root `.gitignore`.
- Path jail case-insensitivity on macOS relies on `samefile`; verify on a real Mac.

## Audit after T00 to T06 (end-to-end check)

Clean-room install from the zip, wheel build, full suite repeated 5 times (no flakes), edge-case
probing, and a real-socket test (client -> OpenAI-style server -> tools -> client).

**Faults found and fixed (each has a regression test in `tests/test_regressions.py`)**
1. `read_file` with `end < start` returned a nonsense page. Now a `BAD_ARGS` error.
2. `edit_file` counted overlapping matches once (`aa` in `aaa`) and edited silently. Now ambiguous.
3. Path jail blocked `.env.example`, `.env.sample`, `.env.template`, `.env.dist`. Now readable;
   real `.env` files stay denied.
4. Redaction rewrote ordinary text such as `max_tokens: 4096`. Now only strong secret names or
   long non-numeric token values are redacted.
5. `doctor` crashed (AttributeError) on an unexpected server reply. Now a clear message, exit 1.
6. Two tool calls streamed without `index` (or both using index 0) were merged into one corrupt
   call. Calls are now separated by id.
7. A malformed JSON body raised a raw `JSONDecodeError`; an empty or non-SSE reply returned a blank
   answer. Both now raise `ModelError` with a hint.
8. Windows PowerShell output was not forced to UTF-8. Added a guarded prelude. `# WINDOWS-VERIFY`.

**Still unverified (needs a real machine)**
- macOS: path-jail case-insensitivity, `describe_environment`, full suite.
- Windows: PowerShell prelude, `taskkill` tree kill, junction and UNC paths, full suite.

**Known limits (not faults, scheduled)**
- Background processes started by a command keep its pipes open, so such a command runs until
  its timeout and is then killed (whole tree).
- `.pablo/outputs/` spill files are never cleaned up yet.
- `list_dir` shows symlinks that point outside the workspace; reading through them is blocked.
- Time-of-check/time-of-use races on paths are not handled (acceptable until sandbox mode).

## T07 to T11 (second build session)

**Built:** tolerant tool-call parser and repair loop (T07); single-agent loop with budgets, stuck
detection, cancellation-safe transcripts and permission/approval hooks (T08); command analyzer and
plan/ask/auto-edit permission engine (T09); `pablo run`, `pablo chat`, `pablo sessions`, slash
commands and a clean Ctrl+C path (T10); JSONL sessions with `--resume` and shadow-git snapshots
with `/undo` and `/diff` (T11).

**Tested:** 221 tests on Linux (3 repeat runs, no flakes), `ruff` and `mypy --strict` clean, plus
real-subprocess tests: the actual program against a local OpenAI-style server over HTTP, including a
real SIGINT that exits 130 with no traceback.

**Faults found by auditing my own work, all fixed with regression tests**
1. Rich read square brackets as styles: a workspace named `[proj] [bold]` printed as blank, and the
   approval prompt rendered as `Allow? es / o`. All dynamic text is now escaped or plain `Text`.
2. A snapshot was taken at the start of every task even for plain questions. Now one baseline is
   taken just before the first change; a read-only task costs nothing and `/undo` cannot roll back
   an earlier task by accident.
3. Allowlisted commands could still read secrets: `grep -r KEY .`, `cat .*`, `rg --hidden`.
   These now need approval; normal searches such as `grep -rn TODO src` stay automatic.
4. `.pablo/` (transcripts, saved output) could be committed to the user's repo. It now contains
   its own `.gitignore`.
5. Ctrl+C while waiting for approval input could hang at shutdown. Input is read on a daemon thread.

**Known limits**
- After `--resume` the agent must re-read a file before editing it (read hashes are in memory only).
- `/undo` also reverts files the user changed during the task.
- A model that never calls `finish` in a worker role is handled by the loop, but multi-agent
  orchestration, the context builder and Calibrate are still to come (T12 to T19).
- macOS and Windows are unverified; see `# WINDOWS-VERIFY` markers.

## T12 to T20 (third build session)

**Built:** context builder with slot budgets, observation masking and a per-step manifest (T12);
notes, rolling summaries (extractive or model) and a ranked repo map (T13); constrained decoding via
a JSON-schema tool protocol with automatic fallback (T14); Calibrate (T15); eval harness with 16
tasks, repeats, ablations and reports (T16); planner, workers, verifier and orchestrator (T17);
Context Glass, rewind, fork and diff-run (T18); proof receipts and audit (T19); `pablo check`,
docs, CI self-check step and packaging (T20).

**Tested:** 339 tests (Linux, Python 3.12), `ruff` and `mypy --strict` clean. Real-subprocess tests
run the actual program, including `pablo check` against a streaming local server over HTTP.

**Faults found and fixed while building**
1. The context builder overflowed its budget: recent history was given 4x the task allowance as extra
   room. Found by the budget tests across windows from 4k to 32k; fixed and a 5% safety margin added.
2. Compaction needed more than one fold per step because the summary itself uses room. It now loops
   until the prompt fits, with at most one model call.
3. Ad-hoc models assumed an 8192-token window but Ollama starts at 4096 on computers under 24 GB, so
   prompts would be silently cut. The default is now 4096, `pablo check` warns, and Calibrate measures
   the real size.
4. Planner-proposed check commands could have run unreviewed. They now go through the permission
   engine; only `--check` commands typed by the user are trusted.
5. A bad plan from a small model could stop a team run. Any unusable plan or planner error now falls
   back to a single task.
6. Test-suite validity: every eval task is proven to fail at the start and pass with its reference
   solution; a model that claims success without the work is graded as failed.

**Known limits**
- Team mode is sequential (one model at a time). Parallel workers in git worktrees are not built.
- The model-based summarizer is available (`summarizer = "model"`) but the default is extractive.
- Calibrate token counts are estimates (about 3.2 characters per token), consistent with the builder.
- macOS and Windows are verified by CI, not by me. Look for `# WINDOWS-VERIFY`.
- Eval numbers depend on your model and machine. None are published here on purpose.

## Terminal UI and branding (v0.3.0)

New package `src/pablo/ui/` replaces the old `ui.py`. The harness, loop and event names are
unchanged: the UI only reads the events it already emitted. Spec: `docs/UI.md`.

**Built:** theme and palettes (dark, light, mono, plain, ASCII glyph set), banner, welcome screen
from real state (server probe, models, workspace, git, sessions), live status line, tool cards,
approval panel with risk badge and diff, context bar, run summary card, team view, friendly errors,
chat input with Tab completion and history, `/last`, `pablo welcome`, `--theme/--plain/--no-banner/
--debug`. Logo set in `assets/brand/` (SVG and PNG, checked at 16 to 128 px).

**Tested:** 445 tests (Linux, Python 3.13), `ruff` and `mypy --strict` clean. 105 new tests cover
every screen at 60/80/120 columns in four looks, config precedence, a WCAG contrast gate on every
palette, plain-mode purity, the status state machine, error messages, and two real chat sessions
in a pseudo-terminal. `pablo check` has a new entry: "Terminal screens fit every width and theme".

**Faults found and fixed while building**
1. Rich treats `[` in paths and model text as markup. All dynamic text is now built with `Text`;
   a test prints `[proj] [bold]` through every screen.
2. Plain mode still drew Unicode box characters and `·` in tables. The console now reports an
   ASCII encoding in plain/ASCII mode and translates symbols, so output is pure ASCII.
3. The brand grey `#6B7280` is only about 3.9:1 on the ink background. Secondary text uses
   `#9CA3AF`; `#6B7280` is for borders. A test enforces 4.5:1.
4. prompt_toolkit pushed 8 blank lines into the scrollback and warned when the terminal did not
   answer a cursor-position query. Menu space is no longer reserved and the query is off.
5. A bug in drawing could have stopped an agent run. Display errors are now contained
   (re-raised with `--debug`).
6. The summary card must not claim verification that did not happen. It shows `not checked`
   when files changed and no check ran.
7. Light-theme screenshots were first drawn on a dark window and were unreadable; the capture
   script now draws each theme on its own background.

**Known limits**
- Verified on Linux only. macOS libedit Tab binding is marked `# MAC-VERIFY`; Windows terminals
  are unverified (`# WINDOWS-VERIFY`). Run `pablo check` on each.
- Team mode is still sequential, and the screen says so.
- Not yet run against a real local model.

## v0.3.1: first real run on the Mac

From the person's own chat log (qwen3:4b, default 4k context):
- **Bug fixed:** a tool's time included the seconds the person took to press `y`, so `mkdir`
  showed `21s` and a file write `56s`. Time spent waiting for approval is now excluded
  (`tests/test_ui_cli.py::test_tool_time_does_not_include_the_wait_for_approval`). The total in the
  summary card is still wall-clock time, which is honest.
- **Not a bug, but worth knowing:** the chat ran inside the Pablo source folder, not the challenge
  project, so `shop/prices.py` did not exist. The model then wrote a `TASK.md` of its own instead of
  reporting the missing project. Use `-w ~/pablo-challenge` or `cd` into it first.
- Seen working on real hardware: tool errors with hints, the empty-reply repair
  ("unusable reply, asking again"), approval panels, and a summary that said `not checked`.
- Context was 81% full after five steps of a tiny task on the default 4k window.
  Run `pablo calibrate` and pass `--context 8192` (and raise Ollama's context to match).

## Next
Run `pablo check` and `pablo check --model <name>` on your computer; then `pablo calibrate` and
`pablo eval --ablate` to get your own measured numbers for the README.

## v0.4.0: parallel team, Claude Code as a second harness, browser tool

**Built**
- **Parallel team** (`--parallel N`, default 3; `agents/orchestrator.py`). Ready subtasks run at
  the same time. Approvals and shadow-git calls are serialised, each parallel worker gets its own
  block of step ids and its own read-hashes (so it cannot edit a file only another worker read),
  vary-temperature retries clone the client instead of changing a shared one, a clean restore is
  skipped while other tasks run, and a failure lets the running tasks finish before the re-plan.
  Ctrl+C cancels every worker and leaves the ledger resumable. `--parallel 1` is the old behaviour.
- **Sandboxes** (`agents/sandbox.py`): a copy of the workspace per engine per attempt. Changes are
  applied back file by file through `PermissionEngine` (diff prompt in ask mode, refused in plan
  mode); a file that changed after the copy was taken is refused as a conflict.
- **Claude Code engine** (`agents/claude_code.py`, `--engine claude|pablo+claude`). Runs
  `claude -p --output-format json` in a sandbox with file tools only (Bash/WebFetch/WebSearch
  denied) and only its login variables in the environment. With both engines, every attempt runs
  Pablo's loop and Claude Code at the same time; each is verified, the best (verified, then
  passed, then changed files, then Claude) is applied, and the proof is re-checked in the real
  workspace. New event `engine_result`; `plan` gained `parallel` and `engines`.
- **Browser tool** (`tools/browser.py`, `platform/browsers.py`, `--browser`): `browse_web` opens a
  page in Chrome/Brave/Edge/Chromium headless with a fresh profile, returns text and links, marks
  it untrusted and redacts keys. Risk "network": asks per site (`a` = that site for the session),
  refused in plan mode. Falls back to plain HTTP if no browser is found or it cannot start.
- **Evals**: `pablo eval --compare` (LLM only = one reply and no tools, bare loop, Pablo, Pablo
  team parallel, and the Claude rows when the CLI is installed); `--engine`, `--parallel`.
- `pablo doctor` reports the claude CLI and the browser; `pablo check` has a new entry
  "Parallel subtasks and sandboxes"; UI labels interleaved lines with their task id and counts only
  applied files as changed.

**Faults found and fixed while building**
1. `fix_failing_test` could be passed by deleting the test: on Python 3.11 `unittest` exits 0
   when no test ran. Added a check that the test is still there (this failed on the 0.3.1 code too).
2. Asking for a check command once per run (to avoid asking per engine) silently changed the old
   per-task approval rule; it is now asked once per attempt and shared by the engines.
3. The summary card listed only Pablo's writes in a two-engine run; it said "changed a.txt" when
   Claude's b.txt had also been applied. It now counts only files actually applied.
4. A real headless browser test hung: Chromium cannot start inside the Claude desktop app's
   sandbox (mach-port lookups are denied). The tool now falls back to HTTP and remembers a browser
   that cannot start; the real-browser test probes first and skips when the browser cannot start.

**Tested**: 479 tests (macOS, Python 3.11), `ruff`, `mypy --strict`, `pablo check` 13/13. A
subprocess end-to-end test runs two parallel subtasks with both engines against a local HTTP model
server and a stand-in `claude`: Pablo solves one, Claude the other, the overall check passes.

**Not verified here**: the real-browser test (skipped inside the app sandbox; run it from
Terminal.app).

**Real Claude Code on a local model (later the same day).** The person installed Claude Code
2.1.337 and set it up with `ollama launch claude` on qwen3:4b. Added `--claude-endpoint` so Pablo
points Claude Code at Ollama itself (base URL, token "ollama", no Anthropic key passed on) and
reuses `-m` as its model. Through Pablo's engine, real Claude Code on qwen3:4b created
`greeting.txt` correctly: 2 turns, about 20k prompt tokens, 89 s.
Found on the way: Ollama had loaded qwen3:4b with a 262,144-token context, so generation fell to
about 1.3 tokens/s while two clients shared it, and the server stopped mid-benchmark (every run
after that failed). Restarted with `OLLAMA_CONTEXT_LENGTH=32768 OLLAMA_NUM_PARALLEL=1`.

**Faults the first real benchmark found (fixed, benchmark restarted)**
5. `pablo run --check` was ignored without `--team`. On the shop challenge qwen3:4b said "All tests
   now pass" with 16 of 29 still failing, and the run exited 0 (the card did say "not checked").
   The loop now accepts `finish` only when the check passes; a failure goes back to the model with
   the output, up to 3 times, then the run stops as stuck. The card says "verified" only then.
6. Parallel workers timed out in Ollama's queue: the client allowed 120 s of silence, and with
   one server slot and three workers a queued request got nothing for longer, so Pablo dropped it
   (Ollama logged `500 | 2m0s ... client closing the connection`). Requests now wait their turn
   inside Pablo (a gate per server, `server_slots` in the profile, default 1), and the allowed
   silence is 600 s because Claude Code's requests to the same server cannot be gated by Pablo.
7. One qwen3:4b reply "thought" for over 10,000 tokens (about 10 minutes) and blocked everyone
   queued behind it. Replies are now capped (`max_output_tokens`, default 6144).
8. Unattended team runs could never pass a subtask: nobody could approve the planner's check
   commands, so every verdict failed ("the check command was not approved"). Now, when nobody can
   be asked and the person gave their own `--check`, the planner's check is skipped, the subtask
   is accepted as "not verified by a command", and the overall `--check` decides. Without a
   `--check` it still fails, as before.
9. Thinking cannot be switched off for the installed qwen3:4b: it is the thinking-only 2507 build
   (256k context, thinking on by default). On Ollama 0.40.19, `reasoning_effort: none` and
   native `think: false` move the reasoning into the answer text; `/no_think` only shortens it.
   The non-thinking build of the same size is `qwen3:4b-instruct`.

**Second real benchmark (qwen3:4b-instruct, no thinking) and the fixes it led to**
Shop challenge (19 failing / 10 passing at the start): Pablo alone 2.5 min, no change (it read the
same four test files for 30 steps); team 6 min, no change; Pablo + Claude Code team hit the 40 min
cap and left the project WORSE (3 test files no longer import): Claude Code on a 4B model wrote
literal `\n` into Python files, and with planner checks skipped nothing stopped it.
10. Regression guard (`agents/progress.py`): with a `--check`, every sandbox candidate is scored
    with it (pytest/unittest counts, otherwise exit code) against a fresh copy of the start. A
    candidate that scores lower, or whose changed `.py` files do not compile, is never applied;
    better scores rank first. The engine line shows the score and why a candidate was refused.
11. Reading in circles: 8 reads in a row over at most 4 targets with nothing in between now gets
    one nudge ("make the change now"), then the run stops as stuck.
12. Found while testing 10: a check run before a same-size edit within one second left a .pyc that
    hid the edit, so a correct fix scored as failing. The baseline now runs in its own copy, and
    every command and check runs with PYTHONDONTWRITEBYTECODE=1.

**Third real benchmark (current code) and what it showed**
13. The tie between two finished, unverified results went to Claude Code, which on the 4B model had
    the wrong answer (count_lines). Ties now go to `--prefer`; the default is Pablo when Claude Code
    runs on a local endpoint and Claude Code otherwise. Pablo + Claude Code went from 15/16 to 16/16.
14. Two Pablo + Claude Code team runs timed out at 400 s but were scored as passes because the files
    they had already written satisfied the checks. A timeout now always counts as a failure
    (test in `tests/test_t16_evals.py`). Strict result for that row: 10/16.
15. On the shop challenge the parallel team (Pablo only) left two test files unable to import.
    Its workers edited the real workspace in place, so the regression guard (fault 10) did not cover
    them, and a restore after failure was skipped while other workers ran. Fixed below (T24).
Final numbers are in docs/EVALS.md ("Measured on one laptop").

## T24: the parallel team cannot leave the project worse
- With `parallel > 1` every Pablo worker edits its own sandbox copy, so the regression guard covers
  team runs too. Results are applied all or nothing: `Sandbox.apply_to` used to apply the files
  that did not conflict and skip the rest (half a result on top of another subtask's files). A
  conflicting subtask is redone once on the current files without using up an attempt.
- The `--check` score is computed once per workspace state (keyed by content hashes), not once per
  worker and attempt.
- Safety net: with `--check`, the run is scored at the start and the end; a worse end puts every
  file the run wrote back as it was (`sandbox.restore_files`). Files it did not write, `.git`,
  bulky folders and files over 2 MB are never touched. New event `run_restored`; `plan` has a
  `sandboxed` field. Tests: `tests/test_t24_team_guard.py`.
- Measured on the shop challenge (qwen3:4b-instruct, team, parallel 3): 10 passed / 19 failed at
  the start, 11 / 18 at the end in 7 minutes (before the fix: two test files no longer imported).
  The 16 built-in tasks in team mode scored 9/16 in that run (12/16 and 13/16 in earlier runs; one
  run per task). The 7 failures were the planner's own malformed check commands (3) and workers
  repeating the same call (4); neither is code this change touched, but one run per task cannot
  rule out an effect.

## hard10: a benchmark for the raw model against the harness
- `benchmarks/hard10/`: 10 harder tasks in the eval format (multi-file bugs, a class from a spec,
  a strict parser, a rename across four files, a CSV report with a command line, argparse options,
  recursion, intervals used from another module). Each is graded by its visible unittest suite
  (with the test count), hidden assertions no setup sees, and checks that tests were not edited.
  `tests/test_benchmark_hard10.py` proves each fails as given, passes with its reference, and
  rejects near misses (a partial fix, a kept alias, a deleted test, hard-coded answers).
- `run.py` uses only existing eval functions; A (one raw reply) and B (Pablo's defaults) differ
  only in the harness. Every run is saved as it ends; the report is generated from that file.
- The first smoke run showed the problem the next task fixes: Pablo said "Fixed" after 7 steps
  without running the tests (0/3 passing); the raw reply got 2/3.

## T25: verify first (`pablo run --verify`)
Three switches in `HarnessOptions`, off by default, all on with `--verify` (`runtime/verify.py`):
- `auto_check`: with no `--check`, find the project's tests (unittest or pytest with this
  interpreter, `npm test`, `cargo test`, `go test`). The command is not trusted: it goes through
  the PermissionEngine and the approval prompt. For a request about tests, failures or fixes, a
  finish is accepted only when it passes; for any other request (a question, a docstring) only
  when the tests are not worse than at the start.
- `failures_first`: run it before the first step and add its output to the request (appended to
  the request message, so it stays pinned with it).
- `draft_first`: one raw-style reply (the same request as the eval's "LLM only" row), applied to
  a sandbox copy and scored. Passing: applied through the normal permission check (a diff prompt in
  ask mode) and re-checked in the workspace; passing there ends the run in one step. Better:
  applied, and the loop continues from it. Worse, broken Python, unusable or not approved: thrown
  away, the workspace untouched.
- Team workers switch all three off (their subtask contract is their check). New events
  `auto_check` and `draft`, with screen lines and selftest samples.
- `--verify` is opt-in: switched on by default it changes what
  `tests/test_t23_check_and_queue.py::test_cli_run_check_without_team_verifies` pins down, and
  existing tests are kept as they are. Tests: `tests/test_t25_verify_first.py`.

## Publishing: README, demo, CI
- `scripts/record_demo.py` records a real run (real model, tools and UI; only the approval key
  presses are automated) as an SVG screenshot and an animated SVG that replays the run. The
  interpreter path and the temporary folder are shown shortened so no local paths are published.
  The two recordings on the same task: without `--verify` 20 steps, 150 s, not finished (the 4B
  model kept writing `edit_file` text that did not match the file); with `--verify` 1 step, 3.4 s,
  verified by the tests.
- Open, found by that recording: `edit_file` fails when a small model's `old` text differs from the
  file only in whitespace or escaping. A tolerant match (whitespace-insensitive, or by line range)
  would remove most of those wasted steps.
- CI lints `benchmarks` and `scripts` too and checks formatting; Windows jobs report but do not
  fail the build until Windows support is verified.

## Windows: CI green on Python 3.11 to 3.13
Windows CI first stopped at `mypy` (readline has no stubs there), then showed 23 failing tests.
Three were real bugs for Windows users, fixed:
1. PowerShell printed a command that starts with a quoted path (`"C:\...\python.exe" -c ...`)
   instead of running it, so `--check` and `--verify` test commands never ran. Such commands now
   get the call operator `&`, and the program's own exit code is passed on.
2. `pablo check` crashed when output was redirected: Rich treated the pipe as an old console and
   wrote through the cp1252 console API. Only a real console counts as legacy now, and redirected
   output on Windows is written as UTF-8.
3. The repo map cached symbols by mtime and size, so a same-size edit within the clock's
   resolution showed the model the old file (visible on Windows, possible anywhere). Files
   changed in the last 2 seconds are read again.
The rest were test assumptions (Unix paths, the PowerShell prelude, timing on slow runners,
prompt_toolkit without a console). The process-tree timeout test now checks that the
grandchild's heartbeat stops instead of probing its pid, which was flaky on Linux runners too.
Windows jobs are now required in CI.

## T26: edit_file tolerates near misses
The recorded demo without `--verify` failed `edit_file` 9 times in 20 steps: the model's `old`
text had one blank line more than the file (three newlines between two functions instead of two).
When the exact text is not found, `edit_file` now tries, in order: literal `\n`/`\t` written as
text read as line breaks; blank lines and trailing spaces ignored; a consistent indentation shift
(the replacement re-indented the same way, refused if inconsistent). A tolerant match is used only
when exactly one place matches, and the result says how it matched. Tests replay the exact text the
model sent (`tests/test_t26_tolerant_edit.py`).
Measured after the change, same task and model, without `--verify`: 3 of 3 runs finished in 5 steps
(about 24 s) with the tests passing. In those runs the model's edits happened to match exactly, so
the tolerant path was not needed; the earlier 20-step failure was one run, and small models vary.

## CI: one run per change
`main` is now protected (pull request required, the 9 test jobs required, no force-push or
deletion, admins included). CI ran on every push to any branch and on every pull request, so a
branch with an open pull request got two identical runs; four quick pushes left macOS jobs waiting
for a runner until GitHub cancelled one after 39 minutes without starting it. CI now runs on pushes
to `main` and on pull requests (plus a manual `workflow_dispatch`), and a newer push to the same
pull request cancels the run it replaces. Runs on `main` are never cancelled.
The first run of this change failed one test on Ubuntu with Python 3.12:
`test_independent_subtasks_run_at_the_same_time` required the parallel run to finish in under
1.3 s and took 1.44 s on a busy runner (558 other tests passed). The test now relies on what
proves parallelism, the model client's peak of two concurrent calls, and no longer on the wall
clock, which it already skipped on Windows for the same reason.
macOS jobs then kept waiting for a free runner and were cancelled after 35-40 minutes without
starting (three times for macOS with Python 3.11). CI now runs macOS on Python 3.13 only; Linux
and Windows still run 3.11, 3.12 and 3.13, so 7 jobs instead of 9. The required checks on `main`
are the same 7.
