# Terminal UI

How Pablo looks and behaves in a terminal, and the rules that keep it honest. Everything here is
implemented in `src/pablo/ui/`. The screenshots are real output: `scripts/capture_ui.py` runs the
real loop, tools, permission engine and approval prompt with a scripted model and records what the
terminal shows. Nothing is drawn by hand.

![Welcome screen](ui/screens/welcome-dark-80.png)

![One task with two approvals](ui/screens/run-dark-80.png)

## What you see

| Screen | When | What it shows |
| --- | --- | --- |
| Welcome | `pablo` with no command, `pablo welcome`, start of `pablo chat` | Banner, then rows read from this computer right now: model server (probed), models installed, workspace, git, saved sessions. Then five commands to try. |
| Status line | While the agent works, on a real terminal only | `⠋ Running read_file · Step 2/30 · 15s · 20 tokens · ctx 26% · Ctrl+C to stop`. Redraws in place and disappears when the step ends. |
| Tool card | Each tool call | `▶ name  args`, then `✓ N lines` and a short preview. Long output is cut with `… N more lines`; in chat `/last` prints the full output. |
| Approval panel | A change or command needs permission | Risk badge (LOW, MEDIUM, HIGH), what it does, why it asks, and the diff for an edit. Same `y / n / a` answers as before. |
| Summary card | End of a task | The model's answer, steps, time, tokens, a context bar, what changed, whether it was verified, the session id. |
| Team view | `--team`, `/team` | The plan, then each task in turn with its attempts and verdicts, then a team summary. |
| Errors | Anything that goes wrong | What happened, why, and what to try next. A traceback only with `--debug`. |

The plan line says how tasks run: "run one after another", or "up to N at once" (never more than
the number of tasks). When tasks run in parallel, every tool card, engine line and verdict starts
with its task id so interleaved lines stay readable. With two engines (`--engine pablo+claude`)
each attempt shows one line per engine (`pablo: ✓ passed (verified) · 1 file · kept`), and the
summary lists only files that were really applied to the workspace. Parallel Pablo workers work in
copies too, so they get the same line. "kept" means the result was applied, not only chosen. When
the safety net puts files back, one warning line says which check got worse (before → after) and
which files went back, and those files leave the summary's "changed" list.

![A team run](ui/screens/team-dark-80.png)

## Honesty rules

These are tested, not just intended.

1. **Verified means a check ran.** The summary shows "verified" only when a `--check` command or a
   team verifier actually passed. In single-agent mode, when files changed and nothing checked them,
   it says `not checked` and shows how to add a check. A run that changed nothing shows no verified row.
2. **Only real events are drawn.** Every line comes from an event the harness emitted. There are no
   timers or progress percentages that are not backed by one.
3. **A display bug never stops the agent.** If drawing something raises, the run carries on. With
   `--debug` the error is re-raised so you can see it.
4. **The context bar is the real number.** Green below 70%, yellow from 70% to under 90%, red at 90% and
   above. The percentage is the builder's own count of the last prompt against the model's window.

## Themes and accessibility

| Setting | Effect |
| --- | --- |
| `--theme dark` / `light` / `mono` / `auto`, or `PABLO_THEME` | Pick a palette. `auto` reads `COLORFGBG` and falls back to dark. |
| `NO_COLOR` set | Uses the `mono` palette (bold and dim only, no colour). |
| `--plain` or `PABLO_PLAIN=1` | No colour, boxes or animation, and a one-line title instead of the big banner. ASCII only. Use it for logs, pipes and screen readers. |
| `--no-banner` | Skip the banner. |
| `PABLO_ASCII=1` | Keep colour but draw with ASCII characters only (for terminals or fonts without box drawing). |
| `PABLO_NO_LIVE=1` | Never draw the animated status line. |
| `PABLO_SIMPLE_INPUT=1` | Chat uses plain line input (readline or `input()`), not prompt_toolkit. A fallback if a terminal misbehaves. |
| `PABLO_NO_HISTORY=1` | Do not keep chat input history. |
| `--debug` / `PABLO_DEBUG=1` | Full tracebacks, and display errors are re-raised. |

Precedence for the theme: `--theme` flag, then `PABLO_THEME`, then `NO_COLOR`, then auto detection.
Output that is not a terminal (a pipe, a file, a test) never gets the animation, the banner or
control codes.

Brand colours: amber `#F5A623`, teal `#2DD4BF`, ink `#0F1115`, text `#E5E7EB`. The brand grey `#6B7280`
is too faint to read as text on the ink background, so secondary text uses `#9CA3AF` and `#6B7280`
is kept for borders. A test enforces a readable contrast (4.5:1) for every text style on its
background in every palette.

![Light theme](ui/screens/run-light-80.png)

![Mono theme](ui/screens/run-mono-80.png)

## Widths

The layout is checked at 60, 80 and 120 columns in dark, light, mono and plain. At under 70 columns
the large banner becomes one line. Status and tool lines are trimmed from the right to fit, never
wrapped mid-word. Text captures of every screen at every width and theme are in `docs/ui/text/`.

![60 columns](ui/screens/run-dark-60.png)

## Chat

- Type `/` and press Tab to complete a command (prompt_toolkit if installed, readline otherwise).
- A mistyped command gets "did you mean /context?".
- History is kept in the platform's user data folder with owner-only permissions on macOS and Linux.
- `/last` prints the full output of the most recent tool call.
- Install the richer input with `pip install "pablo[ui]"`. Pablo works without it.

## For contributors

- Everything the UI prints goes through `src/pablo/ui/`. Do not call `print` or build ad-hoc Rich
  markup in other modules.
- Dynamic text (paths, model output, file contents) must be a `Text`, never interpolated into a
  markup string; `[` appears in real paths and code.
- Use the semantic styles (`pablo.accent`, `pablo.ok`, `pablo.warn`, `pablo.err`, `pablo.muted`,
  `pablo.faint`, `pablo.tool`, ...) and the glyph set from `glyphs_for(console)`. Never hardcode a
  colour or a Unicode symbol; plain mode would show it.
- Event names are a contract between the harness and the UI. The UI reacts to the existing events
  (`user`, `turn`, `tool_call`, `tool_result`, `repair`, `finish`, `done`, `step`, `context`,
  `summary`, `snapshot`, `plan`, `replan`, `task_start`, `verdict`, `worker_done`, `final_check`,
  `orch_done`) and adds none. The loop and orchestrator are unchanged.
- `pablo check` includes "Terminal screens fit every width and theme". Run it after UI changes.
  `tests/test_ui_pty.py` drives a real chat in a pseudo-terminal (POSIX only).
- Regenerate the screenshots: `python scripts/capture_ui.py --width 80 --theme dark --out docs/ui/text`
  (text and SVG). `--plain`, `--theme light`, `--theme mono` and `--only run team` work too.

## What is verified and what is not

Verified here, on Linux with Python 3.13: all themes and widths, plain mode, the animated line, the
approval prompt, `/last`, Tab completion with both input paths, cursor restore, in a real
pseudo-terminal.

Not verified: macOS Terminal and iTerm2 (libedit Tab binding is marked `# MAC-VERIFY` in
`ui/prompts.py`), Windows Terminal, PowerShell and cmd, and a real local model. CI runs `pablo check`
on all three systems; read its result before claiming support.
