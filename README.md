<p align="center"><img src="assets/brand/pablo-logo-a.png" alt="Pablo" width="380"></p>

<p align="center"><b>A coding agent harness that makes small local models do real work.</b><br>
Runs on your laptop with a 4B model through Ollama. Checks its own work. Never claims "done" without proof.</p>

<p align="center">
  <a href="https://github.com/Prithvi100x/pablo/actions/workflows/ci.yml"><img src="https://github.com/Prithvi100x/pablo/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-3776AB" alt="Python 3.11 to 3.13">
  <img src="https://img.shields.io/badge/platforms-macOS%20%7C%20Linux%20%7C%20Windows-555" alt="macOS, Linux, Windows">
  <img src="https://img.shields.io/badge/types-mypy%20strict-2A6DB2" alt="mypy strict">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license"></a>
</p>

---

<p align="center"><img src="docs/demo/demo-animated.svg" alt="Pablo fixing a project with a 4B model: it finds the tests, tries a checked first draft, and finishes verified in one step" width="860"></p>

<p align="center"><sub>A real run, recorded with <code>scripts/record_demo.py</code> (qwen3:4b-instruct on a 16 GB MacBook, sped up).
The same task without <code>--verify</code> took 20 steps and 150 s and did not finish: <a href="docs/demo/demo-loop.svg">see that run</a>.</sub></p>

## Why Pablo

Small models are cheap, private and run offline, but in an agent loop they lose track, emit broken
tool calls, and say "Fixed!" when nothing works. Pablo is the engineering around the model that
fixes that:

- **It proves its work.** A task is done only when a real check passes: your `--check`, the
  project's own tests (`--verify`), or a planner's check per subtask. Proof receipts are saved.
- **It keeps prompts small.** Each step's prompt is rebuilt from structured state within a token
  budget (notes, a ranked project map, a rolling summary, newest steps first), so a 4k to 32k
  context is enough.
- **It repairs and guards.** Bad tool calls get repaired, loops are detected, edits that would make
  the tests worse are refused, and a run that ends worse than it started is rolled back.
- **It is safe by default.** Every write and command goes through one permission engine with an
  approval prompt and a diff. Nothing touches your files from a sandbox without passing it.

## Measured, not claimed

All numbers come from `pablo eval` on one laptop (qwen3:4b-instruct through Ollama, MacBook with
16 GB). One run per task, so a difference of one task is 6 points. Details: [docs/EVALS.md](docs/EVALS.md).

| 16 built-in tasks | passed | avg tokens per task |
| --- | --- | --- |
| The model alone (one reply, no tools) | 13/16 (81%) | low |
| **Pablo** | **16/16 (100%)** | **5.1k** |
| Claude Code alone, same local model | 13/16 (81%) | 41k |
| Pablo + Claude Code together | 16/16 (100%) | 52k |

A harder benchmark ships with the repo: [benchmarks/hard10](benchmarks/hard10/README.md), 10
multi-file tasks graded by hidden tests, run 3 times each, comparing the raw model, Pablo, and
Pablo with `--verify`. A test proves every task is fair and catches cheating (hard-coded answers,
edited tests). Run it yourself with one command.

## Quick start

```bash
git clone https://github.com/Prithvi100x/pablo && cd pablo
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pablo check                                    # proves Pablo works on this computer, no model needed

ollama pull qwen3:4b-instruct                  # any Ollama or OpenAI-compatible model works
pablo run "make the tests pass" -m qwen3:4b-instruct --mode auto-edit --verify
pablo chat -m qwen3:4b-instruct                # interactive; type /help
```

Modes: `plan` (read-only), `ask` (you approve each change; default), `auto-edit` (edits are
automatic, commands still ask). Press `y` to approve, `n` to refuse, `a` to always allow.

## How it works

```mermaid
flowchart LR
    goal([your request]) --> verify{--verify}
    verify -->|find tests, run them| draft[one-reply draft<br/>in a sandbox copy]
    draft -->|passes| done([done, verified])
    draft -->|better| loop
    draft -->|worse| loop
    verify -->|off| loop
    loop[agent loop<br/>context builder, tool calls,<br/>repair, loop detection] --> perms[permission engine<br/>approval + diff]
    perms --> tools[tools: read, edit,<br/>run, search, web]
    tools --> loop
    loop -->|finish| check{check passes?}
    check -->|no| loop
    check -->|yes| done
```

- **Single agent:** `src/pablo/runtime/loop.py`, with the prompt rebuilt each step by
  `context/builder.py` and the verify-first prelude in `runtime/verify.py`.
- **Team mode** (`--team`): a planner splits the goal, workers run in parallel (`--parallel N`),
  each in its own sandbox copy, a verifier runs each subtask's check, one re-plan if needed.
- **Two harnesses** (`--engine pablo+claude`): Pablo's loop and Claude Code work on the same
  subtask at the same time in separate sandboxes; the best checked result is applied.

More: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md) ·
[docs/UI.md](docs/UI.md) · [DEVLOG.md](DEVLOG.md) (every fault found and how it was fixed).

## Features

| Feature | Command | What it does |
| --- | --- | --- |
| **Verify first** | `--verify` | Finds the project's tests (asks first), shows failures up front, tries a checked one-reply draft, and accepts "done" only when the tests pass. |
| **Proof receipts** | `--check`, `pablo audit` | A task counts as done only when its check passes; evidence is saved in `.pablo/receipts/` and can be re-run later. |
| **Team mode** | `--team --parallel 3` | Planner, parallel workers in sandboxes, verifier, one re-plan. A run that leaves your check worse is rolled back. |
| **Two harnesses** | `--engine pablo+claude` | Pablo and Claude Code race on each subtask; the best verified result is applied. |
| **Calibrate** | `pablo calibrate -m <name>` | Measures the model's real usable context and best tool-calling mode, writes a tuned profile. |
| **Context Glass** | `/context`, `pablo context --step N` | Shows exactly what the model saw at any step and why each piece was included. |
| **Time travel** | `/rewind N`, `pablo fork`, `pablo diff-run` | Go back to any step (files and conversation), continue with a different model, compare runs. |
| **Constrained decoding** | `--protocol json` | The server is told the exact shape of a valid tool call, so small models cannot emit broken ones. |
| **Browser tool** | `--browser` | Reads web pages with your local Chrome-family browser, headless, fresh profile, asks per site. |
| **Evals** | `pablo eval -m <name> --compare` | Built-in tasks graded by outcome; compares the raw model, the harness, team mode and Claude Code. |

## What the terminal looks like

A welcome screen built from what is really on your computer, a live status line, tool cards, an
approval panel with a risk badge and a diff, a context bar, and a summary card that says whether
the work was actually verified. Dark, light, mono and plain themes; `NO_COLOR` is respected;
tested at 60, 80 and 120 columns.

![One task with two approvals](docs/ui/screens/run-dark-80.png)

```bash
pablo --theme light run "..."      # dark, light, mono, auto (or PABLO_THEME)
pablo --plain run "..."            # no colour, boxes or animation: for logs and screen readers
pip install "pablo[ui]"            # optional: richer chat input (Tab completion, history)
```

## Make small models work better (Ollama)

Ollama starts with a small context window on computers with less than 24 GB of memory, which makes
agents forget things. Start it with a larger one (`OLLAMA_CONTEXT_LENGTH=32768 ollama serve`, or
**Settings > Context length** in the app), then run `pablo calibrate -m <name>` and use the profile
it saves: `pablo run "..." --profile <name>`. Avoid huge contexts on small machines: a 262k
context on a 16 GB Mac made a 4B model generate about one token per second.

<details>
<summary><b>Team mode, Claude Code and the browser in detail</b></summary>

```bash
pablo run "add tests for the parser and the CLI" --team --parallel 3 --check "pytest -q"
pablo run "fix the failing tests" --engine pablo+claude --check "pytest -q"
pablo run "summarise the docs at https://example.org" --browser
pablo eval --model qwen3:4b-instruct --compare
```

- **Parallel team** (`--parallel N`, default 3): subtasks whose dependencies are done run at the
  same time. Approvals are still asked one at a time and step ids never clash. With more than one
  at once, each worker edits its own copy and its result is applied all or nothing, so with
  `--check` a worker that makes things worse is refused, and a run that ends with your check worse
  than it started puts back the files it wrote. A single local model only gets faster if its
  server serves requests in parallel (Ollama: `OLLAMA_NUM_PARALLEL`).
- **Two harnesses** (`--engine pablo+claude`): on every attempt Pablo's loop and Claude Code
  (`claude -p`) work on the same subtask at the same time, each in its own sandbox copy. Pablo's
  verifier checks both; the best result (verified first, then finished, then the better score on
  your `--check`) is applied file by file through Pablo's permission check, with a diff. Claude
  Code may read and edit files in its copy but may not run commands or browse.
  - With Anthropic's models: sign in once by running `claude`.
  - With a local model (what `ollama launch claude` does): `--claude-endpoint http://localhost:11434`.
- **Browser tool** (`--browser`): `browse_web` opens a page in the Chrome, Brave, Edge or Chromium
  on this computer, headless, with a fresh empty profile (your cookies are never used). It asks
  before every site; plan mode refuses it; without a usable browser it falls back to plain HTTP.
  Page text is marked untrusted for the model.

</details>

## All commands

`welcome` · `run` · `chat` · `check` · `doctor` · `calibrate` · `eval` · `context` · `rewind` ·
`fork` · `diff-run` · `audit` · `sessions`. Add `--help` to any of them.

Chat commands: `/help` `/mode` `/model` `/cost` `/context` `/why N` `/last` `/notes` `/pin`
`/drop` `/team` `/rewind N` `/diff` `/undo` `/clear` `/exit`

## If something goes wrong

| Problem | Try |
| --- | --- |
| `command not found: pablo` | Activate the environment: `source .venv/bin/activate` |
| Model server not reachable | Open the Ollama app, then `pablo doctor` |
| The model forgets or loops | Raise Ollama's context length, then `pablo calibrate` |
| Tool calls fail | `--protocol json`, or a different model |
| A bad change | `/undo`, or `pablo rewind --step N` |

## Safety

Pablo asks before changing anything and only auto-runs a short list of read-only commands. That is
a convenience filter, not a sandbox: an approved command runs with your full rights. Commands a
planner proposes as checks, and test commands Pablo finds itself, need approval too. Read
[docs/THREAT_MODEL.md](docs/THREAT_MODEL.md), and keep a git commit or backup of anything
important. State lives in `.pablo/` (transcripts, snapshots, receipts); treat it as sensitive.

## Development

```bash
pip install -e ".[dev]"
ruff check src tests && mypy src && pytest -q    # 550 tests, no network or real model needed
pablo check                                      # the self-check CI runs on Linux, macOS, Windows
```

Tests use a scripted model (`FakeModelClient`) and local HTTP servers, never a real model or the
network. Contributor rules for people and coding agents are in [AGENTS.md](AGENTS.md); the history
of every fault found by real runs, and its fix, is in [DEVLOG.md](DEVLOG.md).

## Status

Version 0.4.0. The full test suite and `pablo check` pass in CI on Linux, macOS and Windows
(Python 3.11, 3.12 and 3.13). Day-to-day development and the real-model runs are on macOS;
on Windows commands run through PowerShell.

## License

[MIT](LICENSE) © Prithviraj B
