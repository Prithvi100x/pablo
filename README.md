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
In <a href="docs/demo/demo-loop.svg">one recorded run without <code>--verify</code></a> the model failed every edit over a single extra blank line and gave up after 20 steps; <code>edit_file</code> now tolerates that, and three new runs without <code>--verify</code> each finished in 5 steps.</sub></p>

<p align="center"><a href="docs/demo/pablo-promo.mp4"><img src="docs/demo/pablo-promo-poster.png" alt="Watch the 40-second Pablo film: Pablo passes 16 of 16 built-in tasks with a 4B model, against 13 of 16 for the model alone and for Claude Code on the same model, with 8 times fewer tokens than Claude Code" width="860"></a></p>

<p align="center"><sub><a href="docs/demo/pablo-promo.mp4"><b>Watch the 40-second film</b></a> (MP4, 15 MB): the 16-task comparison from <a href="docs/EVALS.md">docs/EVALS.md</a>,
the same task recorded with and without <code>--verify</code>, and the test suite.</sub></p>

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
    req(["Request"]) --> chk{"1 · Check"}
    chk -->|"found"| draft["2 · First draft"]
    chk -->|"none"| loop
    draft -->|"passes"| done(["Done, verified"])
    draft -->|"better"| loop
    draft -->|"worse"| loop
    loop["3 · Agent loop"] --> perm["4 · Permission"]
    perm --> tools["5 · Tools"]
    tools --> loop
    loop -->|"finish"| fin{"6 · Check passes?"}
    fin -->|"no, max 3"| loop
    fin -->|"yes"| done
    loop -->|"limit or stuck"| stop(["Stopped"])

    classDef good fill:#123d2a,stroke:#3fb950,color:#e6edf3
    classDef bad fill:#3d1414,stroke:#f85149,color:#e6edf3
    classDef safe fill:#1b2b45,stroke:#58a6ff,color:#e6edf3
    class done good
    class stop bad
    class perm safe
```

| Step | What it is | Specifics |
| --- | --- | --- |
| **1 · Check** | The command that proves the work | Your `--check "cmd"` (trusted, you typed it), or with `--verify` the project's own tests, which Pablo finds (unittest, pytest, `npm test`, `cargo test`, `go test`) and runs only after the permission engine allows it. Run once at the start to score the starting point, e.g. *1 passed, 2 failed*. No check: the loop runs without one. |
| **2 · First draft** | One raw reply, tried safely | With `--verify` and a failing check: the model gets every file in one request and returns full new contents, written to a **sandbox copy** and scored there. **Passes:** applied to your files, re-checked, done in one step. **Better:** applied, the loop continues from it. **Worse**, broken Python or unusable: thrown away, your files untouched. |
| **3 · Agent loop** | One step per model reply | The prompt is rebuilt every step within the token budget: instructions, notes, a ranked repo map, a summary of older steps, the newest steps, and the check's latest failures. An invalid tool call gets up to **2 repair** tries. |
| **4 · Permission** | One gate for every change and command | `plan`: read only. `ask` (default): you approve each change, with a diff. `auto-edit`: edits allowed, commands still ask. A refusal goes back to the model as the result. |
| **5 · Tools** | What the model can do | Read, list, search, edit, write, run a command, notes, and web pages with `--browser`. A call and its result are always saved together. |
| **6 · Check passes?** | "Done" has to be proven | Finish is accepted only when the check passes. If it fails, its output goes back to the model, up to **3 rounds**. With no check, the run ends as *done, not verified*. |
| **Stopped** | Ends honestly, with the reason | The step limit, the same call repeated, re-reading files in circles (after one nudge), or the check still failing after 3 rounds. |

<details>
<summary><b>Show the detailed diagrams</b>: every step of a run, the agent loop, and team mode with both engines</summary>

#### One run, step by step

`pablo run "<request>"` (and every message in `pablo chat`). Green is where the work is proven,
red is where a run stops, blue is the permission engine: every command and every change to your
files passes it first.

**1. Before the first step: what will prove the work, and a checked first draft** (`--check`, `--verify`)

```mermaid
flowchart TD
    req(["Your request"]) --> pick{"What proves the work?"}
    pick -->|"--check CMD"| given["The check: your command (trusted),<br/>or the detected tests once approved"]
    pick -->|"--verify, no --check"| detect["Find the project's tests<br/>unittest, pytest, npm test, cargo test, go test"]
    detect --> askrun{"Permission engine:<br/>may it run them?"}
    askrun -->|"yes"| given
    given --> start["Run the check once and score the start<br/>e.g. 1 passed, 2 failed"]
    start -->|"fails, with --verify"| draft["First draft: one reply,<br/>every file in, full new contents out,<br/>written to a sandbox copy"]
    draft --> rescore{"Run the check in the copy.<br/>Compared with the start?"}
    rescore -->|"passes"| apply["Apply to your files<br/>diff shown in ask mode"]
    apply --> again{"Passes in<br/>your folder?"}
    again -->|"yes"| verified(["Done, verified, in one step"])
    rescore -->|"better"| keep["Apply it; the loop starts<br/>from the improved files"]
    rescore -->|"worse, broken Python<br/>or unusable"| toss["Throw the copy away;<br/>your files are untouched"]
    pick -->|"neither"| loop(["Agent loop, below"])
    askrun -->|"no"| loop
    start -->|"already passes"| loop
    again -->|"no"| loop
    keep --> loop
    toss --> loop

    classDef good fill:#123d2a,stroke:#3fb950,color:#e6edf3
    classDef safe fill:#1b2b45,stroke:#58a6ff,color:#e6edf3
    class verified good
    class askrun,apply safe
```

**2. The agent loop: one step per model reply**

```mermaid
flowchart TD
    build["Rebuild the prompt from state, within the token budget:<br/>instructions, notes, ranked repo map, summary, newest steps,<br/>and the check's latest failures"] --> reply["Model reply"]
    reply --> valid{"A valid<br/>tool call?"}
    valid -->|"no: repair prompt,<br/>up to 2 tries"| reply
    valid -->|"a tool"| perm{"Permission engine<br/>plan: read only<br/>ask: you approve, with a diff<br/>auto-edit: edits allowed"}
    perm -->|"allowed or approved"| tool["Run the tool<br/>read, list, search, edit, write,<br/>run a command, notes, web"]
    perm -->|"denied or declined"| record
    tool --> record["Call and result saved together<br/>as one history group"]
    record --> guard{"Steps left, not repeating,<br/>not re-reading in circles?"}
    guard -->|"yes"| build
    guard -->|"no"| stopped(["Stopped, with the reason:<br/>step limit, stuck, or circling"])
    valid -->|"finish"| fin{"Run the check.<br/>Passes?"}
    fin -->|"yes"| verified(["Done, verified"])
    fin -->|"no check set up"| unverified(["Done, not verified by a command"])
    fin -->|"fails: the output goes back<br/>to the model, up to 3 rounds"| build
    fin -->|"still failing after 3 rounds"| stopped

    classDef good fill:#123d2a,stroke:#3fb950,color:#e6edf3
    classDef bad fill:#3d1414,stroke:#f85149,color:#e6edf3
    classDef safe fill:#1b2b45,stroke:#58a6ff,color:#e6edf3
    class verified,unverified good
    class stopped bad
    class perm safe
```

#### Team mode and the two engines

`pablo run "<goal>" --team --parallel 3 [--engine pablo+claude] --check "pytest -q"`

```mermaid
flowchart TD
    goal(["Goal"]) --> plan["Planner: subtasks with dependencies<br/>and a check command for each"]
    plan --> sched{"Scheduler: every subtask whose dependencies<br/>are done, up to --parallel at once"}
    sched -->|"each ready subtask"| copies["Fresh sandbox copies of the workspace"]
    subgraph ATTEMPT["One attempt at one subtask"]
        copies --> p["Pablo's agent loop<br/>in copy A"]
        copies --> c["Claude Code, claude -p<br/>in copy B, file tools only<br/>(with --engine pablo+claude)"]
        p --> judge{"Score every result: the subtask's check<br/>and your --check. Refuse anything worse<br/>or Python that does not compile"}
        c --> judge
    end
    judge -->|"best result"| applyt["Apply it all or nothing, then re-run the check in your folder<br/>(redone once if another subtask changed the same files)"]
    applyt -->|"passes"| receipt["Proof receipt saved<br/>.pablo/receipts/"]
    receipt --> sched
    judge -->|"none passed"| retry{"Attempts left?<br/>3 per subtask"}
    applyt -->|"fails"| retry
    retry -->|"yes, with the failure shown"| copies
    retry -->|"no"| replan["Re-plan the remaining work, once"]
    replan --> sched
    sched -->|"all subtasks done"| final["Run your --check;<br/>if it fails, one fix task"]
    final --> net{"Safety net: is the end<br/>scored worse than the start?"}
    net -->|"no"| done(["Done"])
    net -->|"yes"| back(["Every file the run wrote<br/>is put back as it was"])

    classDef good fill:#123d2a,stroke:#3fb950,color:#e6edf3
    classDef bad fill:#3d1414,stroke:#f85149,color:#e6edf3
    classDef safe fill:#1b2b45,stroke:#58a6ff,color:#e6edf3
    class done,receipt good
    class back bad
    class applyt,judge,net safe
```


</details>

### Where each part lives

| Part | File | What it guarantees |
| --- | --- | --- |
| Agent loop | `src/pablo/runtime/loop.py` | A tool call and its result are always stored together; tools never crash the loop; repair, step limit, finish check |
| Verify first | `src/pablo/runtime/verify.py` | Finds and runs the tests (with permission); a draft reaches your files only if it scores better |
| Prompt builder | `src/pablo/context/builder.py` | The prompt is rebuilt every step and fits the budget (tested for 4k to 32k windows) |
| Repo map | `src/pablo/context/repomap.py` | Files ranked by relevance to the request, with their functions and classes |
| Permission engine | `src/pablo/safety/permissions.py` | One gate for every write and command, including team checks and detected tests |
| Stuck detection | `src/pablo/runtime/stuck.py` | Stops repeated calls and re-reading in circles (one nudge, then stop) |
| Orchestrator | `src/pablo/agents/orchestrator.py` | Parallel subtasks, both engines, retries, one re-plan, the safety net |
| Sandboxes | `src/pablo/agents/sandbox.py` | Copies of the workspace; results applied all or nothing, with conflict checks |
| Regression guard | `src/pablo/agents/progress.py` | Scores pytest and unittest output; refuses results that make it worse |
| Claude Code engine | `src/pablo/agents/claude_code.py` | Runs `claude -p` in a copy with file tools only: no shell, no web |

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
