# Evals

`pablo eval --model <name>` runs the built-in tasks in throwaway folders and grades the OUTCOME
(files and command results), never what the model says.

## Why they are trustworthy
- Each task is one TOML file in `src/pablo/evals/tasks/` with a starting folder, a goal, checks and
  a reference solution. The test suite proves every task fails at the start and passes after the
  reference solution, so no task can be passed by luck or failed unfairly.
- A model that claims success without doing the work fails (tested).
- Every run gets a fresh folder, so runs cannot affect each other.
- Models vary, so each task runs several times (`--runs`, default 3). The report shows the pass
  rate and the spread between runs.

## Commands
```
pablo eval --list [--tier easy|medium|hard]
pablo eval --model <name> --runs 3
pablo eval --model <name> --tasks fix_failing_test,rename_variable
pablo eval --model <name> --team            # plan, workers, verifier
pablo eval --model <name> --ablate          # full harness vs features switched off
pablo eval --model <name> --compare         # LLM only vs bare loop vs Pablo vs parallel team,
                                            # plus Claude Code and Pablo + Claude Code if installed
pablo eval --model <name> --engine pablo+claude   # both harnesses on every task
```
Results are saved as JSON and Markdown in `.pablo/evals/`.

## Ablations
`--ablate` compares: full harness, no context builder, no repair loop, no notes or repo map. The
table shows what each feature is worth for YOUR model. Only quote numbers you measured yourself.

## The comparison (`--compare`)
| setup | what it is |
| --- | --- |
| LLM only (one reply, no tools) | The model gets the goal and every file once and must reply with the new file contents. Nothing runs. |
| bare tool loop | Pablo's tools and loop with the context builder, repair loop, notes and repo map switched off. |
| Pablo harness | The full single-agent harness. |
| Pablo team, parallel | Planner, parallel workers (`--parallel`), verifier. |
| Claude Code only | `claude -p` on the goal in a sandbox (only when the CLI is installed). |
| Pablo + Claude Code | Both harnesses on every task at once; the best result is applied. |
| Pablo + Claude Code team, parallel | The same, per planned subtask. |

The checks stay hidden from every setup, so the two-harness setups cannot pick a result by peeking at
the grader: they prefer a result a planner check verified, then one whose engine finished, then
(when a `--check` is given) the better score on it, then fewer changed files, then the preferred
engine (`--prefer`; default Pablo when Claude Code runs on a local model, otherwise Claude Code).
A run that times out counts as failed even if its files happen to pass. Tables are saved to
`.pablo/evals/compare/table.md`.

### Measured on one laptop (Dec 2026)
qwen3:4b-instruct on Ollama (32k context, one server slot), MacBook with 16 GB, 16 tasks, one run
each. Claude Code is the real `claude` CLI pointed at the same local model. One run per task is a
small sample: a difference of one task is 6 points and can be noise.

| setup | passed | avg tokens | notes |
| --- | --- | --- | --- |
| LLM only (one reply, no tools) | 13/16 (81%) | 148* | |
| bare tool loop | 16/16 (100%) | 6.6k | |
| Pablo harness | 16/16 (100%) | 5.1k | fewest steps (3.9) |
| Pablo team, parallel | 12/16 (75%) | 36k | was 13/16 before the v0.4.0 fixes |
| Claude Code only | 13/16 (81%) | 41k | |
| Pablo + Claude Code | 16/16 (100%) | 52k | was 15/16; the tie-break fix |
| Pablo + Claude Code team, parallel | 10/16 (62%) | 112k | 2 more timed out at 400 s |

\* probably under-counted for this row.

On these small tasks a harness beats the bare model (100% vs 81%), and two harnesses together beat
Claude Code alone (100% vs 81%) but do not beat Pablo alone. The team mode costs more than it
gains on one- or two-step tasks: the planner adds subtasks and format repairs.

Shop challenge (`scripts/make_challenge.py`, 29 tests, 19 failing at the start, `--check "pytest -q"`):

| setup | time | tests failing after |
| --- | --- | --- |
| Pablo alone | 3 min | 14 (5 fixed) |
| Pablo team, parallel | 8.5 min | 2 collection errors: the project was left broken |
| Pablo + Claude Code | 108 min | 15 (4 fixed) |

None finished the challenge on a 4B model. The team row's in-place workers have no regression
guard; only sandboxed attempts (any run that includes Claude Code) are scored before applying.

## Adding a task
Copy a file in `src/pablo/evals/tasks/`, change the goal, files, checks and solution, and run
`pytest tests/test_t16_evals.py`; the validity test covers it automatically.
