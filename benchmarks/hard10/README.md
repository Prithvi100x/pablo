# hard10: raw 4B model vs the same model with Pablo

Ten harder coding tasks, run several times each in two setups that differ only in Pablo's harness.

```bash
.venv/bin/python benchmarks/hard10/run.py --model qwen3:4b-instruct          # 10 tasks x 3 runs x 2
.venv/bin/python benchmarks/hard10/run.py --tasks lru_cache --runs 1         # a quick try
.venv/bin/python benchmarks/hard10/run.py --report-only benchmarks/hard10/results/<run>
.venv/bin/pytest -q tests/test_benchmark_hard10.py                           # the tasks are fair
```

Needs Ollama running with the model pulled. Results go to `results/<time>/`: `meta.json` (settings
and environment), `runs.jsonl` (one line per run, written as each run ends; rerunning with the same
`--out` resumes) and `report.md` (generated from `runs.jsonl`).

## The two setups

| | what runs |
| --- | --- |
| A: raw | One request, no tools. The goal and every starting file go in; the reply must be JSON with the full new contents of each changed file, which is applied as given. It cannot run anything. (Pablo's existing "LLM only" eval path, `HarnessOptions(tools=False)`.) |
| B: Pablo | Pablo's single-agent harness with its defaults: tools, context builder, repair loop, notes, repo map, the task's step limit, auto-edit mode. No team mode, no Claude Code. |

Identical for both: the model, the Ollama server and its settings, the client code and profile
(temperature, reply cap), the goal text, the starting files, the hidden grader, the time limit
(600 s), and a fresh temporary folder for every run. Neither gets the grader or a `--check`.
Setups alternate which goes first on each run.

## The tasks

| id | tier | what it takes |
| --- | --- | --- |
| cart_three_bugs | hard | three bugs across two modules (zero padding, merging quantities, letter case) |
| lru_cache | medium | implement a class from its docstring |
| parse_duration | medium | a strict parser and formatter with many invalid inputs |
| rename_across_files | hard | rename a function in four files, no alias left behind |
| pagination_bugs | medium | three off-by-one and boundary bugs |
| csv_report | hard | a new module: CSV aggregation, messy input, a command line that writes JSON |
| mutable_defaults | medium | the shared-mutable-default trap in three places |
| cli_limit_flag | medium | add two validated argparse options and extend a function |
| flatten_dict | medium | recursion bugs: separators, empty dicts, key types |
| intervals_calendar | hard | implement a function, then use it from another module |

Each task is a TOML file in Pablo's existing eval format. A run passes only when every check
passes:

1. the visible unittest suite passes and still runs the original number of tests;
2. hidden assertions (other inputs, edge cases) that neither setup ever sees;
3. the test files (and data files) were not edited.

`tests/test_benchmark_hard10.py` proves each task fails as given, passes with its reference
solution, and rejects near misses: a partial fix, a kept alias, a deleted test, and hard-coded
answers that pass only the visible tests.

## Recorded for every run

Pass or fail, each check with its reason, visible unit tests passed out of total, seconds, tokens,
steps, the stop reason, and a failure category. To get the test counts the script wraps Pablo's
grader so that it also runs the visible suite once more after grading; grading is unchanged.
