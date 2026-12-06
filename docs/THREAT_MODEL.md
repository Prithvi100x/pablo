# Threat model (v0.2)

## What Pablo protects against
- **Accidental damage:** file changes need approval (default mode), edits are exact-match with a
  diff, every changing task has an undo snapshot.
- **Path escapes:** file tools resolve symlinks and `..` and refuse anything outside the workspace.
- **Secret files:** `.env`, `*.pem`, `*.key`, SSH and cloud credential folders are blocked for the
  file tools and for auto-approved commands. Template files such as `.env.example` are allowed.
- **Secret leakage:** subprocesses get an allowlisted environment (no API keys). Key-shaped strings
  are redacted from command output and from saved transcripts.
- **Runaway agents:** step, token and time budgets; repeated-call and repeated-error detection.
- **Hung commands:** stdin is closed and timeouts kill the whole process tree.

- **Model-proposed check commands:** in team mode a planner may suggest a command to verify a
  subtask. It goes through the same permission rules as any command (hard-denied commands never
  run; others need your approval). Only `--check` commands you typed yourself are trusted.
- **Unverified "done":** a subtask counts as verified only if a command confirmed it. Receipts say
  plainly when nothing did, and `pablo audit` re-runs the checks later.

- **A second harness (Claude Code):** `claude -p` runs in a throwaway copy of the workspace with
  only file tools (Read, Edit, Write, Glob, Grep); Bash, WebFetch and WebSearch are denied. Its
  environment holds only the variables its login needs. Its changes reach your folder only through
  Pablo's permission check (a diff prompt in ask mode, refused in plan mode), and a file that
  changed meanwhile is refused as a conflict (then nothing of that result is applied).
- **Parallel team workers:** with `--parallel` above 1, each Pablo worker also edits a copy, and
  its result is applied the same way. Commands a worker runs still follow your mode, and they run
  in the copy but can reach outside it.
- **Safety net:** with `--check`, a team run (or `--engine`) that ends with the check worse than at
  the start puts back every file it wrote, as it was at the start, and says so. Files it did not
  write are left alone; so are files in `.git`, `node_modules` and similar folders, and files over
  2 MB. Changes made by commands (not by file writes) are not tracked, so they are not put back.
- **Verify first (`--verify`):** the test command Pablo finds in the project runs that project's
  code, so it is treated like a command a model proposes: it goes through the PermissionEngine and
  asks in ask mode; unattended without permission it is not run. The one-reply first draft is
  written to a sandbox copy first; it reaches your folder only through the normal permission check
  (a diff prompt in ask mode) and only when it makes the tests better.
- **Browsing:** `browse_web` is off unless you pass `--browser`, needs approval per site, uses a
  fresh browser profile, and only accepts http/https. Page text is labelled untrusted and redacted.

## What it does NOT protect against
- **Approved commands run with your full user rights.** Approval prompts and the read-only
  allowlist are a convenience filter, not a security boundary. A command you approve can do
  anything you can do. Use a container or VM for untrusted tasks (sandbox mode is planned).
- **Prompt injection.** Text in files or command output can try to steer the model. Pablo limits
  the damage (approvals, the network tool is opt-in and asks per site, allowlist) but cannot
  detect injection. Web pages read with `--browser` are an obvious injection source.
- **Claude Code itself.** Pablo restricts the tools it passes to `claude`, but it trusts the CLI to
  honour them, and the subtask text is sent to Anthropic's service.
- **Secrets that are not key-shaped.** Redaction is pattern based and will miss some values.
- **Races.** A path can change between the check and the use (time-of-check/time-of-use).
- **Transcripts.** `.pablo/` stores sessions and saved command output on disk. It ignores itself in
  git, but treat it as sensitive and delete it when finished.
- **Snapshots.** `/undo` restores the workspace to before the last task. Files you created or
  changed yourself during that task are reverted too. Files ignored by `.gitignore` are not touched.
- **Windows and macOS.** Platform-specific code is not yet verified on those systems.

## Rules the code follows
1. Resolve a path first, check the resolved path, use the resolved path.
2. Tools never raise into the loop; they return an error with a hint.
3. A tool call is always stored together with its result.
4. Anything unclear is treated as not read-only and needs approval.
5. Anything a model proposes to run goes through the permission engine, including check commands.
6. A prompt is rebuilt from structured state every step; nothing is trusted to survive in history.
