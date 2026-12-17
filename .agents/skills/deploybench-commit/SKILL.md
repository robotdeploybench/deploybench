---
name: deploybench-commit
description: Create scoped Conventional Commits for DeployBench, preserving unrelated changes and reporting verification. Use when the user asks to commit in this repository or invokes $deploybench-commit or /deploybench-commit.
---

# Commit DeployBench changes

Commit only what the user explicitly requests. A request for a review or a
suggested message does not authorize a commit. Push, amend, rebase or rewrite
history only with explicit authorization for that action.

## Workflow

1. Inspect `git status --short --branch`, `git diff` and `git diff --staged`.
   Read new files and relevant history as needed. If existing staged work mixes
   purposes or falls outside the request, ask before changing the index.
2. Group each behavior change with its tests and documentation. Split independent
   changes. Exclude incidental edits, credentials, private seeds, checkpoints,
   caches and generated run output.
3. Run checks proportional to each change. Stage explicit paths with
   `git add -- <paths>`. For mixed files, stage only the requested hunks with
   `git add -p -- <paths>`. Never use `git add .` or `git commit -a`.
4. Inspect `git diff --staged --stat`, `git diff --staged` and
   `git diff --staged --check`. Verify the staged change stands on its own.
   Commit only the reviewed unit. Never bypass hooks or edit code for staging convenience.
5. Report each SHA, subject, checks and remaining changes. If a push was
   requested, verify the remote branch contains the commit.

## Verification

Use targeted `uv run --no-sync pytest -q <test-path>` and, for import changes,
`uv run --no-sync python -c "import deploybench"`. Keep checks offline unless
the user authorizes downloads, model inference or official evaluations.

For documentation or asset changes, run `python3 .github/scripts/check-tree.py`
after staging. For workcell changes, follow `CONTRIBUTING.md` and
`docs/experiment.md`. Identify the task version, robot, seed and solver. Check
how contacts, clocks and accepted units affect productivity. For existing
development runs, `deploybench verify <run-directory>` checks recorded metrics.
Test dynamics separately with action replay. Preserve released task versions
and explain any change in comparability. Keep videos and private datasets out of Git.

## Message

Use an imperative subject with a meaningful scope. Omit the body for a
self-explanatory change. Otherwise use one to three bullets about behavior,
rationale or compatibility and record actual checks. If skipped, write
`Verification not run: <reason>`. Report failures and skips accurately.
Never add AI attribution to commits or pull requests.

```text
<type>(<scope>): <imperative summary>

What changed:
- <behavior and relevant path>
- <reason or compatibility impact>

Verification:
- `<command>` — <observed result>
```
