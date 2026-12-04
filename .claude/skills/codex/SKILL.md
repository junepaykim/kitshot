---
name: codex
description: Hand a task in this repo to the OpenAI Codex CLI — implementation in its own git worktree (parallel with Claude agents) or a read-only question/review. Use when the user asks for Codex, or when an orchestrated stage can run in parallel on disjoint files.
---

# Codex calls for Kitshot

`codex.sh` (beside this file) wraps `codex exec` with this repo's rules. It prepends a
preamble (read AGENTS.md, never commit/sync/install, never touch `data/`, saves, pictures or
`config/local.toml`, leave safety code alone, report format), so the task text only needs
the work itself.

```bash
.claude/skills/codex/codex.sh impl <name> <prompt-file> <out-dir>   # writes, own worktree
.claude/skills/codex/codex.sh ask  <name> <prompt-file> <out-dir>   # read-only, main checkout
```

- `<out-dir>`: the session scratchpad (e.g. `<scratchpad>/codex`). Results land in
  `<out-dir>/<name>.md` (final report) and `<name>.log` (full run log; read only its tail).
- Env: `CODEX_EFFORT=low|medium|high|...` (the user's default config is very high and slow),
  `CODEX_MODEL=...`, `CODEX_BASE=<ref>` (start point of a new impl branch, default `HEAD`).
- The user's `~/.codex/config.toml` defaults to `danger-full-access`; the script always
  overrides it with `-s read-only` (ask) or `-s workspace-write` (impl, no network).

## Implementation runs (parallel work)

1. Write the prompt file: plan file and section to follow, allowed files (allowlist) and
   do-not-touch list, exact tests to run, what to report. Keep it self-contained.
2. Launch with Bash `run_in_background: true` (runs take minutes); you are re-invoked when it
   exits. Several impl runs, and Claude agents, can go at once if their files do not overlap.
3. `impl` creates worktree `.claude/worktrees/codex-<name>` on branch `codex/<name>` from
   `CODEX_BASE`. Re-running the same name reuses it, so follow-up fixes go to the same tree.
   Tests there use the main checkout's `.venv` with `PYTHONPATH=src` (no install; verified to
   import the worktree's `src/`).
4. When it exits: read `<name>.md`, inspect `git -C <worktree> diff` and untracked files, and
   re-run the relevant tests yourself. Codex's report is input, not approval.
5. Bring the change into `main` without Codex committing: e.g.
   `git -C <worktree> diff --binary HEAD > p.patch` (plus `git add -N` for new files first),
   then `git apply --3way p.patch` in the main checkout. Run the gate, then commit as usual
   ([commit style in memory]; Co-Authored-By trailer).
6. Clean up: `git worktree remove --force <worktree> && git branch -D codex/<name>`.

## Rules for using it

- Hard rule 6: Codex sends the prompt and files it reads to OpenAI. Never put save data,
  player data, pictures, `data/` paths' contents or `config/local.toml` in a prompt.
- Do not hand Codex safety-related work (QC, `web/security.py`, publish guards) unless the
  user asked for that change.
- One owner per file at a time: never give Codex and another agent the same files.
- Never view generated pictures, even if Codex's report links one.
