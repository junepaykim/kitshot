#!/usr/bin/env bash
# Run one Codex task for this repo.
#
#   codex.sh ask  <name> <prompt-file> <out-dir>   read-only, in the main checkout
#   codex.sh impl <name> <prompt-file> <out-dir>   writes, in worktree .claude/worktrees/codex-<name>
#                                                   on branch codex/<name> (made from HEAD if missing)
#
# Writes <out-dir>/<name>.md (Codex's final message) and <out-dir>/<name>.log (its run log).
# Optional env: CODEX_MODEL, CODEX_EFFORT (e.g. high), CODEX_BASE (start ref for impl, default HEAD).
set -euo pipefail

mode=${1:?mode: ask|impl}
name=${2:?name}
prompt_file=${3:?prompt file}
out_dir=${4:?out dir}

repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
# When run from inside a worktree, use the main checkout (it owns .venv).
repo=$(git -C "$repo" worktree list --porcelain | awk 'NR==1 {print $2}')
mkdir -p "$out_dir"
out_dir=$(cd "$out_dir" && pwd)

case "$mode" in
  ask)
    workdir=$repo
    sandbox=read-only
    ;;
  impl)
    workdir=$repo/.claude/worktrees/codex-$name
    sandbox=workspace-write
    if [ ! -d "$workdir" ]; then
      if git -C "$repo" show-ref --verify --quiet "refs/heads/codex/$name"; then
        git -C "$repo" worktree add -q "$workdir" "codex/$name"
      else
        git -C "$repo" worktree add -q -b "codex/$name" "$workdir" "${CODEX_BASE:-HEAD}"
      fi
    fi
    ;;
  *)
    echo "unknown mode: $mode" >&2
    exit 2
    ;;
esac

read -r -d '' preamble <<EOF || true
You are working in the Kitshot repository at: $workdir
Another agent (Claude) orchestrates this work, reviews your result and makes every git commit.

Rules that always apply:
- Read AGENTS.md first, and the local AGENTS.md of each directory you touch. Follow their hard rules.
- Never commit, push, rebase, reset, stash, or switch branches. Leave your changes in the working tree.
- Never run \`uv sync\`, \`pip install\`, \`cargo install\` or anything that downloads packages, models or weights.
- Never read or send anything under \`data/\`, saves (*.fm), generated pictures, or \`config/local.toml\`.
- Never change safety code (content rule and checks in render/quality_checks.py, web/security.py,
  publish path guards) unless the task below says so explicitly.
- Touch only the files the task allows. If the task is unclear or a test fails on the
  unchanged code, stop and say so instead of guessing.
EOF

if [ "$mode" = impl ]; then
  read -r -d '' preamble2 <<EOF || true
- Run Python only through the main checkout's environment, so nothing gets installed:
    cd $workdir
    export PYTHONPATH=src UV_PROJECT_ENVIRONMENT=$repo/.venv
    env -u KITSHOT_TEST_GPU -u KITSHOT_TEST_SAVE HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --no-sync pytest -q <paths>
    uv run --no-sync ruff check . && uv run --no-sync ruff format --check .
- Finish with a short report: verdict, files changed (one line each), exact test and lint
  results, deviations from the task, and anything that needs a decision.
EOF
else
  read -r -d '' preamble2 <<EOF || true
- This is a read-only run: do not edit files. Answer with findings tied to file:line.
EOF
fi

prompt="$preamble
$preamble2

--- Task ---
$(cat "$prompt_file")"

args=(exec -C "$workdir" -s "$sandbox" -c 'approval_policy="never"' --color never
      -o "$out_dir/$name.md")
[ -n "${CODEX_MODEL:-}" ] && args+=(-m "$CODEX_MODEL")
[ -n "${CODEX_EFFORT:-}" ] && args+=(-c "model_reasoning_effort=\"$CODEX_EFFORT\"")

echo "codex $mode '$name' in $workdir (sandbox $sandbox)" >&2
status=0
printf '%s' "$prompt" | codex "${args[@]}" - >"$out_dir/$name.log" 2>&1 || status=$?
echo "exit $status; report: $out_dir/$name.md; log: $out_dir/$name.log" >&2
if [ "$mode" = impl ]; then
  git -C "$workdir" status --short >&2
fi
exit "$status"
