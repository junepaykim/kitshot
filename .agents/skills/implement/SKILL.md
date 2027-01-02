---
name: implement
description: Implement an explicitly requested Kitshot ticket by ID using the configured workers, parallel worktrees, deterministic gates and fresh independent reviews.
---

# Implement a Kitshot ticket

Use this workflow for an explicit implementation request such as `FEAT-039 구현해줘`.
For registration, planning or status only, use [ticket](../ticket/SKILL.md) and stop there.
Read [project rules](../../../AGENTS.md), [test guidance](../../../tests/AGENTS.md),
[review](../cross-review/SKILL.md), the local ticket, dependencies and relevant specs.
Workers receiving one scoped Task perform only that Task. Never recursively dispatch.

## Prepare the integration checkout

Use Bash in WSL. Set `ID` to the requested ticket. From the primary checkout:

```bash
MAIN=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
TOOLS="$MAIN/scripts"
OUT="$MAIN/var/$ID"
mkdir -p "$OUT"
python3 "$TOOLS/dispatch.py" roster
python3 "$TOOLS/dispatch.py" doctor
python3 "$TOOLS/tickets.py" show "$ID" > "$OUT/original.md"
git status --short --branch
git rev-parse HEAD
```

Inspect [workflow_roster.json](../../../scripts/workflow_roster.json) on every run.
Change only that file for future defaults. Respect an explicit model or effort
override for this run and align the reviewer identity. Never silently substitute.
Doctor checks CLI discovery only. Verify authorization (including repository-local
`git config --local` grants in `AGENTS.md`) before sending any material to a
provider. Private review authorization in another repository does not apply.

Use the requested integration base. For a new isolated integration branch run
`python3 "$TOOLS/worktree.py" create "$INT" --branch "ticket/$ID" --base HEAD`
with a unique lowercase name, then `cd "$MAIN/var/worktrees/$INT"`.
Branch independent tickets directly from `main`; avoid cross-merging unfinished
tickets into a shared `phase/*` branch as a base for other tickets (branch
dependent work from `main` or an already-finalized dependency, and use `phase/*`
only when tickets are explicitly integrated and landed together). Reuse the
existing checkout when resuming. Each concurrent ticket needs a distinct
integration checkout.
Read local docs under `$MAIN/docs`. Keep Personal, the primary working tree and
unrelated changes intact. Git worktrees start from commits. Identify any required
uncommitted inputs before proceeding and carry only their approved scoped patches.
Run primary tools by absolute path from the integration checkout even before the
tooling is committed. Use `--roster "$TOOLS/workflow_roster.json"` before the
dispatch subcommand when the checkout does not yet include the roster.

## Capture the ticket once

Create `$OUT/plan.json` before editing code. Example for one Wave:

```json
{
  "scope": ["src/kitshot/core/example.py", "tests/unit/core/test_example.py"],
  "participants": ["orchestrator", "integrator"],
  "waves": [{
    "id": "w1", "depends_on": [],
    "tasks": [
      {"owner":"worker-a","scope":["src/kitshot/core/example.py"],"inputs":["fixed contract"],"outputs":["implementation"],"acs":["AC1"]},
      {"owner":"worker-b","scope":["tests/unit/core/test_example.py"],"inputs":["fixed contract"],"outputs":["regression test"],"acs":["AC1"]}
    ],
    "required_checks": ["offline", "lint", "format", "whitespace"]
  }]
}
```

Use the real files, checks and every automated AC. Assign each Task one owner
and disjoint paths. Each later Wave depends on the previous one. Legacy unnumbered
boxes receive AC1, AC2, … in reading order in memory. Preserve their source.
Use narrow paths. Include relevant local specifications in scope when changed.
Only the Orchestrator updates local docs. Never include generated or personal inputs.

```bash
python3 "$TOOLS/tickets.py" move "$ID" in-progress
python3 "$TOOLS/tickets.py" start "$ID" "$OUT/plan.json"
```

This stores the backlog text reconstructed from the unchanged ticket, scoped baseline,
plan and subsequent evidence in `$MAIN/docs/tickets/evidence/$ID.json`.
On resume inspect that file and `tickets.py hash "$ID"`. Never reset a baseline
or erase a failed verdict. For an older in-progress ticket establish a trustworthy
original baseline before crediting any work.

## Dispatch and integrate each Wave

Use separate managed worktrees for parallel Tasks and concurrent tickets. Create
all siblings from the same Wave base before starting any worker. One small isolated
Task can stay on the integration branch. Use distinct names and output files
per Task and attempt. Define `WT`, `WAVE`, `ATTEMPT` and the tier from the roster.

```bash
python3 "$TOOLS/worktree.py" create "$WT" --base HEAD
WORKDIR="$MAIN/var/worktrees/$WT"
RUN="$OUT/$WAVE-$WT-$ATTEMPT"
python3 "$TOOLS/dispatch.py" --roster "$TOOLS/workflow_roster.json" worker \
  --tier "$TIER" --workdir "$WORKDIR" --prompt-file "$RUN.prompt.md" --out "$RUN.md"
```

Start on `primary`. Run independent worker commands in parallel and wait for each
exit status. Inspect prompts first. Include exact assigned paths, ACs, contracts,
relevant spec excerpts, test commands and Kitshot hard rules. Exclude saves,
player records, portraits, credentials, local settings, raw logs and identifying
paths. Require `Issues` and `Methodology & Contract Assumptions` in the result.
Workers must stay in scope and leave ticket state, releases and Personal untouched.

No dependency sync by default. In each worktree use the prepared interpreter with
local sources first. Verify the import location before crediting a test.

```bash
export PATH="$MAIN/.venv/bin:$PATH" PYTHONPATH="$PWD/src:$PWD"
unset KITSHOT_TEST_GPU KITSHOT_TEST_SAVE
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -c 'import kitshot,pathlib; assert pathlib.Path(kitshot.__file__).resolve().is_relative_to(pathlib.Path.cwd() / "src")'
python -m pytest tests/unit/core -q
```

Set `PYTHONPATH` independently after each change of checkout. Replace the example
suite with the ticket's tests. Never claim native parity from a stale installed wheel.
Explicit `create --sync` is limited to locked offline light setup without GPU or native
groups. Do not sync just to run a check.

Use a dedicated Integrator. Inspect `worktree.py status "$WT"`, the full change,
untracked files and ownership before integration. With authorized local commits,
workers commit only scoped files on `wt/*`. The Integrator merges each clean
branch using `worktree.py merge "$WT"` (which defaults to fast-forward when
possible on integration branches and `--no-ff` when landing into `main` with
`--allow-main`), resolves conflicts against both contracts, checks the
integrated tree and removes only merged workers using
`worktree.py remove "$WT" --delete-branch` from the integration checkout.
When landing an authorized `ticket/*` branch into `main`, keep `--no-ff` so the
reviewed ticket commit remains a merge parent for `tickets.py move` evidence
verification and per-ticket rollback.
If Git metadata is read-only, the authorized Integrator can inspect and commit
the exact worker paths in that checkout. Without commit authorization, integrate
scoped patches including new files, modes and deletions after `git apply --check`.
Carry earlier integrated patches into subsequent workers. Preserve dirty worktrees
until results are safely retained. Never force cleanup or mix in unrelated branches.

## Gates, escalation and completion

Run all required checks on the integrated tree before review. Include affected
offline tests, Ruff check and format, applicable locked Rust checks and whitespace
checks for committed and uncommitted changes. Use the full regression gate for final.
Record required checks as a JSON array. Example for one check:

```json
[{"name":"offline","command":"python -m pytest tests/unit/core -q","exit_code":0,"passed":2,"failed":0,"skipped":0,"output":"2 passed","acs":["AC1"]}]
```

Use actual sanitized results. Include a record per required name, with `acs: []`
for lint or formatting. Report optional platform skips separately and never count
a skipped required test as covered. Use a focused no-skip run for required evidence.
Run `python3 "$TOOLS/tickets.py" record-checks "$ID" "$RUN.checks.json" --wave "$WAVE"`.
Follow [cross-review](../cross-review/SKILL.md). Repeat checks after edits.
Changes in a previous Wave's scope require fresh checks and review for that Wave
and its dependents. After every Wave passes, rerun the combined checks covering all
required names and ACs, omit `--wave` and request a fresh final review.

On deterministic failures return the concrete failure to the worker before review.
Track consecutive reviewer blockers and escalation failures per Wave or final in
`$OUT` across retries. On BLOCKER increment the primary blocker count or, once
escalated, the escalation failure count. Also increment the escalation failure
count on unrecoverable escalated worker failures or deterministic-gate failures
that require another escalated dispatch. Run `python3 "$TOOLS/dispatch.py" next-action --tier "$TIER" --review-blockers "$B" --escalation-failures "$F"`.
Obey `retry_primary`, `escalate`, `retry_escalation` or `stop_and_report`.
With `kitshot.astraEscalation=true` in local Git config (see `AGENTS.md`),
`escalate` and one `retry_escalation` (at most two escalated attempts per Wave
or final gate) are pre-authorized without asking the user again; stop and report
to the user on `stop_and_report` or when the grant is unset/false. Give the
escalated worker all unresolved blockers. Reset counters on PASS.

After independent final PASS and Orchestrator verification, preserve the existing
landing rule. Until the change lands on main, leave it in progress. Only with the
actual landing SHA move to `verify` for pending manual checks or `done` when complete
using `tickets.py move "$ID" STATUS --commit "$SHA"`. Use `record-manual "$ID" AC3 "evidence"`
with `--waived-by` only for explicit user waivers. Update durable local docs and
release notes. Commits, main merges, tags, pushes, releases and Personal refreshes
require their own authorization. End with a concise Korean summary of status,
models, integration, checks, reviews, issues, pending verification and meaningful
user-facing assumptions.
