---
name: ticket
description: Create, plan, implement, review or update a Kitshot ticket (FEAT/BUG/DEBT, "티켓 만들어줘"). Use for ticket requests in any language, sequential Waves of parallel Worker Tasks, deterministic gates, independent review and lifecycle changes from backlog through release.
---

# Kitshot tickets

For an independent final review, use only the three inputs specified below.
For authoring and orchestration, first read the [rules and template](../../../docs/tickets/README.md).
Run `python3 scripts/tickets.py ...` in WSL from the repository root.
In a linked checkout, read local documents in the primary checkout
(`MAIN=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")`).
All ticket commands share that board. Use the workflow paths in this skill
when local documentation is available.
For a filing request, stop after writing and checking the ticket. Leave existing
tickets in their original format. Never migrate them to introduce Waves.

## Writing one high-level request

1. **Look before asking.** Route through `docs/README.md` to the relevant spec, decision and
   code. Read only that slice. Check `scripts/tickets.py list --all` for a ticket that
   already covers the request. Avoid duplicates and keep any updates in its current format.
   Never ask something the code, spec or an earlier decision answers.
2. **Decide whether to ask.** Only ask about decisions that change the outcome.
   - behavior or UX that could reasonably go two ways (migrate existing data or leave it,
     re-queue on a setting change or not),
   - an In Scope / Out of Scope boundary that an edge case makes unclear,
   - a costly or hard-to-reverse trade-off (schema change, compatibility, speed vs quality).

   When the request is clear, write the ticket without asking.
3. **Keep questions brief.** When needed, group up to four questions in one turn, each
   with 2–3 lettered options, one marked `(Recommended)`, and a one-line trade-off per option,
   so the user can answer `1A, 2B` or `추천대로`. Use the client's question tool when it has
   one. Record minor defaults as assumptions under Decisions & Trade-offs.
4. **Get the ID** with `scripts/tickets.py next feat|bug|debt`.
5. **Write** the draft under ignored `var/` (create it if needed) as `var/<ID>-<short-kebab-title>.md` from the README template.
   Run `python3 scripts/tickets.py register var/<ID>-<short-kebab-title>.md`
   to validate and publish the new ticket under `docs/tickets/backlog/`.
   - English only, whatever language the conversation used. Quote fixed Korean UI strings
     inline (`스타일 보정`).
   - Summarize the goal in 1–3 sentences. List scope and exclusions as short bullets.
   - Every answer the user gave goes into Decisions & Trade-offs (marked `user, YYYY-MM-DD`)
     and, where it excludes something, into Out of Scope, so the implementer never asks again.
   - Define one outcome. Give each ticket-level acceptance criterion an ID and an
     observable result. Include the end-to-end path and relevant spec or contract
     requirements in the ticket itself. Split Automated (Offline) from Manual /
     Windows / GPU / In-game and omit Manual when empty.
   - Plan numbered Waves in dependency order inside the ticket. Each Wave names
     its goal, independent Tasks, Deterministic Gate and review requirements.
     Give each Task one Worker, a deliverable, owned files (including tests),
     a contract and criterion IDs. One Wave or a single Task is fine. Keep detailed
     implementation steps in `docs/plans/` if needed.
   - Define the final integrated gate. Link code paths and specs relatively
     (`../../../src/...`, `../../spec/...`).
6. **Check and report.** Verify `scripts/tickets.py list` and report the path, summary
   and assumptions in the user's language. Keep `docs/` out of Git.

## Running a ticket as Orchestrator

Use [implement](../implement/SKILL.md) for explicit execution and
[cross-review](../cross-review/SKILL.md) for every review. Preserve the original
ticket and the pre-work baseline. Keep older tickets in their current format.
Derive a missing Wave plan in ignored `var/`. Only the Orchestrator changes
the ticket or its checks, review records and manual evidence.

Run Waves in order. Give every parallel Task a disjoint scope and a separate
managed worktree from the same integrated baseline. Use a dedicated Integrator
to reconcile the results before running the gate. Require the independent
Reviewer's PASS for each Wave, then combined checks and a fresh final PASS.
Keep gate results and decisions in `docs/tickets/evidence/<ID>.json`.
Do not edit the ticket's requirements or inline result placeholders mid-run.

### Deterministic Gate before every review

Run the exact offline commands and pass conditions defined for this scope on the
integrated revision. Include affected tests, applicable lint, format or build
checks from `AGENTS.md` and a whitespace check over the relevant diff. PASS means
every required check ran and met its conditions. Record commands, revision or
diff identity, exit codes, test counts and skips. Missing, failed, stale or skipped
required checks block review. Never start a Reviewer before PASS, even on retries.
Edits invalidate affected results. Report outstanding manual checks separately.
They can remain pending for `verify` and cannot substitute for a gate.

### Reviewer rubric and corrections

- **Test Diff audit.** Check that tests detect the regression or missing behavior.
  Examine removed or weakened assertions, skips, mocks, fixtures and snapshots for
  hidden coverage loss. Flag missing coverage even when the test diff is empty.
  Apply the [test guide](../../../tests/AGENTS.md#test-growth-and-setup-checks).
  Request separate added, removed and net test and product line counts, including
  helpers, and explanations for suspicious repetition. Positive net test growth
  above twice positive net product growth prompts an advisory review question.
  Consider nonpositive product growth, test-only work, tooling and optional parity
  separately. For consolidation, compare mapped node IDs, outcomes, skips,
  assertions and relevant fault-injection results against the baseline.
  Require equivalent defect detection. Shared lines, coverage figures, private
  calls, duration or the ratio alone cannot justify case deletion.
- **Spec and contracts.** Check acceptance criteria, public interfaces, data formats,
  side effects and compatibility against the stated requirements.
- **Verdict.** Return `BLOCKER` for a material defect, unmet requirement, broken
  contract or unreliable verification. Cite the location, evidence, impact and
  required correction. Otherwise return `PASS`. Style-only suggestions are
  non-blocking and never start a correction round.
- **Corrections.** Use the active roster and `dispatch.py next-action` as
  described in [implement](../implement/SKILL.md). Record failures and fixes,
  repeat checks and use a new reviewer session for each attempt. Leave blocked
  tickets in progress. Never substitute another reviewer silently.

### Independent final review

Start a fresh Reviewer session without inherited history or any prior role in
this ticket, including on retries. Supply only the original ticket text, the
cumulative scoped diff for the ticket from the pre-work baseline (include staged
and unstaged changes, new files, deletions and tests), and test results with
Wave and final gate outputs. Exclude Worker summaries, earlier verdicts, guesses
and the Orchestrator's conclusions. Ask neutrally using the same rubric.

> 1. Which earlier Wave changes are reachable in the final result? What, if
>    anything, was overwritten or left orphaned?
> 2. Which high-level acceptance criteria hold end to end, fail or lack evidence?
>    How does the implementation match the spec and contracts? What coverage
>    did the test diff add, remove or weaken?
> 3. What do the recorded results establish for each required Deterministic Gate?
>
> Cite evidence for PASS or BLOCKER. Mark unknowns explicitly. Separate pending
> manual checks and non-blocking style suggestions.

## Moving a ticket while working

Use the README transition table. Move to `in-progress` when implementation starts.
After final review and Orchestrator verification, tick only proven checks. Use the
landing SHA for `verify` (pending manual checks) or `done` (all checks satisfied or
manual waivers recorded). Commit only when asked. Follow the same table for
`wontfix` and release archival. Check `scripts/tickets.py list` after each move and
check the release notes against `done/` before `scripts/tickets.py release vX.Y.Z`.
