---
name: ticket
description: Write a Kitshot ticket (FEAT/BUG/DEBT) in docs/tickets/backlog/ from a request in any language, asking only the few questions that change the outcome. Also covers moving tickets through backlog → in-progress → verify → done → archive while implementing. Use when the user asks to make, file or update a ticket ("티켓 만들어줘"), or when work on a ticket starts, lands or is verified.
---

# Kitshot tickets

Rules, folders and the template live in `docs/tickets/README.md`; read it first. This skill
is the procedure. Run the helper as `uv run --no-sync python scripts/tickets.py ...`.

## Writing a ticket

1. **Look before asking.** Route through `docs/README.md` to the relevant spec, decision and
   code; read only that slice. Check `scripts/tickets.py list --all` for a ticket that
   already covers the request (update it instead of filing a duplicate). Never ask
   something the code, spec or an earlier decision answers.
2. **Decide whether to ask.** Ask only about high-leverage points:
   - behavior or UX that could reasonably go two ways (migrate existing data or leave it;
     re-queue on a setting change or not);
   - an In Scope / Out of Scope boundary that an edge case makes unclear;
   - a costly or hard-to-reverse trade-off (schema change, compatibility, speed vs quality).

   When the request is clear, write the ticket without asking.
3. **Ask cheaply** (only if step 2 found something): at most 2–4 questions in one turn, each
   with 2–3 lettered options, one marked `(Recommended)`, and a one-line trade-off per option,
   so the user can answer `1A, 2B` or `추천대로`. Use the client's question tool when it has
   one. Do not ask about minor details: pick a sensible default and record it under
   Decisions & Trade-offs as an assumption.
4. **Get the ID:** `scripts/tickets.py next feat|bug|debt`.
5. **Write** `docs/tickets/backlog/<ID>-<short-kebab-title>.md` from the README template:
   - English only, whatever language the conversation used; quote fixed Korean UI strings
     inline (`스타일 보정`).
   - Problem / Goal in 1–3 sentences; Scope and Out of Scope as short bullets.
   - Every answer the user gave goes into Decisions & Trade-offs (marked `user, YYYY-MM-DD`)
     and, where it excludes something, into Out of Scope, so the implementer never asks again.
   - Split Acceptance Criteria into Automated (Offline) and Manual / Windows / GPU / In-game;
     omit Manual when nothing needs a person or real hardware.
   - Link code paths and specs relatively (`../../../src/...`, `../../spec/...`).
   - A step-by-step implementation plan does not belong in the ticket; if one is needed,
     put it in `docs/plans/` and link it.
6. **Report** in the user's language: the path, a one-line summary, and the assumptions
   they may want to change. Do not commit (`docs/` is not in git).

## Moving a ticket while working

Do these as part of the work, without being asked (details in the README's transition table):

- Starting implementation: `scripts/tickets.py move <ID> in-progress`.
- Code and Automated checks pass: tick those boxes, then `move <ID> verify --commit <sha>`
  if Manual boxes remain, or `move <ID> done --commit <sha>` if none do.
- All Manual boxes ticked, or the user waives the rest (record the waiver):
  `move <ID> done`. Before or with that move, fold durable outcomes into `docs/spec/`,
  `docs/architecture/`, `docs/decisions/` or `docs/research/`, and add the user-facing line
  to `docs/status/release-notes-next.md`.
- User drops it: record why, `move <ID> wontfix`.
- Release tagged: `scripts/tickets.py release vX.Y.Z` archives everything in `done/`; run
  `list` first to check the release notes cover each `done/` ticket.

After any move, `scripts/tickets.py list` should show no warnings for that ticket.
