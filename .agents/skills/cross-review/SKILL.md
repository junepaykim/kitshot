---
name: cross-review
description: Conduct a scoped read-only Kitshot design, Wave or fresh final review and validate evidence against the reviewed change.
---

# Independent Kitshot review

Read the [rubric](../ticket/SKILL.md) and [execution guide](../implement/SKILL.md).
Use the configured named reviewer unless the user explicitly chooses another.
Use a unique session label for every attempt, independent of all participants.
The reviewer never edits files or advances tickets.

From the integration checkout, use the primary scripts directory `$TOOLS` and
ignored ticket output directory `$OUT`. Set `REVIEWER` from `reviewer.reviewer_id`
and `SESSION` to an unused label. Set `REQ` and `RES` to distinct files under `$OUT`.

```bash
python3 "$TOOLS/review.py" --reviewer "$REVIEWER" --session "$SESSION" wave "$ID" "$WAVE" > "$REQ"
```

For final, replace `wave "$ID" "$WAVE"` with `final "$ID"`. Supply only the
original requirements, cumulative scoped diff and sanitized combined checks.
Use a fresh reviewer session with no implementation history. For a design request
use `design "$DOC" "$QUESTION"` and return findings without changing ticket state.

Inspect the entire request and confirm authorization for the exact provider and
scope before dispatch. Exclude game data, player records, pictures, local settings,
home paths, credentials, raw logs, worker summaries and prior verdicts. Keep
unapproved requests local. Use `--dry-run` to check command construction offline.

```bash
python3 "$TOOLS/dispatch.py" --roster "$TOOLS/workflow_roster.json" review --request "$REQ" --out "$RES"
python3 "$TOOLS/tickets.py" record-review "$ID" "$REQ" "$RES" --wave "$WAVE"
```

Record both PASS and BLOCKER. Omit `--wave "$WAVE"` for final. A nonzero
recording exit may indicate a recorded BLOCKER. Inspect the JSON verdict.
Require matching identity, session, change hash and evidence for every automated
criterion. Treat failures, stale requests, missing evidence and identity mismatch
as unverified. Retry malformed output once in a fresh session on the same reviewer.
Stop on unavailable CLI or repeated failure. Retain sanitized inputs and never
silently fall back or copy raw responses into tickets.
