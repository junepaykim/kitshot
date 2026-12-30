"""Offline acceptance for the ticket and named cross-review workflow."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from scripts import review
from scripts import ticket_evidence as tickets
from support.paths import ROOT

ID = "FEAT-001"
FILENAME = f"{ID}-example.md"
GOOD_CHECK = {
    "name": "offline",
    "command": "pytest -q",
    "exit_code": 0,
    "passed": 2,
    "failed": 0,
    "skipped": 0,
    "output": "2 passed",
    "acs": ["AC1"],
}


def ticket_text(ticket_id=ID, *, manual=False, two=False, status="backlog"):
    second = "- [ ] **AC2** produces the combined output.\n" if two else ""
    manual_ac = "- [ ] **AC3** runs with a live agent.\n" if manual else "None required.\n"
    return f"""---
id: {ticket_id}
type: {ticket_id.split("-")[0].lower()}
status: {status}
priority: P0
parent: none
commit: none
release: none
area: workflow
source: "docs/spec/workflow.md"
created: 2026-12-12
---

# Validate the workflow

## Acceptance Criteria

### Automated (Offline)

- [ ] **AC1** has a first line
  and a required second line.
{second}
### Manual / Windows / GPU / In-game

{manual_ac}"""


def write(root: Path, relative: str, content: str) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


def plan(wave_id, scope, ac, *, deps=()):
    return {
        "id": wave_id,
        "depends_on": list(deps),
        "tasks": [
            {
                "owner": "implementer",
                "scope": [scope],
                "inputs": ["Frozen specification"],
                "outputs": [scope],
                "acs": [ac],
            }
        ],
        "required_checks": ["offline"],
    }


def started(root, *, two=False, manual=False, original=None, reviewed=()):
    tickets.register(root, FILENAME, original or ticket_text(two=two, manual=manual))
    path = tickets.move(root, ID, "in-progress")
    test = write(root, "src/test_model.py", "assert 2 + 2 == 4\n")
    waves = [plan("core", "src", "AC1")]
    waves[0]["tasks"][0]["scope"].extend(reviewed)
    if two:
        waves.append(plan("followup", "cli", "AC2", deps=("core",)))
    tickets.start(root, ID, scope=["src", "cli", *reviewed], waves=waves)
    return path, test


def checks(root, wave=None, *, acs=("AC1",), **overrides):
    item = {**GOOD_CHECK, "acs": list(acs), **overrides}
    tickets.record_checks(root, ID, wave=wave, checks=[item])


def request(root, wave=None, *, session=None, reviewer="codex"):
    return review.ticket_request(
        root,
        ID,
        kind="wave" if wave else "final",
        reviewer=reviewer,
        session=session or f"review-{wave or 'final'}",
        wave=wave,
    )


def response(req, **overrides):
    return {
        "reviewer": req.reviewer,
        "session": req.session,
        "change_hash": req.change_hash,
        "verdict": "PASS",
        "evidence": {ac: "src/test_model.py:1" for ac in req.required_acs or ("design",)},
        "gaps": [],
        "regressions": [],
        "weakened_tests": [],
        "unknowns": [],
        **overrides,
    }


def approve(root, wave=None, *, session=None, reviewer="codex", **overrides):
    req = request(root, wave, session=session, reviewer=reviewer)
    record = review.evaluate(req, response(req, **overrides))
    tickets.record_review(root, ID, record)
    return req


def ticket_cli(root, *args):
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts/tickets.py"), "--root", str(root), *args],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
