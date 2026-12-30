"""Offline tests for the config-driven worker/reviewer dispatcher and roster policy."""

from __future__ import annotations

import copy
import json
import os
import stat
import sys
from pathlib import Path

import pytest
from support.paths import ROOT as CHECKOUT
from support.workflow import ID, checks, request, started, ticket_cli

from scripts import dispatch, review
from scripts import ticket_evidence as tickets
from scripts.review_inputs import WorkflowError, capture


def sample_roster() -> dict:
    return {
        "version": 1,
        "worker": {
            "primary": {
                "provider": "codex",
                "model": "gpt-6.2-sol",
                "reasoning_effort": "medium",
                "reasoning_efforts": ["medium", "high"],
                "sandbox": "workspace-write",
                "ephemeral": True,
            },
            "escalation": {
                "provider": "codex",
                "model": "gpt-6.3-astra",
                "reasoning_effort": "high",
                "reasoning_efforts": ["medium", "high"],
                "sandbox": "workspace-write",
                "ephemeral": True,
            },
            "escalation_policy": {
                "escalate_after_consecutive_review_blockers": 2,
                "max_escalation_failures": 2,
                "stop_and_report_on_exhaustion": True,
            },
        },
        "reviewer": {
            "provider": "claude",
            "model": "claude-opus-5-6",
            "reviewer_id": "claude-opus-5-6",
            "effort": "high",
            "efforts": ["high"],
            "read_only": True,
            "tools": ["Read", "Grep", "Glob"],
            "allow_fallback": False,
        },
    }


def make_executable(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def test_repo_roster_invariants():
    """Validate repo roster structure without locking specific future model IDs."""
    roster = dispatch.load_roster(CHECKOUT)
    assert roster["version"] == 1
    assert roster["worker"]["primary"]["provider"] in dispatch.SUPPORTED_PROVIDERS
    assert roster["worker"]["escalation"]["provider"] in dispatch.SUPPORTED_PROVIDERS
    assert roster["reviewer"]["provider"] in dispatch.SUPPORTED_PROVIDERS
    assert roster["reviewer"]["read_only"] is True
    assert roster["reviewer"]["allow_fallback"] is False
    assert set(roster["reviewer"]["tools"]) <= dispatch.ALLOWED_READ_ONLY_TOOLS
    policy = roster["worker"]["escalation_policy"]
    assert policy["escalate_after_consecutive_review_blockers"] >= 1
    assert policy["max_escalation_failures"] >= 1
    assert policy["stop_and_report_on_exhaustion"] is True
    assert "scripts/workflow_roster.json" in capture(CHECKOUT, ("scripts/workflow_roster.json",))


@pytest.mark.parametrize(
    "mutator,match",
    [
        (lambda r: r["reviewer"].update({"reviewer_id": "claude.opus.5.6"}), "reviewer_id"),
        (lambda r: r["reviewer"].update({"allow_fallback": True}), "allow_fallback"),
        (lambda r: r["reviewer"].update({"read_only": False}), "read_only"),
        (lambda r: r["reviewer"].update({"tools": ["Read", "Bash"]}), "Disallowed tool"),
        (lambda r: r["reviewer"].update({"tools": ["Read", "Edit"]}), "Disallowed tool"),
        (lambda r: r["worker"]["primary"].update({"reasoning_effort": "low"}), "included"),
        (
            lambda r: r["worker"]["escalation_policy"].update(
                {"escalate_after_consecutive_review_blockers": 0}
            ),
            "positive integer",
        ),
        (
            lambda r: r["worker"]["escalation_policy"].update({"max_escalation_failures": 0}),
            "positive integer",
        ),
        (lambda r: r["worker"]["primary"].update({"provider": "unknown"}), "Unsupported provider"),
    ],
)
def test_roster_validation_rejects_unsafe_or_invalid_configs(mutator, match):
    raw = sample_roster()
    mutator(raw)
    with pytest.raises(WorkflowError, match=match):
        dispatch.validate_roster(raw)


def test_escalation_policy_transitions():
    roster = dispatch.validate_roster(sample_roster())

    assert (
        dispatch.decide_escalation(
            roster, tier="primary", consecutive_review_blockers=0, escalation_failures=0
        )["action"]
        == "retry_primary"
    )
    assert (
        dispatch.decide_escalation(
            roster, tier="primary", consecutive_review_blockers=1, escalation_failures=0
        )["action"]
        == "retry_primary"
    )
    escalate = dispatch.decide_escalation(
        roster, tier="primary", consecutive_review_blockers=2, escalation_failures=0
    )
    assert escalate["action"] == "escalate"
    assert escalate["next_tier"] == "escalation"
    assert escalate["model"] == "gpt-6.3-astra"

    assert (
        dispatch.decide_escalation(
            roster, tier="escalation", consecutive_review_blockers=2, escalation_failures=1
        )["action"]
        == "retry_escalation"
    )
    stopped = dispatch.decide_escalation(
        roster, tier="escalation", consecutive_review_blockers=2, escalation_failures=2
    )
    assert stopped["action"] == "stop_and_report"
    assert stopped["next_tier"] is None


def test_command_builders_workdir_and_provider_switching(tmp_path):
    root = tmp_path
    wt = root / "var" / "worktrees" / "wt-demo"
    wt.mkdir(parents=True)
    roster = dispatch.validate_roster(sample_roster())
    out = root / "var" / "out.md"

    cmd, model, effort = dispatch.build_worker_command(
        roster["worker"]["primary"], workdir=wt, executable="/bin/codex", out_file=out
    )
    assert model == "gpt-6.2-sol"
    assert effort == "medium"
    assert cmd == [
        "/bin/codex",
        "exec",
        "-C",
        str(wt),
        "-s",
        "workspace-write",
        "-m",
        "gpt-6.2-sol",
        "-c",
        'model_reasoning_effort="medium"',
        "--ephemeral",
        "-o",
        str(out),
        "-",
    ]

    cmd_hi, _, effort_hi = dispatch.build_worker_command(
        roster["worker"]["primary"],
        workdir=wt,
        executable="/bin/codex",
        out_file=out,
        effort="high",
    )
    assert effort_hi == "high"
    assert 'model_reasoning_effort="high"' in cmd_hi

    with pytest.raises(WorkflowError, match="configured list"):
        dispatch.build_worker_command(
            roster["worker"]["primary"],
            workdir=wt,
            executable="/bin/codex",
            out_file=out,
            effort="low",
        )

    rev_cmd, rev_model, rev_effort = dispatch.build_reviewer_command(
        roster["reviewer"], root=root, executable="/bin/claude", out_file=out
    )
    assert rev_model == "claude-opus-5-6"
    assert rev_effort == "high"
    assert rev_cmd[:11] == [
        "/bin/claude",
        "-p",
        "--permission-mode",
        "plan",
        "--tools",
        "Read,Grep,Glob",
        "--model",
        "claude-opus-5-6",
        "--effort",
        "high",
        "--no-session-persistence",
    ]
    assert rev_cmd[11] == "--"

    # Cross-provider swap: Claude as worker, Codex as read-only reviewer.
    swapped = copy.deepcopy(sample_roster())
    swapped["worker"]["primary"].update(
        {
            "provider": "claude",
            "model": "claude-sonnet-5-6",
            "reasoning_effort": "high",
            "reasoning_efforts": ["medium", "high"],
        }
    )
    swapped["reviewer"].update(
        {
            "provider": "codex",
            "model": "gpt-6.3-astra",
            "reviewer_id": "gpt-6-3-astra",
            "effort": "high",
            "efforts": ["high"],
            "tools": [],
        }
    )
    validated = dispatch.validate_roster(swapped)
    w_cmd, _, _ = dispatch.build_worker_command(
        validated["worker"]["primary"], workdir=wt, executable="/bin/claude", out_file=out
    )
    assert "--permission-mode" in w_cmd and "acceptEdits" in w_cmd
    r_cmd, _, _ = dispatch.build_reviewer_command(
        validated["reviewer"], root=root, executable="/bin/codex", out_file=out
    )
    assert "-s" in r_cmd and "read-only" in r_cmd


def test_resolve_binary_finds_local_and_nvm_fallbacks(tmp_path):
    fake_home = tmp_path
    claude_bin = make_executable(fake_home / ".local/bin/claude", "pass\n")
    make_executable(fake_home / ".nvm/versions/node/v20.10.0/bin/codex", "pass\n")
    newer_codex = make_executable(fake_home / ".nvm/versions/node/v22.22.0/bin/codex", "pass\n")

    assert dispatch.resolve_binary("claude", env={"PATH": ""}, home=fake_home) == str(claude_bin)
    assert dispatch.resolve_binary("codex", env={"PATH": ""}, home=fake_home) == str(newer_codex)


def test_worker_dispatch_with_isolated_workdir_double(tmp_path):
    root = tmp_path
    wt = root / "var/worktrees/feat-099-w1"
    wt.mkdir(parents=True)
    roster = dispatch.validate_roster(sample_roster())
    fake_codex = make_executable(
        root / "bin/codex",
        """
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
prompt = sys.stdin.read()
out_path = Path(args[args.index("-o") + 1])
out_path.write_text(
    json.dumps({"cwd": os.getcwd(), "args": args, "prompt": prompt}),
    encoding="utf-8",
)
""",
    )
    prompt_file = root / "var/prompt.md"
    prompt_file.write_text("Implement AC1 within src/kitshot/.", encoding="utf-8")
    out_file = root / "var/worker-out.md"

    result = dispatch.run_worker(
        root,
        roster,
        tier="escalation",
        prompt_file=prompt_file,
        out_file=out_file,
        workdir=wt,
        effort="medium",
        binary_resolver=lambda provider: str(fake_codex) if provider == "codex" else None,
    )
    assert result["exit_code"] == 0
    assert result["tier"] == "escalation"
    assert result["model"] == "gpt-6.3-astra"
    assert result["effort"] == "medium"
    assert result["workdir"] == str(wt.resolve())
    recorded = json.loads(out_file.read_text(encoding="utf-8"))
    assert recorded["cwd"] == str(wt.resolve())
    assert recorded["prompt"] == "Implement AC1 within src/kitshot/."
    assert str(wt.resolve()) in recorded["args"]
    assert "gpt-6.3-astra" in recorded["args"]
    assert 'model_reasoning_effort="medium"' in recorded["args"]


@pytest.mark.parametrize("wrap_fenced", [False, True])
def test_review_dispatch_integrates_with_tickets_record_review(tmp_path, wrap_fenced):
    root = tmp_path
    started(root)
    checks(root, "core")
    roster = dispatch.validate_roster(sample_roster())
    req = request(root, "core", reviewer="claude-opus-5-6", session="kitshot-wave-r1")
    req_file = root / "var/wave-req.json"
    req_file.parent.mkdir(parents=True, exist_ok=True)
    req_file.write_bytes(req.payload)
    res_file = root / "var/wave-res.json"
    raw_file = root / "var/wave-raw.txt"

    fake_claude = make_executable(
        root / "bin/claude",
        f"""
import json, sys
text = sys.stdin.read()
assert "config/local.toml" in text
payload = json.loads(text.split("Scoped review request JSON:\\n", 1)[1])
assert payload["reviewer"] == "claude-opus-5-6"
assert payload["session"] == "kitshot-wave-r1"
body = {{
    "reviewer": payload["reviewer"],
    "session": payload["session"],
    "change_hash": payload["change_hash"],
    "verdict": "PASS",
    "evidence": {{"AC1": "src/test_model.py:1"}},
    "gaps": [],
    "regressions": [],
    "weakened_tests": [],
    "unknowns": ["Confirm default UI setting"],
}}
encoded = json.dumps(body)
if {wrap_fenced!r}:
    print("```json\\n" + encoded + "\\n```")
else:
    print(encoded)
""",
    )

    result = dispatch.run_review(
        root,
        roster,
        request_file=req_file,
        out_file=res_file,
        raw_out_file=raw_file,
        binary_resolver=lambda provider: str(fake_claude) if provider == "claude" else None,
    )
    assert result["status"] == "PASS"
    assert result["verdict"] == "PASS"
    assert result["exit_code"] == 0
    assert raw_file.is_file()
    result = ticket_cli(root, "record-review", ID, str(req_file), str(res_file), "--wave", "core")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["status"] == "PASS"


def test_review_dispatch_blocker_and_no_fallback(tmp_path):
    root = tmp_path
    started(root)
    checks(root, "core")
    roster = dispatch.validate_roster(sample_roster())
    req = request(root, "core", reviewer="claude-opus-5-6", session="kitshot-wave-b1")
    req_file = root / "var/b1-req.json"
    req_file.parent.mkdir(parents=True, exist_ok=True)
    req_file.write_bytes(req.payload)
    res_file = root / "var/b1-res.json"

    unavailable = dispatch.run_review(
        root,
        roster,
        request_file=req_file,
        out_file=res_file,
        binary_resolver=lambda _provider: None,
    )
    assert unavailable["status"] == "UNVERIFIED"
    assert unavailable["exit_code"] == 1
    assert not res_file.exists()

    res_file.write_text('{"stale": true}', encoding="utf-8")
    failing_claude = make_executable(root / "bin/claude-fail", "raise SystemExit(2)\n")
    failed = dispatch.run_review(
        root,
        roster,
        request_file=req_file,
        out_file=res_file,
        binary_resolver=lambda _provider: str(failing_claude),
    )
    assert failed["status"] == "UNVERIFIED"
    assert failed["exit_code"] == 2
    assert not res_file.exists()

    blocker_claude = make_executable(
        root / "bin/claude-blocker",
        """
import json, sys
payload = json.loads(sys.stdin.read().split("Scoped review request JSON:\\n", 1)[1])
print(json.dumps({
    "reviewer": payload["reviewer"],
    "session": payload["session"],
    "change_hash": payload["change_hash"],
    "verdict": "BLOCKER",
    "evidence": {"AC1": "src/test_model.py:1"},
    "gaps": ["Missing boundary case"],
    "regressions": [],
    "weakened_tests": [],
    "unknowns": [],
    "blockers": [{"impact": "Boundary case fails", "required_fix": "Handle empty input"}],
}))
""",
    )
    blocked = dispatch.run_review(
        root,
        roster,
        request_file=req_file,
        out_file=res_file,
        binary_resolver=lambda _provider: str(blocker_claude),
    )
    assert blocked["status"] == "BLOCKER"
    assert blocked["verdict"] == "BLOCKER"
    assert blocked["exit_code"] == 0

    other_req = request(root, "core", reviewer="codex", session="kitshot-wave-other")
    other_file = root / "var/other-req.json"
    other_file.write_bytes(other_req.payload)
    with pytest.raises(WorkflowError, match="does not match configured reviewer_id"):
        dispatch.run_review(
            root,
            roster,
            request_file=other_file,
            out_file=res_file,
            binary_resolver=lambda _provider: str(blocker_claude),
        )


def test_review_dispatch_validates_final_request_acs(tmp_path):
    root = tmp_path
    started(root)
    checks(root, "core")
    roster = dispatch.validate_roster(sample_roster())
    wave_req = request(root, "core", reviewer="claude-opus-5-6", session="kitshot-w1")
    wave_record = review.evaluate(
        wave_req,
        {
            "reviewer": wave_req.reviewer,
            "session": wave_req.session,
            "change_hash": wave_req.change_hash,
            "verdict": "PASS",
            "evidence": {"AC1": "src/test_model.py:1"},
            "gaps": [],
            "regressions": [],
            "weakened_tests": [],
            "unknowns": [],
        },
    )
    tickets.record_review(root, ID, wave_record)
    checks(root)

    final_req = request(root, reviewer="claude-opus-5-6", session="kitshot-final-1")
    final_file = root / "var/final-req.json"
    final_file.parent.mkdir(parents=True, exist_ok=True)
    final_file.write_bytes(final_req.payload)
    res_file = root / "var/final-res.json"

    bad_final = make_executable(
        root / "bin/claude-bad-final",
        """
import json, sys
payload = json.loads(sys.stdin.read().split("Scoped review request JSON:\\n", 1)[1])
print(json.dumps({
    "reviewer": payload["reviewer"],
    "session": payload["session"],
    "change_hash": payload["change_hash"],
    "verdict": "PASS",
    "evidence": {},
    "gaps": [],
    "regressions": [],
    "weakened_tests": [],
    "unknowns": [],
}))
""",
    )
    result = dispatch.run_review(
        root,
        roster,
        request_file=final_file,
        out_file=res_file,
        binary_resolver=lambda _provider: str(bad_final),
    )
    assert result["status"] == "UNVERIFIED"
    assert result["exit_code"] == 1


def test_cli_roster_next_action_and_doctor(tmp_path, capsys):
    root = tmp_path
    roster_file = root / "scripts/workflow_roster.json"
    roster_file.parent.mkdir(parents=True)
    roster_file.write_text(json.dumps(sample_roster()), encoding="utf-8")

    assert dispatch.main(["--root", str(root), "roster"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["reviewer"]["reviewer_id"] == "claude-opus-5-6"

    assert (
        dispatch.main(
            [
                "--root",
                str(root),
                "next-action",
                "--tier",
                "primary",
                "--review-blockers",
                "2",
                "--escalation-failures",
                "0",
            ]
        )
        == 0
    )
    decision = json.loads(capsys.readouterr().out)
    assert decision["action"] == "escalate"
    assert decision["model"] == "gpt-6.3-astra"

    fake_bin = root / "bin"
    make_executable(fake_bin / "codex", "pass\n")
    make_executable(fake_bin / "claude", "pass\n")
    report = dispatch.doctor(
        root,
        binary_resolver=lambda p: str(fake_bin / p) if (fake_bin / p).is_file() else None,
    )
    assert report["ok"] is True
    assert report["missing"] == []
    assert os.path.basename(report["providers"]["codex"]) == "codex"
    assert os.path.basename(report["providers"]["claude"]) == "claude"
