"""Exercise check, review, privacy and lifecycle gates without provider calls."""

import json

import pytest
from support.workflow import (
    ID,
    approve,
    checks,
    request,
    response,
    started,
    ticket_cli,
    ticket_text,
    write,
)

from scripts import review
from scripts import ticket_evidence as tickets
from scripts.review_inputs import scope_paths


@pytest.mark.parametrize(
    "change",
    ["edit-test", "delete-file", "add-untracked", "change-ac"],
)
def test_source_and_acceptance_edits_invalidate(tmp_path, change):
    path, test = started(tmp_path)
    checks(tmp_path, "core")
    approve(tmp_path, "core")
    checks(tmp_path)
    final = approve(tmp_path)
    initial = final.change_hash

    if change == "edit-test":
        test.write_text("assert True\n")
    elif change == "delete-file":
        test.unlink()
    elif change == "add-untracked":
        write(tmp_path, "src/not-in-the-index.py", "added = True\n")
    else:
        path.write_text(path.read_text().replace("a required second line", "a new requirement"))
    assert tickets.change_hash(tmp_path, ID) != initial
    with pytest.raises(tickets.WorkflowError, match="Fresh"):
        tickets.move(tmp_path, ID, "done", commit="1234567")
    assert path.is_file()


def test_nonsemantic_notes_and_move_preserve_hash(tmp_path):
    original = ticket_text().replace(
        "## Acceptance Criteria",
        "## Review evidence\n\nPRIOR_CONCLUSION_7B0D\n\n"
        "- [ ] **AC1** Reviewer's checklist copy.\n\n"
        "## Acceptance Criteria",
    )
    path, _ = started(tmp_path, original=original)
    checks(tmp_path, "core")
    approve(tmp_path, "core")
    checks(tmp_path)
    final = request(tmp_path)
    log = (
        "\n## Verification evidence\n\nFIRST_WAVE_LOG_6AD6\n"
        "\n## Workflow evidence\n\nSECOND_WAVE_LOG_C19E\n"
        "\n## Implementation summary\n\nIMPLEMENTER_SUMMARY_B93A\n"
    )
    path.write_text(path.read_text().replace("[ ]", "[x]") + log)
    write(tmp_path, "unrelated/unreviewed.txt", "outside scope")
    assert tickets.change_hash(tmp_path, ID) == final.change_hash
    after_log = request(tmp_path)
    assert after_log.payload == final.payload
    inputs = json.loads(after_log.payload)["inputs"]
    assert all(
        marker not in json.dumps(inputs)
        for marker in (
            "PRIOR_CONCLUSION_7B0D",
            "FIRST_WAVE_LOG_6AD6",
            "SECOND_WAVE_LOG_C19E",
            "IMPLEMENTER_SUMMARY_B93A",
            "Reviewer's checklist copy",
        )
    )
    assert "status: backlog" in inputs["original_ticket"]
    assert "and a required second line." in inputs["original_ticket"]
    assert "### Manual / Windows / GPU / In-game" in inputs["original_ticket"]
    tickets.record_review(tmp_path, ID, review.evaluate(after_log, response(after_log)))
    done = tickets.move(tmp_path, ID, "done", commit="1234567")
    assert done.parent.name == "done"
    assert tickets.change_hash(tmp_path, ID) == final.change_hash
    assert not (tmp_path / ".git").exists()


@pytest.mark.parametrize(
    "location", ["input-path", "diff", "test-output", "source-link", "hardlink"]
)
def test_unsafe_material_is_blocked(tmp_path, location):
    path, test = started(tmp_path)
    text = "fake-" + "secret-" + "DO-NOT-SEND"
    tree_before = test.read_bytes()
    ticket_before = path.read_bytes()
    if location == "input-path":
        write(tmp_path, f"src/{text}.txt", "safe text")
    elif location == "diff":
        test.write_text("test_data = " + repr(text) + "\n")
    elif location == "source-link":
        private = write(tmp_path, "var/hidden.txt", text)
        (test.parent / "shortcut").symlink_to(private)
    elif location == "hardlink":
        private = write(tmp_path, "var/hidden.txt", text)
        (test.parent / "shortcut").hardlink_to(private)
    with pytest.raises(tickets.WorkflowError):
        checks(tmp_path, "core", output=text if location == "test-output" else "2 passed")
    assert path.read_bytes() == ticket_before
    if location != "diff":
        assert test.read_bytes() == tree_before
    assert b"DO-NOT-SEND" not in (tmp_path / tickets.EVIDENCE / f"{ID}.json").read_bytes()


def test_two_waves_freshness_and_independence(tmp_path):
    path, test = started(tmp_path, two=True)
    with pytest.raises(tickets.WorkflowError, match="Fresh"):
        checks(tmp_path, "followup", acs=("AC2",))
    checks(tmp_path, "core", skipped=1)
    with pytest.raises(tickets.WorkflowError, match="did not pass"):
        request(tmp_path, "core")
    checks(tmp_path, "core", failed=1, exit_code=1)
    with pytest.raises(tickets.WorkflowError, match="did not pass"):
        request(tmp_path, "core")
    checks(tmp_path, "core")
    with pytest.raises(tickets.WorkflowError, match="participated"):
        request(tmp_path, "core", session="implementer")
    approve(tmp_path, "core", session="missing", evidence={})
    with pytest.raises(tickets.WorkflowError, match="PASS"):
        checks(tmp_path, "followup", acs=("AC2",))
    approve(
        tmp_path,
        "core",
        session="blocked",
        verdict="BLOCKER",
        blockers=[{"impact": "Incorrect input", "required_fix": "Check upper bound"}],
    )
    with pytest.raises(tickets.WorkflowError, match="PASS"):
        checks(tmp_path, "followup", acs=("AC2",))
    test.write_text("assert 3 == 3\n")
    with pytest.raises(tickets.WorkflowError, match="Fresh"):
        request(tmp_path, "core")
    checks(tmp_path, "core")
    approve(tmp_path, "core")
    write(tmp_path, "cli/entry.py", "value = 3\n")
    checks(tmp_path, "followup", acs=("AC2",))
    approve(tmp_path, "followup")
    checks(tmp_path, acs=("AC1", "AC2"))
    with pytest.raises(tickets.WorkflowError, match="participated"):
        request(tmp_path, session="review-followup")
    with pytest.raises(tickets.WorkflowError, match="PASS"):
        tickets.move(tmp_path, ID, "done", commit="1234567")
    assert path.is_file()

    approve(tmp_path)
    checks(tmp_path, "core")
    approve(tmp_path, "core", session="fresh-core")
    with pytest.raises(tickets.WorkflowError, match="Fresh"):
        tickets.move(tmp_path, ID, "done", commit="1234567")
    checks(tmp_path, "followup", acs=("AC2",))
    approve(tmp_path, "followup", session="fresh-followup")
    checks(tmp_path, acs=("AC1", "AC2"))
    approve(tmp_path, session="review-fresh-final")
    assert tickets.move(tmp_path, ID, "done", commit="1234567").is_file()


@pytest.mark.parametrize("waived_by", [None, "requesting-user"])
def test_verify_requires_live_evidence_or_waiver(tmp_path, waived_by):
    path, _ = started(tmp_path, manual=True)
    checks(tmp_path, "core")
    approve(tmp_path, "core")
    checks(tmp_path)
    approve(tmp_path)
    with pytest.raises(tickets.WorkflowError, match="outstanding"):
        tickets.move(tmp_path, ID, "done", commit="1234567")
    assert path.is_file()
    verify = tickets.move(tmp_path, ID, "verify", commit="1234567")
    assert "[x] **AC1**" in verify.read_text()
    assert "[ ] **AC3**" in verify.read_text()
    with pytest.raises(tickets.WorkflowError, match="outstanding"):
        tickets.move(tmp_path, ID, "done", commit="1234567")
    tickets.record_manual(tmp_path, ID, "AC3", evidence="Live check record", waived_by=waived_by)
    done = tickets.move(tmp_path, ID, "done", commit="1234567")
    assert "[x] **AC3**" in done.read_text()
    assert not verify.exists()


def test_saved_request_binds_exact_check_record(tmp_path):
    started(tmp_path)
    checks(tmp_path, "core")
    earlier = request(tmp_path, "core")
    body = write(tmp_path, "wave.json", earlier.payload.decode())
    result = write(tmp_path, "response.json", json.dumps(response(earlier)))
    checks(tmp_path, "core")
    current = request(tmp_path, "core")
    assert earlier.change_hash == current.change_hash
    assert earlier.payload != current.payload
    result = ticket_cli(tmp_path, "record-review", ID, str(body), str(result), "--wave", "core")
    assert result.returncode == 1 and "stale" in result.stderr
    with pytest.raises(tickets.WorkflowError, match="stale"):
        tickets.record_review(tmp_path, ID, review.evaluate(earlier, response(earlier)))


@pytest.mark.parametrize(
    "path",
    [
        "data/personal/branch",
        "data/snapshots/demo.fm",
        "config/local.toml",
        "models/weights",
        "gallery/demo.png",
        "docs/tickets/evidence",
        "var/worker.log",
    ],
)
def test_private_paths_are_not_review_inputs(path):
    with pytest.raises(tickets.WorkflowError):
        scope_paths([path])
    assert scope_paths(["src/kitshot/data/example.json"]) == ("src/kitshot/data/example.json",)


def test_local_board_legacy_and_dotted_ids(tmp_path):
    raw = ticket_text("BUG-022.3", manual=True).replace("**AC1** ", "").replace("**AC3** ", "")
    path = write(tmp_path, "docs/tickets/backlog/BUG-022.3-sample.md", raw)
    write(tmp_path, "docs/archive/tickets/BUG-111-legacy.md", "old format")
    assert ticket_cli(tmp_path, "next", "bug").stdout.strip() == "BUG-112"
    assert ticket_cli(tmp_path, "show", "bug-022.3").stdout.strip() == raw.strip()
    ticket = tickets._get(tmp_path, "BUG-022.3")
    assert ticket.automated == {"AC1": False} and ticket.manual == {"AC2": False}
    assert path.read_text() == raw
    assert "AC1" not in ticket.transition_text("verify", {"AC1"})
    assert "[x] has a first line" in ticket.transition_text("verify", {"AC1"})


def test_review_input_paths_and_nonsecret_generated_tokens():
    from scripts.review_inputs import ensure_safe

    ensure_safe("token=uuid.uuid4().hex")
    ensure_safe("TOKEN = re.compile(pattern)")
    for value in (
        "token=" + "eightchars",
        "/home/" + "example/source",
        "C:/Users/" + "example/source",
    ):
        with pytest.raises(tickets.WorkflowError, match="Sensitive"):
            ensure_safe(value)


def test_waves_require_disjoint_ownership_and_full_coverage(tmp_path):
    from support.workflow import plan

    from scripts.ticket_schema import waves_for

    base = plan("one", "src", "AC1")
    following = plan("two", "src/kitshot", "AC2")
    with pytest.raises(tickets.WorkflowError, match="preceding"):
        waves_for([base, following], ("src",), {"AC1", "AC2"})
    with pytest.raises(tickets.WorkflowError, match="Every automated"):
        waves_for([base], ("src",), {"AC1", "AC2"})
    base["tasks"].extend(following["tasks"])
    with pytest.raises(tickets.WorkflowError, match="overlap"):
        waves_for([base], ("src",), {"AC1", "AC2"})
