"""Offline integration tests for parallel Git worktree and merge helpers."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from support.workflow import FILENAME, ID, approve, checks, plan, ticket_cli, ticket_text, write

from scripts import ticket_evidence as tickets
from scripts import worktree
from scripts.review_inputs import WorkflowError


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _commit(root: Path, message: str) -> str:
    _git(root, "add", "-A")
    _git(root, "commit", "--quiet", "-m", message)
    return _git(root, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path):
    root = tmp_path
    (root / ".gitignore").write_text("/var/\n/.venv/\n", encoding="utf-8")
    (root / "src").mkdir()
    (root / "src/alpha.py").write_text("ALPHA = 1\n", encoding="utf-8")
    (root / "src/beta.py").write_text("BETA = 1\n", encoding="utf-8")
    _git(root, "init", "--quiet", "--initial-branch=main")
    _git(root, "config", "commit.gpgsign", "false")
    _git(root, "config", "user.name", "Test Agent")
    _git(root, "config", "user.email", "test" + "@example.invalid")
    _commit(root, "Initial commit")
    return root


def test_create_list_status_merge_and_remove_parallel_worktrees(repo, capsys):
    _git(repo, "checkout", "--quiet", "-b", "ticket/feat-100")

    assert worktree.main(["--root", str(repo), "create", "feat-100-a", "--no-sync"]) == 0
    created_a = json.loads(capsys.readouterr().out)
    assert created_a["name"] == "feat-100-a"
    assert created_a["branch"] == "wt/feat-100-a"
    assert Path(created_a["path"]) == (repo / "var/worktrees/feat-100-a").resolve()
    assert created_a["synced"] is False

    assert worktree.main(["--root", str(repo), "create", "feat-100-b", "--no-sync"]) == 0
    created_b = json.loads(capsys.readouterr().out)
    assert created_b["branch"] == "wt/feat-100-b"

    assert worktree.main(["--root", str(repo), "list", "--managed"]) == 0
    managed = json.loads(capsys.readouterr().out)
    assert {entry["name"] for entry in managed} == {"feat-100-a", "feat-100-b"}
    assert all(entry["managed"] and not entry["dirty"] for entry in managed)

    wt_a = Path(created_a["path"])
    wt_b = Path(created_b["path"])
    (wt_a / "src/alpha.py").write_text("ALPHA = 10\n", encoding="utf-8")
    (wt_b / "src/beta.py").write_text("BETA = 20\n", encoding="utf-8")

    # Uncommitted worktree edits are reported as not ready and block merge.
    assert worktree.main(["--root", str(repo), "status", "feat-100-a"]) == 0
    dirty_status = json.loads(capsys.readouterr().out)
    assert dirty_status["dirty"] is True
    assert dirty_status["dirty_files"] == ["src/alpha.py"]
    assert dirty_status["ready_to_merge"] is False
    with pytest.raises(WorkflowError, match="uncommitted changes"):
        worktree.merge_worktree(repo, "feat-100-a")

    _commit(wt_a, "Update alpha in worker A")
    _commit(wt_b, "Update beta in worker B")

    status_a = worktree.worktree_status(repo, "feat-100-a")
    assert status_a["ready_to_merge"] is True
    assert status_a["commits_ahead"] == 1
    assert status_a["changed_files"] == ["src/alpha.py"]
    assert status_a["touches_ticket_state"] is False

    assert worktree.main(["--root", str(repo), "merge", "feat-100-a"]) == 0
    merged_a = json.loads(capsys.readouterr().out)
    assert merged_a["status"] == "merged"
    assert merged_a["into"] == "ticket/feat-100"
    assert merged_a["changed_files"] == ["src/alpha.py"]

    assert worktree.main(["--root", str(repo), "merge", "feat-100-b"]) == 0
    merged_b = json.loads(capsys.readouterr().out)
    assert merged_b["status"] == "merged"
    assert (repo / "src/alpha.py").read_text(encoding="utf-8") == "ALPHA = 10\n"
    assert (repo / "src/beta.py").read_text(encoding="utf-8") == "BETA = 20\n"

    for name in ("feat-100-a", "feat-100-b"):
        assert worktree.main(["--root", str(repo), "remove", name, "--delete-branch"]) == 0
        removed = json.loads(capsys.readouterr().out)
        assert removed["branch_deleted"] is True

    assert worktree.list_worktrees(repo, managed_only=True) == []
    assert not (repo / "var/worktrees").exists()


def test_protected_main_and_ticket_state_guards(repo):
    created = worktree.create_worktree(repo, "worker-guard", sync=False)
    wt = Path(created["path"])
    (wt / "src/alpha.py").write_text("ALPHA = 2\n", encoding="utf-8")
    (wt / "docs/tickets/in-progress").mkdir(parents=True)
    (wt / "docs/tickets/in-progress/FEAT-099-bad.md").write_text("# rogue\n", encoding="utf-8")
    _commit(wt, "Worker accidentally edited ticket state")

    status = worktree.worktree_status(repo, "worker-guard")
    assert status["touches_ticket_state"] is True
    assert status["ticket_state_files"] == ["docs/tickets/in-progress/FEAT-099-bad.md"]
    assert status["ready_to_merge"] is False

    # Protected branch guard blocks direct merges into main by default.
    with pytest.raises(WorkflowError, match="protected branch 'main'"):
        worktree.merge_worktree(repo, "worker-guard")

    # Even on an integration branch, ticket-state edits in worker branches are blocked.
    _git(repo, "checkout", "--quiet", "-b", "ticket/feat-099")
    with pytest.raises(WorkflowError, match="ticket workflow files"):
        worktree.merge_worktree(repo, "worker-guard")

    # Explicit overrides permit integrating when authorized.
    result = worktree.merge_worktree(repo, "worker-guard", allow_ticket_state=True)
    assert result["status"] == "merged"

    # Creating a worktree on a protected branch name is rejected.
    with pytest.raises(WorkflowError, match="protected branch 'main'"):
        worktree.create_worktree(repo, "bad-branch", branch="main", sync=False)


def test_merge_conflict_returns_conflict_exit_code_and_supports_abort(repo, capsys):
    _git(repo, "checkout", "--quiet", "-b", "ticket/conflict")
    first = worktree.create_worktree(repo, "worker-one", sync=False)
    second = worktree.create_worktree(repo, "worker-two", sync=False)

    (Path(first["path"]) / "src/alpha.py").write_text("ALPHA = 100\n", encoding="utf-8")
    _commit(Path(first["path"]), "Set ALPHA to 100")
    (Path(second["path"]) / "src/alpha.py").write_text("ALPHA = 200\n", encoding="utf-8")
    _commit(Path(second["path"]), "Set ALPHA to 200")

    assert worktree.merge_worktree(repo, "worker-one")["status"] == "merged"

    # With --abort-on-conflict, conflict is reported cleanly and checkout stays clean.
    exit_code = worktree.main(["--root", str(repo), "merge", "worker-two", "--abort-on-conflict"])
    assert exit_code == worktree.CONFLICT_EXIT_CODE
    aborted = json.loads(capsys.readouterr().out)
    assert aborted["status"] == "conflict"
    assert aborted["aborted"] is True
    assert aborted["conflicts"] == ["src/alpha.py"]
    assert _git(repo, "status", "--porcelain") == ""

    # Without --abort-on-conflict, conflict markers remain for an integrator to resolve.
    exit_code = worktree.main(["--root", str(repo), "merge", "worker-two"])
    assert exit_code == worktree.CONFLICT_EXIT_CODE
    live = json.loads(capsys.readouterr().out)
    assert live["status"] == "conflict"
    assert live["aborted"] is False
    assert live["conflicts"] == ["src/alpha.py"]
    assert "<<<<<<<" in (repo / "src/alpha.py").read_text(encoding="utf-8")

    (repo / "src/alpha.py").write_text("ALPHA = 150\n", encoding="utf-8")
    _git(repo, "add", "src/alpha.py")
    _git(repo, "commit", "--quiet", "--no-edit")
    assert _git(repo, "status", "--porcelain") == ""


def test_sync_environment_sanitization_and_rollback(repo, monkeypatch):
    monkeypatch.setenv("VIRTUAL_ENV", "/fake/main/.venv")
    monkeypatch.setenv("UV_RUN_RECURSION_DEPTH", "2")
    monkeypatch.setenv("GIT_DIR", "/fake/main/.git")

    probe = (
        "import json, os, pathlib; "
        "pathlib.Path('sync-env.json').write_text("
        "json.dumps({k: os.environ.get(k) for k in "
        "('VIRTUAL_ENV', 'UV_RUN_RECURSION_DEPTH', 'GIT_DIR')}))"
    )
    created = worktree.create_worktree(
        repo,
        "synced-worker",
        sync=True,
        sync_command=(sys.executable, "-B", "-c", probe),
    )
    wt = Path(created["path"])
    assert created["synced"] is True
    recorded_env = json.loads((wt / "sync-env.json").read_text(encoding="utf-8"))
    assert recorded_env == {"VIRTUAL_ENV": None, "UV_RUN_RECURSION_DEPTH": None, "GIT_DIR": None}
    # A failing sync rolls back both the worktree directory and the newly created branch.
    with pytest.raises(WorkflowError, match="Worktree environment sync failed"):
        worktree.create_worktree(
            repo,
            "broken-sync",
            sync=True,
            sync_command=(sys.executable, "-B", "-c", "import sys; sys.exit(3)"),
        )
    assert not (repo / "var/worktrees/broken-sync").exists()
    assert not worktree._branch_exists(repo, "wt/broken-sync")


def test_worktree_integration_preserves_orchestrator_ticket_state(repo):
    """Orchestrator captures ticket state on the integration branch while workers edit code."""
    _git(repo, "checkout", "--quiet", "-b", "ticket/feat-200")
    (repo / ".git/info/exclude").write_text("/docs/tickets/\n")
    ticket_md = (
        "---\n"
        "id: FEAT-200\n"
        "type: feat\n"
        "status: backlog\n"
        "priority: P2\nparent: none\ncommit: none\nrelease: none\n"
        "area: engine\n"
        "source: docs/spec/example.md\n"
        "created: 2026-12-21\n"
        "---\n\n"
        "# Parallel worktree integration\n\n"
        "## Acceptance Criteria\n\n"
        "- [ ] AC1 Alpha and beta update cleanly.\n"
    )
    tickets.register(repo, "FEAT-200-parallel.md", ticket_md)
    tickets.move(repo, "FEAT-200", "in-progress")
    tickets.start(
        repo,
        "FEAT-200",
        scope=["src"],
        waves=[
            {
                "id": "w1",
                "depends_on": [],
                "tasks": [
                    {
                        "owner": "worker-a",
                        "scope": ["src/alpha.py"],
                        "inputs": ["spec"],
                        "outputs": ["src/alpha.py"],
                        "acs": ["AC1"],
                    },
                    {
                        "owner": "worker-b",
                        "scope": ["src/beta.py"],
                        "inputs": ["spec"],
                        "outputs": ["src/beta.py"],
                        "acs": ["AC1"],
                    },
                ],
                "required_checks": ["offline"],
            }
        ],
    )
    before_hash = tickets.change_hash(repo, "FEAT-200", wave="w1")

    wt_a = Path(worktree.create_worktree(repo, "feat-200-a", sync=False)["path"])
    wt_b = Path(worktree.create_worktree(repo, "feat-200-b", sync=False)["path"])
    (wt_a / "src/alpha.py").write_text("ALPHA = 42\n", encoding="utf-8")
    _commit(wt_a, "feat: update alpha")
    (wt_b / "src/beta.py").write_text("BETA = 84\n", encoding="utf-8")
    _commit(wt_b, "feat: update beta")

    # Integration succeeds while docs/tickets/in-progress and evidence remain uncommitted locally.
    assert worktree.merge_worktree(repo, "feat-200-a")["status"] == "merged"
    assert worktree.merge_worktree(repo, "feat-200-b")["status"] == "merged"
    assert (repo / "docs/tickets/in-progress/FEAT-200-parallel.md").is_file()
    assert (repo / "docs/tickets/evidence/FEAT-200.json").is_file()
    assert tickets.change_hash(repo, "FEAT-200", wave="w1") != before_hash


def test_remove_guards_and_prune_missing_worktree(repo):
    created = worktree.create_worktree(repo, "temp-worker", sync=False)
    wt = Path(created["path"])
    (wt / "src/alpha.py").write_text("ALPHA = 999\n", encoding="utf-8")

    with pytest.raises(WorkflowError, match="uncommitted changes"):
        worktree.remove_worktree(repo, "temp-worker")

    # Deleting from inside the active worktree is refused.
    with pytest.raises(WorkflowError, match="inside itself"):
        worktree.remove_worktree(wt, "temp-worker", force=True)

    # Removing the directory externally leaves prunable metadata that prune cleans up.
    shutil.rmtree(wt)
    with pytest.raises(WorkflowError, match="missing on disk"):
        worktree.remove_worktree(repo, "temp-worker")
    pruned = worktree.prune_worktrees(repo)
    assert pruned["managed"] == []
    assert not (repo / "var/worktrees").exists()


def test_name_validation_rejects_unsafe_paths(repo):
    for bad_name in ("../escape", "nested/name", "UpperCase", ".hidden", "foo..bar", "x.lock"):
        with pytest.raises(WorkflowError, match="Worktree name"):
            worktree.create_worktree(repo, bad_name, sync=False)


def test_squash_ff_existing_branch_and_nested_invocation(repo):
    _git(repo, "checkout", "--quiet", "-b", "ticket/modes")
    first = worktree.create_worktree(repo, "first-wt", sync=False)
    wt1 = Path(first["path"])

    # Invoking create from inside an existing worktree still places new worktrees under main's var/.
    second = worktree.create_worktree(wt1, "second-wt", sync=False)
    wt2 = Path(second["path"])
    assert wt2 == (repo / "var/worktrees/second-wt").resolve()

    (wt1 / "src/alpha.py").write_text("ALPHA = 11\n", encoding="utf-8")
    _commit(wt1, "Fast-forward alpha")
    ff_res = worktree.merge_worktree(repo, "first-wt", mode="ff-only")
    assert ff_res["status"] == "merged"
    assert (repo / "src/alpha.py").read_text(encoding="utf-8") == "ALPHA = 11\n"

    (wt2 / "src/beta.py").write_text("BETA = 22\n", encoding="utf-8")
    _commit(wt2, "Squash beta")
    sq_res = worktree.merge_worktree(repo, "second-wt", mode="squash")
    assert sq_res["status"] == "squashed"
    assert (repo / "src/beta.py").read_text(encoding="utf-8") == "BETA = 22\n"
    _commit(repo, "Commit squashed beta")

    # Remove worktree while keeping its branch, then re-attach with existing_branch=True.
    worktree.remove_worktree(repo, "second-wt", delete_branch=False)
    reattached = worktree.create_worktree(
        repo, "second-reattached", branch="wt/second-wt", existing_branch=True, sync=False
    )
    assert reattached["branch"] == "wt/second-wt"
    worktree.remove_worktree(repo, "second-reattached", delete_branch=True, force=True)
    worktree.remove_worktree(repo, "first-wt", delete_branch=True)


def test_linked_integration_uses_primary_board_and_local_source(repo):
    (repo / ".git/info/exclude").write_text("/docs/tickets/\n")
    original = ticket_text(manual=True)
    draft = write(repo, "var/" + FILENAME, original)
    assert ticket_cli(repo, "register", str(draft)).returncode == 0
    integration = Path(worktree.create_worktree(repo, "int", branch="ticket/feat-001")["path"])
    assert ticket_cli(integration, "show", ID).stdout.strip() == original.strip()
    assert ticket_cli(integration, "move", ID, "in-progress").returncode == 0
    cfg = {"scope": ["src"], "waves": [plan("core", "src", "AC1")]}
    cfg_path = write(repo, "var/plan.json", json.dumps(cfg))
    assert ticket_cli(integration, "start", ID, str(cfg_path)).returncode == 0
    baseline = tickets.change_hash(integration, ID)
    assert (repo / f"docs/tickets/evidence/{ID}.json").exists()
    assert not (integration / "docs/tickets").exists()
    worker = Path(worktree.create_worktree(integration, "alpha")["path"])
    assert worker.parent == integration.parent
    assert not (worker / ".venv").exists()
    assert ticket_cli(worker, "move", ID, "wontfix").returncode != 0
    assert ticket_cli(worker, "fix-links").returncode != 0
    assert (repo / "docs/tickets/in-progress" / FILENAME).exists()
    write(worker, "src/alpha.py", "ALPHA = 3\n")
    _commit(worker, "Worker updates alpha")
    assert tickets.change_hash(integration, ID) == baseline
    worktree.merge_worktree(integration, "alpha")
    assert tickets.change_hash(integration, ID) != baseline
    assert tickets.change_hash(repo, ID) == baseline
    worktree.remove_worktree(integration, "alpha", delete_branch=True)
    checks(integration, "core")
    approve(integration, "core")
    checks(integration)
    approve(integration)
    assert ticket_cli(integration, "move", ID, "verify").returncode != 0
    _git(repo, "merge", "--ff-only", "ticket/feat-001")
    sha = _git(repo, "rev-parse", "HEAD")
    result = ticket_cli(repo, "move", ID, "verify", "--commit", sha)
    assert result.returncode == 0, result.stderr
    verify = repo / "docs/tickets/verify" / FILENAME
    assert f"commit: {sha}" in verify.read_text()
    assert "[x] **AC1**" in verify.read_text()
    assert ticket_cli(repo, "move", ID, "done").returncode != 0
    assert ticket_cli(repo, "record-manual", ID, "AC3", "Verified on test machine").returncode == 0
    assert ticket_cli(repo, "move", ID, "done").returncode == 0
    assert ticket_cli(repo, "release", "v1.2.3").returncode == 0
    assert "release: v1.2.3" in (repo / "docs/archive/tickets" / FILENAME).read_text()
    worktree.remove_worktree(repo, "int", delete_branch=True)


def test_worker_isolation_rejects_personal_and_symlink_targets(repo):
    with pytest.raises(WorkflowError, match="protected"):
        worktree.create_worktree(repo, "invalid", branch="personal")
    target = repo / "var/worktrees/worker"
    target.parent.mkdir(parents=True)
    target.symlink_to(repo / "outside")
    with pytest.raises(WorkflowError, match="already exists"):
        worktree.create_worktree(repo, "worker")
    assert not (repo / "outside").exists()


def test_default_merge_mode_prefers_ff_on_integration_and_no_ff_on_main(repo):
    def parent_count(rev: str = "HEAD") -> int:
        return len(_git(repo, "rev-list", "--parents", "-n", "1", rev).split()) - 1

    # Even if repo config disables fast-forward by default, explicit `ff` mode overrides it.
    _git(repo, "config", "merge.ff", "false")
    _git(repo, "checkout", "--quiet", "-b", "ticket/feat-ff")

    worker_a = Path(worktree.create_worktree(repo, "ff-a", sync=False)["path"])
    worker_b = Path(worktree.create_worktree(repo, "ff-b", sync=False)["path"])

    # Serial merge (and follow-up commit on the same worker) fast-forwards without merge commits.
    write(worker_a, "src/alpha.py", "ALPHA = 10\n")
    first_sha = _commit(worker_a, "Worker A first commit")
    merged_a1 = worktree.merge_worktree(repo, "ff-a")
    assert merged_a1["status"] == "merged"
    assert merged_a1["mode"] == "ff"
    assert merged_a1["head"] == first_sha
    assert parent_count() == 1

    write(worker_a, "src/alpha.py", "ALPHA = 11\n")
    second_sha = _commit(worker_a, "Worker A follow-up fix")
    merged_a2 = worktree.merge_worktree(repo, "ff-a")
    assert merged_a2["mode"] == "ff"
    assert merged_a2["head"] == second_sha
    assert parent_count() == 1

    # A diverged parallel worker still merges cleanly with a two-parent merge commit.
    write(worker_b, "src/beta.py", "BETA = 20\n")
    _commit(worker_b, "Worker B parallel edit")
    merged_b = worktree.merge_worktree(repo, "ff-b")
    assert merged_b["status"] == "merged"
    assert merged_b["mode"] == "ff"
    assert parent_count() == 2

    # Both merged worker branches pass safe ancestor deletion without --force.
    assert worktree.remove_worktree(repo, "ff-a", delete_branch=True)["branch_deleted"] is True
    assert worktree.remove_worktree(repo, "ff-b", delete_branch=True)["branch_deleted"] is True

    # Explicit no-ff on an integration branch still creates a merge commit when linear.
    worker_c = Path(worktree.create_worktree(repo, "ff-c", sync=False)["path"])
    write(worker_c, "src/alpha.py", "ALPHA = 12\n")
    _commit(worker_c, "Worker C linear edit")
    merged_c = worktree.merge_worktree(repo, "ff-c", mode="no-ff")
    assert merged_c["mode"] == "no-ff"
    assert parent_count() == 2
    worktree.remove_worktree(repo, "ff-c", delete_branch=True)

    # Landing a ticket integration worktree onto main with --allow-main defaults to no-ff.
    _git(repo, "checkout", "--quiet", "main")
    ticket_int = Path(
        worktree.create_worktree(repo, "int-land", branch="ticket/feat-land", sync=False)["path"]
    )
    write(ticket_int, "src/alpha.py", "ALPHA = 99\n")
    reviewed_sha = _commit(ticket_int, "Reviewed ticket commit")

    landed = worktree.merge_worktree(repo, "int-land", allow_main=True)
    assert landed["status"] == "merged"
    assert landed["mode"] == "no-ff"
    assert landed["head"] != reviewed_sha
    assert parent_count() == 2
    assert reviewed_sha in _git(repo, "rev-list", "--parents", "-n", "1", "HEAD").split()[1:]
    assert worktree.remove_worktree(repo, "int-land", delete_branch=True)["branch_deleted"] is True

    # Explicit mode="ff" with allow_main=True overrides the protected-branch default.
    ticket_ff = Path(
        worktree.create_worktree(repo, "int-ff", branch="ticket/feat-main-ff", sync=False)["path"]
    )
    write(ticket_ff, "src/beta.py", "BETA = 99\n")
    ff_sha = _commit(ticket_ff, "Explicit FF landing")
    landed_ff = worktree.merge_worktree(repo, "int-ff", mode="ff", allow_main=True)
    assert landed_ff["mode"] == "ff"
    assert landed_ff["head"] == ff_sha
    assert parent_count() == 1
    worktree.remove_worktree(repo, "int-ff", delete_branch=True)

    with pytest.raises(WorkflowError, match="Unsupported merge mode"):
        worktree.merge_worktree(repo, "nonexistent", mode="rebase")


def test_landed_ticket_moves_and_records_manual_after_later_main_and_doc_edits(repo):
    (repo / ".git/info/exclude").write_text("/docs/\n", encoding="utf-8")
    write(repo, "docs/spec/note.md", "initial spec\n")
    draft = write(repo, "var/" + FILENAME, ticket_text(manual=True))
    assert ticket_cli(repo, "register", str(draft)).returncode == 0
    integration = Path(worktree.create_worktree(repo, "int", branch="ticket/feat-001")["path"])
    assert ticket_cli(integration, "move", ID, "in-progress").returncode == 0
    cfg = {
        "scope": ["src/alpha.py", "docs/spec/note.md"],
        "waves": [
            {
                "id": "core",
                "depends_on": [],
                "tasks": [
                    {
                        "owner": "implementer",
                        "scope": ["src/alpha.py", "docs/spec/note.md"],
                        "inputs": ["Spec"],
                        "outputs": ["Code and spec"],
                        "acs": ["AC1"],
                    }
                ],
                "required_checks": ["offline"],
            }
        ],
    }
    cfg_path = write(repo, "var/plan.json", json.dumps(cfg))
    assert ticket_cli(integration, "start", ID, str(cfg_path)).returncode == 0

    write(integration, "src/alpha.py", "ALPHA = 2\n")
    write(repo, "docs/spec/note.md", "updated by feat-001\n")
    _commit(integration, "Implement FEAT-001")
    checks(integration, "core")
    approve(integration, "core")
    checks(integration)
    approve(integration)

    # Another ticket lands on main and updates shared files before FEAT-001 merges.
    write(repo, "src/beta.py", "BETA = 2\n")
    _commit(repo, "Concurrent work on main")
    _git(repo, "merge", "--no-ff", "--quiet", "-m", "Merge FEAT-001", "ticket/feat-001")
    merge_sha = _git(repo, "rev-parse", "HEAD")

    # Later commits and doc updates drift main away from the reviewed snapshot.
    write(repo, "src/alpha.py", "ALPHA = 3\n")
    write(repo, "docs/spec/note.md", "updated by later ticket\n")
    _commit(repo, "Follow-up ticket edits alpha")

    # Uncommitted edits in scope still block landed moves.
    write(repo, "src/alpha.py", "ALPHA = 99\n")
    dirty = ticket_cli(repo, "move", ID, "verify", "--commit", merge_sha)
    assert dirty.returncode != 0
    assert "uncommitted" in dirty.stderr.lower()
    _git(repo, "checkout", "--", "src/alpha.py")

    moved = ticket_cli(repo, "move", ID, "verify", "--commit", merge_sha)
    assert moved.returncode == 0, moved.stderr
    verify_path = repo / "docs/tickets/verify" / FILENAME
    assert f"commit: {merge_sha}" in verify_path.read_text(encoding="utf-8")
    assert "[x] **AC1**" in verify_path.read_text(encoding="utf-8")
    assert "[ ] **AC3**" in verify_path.read_text(encoding="utf-8")

    # Even after further drift on main, manual verification still closes the ticket.
    write(repo, "src/alpha.py", "ALPHA = 4\n")
    write(repo, "docs/spec/note.md", "third revision\n")
    _commit(repo, "Another follow-up edit")
    assert ticket_cli(repo, "record-manual", ID, "AC3", "Verified on Windows").returncode == 0
    done = ticket_cli(repo, "move", ID, "done")
    assert done.returncode == 0, done.stderr
    assert "[x] **AC3**" in (repo / "docs/tickets/done" / FILENAME).read_text(encoding="utf-8")
    worktree.remove_worktree(repo, "int", delete_branch=True)


def test_unreviewed_post_pass_commit_and_ac_edit_are_rejected(repo):
    (repo / ".git/info/exclude").write_text("/docs/\n", encoding="utf-8")
    draft = write(repo, "var/" + FILENAME, ticket_text())
    assert ticket_cli(repo, "register", str(draft)).returncode == 0
    integration = Path(worktree.create_worktree(repo, "int2", branch="ticket/feat-002")["path"])
    assert ticket_cli(integration, "move", ID, "in-progress").returncode == 0
    cfg = {"scope": ["src/alpha.py"], "waves": [plan("core", "src/alpha.py", "AC1")]}
    cfg_path = write(repo, "var/plan2.json", json.dumps(cfg))
    assert ticket_cli(integration, "start", ID, str(cfg_path)).returncode == 0

    write(integration, "src/alpha.py", "ALPHA = 2\n")
    reviewed_sha = _commit(integration, "Reviewed FEAT-001")
    checks(integration, "core")
    approve(integration, "core")
    checks(integration)
    approve(integration)

    # An unreviewed commit stacked after final PASS must be rejected even if merged to main.
    write(integration, "src/alpha.py", "ALPHA = 3\n")
    unreviewed_sha = _commit(integration, "Unreviewed edit after PASS")
    _git(repo, "merge", "--no-ff", "--quiet", "-m", "Merge unreviewed", "ticket/feat-002")
    merge_sha = _git(repo, "rev-parse", "HEAD")

    for sha in (unreviewed_sha, merge_sha):
        rejected = ticket_cli(repo, "move", ID, "done", "--commit", sha)
        assert rejected.returncode != 0
        assert "does not match reviewed tracked files" in rejected.stderr

    # Editing ticket requirements after PASS must also reject even with the reviewed SHA.
    in_progress = repo / "docs/tickets/in-progress" / FILENAME
    in_progress.write_text(
        in_progress.read_text(encoding="utf-8").replace("a required second line", "altered line"),
        encoding="utf-8",
    )
    ac_rejected = ticket_cli(repo, "move", ID, "done", "--commit", reviewed_sha)
    assert ac_rejected.returncode != 0
    assert "requirements changed" in ac_rejected.stderr.lower()
    worktree.remove_worktree(repo, "int2", delete_branch=True)


def test_legacy_pre_evidence_in_progress_ticket_requires_ticked_auto_and_main_commit(repo):
    (repo / ".git/info/exclude").write_text("/docs/\n", encoding="utf-8")
    main_sha = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "--quiet", "-b", "side")
    write(repo, "src/alpha.py", "ALPHA = 9\n")
    side_sha = _commit(repo, "Unmerged side commit")
    _git(repo, "checkout", "--quiet", "main")

    legacy_path = write(
        repo,
        "docs/tickets/in-progress/FEAT-032-legacy.md",
        ticket_text("FEAT-032", manual=True, status="in-progress"),
    )
    # Unticked automated AC cannot bypass evidence tracking.
    assert ticket_cli(repo, "move", "FEAT-032", "verify", "--commit", main_sha).returncode != 0

    # Tick automated AC1, leave manual AC3 open.
    legacy_path.write_text(
        legacy_path.read_text(encoding="utf-8").replace("- [ ] **AC1**", "- [x] **AC1**"),
        encoding="utf-8",
    )
    # Commit not on main is rejected.
    off_main = ticket_cli(repo, "move", "FEAT-032", "verify", "--commit", side_sha)
    assert off_main.returncode != 0
    assert "main" in off_main.stderr.lower()
    # Moving directly to done with open manual AC3 is rejected.
    assert ticket_cli(repo, "move", "FEAT-032", "done", "--commit", main_sha).returncode != 0

    moved = ticket_cli(repo, "move", "FEAT-032", "verify", "--commit", main_sha)
    assert moved.returncode == 0, moved.stderr
    verify_path = repo / "docs/tickets/verify/FEAT-032-legacy.md"
    assert verify_path.is_file()
    assert f"commit: {main_sha}" in verify_path.read_text(encoding="utf-8")
