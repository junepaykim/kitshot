"""Manage isolated Git worktrees under var/worktrees for parallel development."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.review_inputs import WORKFLOW_PATHS, WorkflowError, within

WORKTREES_DIR = Path("var") / "worktrees"
PROTECTED_BRANCHES = frozenset({"main", "master", "personal"})
_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_GIT_CONTEXT = frozenset(
    {
        "GIT_COMMON_DIR",
        "GIT_DIR",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_PREFIX",
        "GIT_WORK_TREE",
    }
)
_SYNC_STRIP_ENV = frozenset(
    {
        "VIRTUAL_ENV",
        "UV_PROJECT_ENVIRONMENT",
        "UV_RUN_RECURSION_DEPTH",
        "UV_NO_SYNC",
        "PYTHONHOME",
        "PYTHONPATH",
    }
)
CONFLICT_EXIT_CODE = 2


def _git(
    directory: Path,
    *args: str,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    env = {key: value for key, value in os.environ.items() if key not in _GIT_CONTEXT}
    result = subprocess.run(
        ["git", "--no-optional-locks", "-C", str(directory), *args],
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if check and result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or f"git {' '.join(args)} failed"
        raise WorkflowError(detail)
    return result


def _repo_layout(root: Path) -> tuple[Path, Path]:
    resolved = root.resolve()
    if not resolved.is_dir():
        raise WorkflowError(f"Repository path does not exist: {resolved}")
    bare = _git(resolved, "rev-parse", "--is-bare-repository").stdout.strip()
    if bare == "true":
        raise WorkflowError("Bare repositories are not supported for worktree management")
    checkout = Path(_git(resolved, "rev-parse", "--show-toplevel").stdout.strip()).resolve()
    common_raw = _git(checkout, "rev-parse", "--git-common-dir").stdout.strip()
    common_dir = Path(common_raw)
    if not common_dir.is_absolute():
        common_dir = (checkout / common_dir).resolve()
    else:
        common_dir = common_dir.resolve()
    if common_dir.name != ".git":
        raise WorkflowError(f"Unexpected Git common directory layout: {common_dir}")
    return checkout, common_dir.parent


def _validate_name(name: str) -> str:
    if (
        not isinstance(name, str)
        or not _NAME_PATTERN.fullmatch(name)
        or ".." in name
        or name.endswith((".", ".lock"))
    ):
        raise WorkflowError(
            "Worktree name must start with a lowercase letter or digit and use only "
            "a-z, 0-9, '.', '_' or '-' (max 64 chars, no '..' or '.lock')."
        )
    return name


def _validate_branch(checkout: Path, branch: str, *, allow_protected: bool = False) -> str:
    if not isinstance(branch, str) or not branch.strip():
        raise WorkflowError("Branch name must be non-empty")
    check = _git(checkout, "check-ref-format", "--branch", branch, check=False)
    if check.returncode != 0:
        raise WorkflowError(f"Invalid Git branch name: {branch}")
    normalized = check.stdout.strip()
    if not allow_protected and normalized in PROTECTED_BRANCHES:
        raise WorkflowError(f"Refusing to use protected branch '{normalized}' for a worktree")
    return normalized


def _branch_exists(checkout: Path, branch: str) -> bool:
    result = _git(checkout, "show-ref", "--verify", "--quiet", f"refs/heads/{branch}", check=False)
    return result.returncode == 0


def _ensure_real_directory(root: Path, relative: Path) -> Path:
    current = root
    for part in relative.parts:
        current /= part
        if current.is_symlink() or (current.exists() and not current.is_dir()):
            raise WorkflowError(f"Expected a real directory at {current}")
        current.mkdir(exist_ok=True)
    return current


def _status_paths(checkout: Path) -> list[str]:
    if not checkout.exists():
        return []
    raw = _git(checkout, "status", "--porcelain=v1", "-z", "--untracked-files=all").stdout
    if not raw:
        return []
    entries = raw.split("\0")
    paths: list[str] = []
    index = 0
    while index < len(entries):
        entry = entries[index]
        if not entry:
            index += 1
            continue
        code = entry[:2]
        path = entry[3:]
        paths.append(path)
        # Renamed/copied porcelain -z records emit a second NUL-terminated original path.
        if "R" in code or "C" in code:
            index += 2
        else:
            index += 1
    return sorted(set(paths))


def _null_separated(text: str) -> list[str]:
    return sorted({item for item in text.split("\0") if item})


def _parse_worktrees(main_root: Path) -> list[dict[str, Any]]:
    raw = _git(main_root, "worktree", "list", "--porcelain").stdout
    managed_root = (main_root / WORKTREES_DIR).resolve()
    entries: list[dict[str, Any]] = []
    block: dict[str, Any] = {}

    def flush() -> None:
        if not block:
            return
        path = Path(block["path"]).resolve()
        is_main = path == main_root
        managed = path.parent == managed_root
        branch = block.get("branch")
        dirty_files = _status_paths(path) if path.is_dir() else []
        entries.append(
            {
                "name": path.name if managed else None,
                "path": str(path),
                "is_main": is_main,
                "managed": managed,
                "branch": branch,
                "head": block.get("head"),
                "detached": bool(block.get("detached", False)),
                "locked": bool(block.get("locked", False)),
                "prunable": bool(block.get("prunable", False)),
                "dirty": bool(dirty_files),
            }
        )

    for line in raw.splitlines():
        if not line.strip():
            flush()
            block = {}
            continue
        key, _, value = line.partition(" ")
        if key == "worktree":
            block["path"] = value
        elif key == "HEAD":
            block["head"] = value
        elif key == "branch":
            prefix = "refs/heads/"
            block["branch"] = value.removeprefix(prefix)
        elif key == "detached":
            block["detached"] = True
        elif key == "locked":
            block["locked"] = True
        elif key == "prunable":
            block["prunable"] = True
    flush()
    return entries


def _find_managed(main_root: Path, name: str) -> dict[str, Any]:
    validated = _validate_name(name)
    for entry in _parse_worktrees(main_root):
        if entry["managed"] and entry["name"] == validated:
            return entry
    raise WorkflowError(f"Unknown managed worktree '{validated}'")


def _sync_worktree(
    worktree_path: Path,
    command: tuple[str, ...] | None = None,
) -> str:
    if command is None:
        if (
            not (worktree_path / "pyproject.toml").is_file()
            or not (worktree_path / "uv.lock").is_file()
        ):
            raise WorkflowError(
                "Cannot sync worktree environment without pyproject.toml and uv.lock; "
                "pass --no-sync to skip."
            )
        cmd = (
            os.environ.get("UV") or "uv",
            "sync",
            "--locked",
            "--offline",
            "--no-group",
            "gpu",
            "--no-group",
            "native",
        )
    else:
        cmd = command
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in _GIT_CONTEXT and key not in _SYNC_STRIP_ENV
    }
    try:
        result = subprocess.run(
            list(cmd),
            cwd=worktree_path,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError as exc:
        raise WorkflowError(f"Worktree environment sync failed: {exc}") from exc
    if result.returncode == 0:
        return "custom" if command is not None else "uv"
    detail = result.stderr.strip() or result.stdout.strip() or "uv sync failed"
    raise WorkflowError(f"Worktree environment sync failed: {detail}")


def create_worktree(
    root: Path,
    name: str,
    *,
    base: str = "HEAD",
    branch: str | None = None,
    existing_branch: bool = False,
    sync: bool = False,
    sync_command: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Create a managed worktree under var/worktrees/<name> on a dedicated branch."""
    checkout, main_root = _repo_layout(root)
    validated_name = _validate_name(name)
    branch_name = _validate_branch(checkout, branch or f"wt/{validated_name}")
    parent = _ensure_real_directory(main_root, WORKTREES_DIR)
    target = parent / validated_name

    if target.exists() or target.is_symlink():
        raise WorkflowError(f"Worktree path already exists: {target}")
    if any(Path(entry["path"]).resolve() == target for entry in _parse_worktrees(main_root)):
        raise WorkflowError(f"Worktree '{validated_name}' is already registered; run prune first")

    created_branch = False
    if existing_branch:
        if not _branch_exists(checkout, branch_name):
            raise WorkflowError(f"Existing branch '{branch_name}' does not exist")
        _git(checkout, "worktree", "add", str(target), branch_name)
    else:
        if _branch_exists(checkout, branch_name):
            raise WorkflowError(
                f"Branch '{branch_name}' already exists; pass --existing-branch or choose another"
            )
        base_sha = _git(checkout, "rev-parse", "--verify", f"{base}^{{commit}}").stdout.strip()
        _git(checkout, "worktree", "add", "-b", branch_name, str(target), base_sha)
        created_branch = True

    sync_mode = "none"
    try:
        if sync:
            sync_mode = _sync_worktree(target, command=sync_command)
    except BaseException:
        _git(checkout, "worktree", "remove", "--force", str(target), check=False)
        if created_branch:
            _git(checkout, "branch", "-D", branch_name, check=False)
        if parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()
        raise

    head = _git(target, "rev-parse", "--verify", "HEAD").stdout.strip()
    return {
        "name": validated_name,
        "path": str(target),
        "branch": branch_name,
        "head": head,
        "synced": sync,
        "sync_mode": sync_mode,
    }


def list_worktrees(root: Path, *, managed_only: bool = False) -> list[dict[str, Any]]:
    """List Git worktrees for the repository."""
    _, main_root = _repo_layout(root)
    entries = _parse_worktrees(main_root)
    if managed_only:
        return [entry for entry in entries if entry["managed"]]
    return entries


def worktree_status(root: Path, name: str, *, into: str = "HEAD") -> dict[str, Any]:
    """Inspect a managed worktree's commit readiness and workflow-path isolation."""
    checkout, main_root = _repo_layout(root)
    entry = _find_managed(main_root, name)
    wt_path = Path(entry["path"])
    if not wt_path.is_dir():
        raise WorkflowError(f"Worktree directory is missing on disk: {wt_path}")
    if entry["detached"] or not entry["branch"]:
        raise WorkflowError(f"Worktree '{entry['name']}' is on a detached HEAD")

    into_sha = _git(checkout, "rev-parse", "--verify", f"{into}^{{commit}}").stdout.strip()
    wt_head = _git(wt_path, "rev-parse", "--verify", "HEAD").stdout.strip()
    merge_base = _git(checkout, "merge-base", into_sha, wt_head).stdout.strip()
    ahead = int(_git(checkout, "rev-list", "--count", f"{into_sha}..{wt_head}").stdout.strip())
    behind = int(_git(checkout, "rev-list", "--count", f"{wt_head}..{into_sha}").stdout.strip())
    changed_files = _null_separated(
        _git(checkout, "diff", "--name-only", "-z", f"{merge_base}..{wt_head}").stdout
    )
    ticket_state_files = [
        path
        for path in changed_files
        if any(within(path.casefold(), prefix) for prefix in WORKFLOW_PATHS)
    ]
    dirty_files = _status_paths(wt_path)
    return {
        "name": entry["name"],
        "path": entry["path"],
        "branch": entry["branch"],
        "head": wt_head,
        "into_ref": into,
        "into_head": into_sha,
        "merge_base": merge_base,
        "commits_ahead": ahead,
        "commits_behind": behind,
        "dirty": bool(dirty_files),
        "dirty_files": dirty_files,
        "changed_files": changed_files,
        "touches_ticket_state": bool(ticket_state_files),
        "ticket_state_files": ticket_state_files,
        "ready_to_merge": not dirty_files and ahead > 0 and not ticket_state_files,
    }


def merge_worktree(
    root: Path,
    name: str,
    *,
    mode: str | None = None,
    allow_main: bool = False,
    allow_ticket_state: bool = False,
    abort_on_conflict: bool = False,
) -> dict[str, Any]:
    """Merge a committed managed worktree branch into the current integration checkout."""
    if mode is not None and mode not in {"ff", "no-ff", "ff-only", "squash"}:
        raise WorkflowError(f"Unsupported merge mode: {mode}")
    checkout, _ = _repo_layout(root)
    branch_probe = _git(checkout, "symbolic-ref", "--quiet", "--short", "HEAD", check=False)
    if branch_probe.returncode != 0:
        raise WorkflowError("Check out an integration branch before merging")
    current_branch = branch_probe.stdout.strip()
    if current_branch == "personal":
        raise WorkflowError("Personal is outside the Standard integration workflow")
    if current_branch in PROTECTED_BRANCHES and not allow_main:
        raise WorkflowError(
            f"Refusing to merge directly into protected branch '{current_branch}' "
            "without --allow-main."
        )
    effective_mode = (
        mode if mode is not None else ("no-ff" if current_branch in PROTECTED_BRANCHES else "ff")
    )
    merge_head = _git(checkout, "rev-parse", "--verify", "--quiet", "MERGE_HEAD", check=False)
    if merge_head.returncode == 0:
        raise WorkflowError("A merge is already in progress in the integration checkout")

    status = worktree_status(checkout, name, into="HEAD")
    worker_branch = status["branch"]
    if worker_branch == current_branch:
        raise WorkflowError(f"Cannot merge branch '{worker_branch}' into itself")
    if status["dirty"]:
        raise WorkflowError(
            f"Worktree '{name}' has uncommitted changes ({', '.join(status['dirty_files'])}); "
            "commit or clean before merging."
        )
    if status["commits_ahead"] == 0:
        raise WorkflowError(
            f"Branch '{worker_branch}' has no new commits ahead of '{current_branch}'."
        )
    if status["touches_ticket_state"] and not allow_ticket_state:
        raise WorkflowError(
            f"Branch '{worker_branch}' modifies ticket workflow files "
            f"({', '.join(status['ticket_state_files'])}); manage ticket state only in the "
            "integration checkout or pass --allow-ticket-state."
        )

    if _status_paths(checkout):
        raise WorkflowError("Commit or set aside integration checkout changes before merging")

    merge_args = ["merge"]
    if effective_mode == "ff":
        merge_args.extend(["--ff", "--no-edit", worker_branch])
    elif effective_mode == "no-ff":
        merge_args.extend(["--no-ff", "--no-edit", worker_branch])
    elif effective_mode == "ff-only":
        merge_args.extend(["--ff-only", worker_branch])
    else:
        merge_args.extend(["--squash", worker_branch])

    result = _git(checkout, *merge_args, check=False)
    if result.returncode != 0:
        conflicts = _null_separated(
            _git(checkout, "diff", "--name-only", "--diff-filter=U", "-z").stdout
        )
        if conflicts:
            if abort_on_conflict:
                if effective_mode == "squash":
                    _git(checkout, "reset", "--merge", check=False)
                else:
                    _git(checkout, "merge", "--abort", check=False)
            return {
                "status": "conflict",
                "mode": effective_mode,
                "aborted": abort_on_conflict,
                "name": status["name"],
                "branch": worker_branch,
                "into": current_branch,
                "conflicts": conflicts,
            }
        detail = result.stderr.strip() or result.stdout.strip() or "git merge failed"
        raise WorkflowError(detail)

    head = _git(checkout, "rev-parse", "--verify", "HEAD").stdout.strip()
    return {
        "status": "squashed" if effective_mode == "squash" else "merged",
        "mode": effective_mode,
        "name": status["name"],
        "branch": worker_branch,
        "into": current_branch,
        "head": head,
        "changed_files": status["changed_files"],
    }


def remove_worktree(
    root: Path,
    name: str,
    *,
    delete_branch: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Remove a managed worktree under var/worktrees/<name> and optionally delete its branch."""
    checkout, main_root = _repo_layout(root)
    entry = _find_managed(main_root, name)
    wt_path = Path(entry["path"])
    if wt_path.resolve() == checkout.resolve():
        raise WorkflowError("Cannot remove the active worktree from inside itself")
    if (
        delete_branch
        and not force
        and entry["branch"]
        and _git(
            checkout, "merge-base", "--is-ancestor", entry["branch"], "HEAD", check=False
        ).returncode
    ):
        raise WorkflowError("Branch is not merged into the current checkout")
    if entry["dirty"] and not force:
        raise WorkflowError(
            f"Worktree '{entry['name']}' has uncommitted changes; commit them or pass --force."
        )

    if not wt_path.exists():
        if not force:
            raise WorkflowError(
                f"Worktree directory '{entry['name']}' is missing on disk; "
                "run 'prune' or pass --force."
            )
        _git(main_root, "worktree", "prune")
    else:
        remove_args = ["worktree", "remove"]
        if force:
            remove_args.append("--force")
        remove_args.append(str(wt_path))
        _git(main_root, *remove_args)

    branch = entry["branch"]
    branch_deleted = False
    if delete_branch and branch and branch not in PROTECTED_BRANCHES:
        flag = "-D" if force else "-d"
        _git(checkout, "branch", flag, branch)
        branch_deleted = True

    parent = main_root / WORKTREES_DIR
    if parent.is_dir() and not any(parent.iterdir()):
        parent.rmdir()

    return {
        "name": entry["name"],
        "path": entry["path"],
        "branch": branch,
        "branch_deleted": branch_deleted,
    }


def prune_worktrees(root: Path) -> dict[str, Any]:
    """Prune stale worktree metadata and report remaining managed worktrees."""
    _, main_root = _repo_layout(root)
    _git(main_root, "worktree", "prune")
    parent = main_root / WORKTREES_DIR
    if parent.is_dir() and not any(parent.iterdir()):
        parent.rmdir()
    return {"managed": list_worktrees(main_root, managed_only=True)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    commands = parser.add_subparsers(dest="command", required=True)

    create = commands.add_parser("create")
    create.add_argument("name")
    create.add_argument("--base", default="HEAD")
    create.add_argument("--branch")
    create.add_argument("--existing-branch", action="store_true")
    create.add_argument("--sync", action=argparse.BooleanOptionalAction, default=False)

    listing = commands.add_parser("list")
    listing.add_argument("--managed", action="store_true")

    status = commands.add_parser("status")
    status.add_argument("name")
    status.add_argument("--into", default="HEAD")

    merge = commands.add_parser("merge")
    merge.add_argument("name")
    merge.add_argument(
        "--mode",
        choices=("ff", "no-ff", "ff-only", "squash"),
        default=None,
        help="Default: ff on integration branches, no-ff with --allow-main",
    )
    merge.add_argument("--allow-main", action="store_true")
    merge.add_argument("--allow-ticket-state", action="store_true")
    merge.add_argument("--abort-on-conflict", action="store_true")

    remove = commands.add_parser("remove")
    remove.add_argument("name")
    remove.add_argument("--delete-branch", action="store_true")
    remove.add_argument("--force", action="store_true")

    commands.add_parser("prune")

    args = parser.parse_args(argv)
    try:
        if args.command == "create":
            payload: Any = create_worktree(
                args.root,
                args.name,
                base=args.base,
                branch=args.branch,
                existing_branch=args.existing_branch,
                sync=args.sync,
            )
        elif args.command == "list":
            payload = list_worktrees(args.root, managed_only=args.managed)
        elif args.command == "status":
            payload = worktree_status(args.root, args.name, into=args.into)
        elif args.command == "merge":
            payload = merge_worktree(
                args.root,
                args.name,
                mode=args.mode,
                allow_main=args.allow_main,
                allow_ticket_state=args.allow_ticket_state,
                abort_on_conflict=args.abort_on_conflict,
            )
            print(json.dumps(payload, indent=2))
            return CONFLICT_EXIT_CODE if payload["status"] == "conflict" else 0
        elif args.command == "remove":
            payload = remove_worktree(
                args.root,
                args.name,
                delete_branch=args.delete_branch,
                force=args.force,
            )
        else:
            payload = prune_worktrees(args.root)
        print(json.dumps(payload, indent=2))
    except (WorkflowError, ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
