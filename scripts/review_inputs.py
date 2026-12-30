"""Repository inputs and deterministic fingerprints for the development workflow."""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import stat
import unicodedata
from collections.abc import Iterable
from pathlib import Path, PurePosixPath
from typing import Any

WORKFLOW_PATHS = (
    "docs/tickets/evidence",
    "docs/tickets/backlog",
    "docs/tickets/in-progress",
    "docs/tickets/verify",
    "docs/tickets/done",
    "docs/archive/tickets",
)

PRIVATE_DIRS = {
    ".git",
    ".venv",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "__pycache__",
    ".ssh",
    ".aws",
    "var",
    "node_modules",
    "logs",
    "models",
    "target",
    "dist",
    "build",
    "worktrees",
}
PRIVATE_NAMES = {
    ".env",
    "local.toml",
    ".envrc",
    ".netrc",
    "secrets.toml",
    "tax.toml",
    "settings.local.json",
    "credentials.json",
    "account.json",
    "accounts.json",
}
SENSITIVE = re.compile(
    r"""(?ix)
    -----BEGIN\ (?:[A-Z]+\ )*PRIVATE\ KEY-----
    |(?:/home/|/mnt/[a-z]/Users/|[a-z]:[\\/]Users[\\/])[^/\\\s|]+[/\\]
    |\b(?:gh[pousr]_[A-Za-z0-9]{16,}|AKIA[A-Z0-9]{16}|sk-[A-Za-z0-9_-]{16,})\b
    |\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b
    |\b\d{3}-\d{2}-\d{4}\b
    |\b(?:fake[_ -]?secret|real[_ -]?account|sensitive[_ -]?marker)[_-][\w-]{4,}\b
    |\b(?:password|passwd|api[_-]?key|access[_-]?token|client[_-]?secret|
           account[_-]?(?:number|id)|secret|token)
       ["']?\s*[:=]\s*(?!re\.compile\(|uuid\.uuid4\(\))["']?(?:[A-Z0-9][A-Z0-9_./+-]{5,})
    |\b(?:postgres(?:ql)?|mysql|mongodb)://[^/\s]+:[^@\s]+@
    """
)

MAX_FILE_BYTES = 32 * 1024 * 1024
MAX_TEXT_DIFF = 256 * 1024
MAX_REQUEST_BYTES = 12 * 1024 * 1024


class WorkflowError(ValueError):
    """An invalid input or unmet workflow requirement."""


def board_root(root: Path) -> Path:
    """Ignored docs live only in the primary checkout, even on ticket/* branches."""
    if (root / ".git").is_file():
        from scripts.worktree import _repo_layout

        return _repo_layout(root)[1]
    return root


def require_orchestrator(root: Path) -> None:
    if (root / ".git").exists():
        from scripts.worktree import _git

        branch = _git(root, "branch", "--show-current").stdout.strip()
        if branch not in {"main", "master"} and not branch.startswith(("ticket/", "phase/")):
            raise WorkflowError("Only the primary or integration branch may edit the ticket board")


def canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def within(path: str, scope: str) -> bool:
    return scope == "." or path == scope or path.startswith(scope + "/")


def excluded(path: str) -> bool:
    folded = path.casefold()
    if any(
        within(folded, prefix)
        for prefix in (*WORKFLOW_PATHS, "data", "docs/images", "reports/private")
    ):
        return True
    parts = PurePosixPath(folded).parts
    return any(
        part in PRIVATE_DIRS
        or part in PRIVATE_NAMES
        or part.startswith(".env.")
        or part.endswith(
            (
                ".fm",
                ".dat",
                ".db",
                ".safetensors",
                ".ckpt",
                ".gguf",
                ".jpg",
                ".jpeg",
                ".png",
                ".webp",
                ".log",
                ".sqlite",
                ".sqlite3",
                ".pyc",
                ".pem",
                ".key",
            )
        )
        for part in parts
    ) or (".config" in parts and "kitshot" in parts)


def ensure_safe(value: str) -> None:
    normalized = unicodedata.normalize("NFKC", value)
    if SENSITIVE.search(normalized):
        raise WorkflowError("Sensitive content found in review material")
    if any(char < " " and char not in "\t\n\r" for char in value):
        raise WorkflowError("Control character found in review material")


def relative(value: str, *, directory_root: bool = False) -> str:
    if not isinstance(value, str):
        raise WorkflowError("Expected a repository-relative path")
    value = value.rstrip("/")
    if value == "." and directory_root:
        return value
    if (
        not value
        or value.startswith("/")
        or "\\" in value
        or ":" in value
        or any(part in {"", ".", ".."} for part in value.split("/"))
    ):
        raise WorkflowError("Expected a repository-relative path")
    ensure_safe(value)
    return value


def scope_paths(values: Iterable[str]) -> tuple[str, ...]:
    if isinstance(values, str):
        raise WorkflowError("Expected a list of scope paths")
    candidates = [relative(value, directory_root=True) for value in values]
    if not candidates or any(excluded(path) for path in candidates):
        raise WorkflowError("Source scope is empty or includes excluded paths")
    paths: list[str] = []
    for candidate in sorted(set(candidates), key=lambda value: (value.count("/"), value)):
        if not any(within(candidate, path) for path in paths):
            paths.append(candidate)
    return tuple(sorted(paths))


def _open_parent(root: Path, path: str) -> tuple[int, str]:
    parts = PurePosixPath(path).parts
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(root, flags)
    try:
        for part in parts[:-1]:
            child_fd = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child_fd
    except BaseException:
        os.close(fd)
        raise
    return fd, parts[-1]


def read_plain(root: Path, path: str) -> bytes:
    """Read a standalone regular file while refusing to follow repository links."""
    fd, name = _open_parent(root, path)
    try:
        node = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    finally:
        os.close(fd)
    with os.fdopen(node, "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise WorkflowError("Review inputs must be standalone regular files")
        result = stream.read(MAX_FILE_BYTES + 1)
        after = os.fstat(stream.fileno())
    if len(result) > MAX_FILE_BYTES or (before.st_size, before.st_mtime_ns) != (
        after.st_size,
        after.st_mtime_ns,
    ):
        raise WorkflowError("Input exceeds the review limit or changed during capture")
    return result


def _file_record(root: Path, path: str, info: os.stat_result) -> dict[str, Any]:
    if stat.S_ISLNK(info.st_mode):
        raise WorkflowError("Unsafe link in source scope")
    raw = read_plain(root, path)
    mode = "executable" if stat.S_IMODE(info.st_mode) & 0o111 else "file"
    item: dict[str, Any] = {"sha256": sha256(raw), "size": len(raw), "mode": mode}
    if path.endswith((".gz", ".zip", ".png", ".jpg", ".jpeg", ".pdf")):
        raise WorkflowError("Binary source requires explicit digest-only scope")
    try:
        content = raw.decode("utf-8")
        ensure_safe(content)
    except UnicodeDecodeError as exc:
        raise WorkflowError("Binary source requires explicit digest-only scope") from exc
    if len(raw) <= MAX_TEXT_DIFF:
        item["text"] = content
    else:
        raise WorkflowError("Large source requires explicit digest-only scope")
    return item


def capture(
    root: Path, scopes: tuple[str, ...], digest_paths: tuple[str, ...] = ()
) -> dict[str, dict[str, Any]]:
    """Capture current scoped files, including additions outside the Git index."""
    result: dict[str, dict[str, Any]] = {}
    board = board_root(root)

    def visit(path: str) -> None:
        if excluded(path):
            return
        relative(path, directory_root=True)
        base = board if within(path, "docs") else root
        node = base / path
        for parent in node.relative_to(base).parents:
            if parent != Path(".") and (base / parent).is_symlink():
                raise WorkflowError("Unsafe link in source scope")
        try:
            info = node.lstat()
        except FileNotFoundError:
            return
        if stat.S_ISDIR(info.st_mode):
            for child in sorted(node.iterdir()):
                visit(child.relative_to(base).as_posix())
        elif any(within(path, prefix) for prefix in digest_paths):
            raw = read_plain(base, path)
            result[path] = {
                "sha256": sha256(raw),
                "size": len(raw),
                "mode": "executable" if stat.S_IMODE(info.st_mode) & 0o111 else "file",
            }
        else:
            result[path] = _file_record(base, path, info)

    for scope in scopes:
        try:
            visit(scope)
        except OSError as exc:
            raise WorkflowError("Cannot safely capture the scoped source tree") from exc
    return result


def delta(
    before: dict[str, dict[str, Any]], after: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    changes = []
    for path in sorted(before.keys() | after.keys()):
        old, new = before.get(path), after.get(path)
        if old == new:
            continue
        metadata = {
            key: {name: val for name, val in value.items() if name != "text"} if value else None
            for key, value in (("before", old), ("after", new))
        }
        changes.append({"path": path, **metadata, "diff": _diff(path, old, new)})
    return changes


def _diff(path: str, old: dict | None, new: dict | None) -> list[str] | None:
    if (old and "text" not in old) or (new and "text" not in new):
        return None
    before = old["text"].splitlines(keepends=True) if old else []
    after = new["text"].splitlines(keepends=True) if new else []
    return list(
        difflib.unified_diff(
            before, after, f"a/{path}" if old else "/dev/null", f"b/{path}" if new else "/dev/null"
        )
    )
