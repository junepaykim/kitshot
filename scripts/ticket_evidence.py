"""English Markdown ticket registration, evidence, and status transitions."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from scripts import ticket_schema as schema
from scripts.review_inputs import (
    WorkflowError,
    board_root,
    canonical,
    capture,
    delta,
    ensure_safe,
    excluded,
    read_plain,
    require_orchestrator,
    scope_paths,
    sha256,
    within,
)

if TYPE_CHECKING:
    from scripts.review import ReviewRecord

ACTIVE = "docs/tickets"
ARCHIVE = "docs/archive/tickets"
EVIDENCE = f"{ACTIVE}/evidence"
TRANSITIONS = {"backlog": {"in-progress"}, "in-progress": {"verify", "done"}, "verify": {"done"}}


def _directory(root: Path, relative: str, *, create: bool = False) -> Path:
    folder = board_root(root)
    for part in Path(relative).parts:
        folder /= part
        if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
            raise WorkflowError("Ticket directories must be real directories")
        if create:
            folder.mkdir(exist_ok=True)
    return folder


@contextmanager
def _edit(root: Path, *, create: bool = False) -> Iterator[None]:
    """Serialize all local writes without adding a lock file to the checkout."""
    import fcntl

    require_orchestrator(root)
    index = _directory(root, ACTIVE, create=create)
    try:
        fd = os.open(index, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError as exc:
        raise WorkflowError("Ticket index is unavailable") from exc
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    except OSError as exc:
        raise WorkflowError("Ticket write failed") from exc
    finally:
        os.close(fd)


def _publish(path: Path, data: bytes, *, replace: bool = False) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".ticket-", delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            if replace:
                os.replace(temp, path)
            else:
                # Publishing through a new hard link fails atomically on any target collision.
                os.link(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def _matches(root: Path, ticket_id: str) -> list[Path]:
    if not schema.ID.fullmatch(ticket_id):
        raise WorkflowError("Invalid ticket ID")
    return [
        path
        for location in (*[f"{ACTIVE}/{status}" for status in schema.STATUSES], ARCHIVE)
        for path in _directory(root, location).glob(f"{ticket_id}-*.md")
    ]


def _get(root: Path, ticket_id: str) -> schema.Ticket:
    matches = _matches(root, ticket_id)
    if len(matches) != 1 or matches[0].parent == board_root(root) / ARCHIVE:
        raise WorkflowError("Expected exactly one active ticket")
    path = matches[0]
    board = board_root(root)
    return schema.parse(path, read_plain(board, path.relative_to(board).as_posix()).decode())


def register(root: Path, filename: str, text: str) -> Path:
    root = root.resolve()
    if not isinstance(filename, str) or not schema.FILENAME.fullmatch(filename):
        raise WorkflowError("Expected the new ticket filename")
    with _edit(root, create=True):
        path = board_root(root) / ACTIVE / "backlog" / filename
        new = schema.parse(path, text)
        if not {"commit", "parent", "release"} <= new.fields.keys():
            raise WorkflowError("Use the Kitshot template including parent, commit and release")
        if (
            new.fields.get("commit", "none") != "none"
            or new.fields.get("release", "none") != "none"
        ):
            raise WorkflowError("New tickets cannot already have a commit or release")
        if _matches(root, new.id):
            raise WorkflowError("Ticket ID already exists")
        if any((*new.automated.values(), *new.manual.values())):
            raise WorkflowError("A new ticket must leave all acceptance checks open")
        _directory(root, f"{ACTIVE}/backlog", create=True)
        _publish(path, new.text.encode())
    return path


def _state_file(root: Path, ticket: schema.Ticket) -> Path:
    return _directory(root, EVIDENCE) / (ticket.id + ".json")


def _state(root: Path, ticket: schema.Ticket) -> dict[str, Any]:
    path = _state_file(root, ticket)
    try:
        board = board_root(root)
        state = json.loads(read_plain(board, path.relative_to(board).as_posix()))
    except (OSError, ValueError) as exc:
        raise WorkflowError("No readable starting tree and evidence for this ticket") from exc
    if not isinstance(state, dict) or state.get("version") != 1 or state.get("ticket") != ticket.id:
        raise WorkflowError("Invalid workflow evidence")
    return state


def _save(root: Path, ticket: schema.Ticket, state: dict, *, replace: bool = True) -> None:
    _directory(root, EVIDENCE, create=True)
    _publish(_state_file(root, ticket), canonical(state) + b"\n", replace=replace)


def start(
    root: Path,
    ticket_id: str,
    *,
    scope: list[str] | tuple[str, ...],
    waves: list[dict],
    original: str | None = None,
    participants: tuple[str, ...] | list[str] = (),
    digest_only: tuple[str, ...] | list[str] = (),
) -> Path:
    """Capture a ticket's original body and starting tree once, before implementation."""
    root = root.resolve()
    with _edit(root):
        ticket = _get(root, ticket_id)
        if ticket.status != "in-progress":
            raise WorkflowError("Move the ticket into progress before capturing its starting tree")
        if _state_file(root, ticket).exists():
            raise WorkflowError("Starting tree already captured")
        scopes = scope_paths(scope)
        digests = scope_paths(digest_only) if digest_only else ()
        if any(not any(within(path, base) for base in scopes) for path in digests):
            raise WorkflowError("Digest-only path is outside the ticket source scope")
        original_ticket = (
            schema.parse(root / ACTIVE / "backlog" / ticket.path.name, original)
            if original is not None
            else schema.parse(
                root / ACTIVE / "backlog" / ticket.path.name,
                ticket.transition_text("backlog", set()),
            )
        )
        if original_ticket.content() != ticket.content():
            raise WorkflowError("Original ticket does not match current requirements")
        ensure_safe(original_ticket.text)
        normalized_waves = schema.waves_for(waves, scopes, set(ticket.automated))
        participant_ids = sorted(
            {schema.label(identity) for identity in participants}
            | {task["owner"] for wave in normalized_waves for task in wave["tasks"]}
        )
        baseline = capture(root, scopes, digests)
        state = {
            "version": 1,
            "ticket": ticket.id,
            "scope": list(scopes),
            "digest_only": list(digests),
            "original": original_ticket.text,
            "original_status": original_ticket.status,
            "baseline": baseline,
            "starting_tree": sha256(canonical(baseline)),
            "waves": normalized_waves,
            "participants": participant_ids,
            "checks": {},
            "reviews": [],
            "manual": {},
        }
        _save(root, ticket, state, replace=False)
        return _state_file(root, ticket)


def _phase_key(wave: str | None) -> str:
    return f"wave/{wave}" if wave is not None else "final"


def _wave(state: dict, wave_id: str) -> dict:
    for wave in state["waves"]:
        if wave["id"] == wave_id:
            return wave
    raise WorkflowError("Unknown integrated wave")


def _ancestors(state: dict, wave_id: str) -> set[str]:
    wave = _wave(state, wave_id)
    return {dep for parent in wave["depends_on"] for dep in ({parent} | _ancestors(state, parent))}


def _dependencies(state: dict, wave: str | None) -> set[str]:
    return _ancestors(state, wave) if wave is not None else {item["id"] for item in state["waves"]}


def _dependency_hash(state: dict, wave: str | None) -> str:
    fingerprints = {}
    for dependency in sorted(_dependencies(state, wave)):
        key = _phase_key(dependency)
        latest = next((item for item in reversed(state["reviews"]) if item["phase"] == key), None)
        fingerprints[dependency] = {"review": latest, "checks": state["checks"].get(key)}
    return sha256(canonical(fingerprints))


def _phase_requirements(ticket: schema.Ticket, state: dict, wave_id: str | None) -> tuple[set, set]:
    if wave_id is None:
        return (
            set(ticket.automated),
            {name for wave in state["waves"] for name in wave["required_checks"]},
        )
    wave = _wave(state, wave_id)
    return {ac for task in wave["tasks"] for ac in task["acs"]}, set(wave["required_checks"])


def _original_ticket(ticket: schema.Ticket, state: dict) -> schema.Ticket:
    location = ticket.path.parent.parent / state["original_status"] / ticket.path.name
    return schema.parse(location, state["original"])


def _material(root: Path, ticket: schema.Ticket, state: dict, wave: str | None) -> dict:
    if sha256(canonical(state["baseline"])) != state["starting_tree"]:
        raise WorkflowError("Starting tree no longer matches its fingerprint")
    paths = tuple(state["scope"])
    if wave is not None:
        included = {wave} | _ancestors(state, wave)
        paths = scope_paths(
            path
            for item in state["waves"]
            if item["id"] in included
            for task in item["tasks"]
            for path in task["scope"]
        )
    baseline = {
        path: value
        for path, value in state["baseline"].items()
        if any(within(path, scope) for scope in paths)
    }
    now = capture(root, paths, tuple(state["digest_only"]))
    changes = delta(baseline, now)
    original = _original_ticket(ticket, state)
    before_ticket, after_ticket = original.content(), ticket.content()
    ensure_safe(after_ticket)
    if before_ticket != after_ticket:
        old = {
            "mode": "file",
            "text": before_ticket,
            "sha256": sha256(before_ticket.encode()),
            "size": len(before_ticket.encode()),
        }
        new = {
            "mode": "file",
            "text": after_ticket,
            "sha256": sha256(after_ticket.encode()),
            "size": len(after_ticket.encode()),
        }
        changes.extend(delta({ticket.path.name: old}, {ticket.path.name: new}))
    fingerprint = {
        "ticket": ticket.id,
        "start": state["starting_tree"],
        "scope": paths,
        "original_ticket": sha256(before_ticket.encode()),
        "current_ticket": sha256(after_ticket.encode()),
        "wave": wave,
        "changes": changes,
    }
    tracked_files = {
        path: {"mode": value["mode"], "sha256": value["sha256"]}
        for path, value in sorted(now.items())
        if not within(path, "docs")
    }
    return {
        "change_hash": sha256(canonical(fingerprint)),
        "diff": changes,
        "tracked_files": tracked_files,
    }


def change_hash(root: Path, ticket_id: str, *, wave: str | None = None) -> str:
    root = root.resolve()
    ticket = _get(root, ticket_id)
    return _material(root, ticket, _state(root, ticket), wave)["change_hash"]


def _require_active(ticket: schema.Ticket) -> None:
    if ticket.status not in {"in-progress", "verify"}:
        raise WorkflowError("Only active tickets accept workflow evidence")


def _passing_checks(
    root: Path, ticket: schema.Ticket, state: dict, wave: str | None, change: str
) -> dict:
    acs, required = _phase_requirements(ticket, state, wave)
    record = state["checks"].get(_phase_key(wave), {})
    raw = record.get("checks")
    if (
        record.get("change_hash") != change
        or record.get("dependencies") != _dependency_hash(state, wave)
        or not raw
    ):
        raise WorkflowError("Fresh integrated check evidence is required")
    checks = schema.checks_for(raw, acs, root)
    if not schema.checks_pass(checks, required, acs):
        raise WorkflowError("Required integrated checks or ACs did not pass")
    return record


def _require_reviews(
    root: Path, ticket: schema.Ticket, state: dict, waves: set[str | None]
) -> None:
    from scripts import review

    for wave in sorted(waves, key=lambda name: name or ""):
        material = _material(root, ticket, state, wave)
        check_record = _passing_checks(root, ticket, state, wave, material["change_hash"])
        phase = _phase_key(wave)
        latest = next(
            (
                item
                for item in reversed(state["reviews"])
                if item["phase"] == phase
                and item["change_hash"] == material["change_hash"]
                and item["checks_hash"] == sha256(canonical(check_record))
            ),
            None,
        )
        acs, _ = _phase_requirements(ticket, state, wave)
        if (
            latest is None
            or latest["status"] != "PASS"
            or not _independent(state, latest["session"], earlier=latest)
            or review.validated_response(
                latest["response"],
                latest["reviewer"],
                latest["session"],
                latest["change_hash"],
                acs,
            )
            != "PASS"
        ):
            raise WorkflowError(f"Fresh independent PASS required for {phase}")


def _independent(state: dict, session: str, *, earlier: dict | None = None) -> bool:
    if session in state["participants"]:
        return False
    for record in state["reviews"]:
        if record is earlier:
            break
        if record["session"] == session:
            return False
    return True


def record_checks(
    root: Path, ticket_id: str, *, checks: list[dict], wave: str | None = None
) -> None:
    root = root.resolve()
    with _edit(root):
        ticket = _get(root, ticket_id)
        _require_active(ticket)
        state = _state(root, ticket)
        dependencies = _dependencies(state, wave)
        _require_reviews(root, ticket, state, dependencies)
        acs, _ = _phase_requirements(ticket, state, wave)
        material = _material(root, ticket, state, wave)
        state["checks"][_phase_key(wave)] = {
            "change_hash": material["change_hash"],
            "checks": schema.checks_for(checks, acs, root),
            "dependencies": _dependency_hash(state, wave),
            "sequence": state["checks"].get(_phase_key(wave), {}).get("sequence", 0) + 1,
            "tracked_files": material["tracked_files"],
        }
        _save(root, ticket, state)


def review_inputs(root: Path, ticket_id: str, wave: str | None, session: str) -> dict:
    """Prepare one coherent view for a named request and its check fingerprint."""
    root = root.resolve()
    ticket = _get(root, ticket_id)
    _require_active(ticket)
    state = _state(root, ticket)
    if not _independent(state, session):
        raise WorkflowError("Reviewer session has already participated in the ticket")
    dependencies = _dependencies(state, wave)
    _require_reviews(root, ticket, state, dependencies)
    material = _material(root, ticket, state, wave)
    checks = _passing_checks(root, ticket, state, wave, material["change_hash"])
    acs, _ = _phase_requirements(ticket, state, wave)
    return {
        **material,
        "original_ticket": _original_ticket(ticket, state).review_text(),
        "wave_acs": schema.descriptions(ticket, acs),
        "required_acs": sorted(acs),
        "checks_hash": sha256(canonical(checks)),
        "checks": checks["checks"],
    }


def record_review(root: Path, ticket_id: str, record: ReviewRecord) -> None:
    from scripts import review

    root = root.resolve()
    with _edit(root):
        ticket = _get(root, ticket_id)
        if record.request.ticket_id != ticket_id or record.request.kind not in {"wave", "final"}:
            raise WorkflowError("Review does not belong to this ticket")
        request = review.ticket_request(
            root,
            ticket_id,
            kind=record.request.kind,
            reviewer=record.request.reviewer,
            session=record.request.session,
            wave=record.request.wave,
        )
        if request != record.request:
            raise WorkflowError("Review request is stale")
        verified = review.evaluate(request, record.response)
        state = _state(root, ticket)
        state["reviews"].append(
            {
                "phase": _phase_key(request.wave),
                "reviewer": request.reviewer,
                "session": request.session,
                "change_hash": request.change_hash,
                "checks_hash": request.checks_hash,
                "status": verified.status,
                "response": verified.response,
                "reason": verified.reason if record.response is not None else record.reason,
            }
        )
        _save(root, ticket, state)


def _git_bytes(root: Path, *args: str, stdin: bytes | None = None) -> bytes:
    from scripts.worktree import _GIT_CONTEXT

    env = {key: value for key, value in os.environ.items() if key not in _GIT_CONTEXT}
    result = subprocess.run(
        ["git", "--no-optional-locks", "-C", str(root), *args],
        input=stdin,
        env=env,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip() or f"git {args[0]} failed"
        raise WorkflowError(detail)
    return result.stdout


def _verify_commit_on_main(root: Path, commit: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{7,40}", commit):
        raise WorkflowError("Invalid landing commit")
    if not (root / ".git").exists():
        return commit
    from scripts.worktree import _git

    resolved = _git(root, "rev-parse", "--verify", f"{commit}^{{commit}}").stdout.strip()
    if _git(root, "merge-base", "--is-ancestor", resolved, "main", check=False).returncode:
        raise WorkflowError("The landing SHA must exist on main")
    return resolved


def _git_tracked_digests(
    root: Path, commit: str, scopes: tuple[str, ...]
) -> dict[str, dict[str, str]]:
    tracked_scopes = [path for path in scopes if not within(path, "docs")]
    if not tracked_scopes:
        return {}
    raw = _git_bytes(root, "ls-tree", "-r", "-z", commit, "--", *tracked_scopes)
    entries: list[tuple[str, str, str]] = []
    for record in raw.split(b"\0"):
        if not record:
            continue
        meta, sep, path_bytes = record.partition(b"\t")
        if not sep:
            continue
        mode, kind, oid = meta.decode("ascii").split(" ")
        path = path_bytes.decode("utf-8")
        if within(path, "docs") or excluded(path):
            continue
        if mode == "120000":
            raise WorkflowError("Unsafe link in source scope")
        if kind != "blob":
            continue
        entries.append((path, "executable" if mode == "100755" else "file", oid))
    if not entries:
        return {}
    batch_in = "\n".join(oid for _, _, oid in entries).encode("ascii") + b"\n"
    batch_out = _git_bytes(root, "cat-file", "--batch", stdin=batch_in)
    digests: dict[str, dict[str, str]] = {}
    pos = 0
    for path, mode, _ in entries:
        header_end = batch_out.index(b"\n", pos)
        header = batch_out[pos:header_end].decode("ascii").split(" ")
        if len(header) != 3 or header[1] != "blob":
            raise WorkflowError("Unable to read reviewed blob from Git commit")
        size = int(header[2])
        start = header_end + 1
        blob = batch_out[start : start + size]
        pos = start + size + 1
        digests[path] = {"mode": mode, "sha256": hashlib.sha256(blob).hexdigest()}
    return dict(sorted(digests.items()))


def _require_clean_tracked_scope(root: Path, scopes: tuple[str, ...]) -> None:
    tracked_scopes = [path for path in scopes if not within(path, "docs")]
    if not tracked_scopes:
        return
    raw = _git_bytes(
        root, "status", "--porcelain", "-z", "--untracked-files=all", "--", *tracked_scopes
    )
    parts = raw.split(b"\0")
    i = 0
    while i < len(parts):
        entry = parts[i]
        i += 1
        if not entry or len(entry) < 4:
            continue
        status = entry[:2].decode("ascii", errors="replace")
        path = entry[3:].decode("utf-8", errors="replace")
        paths = [path]
        if ("R" in status or "C" in status) and i < len(parts):
            paths.append(parts[i].decode("utf-8", errors="replace"))
            i += 1
        if any(not within(item, "docs") and not excluded(item) for item in paths):
            raise WorkflowError("Scoped tracked files have uncommitted changes")


def _verified_recorded_chain(root: Path, ticket: schema.Ticket, state: dict) -> str:
    from scripts import review

    if sha256(canonical(state["baseline"])) != state["starting_tree"]:
        raise WorkflowError("Starting tree no longer matches its fingerprint")
    if _original_ticket(ticket, state).content() != ticket.content():
        raise WorkflowError("Ticket requirements changed after review")
    for wave in [item["id"] for item in state["waves"]] + [None]:
        phase = _phase_key(wave)
        acs, required = _phase_requirements(ticket, state, wave)
        check_record = state["checks"].get(phase, {})
        raw = check_record.get("checks")
        if check_record.get("dependencies") != _dependency_hash(state, wave) or not raw:
            raise WorkflowError(f"Fresh integrated check evidence is required for {phase}")
        checks = schema.checks_for(raw, acs, root)
        if not schema.checks_pass(checks, required, acs):
            raise WorkflowError(f"Required integrated checks or ACs did not pass for {phase}")
        latest = next((item for item in reversed(state["reviews"]) if item["phase"] == phase), None)
        if (
            latest is None
            or latest["status"] != "PASS"
            or latest["change_hash"] != check_record.get("change_hash")
            or latest["checks_hash"] != sha256(canonical(check_record))
            or not _independent(state, latest["session"], earlier=latest)
            or review.validated_response(
                latest["response"],
                latest["reviewer"],
                latest["session"],
                latest["change_hash"],
                acs,
            )
            != "PASS"
        ):
            raise WorkflowError(f"Fresh independent PASS required for {phase}")
    return state["checks"]["final"]["change_hash"]


def _verified_landed_hash(
    root: Path, ticket: schema.Ticket, state: dict, commit: str | None
) -> str | None:
    effective = commit or ticket.fields.get("commit", "none")
    if not (root / ".git").exists() or effective == "none":
        return None
    from scripts.worktree import _git

    resolved = _verify_commit_on_main(root, effective)
    scopes = tuple(state["scope"])
    _require_clean_tracked_scope(root, scopes)
    sealed_hash = _verified_recorded_chain(root, ticket, state)
    final_check = state["checks"]["final"]
    parents = _git(root, "rev-list", "--parents", "-n", "1", resolved).stdout.strip().split()[1:]

    if "tracked_files" in final_check:
        expected = final_check["tracked_files"]
        if not expected and ticket.status != "verify":
            return None
        candidates = [resolved, *parents] if len(parents) > 1 else [resolved]
        if not any(_git_tracked_digests(root, sha, scopes) == expected for sha in candidates):
            raise WorkflowError("Landing commit does not match reviewed tracked files")
        return sealed_hash

    if ticket.status == "verify":
        recorded_commit = ticket.fields.get("commit", "none")
        if recorded_commit != "none" and _verify_commit_on_main(root, recorded_commit) != resolved:
            raise WorkflowError("Landing commit disagrees with recorded verify commit")
        return sealed_hash

    tracked_scopes = [path for path in scopes if not within(path, "docs")]
    if tracked_scopes:
        baseline_tracked = {
            path: {"mode": value["mode"], "sha256": value["sha256"]}
            for path, value in sorted(state["baseline"].items())
            if not within(path, "docs")
        }
        if _git_tracked_digests(root, resolved, scopes) == baseline_tracked:
            raise WorkflowError("Landing commit contains no scoped tracked changes")
    main_head = _git(root, "rev-parse", "main").stdout.strip()
    ev_mtime = _state_file(root, ticket).stat().st_mtime
    board = board_root(root)
    docs_drifted = any(
        (board / path).exists() and (board / path).stat().st_mtime > ev_mtime
        for path in scopes
        if within(path, "docs")
    )
    if resolved == main_head and len(parents) <= 1 and not docs_drifted:
        return None
    return sealed_hash


def _manual_change_hash(root: Path, ticket: schema.Ticket, state: dict) -> str:
    live = _material(root, ticket, state, None)["change_hash"]
    try:
        _require_reviews(root, ticket, state, {item["id"] for item in state["waves"]} | {None})
        return live
    except WorkflowError:
        if ticket.status == "verify":
            sealed = _verified_landed_hash(root, ticket, state, None)
            if sealed is not None:
                return sealed
        return live


def record_manual(
    root: Path, ticket_id: str, ac: str, *, evidence: str, waived_by: str | None = None
) -> None:
    root = root.resolve()
    with _edit(root):
        ticket = _get(root, ticket_id)
        _require_active(ticket)
        if ac not in ticket.manual:
            raise WorkflowError("Unknown manual or live acceptance criterion")
        state = _state(root, ticket)
        state["manual"][ac] = {
            "change_hash": _manual_change_hash(root, ticket, state),
            "evidence": schema.label(evidence),
            "waived_by": schema.label(waived_by) if waived_by is not None else None,
        }
        _save(root, ticket, state)


def _completion(
    root: Path, ticket: schema.Ticket, status: str, *, commit: str | None = None
) -> set[str]:
    state = _state(root, ticket)
    try:
        _require_reviews(root, ticket, state, {item["id"] for item in state["waves"]} | {None})
        change = _material(root, ticket, state, None)["change_hash"]
    except WorkflowError:
        sealed = _verified_landed_hash(root, ticket, state, commit)
        if sealed is None:
            raise
        change = sealed
    manual = {
        ac
        for ac in ticket.manual
        if (record := state["manual"].get(ac, {})).get("change_hash") == change
        and record.get("evidence")
    }
    pending = set(ticket.manual) - manual
    if status == "done" and pending:
        raise WorkflowError("Manual or live acceptance evidence is outstanding")
    if status == "verify" and not pending:
        raise WorkflowError("Go directly to done when no manual or live acceptance remains")
    return set(ticket.automated) | manual


def move(root: Path, ticket_id: str, status: str, *, commit: str | None = None) -> Path:
    root = root.resolve()
    with _edit(root):
        ticket = _get(root, ticket_id)
        if ticket.path.parent == root / ARCHIVE or status not in TRANSITIONS.get(
            ticket.status, set()
        ):
            raise WorkflowError("Invalid ticket status transition")
        folder = _directory(root, f"{ACTIVE}/{status}")
        target = folder / ticket.path.name
        if target.exists() or target.is_symlink():
            raise WorkflowError("Ticket destination already exists")
        checked = (
            _completion(root, ticket, status, commit=commit)
            if status in {"verify", "done"}
            else set()
        )
        content = ticket.transition_text(status, checked)
        if commit:
            if status not in {"verify", "done"}:
                raise WorkflowError("A landing commit only applies to verify or done")
            _verify_commit_on_main(root, commit)
            content = re.sub(r"(?m)^commit: [^\n]+", f"commit: {commit}", content, count=1)
        if (
            status in {"verify", "done"}
            and ticket.fields.get("commit", "none") == "none"
            and not commit
        ):
            raise WorkflowError("Supply the actual landing SHA with --commit")
        schema.parse(target, content)
        existing_folder = folder.exists()
        if not existing_folder:
            folder.mkdir()
        try:
            _publish(target, content.encode())
            try:
                ticket.path.unlink()
            except OSError:
                target.unlink()
                raise
        except OSError:
            if not existing_folder and not any(folder.iterdir()):
                folder.rmdir()
            raise
        return target
