"""Ticket helper for docs/tickets/ (rules: docs/tickets/README.md).

    register FILE / show ID             validate a new ticket or display an existing one
    start ID PLAN / hash ID              capture or fingerprint scoped work
    record-checks / record-review        bind passing checks and reviews to the current diff
    record-manual                        record manual acceptance or an explicit waiver
    next feat|bug|debt                   print the next free ID (scans the archive too)
    list [--all]                         board by lifecycle folder, open checks and warnings
    where ID                             print a ticket's path
    move ID STATUS [--commit SHA]        move to a lifecycle folder, update the frontmatter
                                         and repair links (STATUS: backlog, in-progress,
                                         verify, done, wontfix; wontfix goes to the archive)
    release VERSION                      archive every done/ ticket with release: VERSION
    fix-links                            repair links in docs/ to tickets that moved

Run with `uv run --no-sync python scripts/tickets.py ...`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.review_inputs import WorkflowError, board_root, canonical, require_orchestrator

SCRIPT_ROOT = Path(__file__).resolve().parent.parent


def default_checkout() -> Path:
    """Allow primary scripts in sibling worktrees without using another project's board."""
    cwd = Path.cwd()
    if (
        cwd != SCRIPT_ROOT
        and (cwd / ".git").exists()
        and board_root(cwd) == board_root(SCRIPT_ROOT)
    ):
        return cwd
    return SCRIPT_ROOT


ROOT = default_checkout()
DOCS = board_root(ROOT) / "docs"
TICKETS = DOCS / "tickets"
ARCHIVE = DOCS / "archive" / "tickets"
BOARD = ("backlog", "in-progress", "verify", "done")
STATUSES = (*BOARD, "wontfix")
PREFIXES = {"feat": "FEAT", "bug": "BUG", "debt": "DEBT"}
NAME = re.compile(r"^((FEAT|BUG|DEBT)-(\d+)(?:\.\d+)?)-.*\.md$")
LINK = re.compile(r"\]\(([^)\s#]+\.md)(#[^)\s]*)?\)")
OPEN_BOX = re.compile(r"\s*[-*] \[ \]")


def ticket_files() -> list[Path]:
    roots = [root for root in (TICKETS, ARCHIVE) if root.is_dir()]
    return sorted(p for root in roots for p in root.rglob("*.md") if NAME.match(p.name))


def ticket_id(path: Path) -> str:
    match = NAME.match(path.name)
    assert match
    return match.group(1)


def read(path: Path) -> str:
    return path.read_bytes().decode("utf-8").replace("\r\n", "\n")


def parse(path: Path) -> tuple[dict[str, str], str, dict[str, int]]:
    """Frontmatter fields, title and open acceptance checkboxes (auto / manual)."""
    text = read(path)
    meta: dict[str, str] = {}
    match = re.match(r"---\n(.*?)\n---\n", text, re.DOTALL)
    if match:
        for line in match.group(1).splitlines():
            key, sep, value = line.partition(":")
            if sep:
                meta[key.strip()] = value.split(" #")[0].strip()
        text = text[match.end() :]
    heading = next((line[2:] for line in text.splitlines() if line.startswith("# ")), path.stem)
    title = heading.split(":", 1)[-1].strip()
    counts = {"auto": 0, "manual": 0}
    in_criteria, bucket = False, "auto"
    for line in text.splitlines():
        if line.startswith("## "):
            in_criteria = line[3:].strip().lower().startswith("acceptance criteria")
            bucket = "auto"
        elif in_criteria and line.startswith("### "):
            bucket = "manual" if "manual" in line.lower() else "auto"
        elif in_criteria and OPEN_BOX.match(line):
            counts[bucket] += 1
    return meta, title, counts


def find(tid: str) -> Path:
    matches = [p for p in ticket_files() if ticket_id(p) == tid.upper()]
    if len(matches) != 1:
        found = ", ".join(str(p.relative_to(DOCS)) for p in matches) or "nothing"
        sys.exit(f"{tid}: expected one ticket, found {found}")
    return matches[0]


def set_fields(text: str, fields: dict[str, str]) -> str:
    if not text.startswith("---\n"):
        raise SystemExit("ticket has no frontmatter; add it first (docs/tickets/README.md)")
    end = text.index("\n---\n", 3)
    lines = text[4:end].split("\n")
    for key, value in fields.items():
        for i, line in enumerate(lines):
            if line.partition(":")[0].strip() == key:
                lines[i] = f"{key}: {value}"
                break
        else:
            lines.append(f"{key}: {value}")
    return "---\n" + "\n".join(lines) + text[end:]


def _legacy_in_progress_ready(root: Path, path: Path, status: str, commit: str | None) -> bool:
    """Allow pre-evidence in-progress tickets that already ticked all automated ACs and landed."""
    from scripts import ticket_schema
    from scripts.ticket_evidence import _verify_commit_on_main

    parsed = ticket_schema.parse(path, read(path))
    if not parsed.automated or not all(parsed.automated.values()):
        return False
    pending_manual = any(not done for done in parsed.manual.values())
    if (status == "verify" and not pending_manual) or (status == "done" and pending_manual):
        return False
    effective = commit or parsed.fields.get("commit", "none")
    if effective == "none":
        return False
    _verify_commit_on_main(root, effective)
    return True


def relocate(path: Path, dest_dir: Path, fields: dict[str, str]) -> Path:
    dest = dest_dir / path.name
    if dest != path and dest.exists():
        sys.exit(f"{dest.relative_to(DOCS)} already exists")
    path.write_bytes(set_fields(read(path), fields).encode("utf-8"))
    dest_dir.mkdir(parents=True, exist_ok=True)
    path.replace(dest)
    return dest


def fix_links() -> int:
    """Point relative links whose ticket file moved at its current location."""
    by_name = {p.name: p for p in ticket_files()}
    changed = 0
    for md in DOCS.rglob("*.md"):
        text = md.read_bytes().decode("utf-8")

        def repoint(match: re.Match[str], md: Path = md) -> str:
            target = match.group(1)
            name = target.rsplit("/", 1)[-1]
            if "://" in target or name not in by_name or (md.parent / target).exists():
                return match.group(0)
            new = os.path.relpath(by_name[name], md.parent).replace(os.sep, "/")
            return f"]({new}{match.group(2) or ''})"

        fixed = LINK.sub(repoint, text)
        if fixed != text:
            md.write_bytes(fixed.encode("utf-8"))
            changed += 1
    return changed


def cmd_list(show_all: bool) -> None:
    warnings: list[str] = []
    for status in (*BOARD, "archive") if show_all else BOARD:
        root = ARCHIVE if status == "archive" else TICKETS / status
        paths = sorted(p for p in root.glob("*.md") if NAME.match(p.name)) if root.is_dir() else []
        print(f"\n{status} ({len(paths)})")
        for path in paths:
            meta, title, counts = parse(path)
            tid = ticket_id(path)
            open_checks = f"open {counts['auto']} auto / {counts['manual']} manual"
            print(f"  {tid:<11} {meta.get('priority', '-'):<3} {open_checks:<24} {title}")
            if status == "archive":
                continue
            if meta.get("status") != status:
                warnings.append(f"{tid}: frontmatter status {meta.get('status')!r} in {status}/")
            if status in ("verify", "done") and meta.get("commit", "none") == "none":
                warnings.append(f"{tid}: {status} without a commit")
            if status == "verify" and counts["manual"] == 0:
                warnings.append(f"{tid}: no open manual checks left; move it to done")
    stray = [p for p in ticket_files() if p.parent.parent == TICKETS and p.parent.name not in BOARD]
    stray += [p for p in ticket_files() if p.parent == TICKETS]
    warnings += [f"{ticket_id(p)}: outside a lifecycle folder ({p.parent.name}/)" for p in stray]
    if warnings:
        print("\nwarnings")
        print("\n".join(f"  {line}" for line in warnings))


def main() -> int:
    global ROOT, DOCS, TICKETS, ARCHIVE
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=ROOT)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("next").add_argument("kind", choices=sorted(PREFIXES))
    sub.add_parser("list").add_argument("--all", action="store_true")
    sub.add_parser("where").add_argument("id")
    move = sub.add_parser("move")
    move.add_argument("id")
    move.add_argument("status", choices=STATUSES)
    move.add_argument("--commit")
    sub.add_parser("release").add_argument("version")
    sub.add_parser("fix-links")
    registration = sub.add_parser("register")
    registration.add_argument("file", type=Path)
    plan = sub.add_parser("start")
    plan.add_argument("id")
    plan.add_argument("plan", type=Path)
    fingerprint = sub.add_parser("hash")
    fingerprint.add_argument("id")
    fingerprint.add_argument("--wave")
    checks = sub.add_parser("record-checks")
    checks.add_argument("id")
    checks.add_argument("checks", type=Path)
    checks.add_argument("--wave")
    review_cmd = sub.add_parser("record-review")
    review_cmd.add_argument("id")
    review_cmd.add_argument("request", type=Path)
    review_cmd.add_argument("response", type=Path)
    review_cmd.add_argument("--wave")
    manual = sub.add_parser("record-manual")
    manual.add_argument("id")
    manual.add_argument("ac")
    manual.add_argument("evidence")
    manual.add_argument("--waived-by")
    sub.add_parser("show").add_argument("id")
    args = parser.parse_args()
    ROOT = args.root.resolve()
    DOCS = board_root(ROOT) / "docs"
    TICKETS = DOCS / "tickets"
    ARCHIVE = DOCS / "archive" / "tickets"
    if hasattr(args, "id"):
        args.id = args.id.upper()
    if args.command not in {"list", "next", "where", "show", "hash"}:
        require_orchestrator(ROOT)

    if args.command == "next":
        prefix = PREFIXES[args.kind]
        numbers = [
            int(m.group(3)) for p in ticket_files() if (m := NAME.match(p.name)) and m[2] == prefix
        ]
        print(f"{prefix}-{max(numbers, default=0) + 1:03d}")
    elif args.command == "list":
        cmd_list(args.all)
    elif args.command == "where":
        print(find(args.id).relative_to(DOCS.parent).as_posix())
    elif args.command == "show":
        print(read(find(args.id)))
    elif args.command == "move":
        fields = {"status": args.status} | ({"commit": args.commit} if args.commit else {})
        dest_dir = ARCHIVE if args.status == "wontfix" else TICKETS / args.status
        path = find(args.id)
        state = TICKETS / "evidence" / f"{args.id}.json"
        if args.status == "wontfix" or (args.status == "backlog" and not state.exists()):
            dest = relocate(path, dest_dir, fields)
        elif path.parent == TICKETS / "verify" and args.status == "done" and not state.exists():
            # Tickets already in manual verification before evidence tracking.
            dest = relocate(path, dest_dir, fields)
        elif (
            path.parent == TICKETS / "in-progress"
            and args.status in {"verify", "done"}
            and not state.exists()
            and _legacy_in_progress_ready(ROOT, path, args.status, args.commit)
        ):
            # Legacy pre-evidence tickets whose automated checks were already ticked and landed.
            dest = relocate(path, dest_dir, fields)
        else:
            from scripts import ticket_evidence

            dest = ticket_evidence.move(ROOT, args.id, args.status, commit=args.commit)
        print(f"{args.id.upper()} -> {dest.relative_to(DOCS.parent).as_posix()}")
        if args.status == "done" and (left := sum(parse(dest)[2].values())):
            print(f"note: {left} open check(s) remain; record the waiver in the ticket")
        print(f"links repaired in {fix_links()} file(s)")
    elif args.command == "release":
        done = sorted(p for p in (TICKETS / "done").glob("*.md") if NAME.match(p.name))
        for path in done:
            meta, title, _ = parse(path)
            relocate(path, ARCHIVE, {"release": args.version})
            print(f"  {ticket_id(path):<11} {meta.get('type', '-'):<5} {title}")
        print(f"{len(done)} ticket(s) archived as {args.version}; links repaired in {fix_links()}")
    elif args.command == "fix-links":
        print(f"links repaired in {fix_links()} file(s)")

    else:
        from scripts.ticket_evidence import (
            change_hash,
            record_checks,
            record_manual,
            record_review,
            register,
            start,
        )

        if args.command == "register":
            print(register(ROOT, args.file.name, args.file.read_text(encoding="utf-8")))
        elif args.command == "start":
            print(start(ROOT, args.id, **json.loads(args.plan.read_bytes())))
        elif args.command == "hash":
            print(change_hash(ROOT, args.id, wave=args.wave))
        elif args.command == "record-checks":
            record_checks(
                ROOT, args.id, wave=args.wave, checks=json.loads(args.checks.read_bytes())
            )
        elif args.command == "record-review":
            from scripts import review

            original = json.loads(args.request.read_bytes())
            request = review.ticket_request(
                ROOT,
                args.id,
                kind="wave" if args.wave else "final",
                reviewer=original["reviewer"],
                session=original["session"],
                wave=args.wave,
            )
            if canonical(original) != request.payload:
                raise WorkflowError("Review request is stale")
            record = review.evaluate(request, args.response.read_bytes())
            record_review(ROOT, args.id, record)
            print(json.dumps({"status": record.status, "reason": record.reason}))
            return 0 if record.status == "PASS" else 1
        elif args.command == "record-manual":
            record_manual(ROOT, args.id, args.ac, evidence=args.evidence, waived_by=args.waived_by)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, TypeError, KeyError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1)
