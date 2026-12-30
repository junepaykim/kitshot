"""Prepare read-only cross-review requests and validate named review responses."""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import ticket_evidence as tickets
from scripts.review_inputs import (
    MAX_REQUEST_BYTES,
    WorkflowError,
    board_root,
    canonical,
    ensure_safe,
    excluded,
    read_plain,
    relative,
    sha256,
)
from scripts.ticket_schema import label

MAX_RESPONSE_BYTES = 1024 * 1024


def unique_keys(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError
        result[key] = value
    return result


@dataclass(frozen=True)
class Request:
    kind: str
    reviewer: str
    session: str
    change_hash: str
    payload: bytes
    ticket_id: str | None = None
    wave: str | None = None
    checks_hash: str | None = None
    required_acs: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReviewRecord:
    request: Request
    status: str
    response: dict | None = None
    reason: str | None = None


def _inspect(value: Any) -> None:
    if isinstance(value, str):
        ensure_safe(value)
    elif isinstance(value, dict):
        for key, child in value.items():
            ensure_safe(key)
            _inspect(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _inspect(child)


def _reviewer(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-z][a-z0-9-]*", value):
        raise WorkflowError("Specify the named reviewer")
    return value


def _request(
    kind: str, reviewer: str, session: str, change: str, inputs: dict, **metadata: Any
) -> Request:
    _reviewer(reviewer)
    label(session)
    body = {
        "kind": kind,
        "reviewer": reviewer,
        "session": session,
        "change_hash": change,
        "inputs": inputs,
    }
    if checks_hash := metadata.get("checks_hash"):
        body["checks_hash"] = checks_hash
    _inspect(body)
    payload = canonical(body)
    if len(payload) > MAX_REQUEST_BYTES:
        raise WorkflowError("Review request exceeds the permitted size")
    return Request(kind, reviewer, session, change, payload, **metadata)


def design_request(
    root: Path, document: str | Path, question: str, *, reviewer: str, session: str
) -> Request:
    root = root.resolve()
    path = relative(str(document))
    if excluded(path):
        raise WorkflowError("Design document is outside the permitted review inputs")
    try:
        text = read_plain(board_root(root) if path.startswith("docs/") else root, path).decode()
    except (OSError, UnicodeError) as exc:
        raise WorkflowError("Cannot safely read the design document") from exc
    inputs = {"document": {"path": path, "text": text}, "question": label(question)}
    return _request("design", reviewer, session, sha256(canonical(inputs)), inputs)


def ticket_request(
    root: Path,
    ticket_id: str,
    *,
    kind: str,
    reviewer: str,
    session: str,
    wave: str | None = None,
) -> Request:
    if kind not in {"wave", "final"} or ((kind == "wave") != bool(wave)):
        raise WorkflowError("A wave is required for wave reviews only")
    material = tickets.review_inputs(root, ticket_id, wave, session)
    inputs: dict = {"diff": material["diff"], "checks": material["checks"]}
    if kind == "wave":
        inputs["acs"] = material["wave_acs"]
    else:
        inputs["original_ticket"] = material["original_ticket"]
    return _request(
        kind,
        reviewer,
        session,
        material["change_hash"],
        inputs,
        ticket_id=ticket_id,
        wave=wave,
        checks_hash=material["checks_hash"],
        required_acs=tuple(material["required_acs"]),
    )


def _nonempty(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validated_response(
    item: Any, reviewer: str, session: str, change_hash: str, acs: set[str]
) -> str:
    if not isinstance(item, dict):
        return "UNVERIFIED"
    if (
        item.get("reviewer") != reviewer
        or item.get("session") != session
        or item.get("change_hash") != change_hash
    ):
        return "UNVERIFIED"
    verdict = item.get("verdict")
    evidence = item.get("evidence")
    allowed = {
        "reviewer",
        "session",
        "change_hash",
        "verdict",
        "evidence",
        "gaps",
        "regressions",
        "weakened_tests",
        "unknowns",
        "style",
        "blockers",
    }
    if (
        not set(item) <= allowed
        or verdict not in ("PASS", "BLOCKER")
        or not isinstance(evidence, dict)
        or any(not _nonempty(key) or not _nonempty(value) for key, value in evidence.items())
        or (acs and not set(evidence) <= acs)
    ):
        return "UNVERIFIED"
    findings = ("gaps", "regressions", "weakened_tests", "unknowns")
    for key in (*findings, "style"):
        values = item.get(key, [] if key == "style" else None)
        if not isinstance(values, list) or not all(_nonempty(value) for value in values):
            return "UNVERIFIED"
    blockers = item.get("blockers", [])
    if not isinstance(blockers, list):
        return "UNVERIFIED"
    if verdict == "PASS":
        if (
            not evidence
            or not acs <= set(evidence)
            or blockers
            or any(item[key] for key in findings[:3])
        ):
            return "UNVERIFIED"
        return "PASS"
    if blockers and all(
        isinstance(blocker, dict)
        and set(blocker) == {"impact", "required_fix"}
        and _nonempty(blocker["impact"])
        and _nonempty(blocker["required_fix"])
        for blocker in blockers
    ):
        return "BLOCKER"
    return "UNVERIFIED"


def evaluate(request: Request, response: bytes | str | dict | None) -> ReviewRecord:
    if response is None or response == b"" or response == "":
        return ReviewRecord(request, "UNVERIFIED", reason="No response")
    try:
        if isinstance(response, dict):
            response = canonical(response)
        if len(response) > MAX_RESPONSE_BYTES:
            raise ValueError
        item = json.loads(response, object_pairs_hook=unique_keys)
        if not isinstance(item, dict):
            raise TypeError
        _inspect(item)
    except (ValueError, TypeError, RecursionError):
        return ReviewRecord(request, "UNVERIFIED", reason="Malformed or unsafe response")
    status = validated_response(
        item, request.reviewer, request.session, request.change_hash, set(request.required_acs)
    )
    reason = (
        "Response identity, verdict, or evidence does not match the request"
        if status == "UNVERIFIED"
        else None
    )
    return ReviewRecord(request, status, item, reason)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--reviewer", required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--response", type=Path)
    commands = parser.add_subparsers(dest="kind", required=True)
    design = commands.add_parser("design")
    design.add_argument("document")
    design.add_argument("question")
    wave = commands.add_parser("wave")
    wave.add_argument("id")
    wave.add_argument("wave")
    final = commands.add_parser("final")
    final.add_argument("id")
    args = parser.parse_args(argv)
    try:
        options = {"reviewer": args.reviewer, "session": args.session}
        if args.kind == "design":
            request = design_request(args.root, args.document, args.question, **options)
        else:
            request = ticket_request(
                args.root, args.id, kind=args.kind, wave=getattr(args, "wave", None), **options
            )
        if args.response is None:
            print(request.payload.decode())
        else:
            record = evaluate(request, args.response.read_bytes())
            print(
                json.dumps(
                    {"status": record.status, "reason": record.reason, "response": record.response}
                )
            )
            return 0 if record.status == "PASS" else 1
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
