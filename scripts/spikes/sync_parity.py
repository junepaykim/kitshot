"""Private, field-addressable result digests for the local sync benchmark.

Only trusted dataclass field names are exposed. Mapping keys, set members, sequence
positions and all values enter length-delimited hashes. Unordered containers use a
canonical key order; lists and tuples retain order. No raw rows are retained in reports.
Snapshot fields marked compare=False (including domestic) are deliberately included.
Callers normalize documented run-specific DB timestamps/paths before passing rows.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from datetime import date, datetime
from enum import Enum
from typing import Any

SECTIONS = ("snapshot", "database", "queue", "sync_counts", "warnings", "pack")
HEX = re.compile("[0-9a-f]{64}")


def _unit(tag: bytes, value: bytes = b"") -> bytes:
    return tag + len(value).to_bytes(8, "big") + value


def _scalar(value: Any) -> bytes:
    if value is None:
        return b"N"
    if isinstance(value, Enum):
        return _unit(b"E", type(value).__qualname__.encode()) + _scalar(value.value)
    if isinstance(value, bool):
        return b"T" if value else b"F"
    if isinstance(value, int):
        return _unit(b"I", str(value).encode())
    if isinstance(value, float) and math.isfinite(value):
        return _unit(b"D", value.hex().encode())
    if isinstance(value, str):
        return _unit(b"S", value.encode())
    if isinstance(value, bytes):
        return _unit(b"B", value)
    if isinstance(value, date):
        return _unit(b"Z" if isinstance(value, datetime) else b"A", value.isoformat().encode())
    raise ValueError("unsupported parity value")


def _key(value: Any) -> bytes:
    if isinstance(value, tuple):
        return _unit(b"Q", b"".join(_key(v) for v in value))
    if isinstance(value, frozenset):
        return _unit(b"H", b"".join(sorted(_key(v) for v in value)))
    if is_dataclass(value):
        return _unit(
            b"C",
            b"".join(
                _unit(b"K", f.name.encode()) + _key(getattr(value, f.name)) for f in fields(value)
            ),
        )
    return _scalar(value)


def fingerprint(value: Any) -> dict[str, str]:
    """Stream independent field digests; memory scales with field count and largest map."""
    streams = {}

    def visit(obj: Any, path: str, location: bytes) -> None:
        h = streams.get(path)
        if h is None:
            h = streams[path] = hashlib.sha256()
        h.update(_unit(b"@", location))
        if is_dataclass(obj):
            h.update(_unit(b"C", type(obj).__qualname__.encode()))
            for f in fields(obj):
                visit(getattr(obj, f.name), path + "." + f.name, location)
        elif isinstance(obj, Mapping):
            h.update(_unit(b"M", str(len(obj)).encode()))
            for key, item in sorted(
                ((_key(k), v) for k, v in obj.items()), key=lambda pair: pair[0]
            ):
                h.update(_unit(b"K", key))
                visit(item, path, location + _unit(b"K", key))
        elif isinstance(obj, (set, frozenset)):
            h.update(
                _unit(
                    b"H" if isinstance(obj, frozenset) else b"h",
                    b"".join(sorted(_key(v) for v in obj)),
                )
            )
        elif isinstance(obj, (tuple, list)):
            h.update(_unit(b"Q" if isinstance(obj, tuple) else b"L", str(len(obj)).encode()))
            for i, item in enumerate(obj):
                visit(item, path, location + b"#" + i.to_bytes(8, "big"))
        else:
            h.update(_scalar(obj))

    visit(value, "$", b"")
    return {path: h.hexdigest() for path, h in sorted(streams.items())}


def _seal(digests: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(digests, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def result_digests(**sections: Any) -> dict[str, Any]:
    if set(sections) != set(SECTIONS):
        raise ValueError("incomplete result sections")
    digests = {name: fingerprint(sections[name]) for name in SECTIONS}
    return {"fields": digests, "seal": _seal(digests)}


def _checked(result: dict[str, Any]) -> dict[str, Any]:
    try:
        digests = result["fields"]
        if (
            set(digests) != set(SECTIONS)
            or result["seal"] != _seal(digests)
            or any(
                not isinstance(rows, dict)
                or "$" not in rows
                or not all(
                    re.fullmatch(r"\$(?:\.[a-z][a-z0-9_]*)*", k) and HEX.fullmatch(v)
                    for k, v in rows.items()
                )
                for rows in digests.values()
            )
        ):
            raise ValueError("incomplete result digests")
    except (KeyError, AttributeError, TypeError) as exc:
        raise ValueError("incomplete result digests") from exc
    return digests


def differences(left: dict[str, Any], right: dict[str, Any]) -> list[str]:
    a, b = _checked(left), _checked(right)
    return [
        name + field.removeprefix("$")
        for name in SECTIONS
        for field in sorted(set(a[name]) | set(b[name]))
        if a[name].get(field) != b[name].get(field)
    ]


def compare_reports(left: dict[str, Any], right: dict[str, Any]) -> list[str]:
    from sync_metrics import validate_report

    for report in (left, right):
        validate_report(report)
    if left["cases"] != right["cases"]:
        raise ValueError("unmatched benchmark scenarios")
    changed = []
    for a, b in zip(left["samples"], right["samples"], strict=True):
        for key in ("input", "baseline"):
            if a[key] != b[key]:
                raise ValueError("unmatched " + key)
        if a["counts"] != b["counts"]:
            changed.append(a["case"] + ".counts")
        try:
            changed.extend(
                a["case"] + "." + field for field in differences(a["result"], b["result"])
            )
        except KeyError as exc:
            raise ValueError("missing child result") from exc
    return changed
