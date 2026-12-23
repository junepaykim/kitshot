"""Opt-in text reports. Only the snapshot shown in the dialog can accompany a submission."""

from __future__ import annotations

import http.client
import json
import re
from urllib.parse import urlsplit

import kitshot
from kitshot.runtime import report
from kitshot.runtime.logging import LOG_FILE
from kitshot.setup import net

MAX_BYTES = 64 * 1024
CATEGORIES = {"setup", "sync", "render", "plugin", "ui", "other"}
_CONTROLS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_CREDENTIAL = re.compile(
    r"(?i)\b(authorization|cookie|(?:access[_-]?)?token|api[_-]?key|password|secret)"
    r"""["']?\s*[:=]\s*[^\r\n]*|\b(?:github_pat_|gh[pousr]_|hf_)[\w-]{12,}"""
)


def _fit(text: str, budget: int) -> str:
    """Keep both ends within a JSON byte budget, without splitting Unicode characters."""
    if len(json.dumps(text, ensure_ascii=False).encode()) <= budget:
        return text
    # Worst case for a cleaned character is four bytes. Prefer the most recent log lines.
    size = (budget - 100) // 4
    return text[: size // 3] + "\n[... truncated ...]\n" + text[-(size * 2 // 3) :]


def preview(facts: report.ReportFacts) -> str:
    """Add up to 100 recent disk lines, including failures from before a restart."""
    path = facts.settings.paths.data_dir / LOG_FILE
    tail = ""
    try:
        if path.is_file() and not path.is_symlink():
            with path.open("rb") as stream:
                start = max(0, stream.seek(0, 2) - MAX_BYTES)
                stream.seek(start)
                raw = stream.read(MAX_BYTES)
            if start:
                raw = raw.partition(b"\n")[2]
            tail = "\n".join(raw.decode("utf-8", "replace").splitlines()[-100:])
    except OSError:
        pass

    def clean(text: str) -> str:
        return (
            _CREDENTIAL.sub("[redacted]", _CONTROLS.sub("", text))
            .replace("\r\n", "\n")
            .replace("\r", "\n")
        )

    result = _fit(clean(report.build(facts)), 28000)
    if tail:
        result += "\nRecent Kitshot log:\n" + _fit(clean(report.redact(tail, facts.homes)), 12000)
    return result


def encode(data: object) -> bytes:
    if not isinstance(data, dict) or set(data) != {"category", "description", "contact", "report"}:
        raise ValueError
    if any(not isinstance(v, str) or _CONTROLS.search(v) for v in data.values()):
        raise ValueError
    if (
        data["category"] not in CATEGORIES
        or len(data["description"].strip()) < 5
        or len(data["description"]) > 4000
        or len(data["contact"]) > 200
        or "\n" in data["contact"]
        or "\r" in data["contact"]
        or not data["report"].startswith("Kitshot report, ")
    ):
        raise ValueError
    payload = {"schema": 1, "app_version": str(kitshot.__version__), **data}
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()


def send(url: str, body: bytes) -> tuple[int, str]:
    """One verified HTTPS request. Never follow a redirect or echo upstream errors."""
    try:
        target = urlsplit(url)
        if (
            target.scheme != "https"
            or not target.hostname
            or target.username is not None
            or target.query
            or target.fragment
            or target.path != "/reports"
        ):
            return 503, ""
        conn = http.client.HTTPSConnection(
            target.hostname, target.port, timeout=15, context=net.ssl_context()
        )
        try:
            conn.request(
                "POST",
                target.path,
                body,
                {"Content-Type": "application/json", "User-Agent": net.USER_AGENT},
            )
            response = conn.getresponse()
            if response.status in (413, 429, 503):
                return response.status, ""
            if response.status == 201:
                result = json.loads(response.read(1024))
                if isinstance(result, dict) and result.get("ok") is True:
                    ref = result.get("ref")
                    if isinstance(ref, str) and re.fullmatch(r"R-[1-9][0-9]{0,15}", ref):
                        return 201, ref
        finally:
            conn.close()
    except (OSError, ValueError, http.client.HTTPException, RecursionError):
        pass
    return 502, ""
