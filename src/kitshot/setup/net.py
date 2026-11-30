"""Release downloads and pyproject.toml versions for `native_wheel` and `update`.

Standard library only: the update in place imports this before it replaces any file.
"""

from __future__ import annotations

import tomllib
import urllib.request
from collections.abc import Mapping
from pathlib import Path

USER_AGENT = "kitshot"
"""The only header that says anything: the program's name, not its version or the PC's."""


def download_capped(
    url: str,
    dest: Path,
    max_bytes: int,
    error: type[Exception],
    too_large: str,
    *,
    timeout: float,
    headers: Mapping[str, str] | None = None,
) -> None:
    """Stream `url` into `dest`. More than `max_bytes` raises `error(too_large)`; urllib's
    OSErrors (no network, an error status, a timeout) raise `error` too. Sends `headers`, by
    default the generic User-Agent alone. A partial `dest` is left to the caller."""
    sent = dict(headers) if headers is not None else {"User-Agent": USER_AGENT}
    request = urllib.request.Request(url, headers=sent)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response, dest.open("wb") as f:
            total = 0
            while block := response.read(1 << 16):
                total += len(block)
                if total > max_bytes:
                    raise error(too_large)
                f.write(block)
    except OSError as exc:
        raise error(f"could not download {url}: {exc}") from exc


def project_version(
    pyproject_text: str,
    error: type[Exception],
    source: str = "pyproject.toml",
    *,
    errors: tuple[type[Exception], ...] = (tomllib.TOMLDecodeError, KeyError, TypeError),
) -> str:
    """The `[project]` version in a pyproject.toml's text; `errors` raise `error` instead."""
    try:
        return str(tomllib.loads(pyproject_text)["project"]["version"])
    except errors as exc:
        raise error(f"{source} has no project version: {exc}") from exc
