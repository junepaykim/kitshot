"""Release downloads, their TLS context and pyproject.toml versions for `native_wheel` and
`update`.

Standard library only, plus `truststore` and `certifi` when the venv has them: the update in
place imports this before it replaces any file, and runs without either package.
"""

from __future__ import annotations

import contextlib
import ssl
import tomllib
import urllib.request
from collections.abc import Mapping
from pathlib import Path

USER_AGENT = "kitshot"
"""The only header that says anything: the program's name, not its version or the PC's."""


def ssl_context() -> ssl.SSLContext:
    """The TLS context of every request to GitHub; it always checks the certificate and the
    host name.

    `truststore` first: on Windows it asks the system's own certificate check, as browsers
    do, which fetches a missing root or intermediate certificate and trusts the CAs that an
    antivirus or a company adds. Python's own context only reads the certificates Windows has
    already stored, and failed with "unable to get issuer certificate" (BUG-015). Then
    `certifi`'s bundle, then Python's default. A missing or broken package is skipped."""
    with contextlib.suppress(Exception):  # not installed, or cannot work on this system
        import truststore

        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    with contextlib.suppress(Exception):  # not installed, or its bundle is missing or unreadable
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    return ssl.create_default_context()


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
    default the generic User-Agent alone, over `ssl_context()`. A partial `dest` is left to the
    caller."""
    sent = dict(headers) if headers is not None else {"User-Agent": USER_AGENT}
    request = urllib.request.Request(url, headers=sent)
    try:
        with (
            urllib.request.urlopen(request, timeout=timeout, context=ssl_context()) as response,
            dest.open("wb") as f,
        ):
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
