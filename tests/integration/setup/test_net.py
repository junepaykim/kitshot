"""Release downloads and pyproject.toml versions (setup/net.py), with each caller's error.

Nothing reaches the network: downloads read local file:// URLs or a stand-in urlopen."""

from __future__ import annotations

import io
import re
import tomllib
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from kitshot.setup import native_wheel, net, update

BLOCK = 1 << 16


class Failed(Exception):
    pass


def test_download_stops_past_the_cap_leaving_only_whole_blocks(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"x" * (3 * BLOCK + 10))
    dest = tmp_path / "copy.bin"
    net.download_capped(source.as_uri(), dest, 3 * BLOCK + 10, Failed, "too big", timeout=5)
    assert dest.read_bytes() == source.read_bytes()
    with pytest.raises(Failed) as caught:
        net.download_capped(source.as_uri(), dest, 2 * BLOCK + 5, Failed, "too big", timeout=5)
    assert str(caught.value) == "too big"
    assert dest.stat().st_size == 2 * BLOCK  # the caller's folder removes the partial file


def test_download_errors_become_the_callers_error(tmp_path: Path) -> None:
    missing = (tmp_path / "missing.bin").as_uri()
    with pytest.raises(Failed, match=f"^could not download {re.escape(missing)}: ") as caught:
        net.download_capped(missing, tmp_path / "copy.bin", 10, Failed, "too big", timeout=5)
    assert isinstance(caught.value.__cause__, OSError)
    assert not (tmp_path / "copy.bin").exists()


def test_download_sends_only_the_given_headers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[tuple[str, list[tuple[str, str]], float]] = []

    def urlopen(request: urllib.request.Request, timeout: float) -> Any:
        sent.append((request.full_url, sorted(request.header_items()), timeout))
        return io.BytesIO(b"ok")

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    url = "https://example.invalid/file"
    net.download_capped(url, tmp_path / "a", 10, Failed, "too big", timeout=7.5)
    net.download_capped(url, tmp_path / "b", 10, Failed, "x", timeout=1, headers=update.HEADERS)
    native_wheel.download(url, tmp_path / "c")
    assert sent == [
        (url, [("User-agent", "kitshot")], 7.5),
        (url, [("Accept", "application/vnd.github+json"), ("User-agent", "kitshot")], 1),
        (url, [("User-agent", "kitshot")], native_wheel.DOWNLOAD_TIMEOUT),
    ]
    assert (tmp_path / "c").read_bytes() == b"ok"


def test_project_version() -> None:
    assert net.project_version('[project]\nversion = "1.2.3"\n', Failed) == "1.2.3"
    for text in ("[project]\nname = 'x'\n", "not toml [", 'project = "x"\n'):
        with pytest.raises(Failed, match="^pyproject.toml has no project version: "):
            net.project_version(text, Failed)


def test_each_callers_version_error() -> None:
    with pytest.raises(update.UpdateError, match="^pyproject.toml has no project version"):
        update.project_version("[project]\n")
    with pytest.raises(native_wheel.WheelError, match="^native/pyproject.toml has no project"):
        native_wheel.native_version("[project]\n")
    with pytest.raises(update.UpdateError):
        update.project_version('project = "x"\n')
    with pytest.raises(native_wheel.WheelError, match="^native/pyproject.toml has no project"):
        native_wheel.native_version('project = "x"\n')
    with pytest.raises(tomllib.TOMLDecodeError):
        net.project_version("not toml [", Failed, errors=(KeyError,))
