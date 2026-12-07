"""The TLS context of requests to GitHub (setup/net.py, BUG-015): truststore, then certifi's
bundle, then Python's default, always checking the certificate and the host name.

Stand-in modules replace truststore and certifi, so each path runs whether or not this
environment has them; the real packages are tried only when installed."""

from __future__ import annotations

import ssl
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from kitshot.setup import net

BUNDLE = "/certifi/cacert.pem"


def assert_strict(context: ssl.SSLContext) -> None:
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname is True


def stand_in(monkeypatch: pytest.MonkeyPatch, name: str, **attributes: Any) -> None:
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    monkeypatch.setitem(sys.modules, name, module)


def missing(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.setitem(sys.modules, name, None)  # `import name` raises ImportError


def failing_truststore(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(protocol: int) -> ssl.SSLContext:
        raise RuntimeError("truststore cannot work on this system")

    stand_in(monkeypatch, "truststore", SSLContext=refuse)


@pytest.fixture
def defaults(monkeypatch: pytest.MonkeyPatch) -> list[str | None]:
    """The cafile of each `ssl.create_default_context` call; the context is Python's own."""
    asked: list[str | None] = []
    real = ssl.create_default_context

    def create(*args: Any, cafile: str | None = None, **kwargs: Any) -> ssl.SSLContext:
        asked.append(cafile)
        return real(*args, **kwargs)

    monkeypatch.setattr(ssl, "create_default_context", create)
    return asked


def test_truststore_comes_first(
    monkeypatch: pytest.MonkeyPatch, defaults: list[str | None]
) -> None:
    made: list[ssl.SSLContext] = []

    def context(protocol: int) -> ssl.SSLContext:
        made.append(ssl.SSLContext(protocol))
        return made[-1]

    stand_in(monkeypatch, "truststore", SSLContext=context)
    stand_in(monkeypatch, "certifi", where=lambda: BUNDLE)
    found = net.ssl_context()
    assert made == [found]
    assert found.protocol == ssl.PROTOCOL_TLS_CLIENT
    assert defaults == []
    assert_strict(found)


@pytest.mark.parametrize("truststore", [missing, failing_truststore])
def test_certifi_when_truststore_is_missing_or_fails(
    monkeypatch: pytest.MonkeyPatch, defaults: list[str | None], truststore: Any
) -> None:
    if truststore is missing:
        missing(monkeypatch, "truststore")
    else:
        truststore(monkeypatch)
    stand_in(monkeypatch, "certifi", where=lambda: BUNDLE)
    assert_strict(net.ssl_context())
    assert defaults == [BUNDLE]


def test_pythons_default_without_either_package(
    monkeypatch: pytest.MonkeyPatch, defaults: list[str | None]
) -> None:
    missing(monkeypatch, "truststore")
    missing(monkeypatch, "certifi")
    assert_strict(net.ssl_context())
    assert defaults == [None]


def test_pythons_default_when_certifis_bundle_is_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    failing_truststore(monkeypatch)
    stand_in(monkeypatch, "certifi", where=lambda: str(tmp_path / "missing.pem"))
    assert_strict(net.ssl_context())


def test_the_installed_truststore_is_used() -> None:
    truststore = pytest.importorskip("truststore")
    found = net.ssl_context()
    assert isinstance(found, truststore.SSLContext)
    assert_strict(found)


def test_the_installed_certifi_bundle_is_loaded(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("certifi")
    missing(monkeypatch, "truststore")
    found = net.ssl_context()
    assert_strict(found)
    assert found.cert_store_stats()["x509_ca"] > 0
