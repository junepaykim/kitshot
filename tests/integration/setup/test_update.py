"""kitshot's releases (Phase 13): the check, the release payload, and the update in place.

Nothing here reaches the network: the root conftest refuses it, and each test gives its own
releases list and archive. The folders updated are made-up trees under tmp_path.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import runpy
import shutil
import ssl
import stat
import subprocess
import sys
import tomllib
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

import pytest
from support.paths import ROOT

from kitshot.platform.procs import run_quiet
from kitshot.setup import cleanup, net, update
from kitshot.setup.update import Release, UpdateError, Updater

FETCH_JSON = update.fetch_json
"""The real one: the root conftest refuses `update.fetch_json` in every test."""


def release(tag: str, **kw: Any) -> dict[str, Any]:
    return {
        "tag_name": tag,
        "draft": False,
        "prerelease": False,
        "html_url": f"https://github.com/junepaykim/kitshot/releases/tag/{tag}",
        **kw,
    }


# --- versions and the releases list ---------------------------------------------------------


def test_versions_are_three_whole_numbers() -> None:
    assert update.parse_version("v1.2.3") == (1, 2, 3)
    assert update.parse_version("0.10.0") == (0, 10, 0)
    for text in ("v1.2", "1.2.3rc1", "native-v0.1.0", "", None, "v1.2.3.4"):
        assert update.parse_version(text) is None


def test_the_newest_app_release_is_chosen() -> None:
    items = [
        release("native-v9.0.0"),  # the Rust wheels' releases are not the app's
        release("v0.2.0"),
        release("v0.10.0"),  # numbers, not text: 0.10 is newer than 0.9 and 0.2
        release("v0.9.0"),
        release("v1.0.0", draft=True),
        release("v0.11.0", prerelease=True),
        release("v0.12"),
        "not a release",
    ]
    chosen = update.choose_release(items)
    assert chosen == Release(
        "0.10.0", "v0.10.0", "https://github.com/junepaykim/kitshot/releases/tag/v0.10.0"
    )
    assert update.choose_release([release("native-v0.1.0")]) is None


def test_a_page_elsewhere_is_replaced_by_the_release_page() -> None:
    chosen = update.choose_release([release("v1.0.0", html_url="https://example.com/x")])
    assert chosen is not None
    assert chosen.page == "https://github.com/junepaykim/kitshot/releases/tag/v1.0.0"


def test_newer_compares_versions() -> None:
    new = Release("0.10.0", "v0.10.0", "p")
    assert update.is_newer(new, "0.9.3")
    assert not update.is_newer(new, "0.10.0")
    assert not update.is_newer(new, "1.0.0")
    assert not update.is_newer(None, "0.1.0")
    assert update.is_newer(new, "not a version")


def test_the_check_is_one_request_for_the_releases_list() -> None:
    asked: list[str] = []

    def fetch(url: str) -> Any:
        asked.append(url)
        return [release("v0.3.0")]

    found = update.latest_release(fetch)
    assert found is not None and found.version == "0.3.0"
    assert asked == ["https://api.github.com/repos/junepaykim/kitshot/releases?per_page=30"]
    with pytest.raises(UpdateError, match="not a list"):
        update.latest_release(lambda url: {"message": "rate limited"})


def test_tests_cannot_reach_github() -> None:
    with pytest.raises(UpdateError, match="tests do not reach the network"):
        update.latest_release()


def test_the_request_says_only_the_programs_name() -> None:
    request = update._request(update.RELEASES_API)
    headers = {k.lower(): v for k, v in request.header_items()}
    assert headers == {"user-agent": "kitshot", "accept": "application/vnd.github+json"}


def test_the_check_asks_github_over_the_tls_context(monkeypatch: pytest.MonkeyPatch) -> None:
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    monkeypatch.setattr(net, "ssl_context", lambda: context)
    sent: list[tuple[str, dict[str, str], float, ssl.SSLContext]] = []

    def urlopen(request: urllib.request.Request, *, timeout: float, context: Any) -> Any:
        headers = {k.lower(): v for k, v in request.header_items()}
        sent.append((request.full_url, headers, timeout, context))
        return io.BytesIO(json.dumps([release("v0.9.1")]).encode())

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    found = update.latest_release(FETCH_JSON)
    assert found is not None and found.version == "0.9.1"
    github = {"user-agent": "kitshot", "accept": "application/vnd.github+json"}
    assert sent == [(update.RELEASES_API, github, update.CHECK_TIMEOUT, context)]


ISSUER = "certificate verify failed: unable to get issuer certificate"


@pytest.mark.parametrize(
    ("urlopen_error", "context_error"),
    [
        (urllib.error.URLError(ssl.SSLCertVerificationError(1, ISSUER)), None),
        (ssl.SSLError(1, ISSUER), None),
        (urllib.error.URLError("no network"), None),
        (TimeoutError("timed out"), None),
        (None, ssl.SSLError(1, ISSUER)),
    ],
)
def test_a_failed_request_is_an_update_error(
    monkeypatch: pytest.MonkeyPatch,
    urlopen_error: OSError | None,
    context_error: OSError | None,
) -> None:
    def context() -> ssl.SSLContext:
        if context_error is not None:
            raise context_error
        return ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)

    def urlopen(request: urllib.request.Request, **kwargs: Any) -> Any:
        assert urlopen_error is not None
        raise urlopen_error

    monkeypatch.setattr(net, "ssl_context", context)
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    with pytest.raises(UpdateError, match="^could not reach GitHub: ") as caught:
        FETCH_JSON(update.RELEASES_API)
    assert caught.value.__cause__ is (urlopen_error or context_error)


def test_the_record_of_a_check_survives_a_restart(tmp_path: Path) -> None:
    assert update.load_record(tmp_path) is None
    record = update.CheckRecord(1000.0, Release("1.0.0", "v1.0.0", "p"), None, "0.9.0")
    update.save_record(tmp_path, record)
    assert update.load_record(tmp_path) == record
    update.check_path(tmp_path).write_text("{broken", encoding="utf-8")
    assert update.load_record(tmp_path) is None


# --- the payload ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "shipped"),
    [
        ("src/kitshot/cli.py", True),
        ("native/src/lib.rs", True),
        ("native/wheels.sha256", True),
        ("config/default.toml", True),
        ("pyproject.toml", True),
        ("uv.lock", True),
        ("Start.bat", True),
        (".python-version", True),
        ("README.md", True),
        ("LICENSE", True),
        ("config/local.toml", False),
        ("data/facegen.db", False),
        (".venv/Scripts/python.exe", False),
        (".bin/uv.exe", False),
        (".git/HEAD", False),
        ("tests/conftest.py", False),
        ("scripts/build_kit_catalog.py", False),
        ("docs/images/hero.jpg", False),
        ("installer/kitshot.iss", False),
        (".github/workflows/ci.yml", False),
        ("AGENTS.md", False),
        ("src/kitshot/web/AGENTS.md", False),
        ("native/AGENTS.md", False),
        ("future/runtime.dat", True),
        ("src/kitshot/__pycache__/cli.cpython-312.pyc", False),
        ("native/target/release/x.dll", False),
    ],
)
def test_the_payload_is_the_release_without_developer_files(path: str, shipped: bool) -> None:
    assert update.in_payload(PurePosixPath(path)) is shipped


def test_the_repositorys_payload_has_what_a_start_needs(tmp_path: Path) -> None:
    """From git's own list of this repository's files (skipped without git)."""
    try:
        listed = subprocess.run(
            ["git", "--git-dir", str(ROOT / ".git"), "--work-tree", str(ROOT), "ls-files"],
            cwd=tmp_path,  # Windows Git cannot use a WSL UNC path as its working directory.
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout.splitlines()
    except (OSError, subprocess.SubprocessError):
        pytest.skip("git is not available here")
    shipped = {p for p in listed if update.in_payload(PurePosixPath(p))}
    for needed in (
        "Start.bat",
        "pyproject.toml",
        "uv.lock",
        ".python-version",
        "LICENSE",
        "README.md",
        "config/default.toml",
        "config/kits.toml",
        "native/kitshot_native.pyi",
        "native/pyproject.toml",
        "native/wheels.sha256",
        "src/kitshot/__init__.py",
        "src/kitshot/cli.py",
        "src/kitshot/persistence/db_backup.py",
        "src/kitshot/setup/gpu_backend.py",
        "src/kitshot/data/icon/kitshot-16.png",
        "src/kitshot/i18n/ko.toml",
        "src/kitshot/data/kit_catalog.json",
        "src/kitshot/web/templates/base.html",
    ):
        assert needed in shipped
    assert not any(p.startswith(("tests/", "docs/", "scripts/", "installer/")) for p in shipped)

    root = installed(tmp_path / "app")
    update.apply_payload(root, ROOT, [PurePosixPath(p) for p in shipped], tmp_path / "backup")
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["name"] == "kitshot"
    assert "-m kitshot.cli launch" in (root / "Start.bat").read_text(encoding="ascii")
    env = {**os.environ, "PYTHONPATH": str(root / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
    commands = [
        (["-c", "import kitshot; print(kitshot.__file__)"], str(root / "src/kitshot/__init__.py")),
        (["-m", "kitshot.desktop", "--help"], "usage: python -m kitshot.desktop"),
        (["-m", "kitshot.cli", "--help"], "usage: kitshot"),
        *[
            (["-m", "kitshot.cli", cmd, "--help"], f"usage: kitshot {cmd}")
            for cmd in ("remove-pack", "launch", "update", "recovery-backup")
        ],
    ]
    for args, expected in commands:
        done = run_quiet(
            [sys.executable, *args], cwd=root, env=env, capture_output=True, text=True, timeout=120
        )
        assert done.returncode == 0, done.stderr
        assert done.stdout.startswith(expected), done.stdout
    assert (root / "data/facegen.db").read_bytes() == b"the database"
    assert not (root / "data/kitshot.db").exists()
    assert not (root / "data/logs/kitshot.log").exists()


def source_zip(path: Path, files: dict[str, str | bytes], top: str = "kitshot-1.0.0") -> Path:
    """A GitHub-style source archive: every file under one top folder."""
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in files.items():
            zf.writestr(f"{top}/{name}" if top else name, data)
    return path


SOURCE = {
    "pyproject.toml": '[project]\nname = "kitshot"\nversion = "1.0.0"\n',
    "Start.bat": "@echo off\r\n",
    "uv.lock": "lock 1.0.0\n",
    "src/kitshot/__init__.py": "",
    "src/kitshot/new_module.py": "NEW = True\n",
    "config/default.toml": "[ui]\n",
    "tests/test_x.py": "def test(): pass\n",
    "docs/images/a.jpg": b"\xff\xd8",
    "README.md": "kitshot 1.0.0\n",
}


def test_an_archive_unpacks_to_its_payload(tmp_path: Path) -> None:
    archive = source_zip(tmp_path / "s.zip", SOURCE)
    files = update.unpack_payload(archive, tmp_path / "out")
    assert [str(f) for f in files] == [
        "README.md",
        "Start.bat",
        "config/default.toml",
        "pyproject.toml",
        "src/kitshot/__init__.py",
        "src/kitshot/new_module.py",
        "uv.lock",
    ]
    assert (tmp_path / "out" / "Start.bat").read_bytes() == b"@echo off\r\n"
    assert not (tmp_path / "out" / "tests").exists()


@pytest.mark.parametrize(
    ("files", "top", "why"),
    [
        ({"a/../../evil.py": "x"}, "f", "unsafe path"),
        ({"/abs.py": "x"}, "", "unsafe path"),
        ({"C:/x.py": "x"}, "", "unsafe path"),
        ({**SOURCE, "data/facegen.db": "x"}, "f", "this PC's own"),
        ({**SOURCE, "config/local.toml": "x"}, "f", "this PC's own"),
        ({"src/x.py": "x"}, "f", "not Kitshot's source"),
    ],
)
def test_an_archive_that_is_not_kitshots_source_is_refused(
    tmp_path: Path, files: dict[str, str], top: str, why: str
) -> None:
    with pytest.raises(UpdateError, match=why):
        update.unpack_payload(source_zip(tmp_path / "s.zip", files, top), tmp_path / "out")


def test_an_archive_with_two_top_folders_or_a_link_is_refused(tmp_path: Path) -> None:
    two = tmp_path / "two.zip"
    with zipfile.ZipFile(two, "w") as zf:
        zf.writestr("a/pyproject.toml", "x")
        zf.writestr("b/Start.bat", "x")
    with pytest.raises(UpdateError, match="one folder"):
        update.unpack_payload(two, tmp_path / "out")
    link = tmp_path / "link.zip"
    with zipfile.ZipFile(link, "w") as zf:
        for name, data in SOURCE.items():
            zf.writestr(f"top/{name}", data)
        info = zipfile.ZipInfo("top/src/kitshot/link.py")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, "/etc/passwd")
    with pytest.raises(UpdateError, match="link"):
        update.unpack_payload(link, tmp_path / "out2")
    bad = tmp_path / "bad.zip"
    bad.write_bytes(b"not a zip")
    with pytest.raises(UpdateError, match="cannot be read"):
        update.unpack_payload(bad, tmp_path / "out3")


# --- putting a payload over a folder -------------------------------------------------------


def installed(root: Path) -> Path:
    """An installed Kitshot 0.9.0 with this PC's own files beside the release's."""
    files = {
        "pyproject.toml": '[project]\nname = "kitshot"\nversion = "0.9.0"\n',
        "Start.bat": "@echo off\r\nrem old\r\n",
        "uv.lock": "lock 0.9.0\n",
        "src/kitshot/__init__.py": "",
        "src/kitshot/old_module.py": "OLD = True\n",
        "src/kitshot/gone/only.py": "x\n",
        "src/kitshot/__pycache__/old_module.cpython-312.pyc": "pyc",
        "config/default.toml": "[ui]\n",
        "config/local.toml": "[paths]\nfm_user_dir = 'C:\\\\FM'\n",
        "config/kits.toml": "# my own edits\n",
        "data/facegen.db": "the database",
        ".venv/Scripts/python.exe": "python",
        ".venv/Scripts/kitshot-app.exe": "launcher",
        "data/app/kitshot.ico": "icon",
        "data/logs/start.log": "log",
        ".bin/uv.exe": "uv",
        "README.md": "kitshot 0.9.0\n",
    }
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))  # as given: write_text adds CR on Windows
    return root


def staged(tmp_path: Path) -> tuple[Path, list[PurePosixPath]]:
    archive = source_zip(tmp_path / "s.zip", SOURCE)
    return tmp_path / "staged", update.unpack_payload(archive, tmp_path / "staged")


def test_a_payload_replaces_the_releases_files_and_keeps_this_pcs(tmp_path: Path) -> None:
    root = installed(tmp_path / "app")
    stage, files = staged(tmp_path)
    applied = update.apply_payload(root, stage, files, tmp_path / "backup")
    text = {p: (root / p).read_text(encoding="utf-8") for p in ("pyproject.toml", "uv.lock")}
    assert 'version = "1.0.0"' in text["pyproject.toml"] and text["uv.lock"] == "lock 1.0.0\n"
    assert (root / "src/kitshot/new_module.py").is_file()
    # src/ files the new release lacks are gone, and so is the folder left empty.
    assert not (root / "src/kitshot/old_module.py").exists()
    assert not (root / "src/kitshot/gone").exists()
    # This PC's own: untouched.
    assert (root / "config/local.toml").read_text(encoding="utf-8").startswith("[paths]")
    assert (root / "data/facegen.db").read_text(encoding="utf-8") == "the database"
    assert (root / ".venv/Scripts/python.exe").is_file() and (root / ".bin/uv.exe").is_file()
    assert (root / ".venv/Scripts/kitshot-app.exe").read_bytes() == b"launcher"
    assert (root / "data/app/kitshot.ico").read_bytes() == b"icon"
    assert (root / "data/logs/start.log").read_bytes() == b"log"
    # A file the release does not ship (here config/kits.toml) is left as it is.
    assert (root / "config/kits.toml").read_text(encoding="utf-8") == "# my own edits\n"
    # Everything replaced or removed is in the backup.
    backup = tmp_path / "backup"
    assert (backup / "src/kitshot/old_module.py").read_text(encoding="utf-8") == "OLD = True\n"
    assert 'version = "0.9.0"' in (backup / "pyproject.toml").read_text(encoding="utf-8")
    assert applied.removed == 2 and applied.unchanged == 2  # __init__.py, default.toml


def test_a_failure_while_replacing_puts_everything_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = installed(tmp_path / "app")
    before = {
        p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()
    }
    stage, files = staged(tmp_path)
    real_replace = os.replace

    def fail_on_uv_lock(src: Any, dst: Any) -> None:
        if str(dst).endswith("uv.lock"):  # after Start.bat, README.md and others were written
            raise PermissionError("[WinError 32] being used by another process")
        real_replace(src, dst)

    monkeypatch.setattr(update.os, "replace", fail_on_uv_lock)
    with pytest.raises(UpdateError, match="nothing changed"):
        update.apply_payload(root, stage, files, tmp_path / "backup")
    after = {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in root.rglob("*")
        if p.is_file() and not p.name.endswith(".update-part")
    }
    assert after == before


# --- `kitshot update` ----------------------------------------------------------------------


class Archive:
    """The download: a source archive of `version` written where asked."""

    def __init__(self, tmp_path: Path, version: str = "1.0.0", **extra: str) -> None:
        files = {**SOURCE, **extra}
        files["pyproject.toml"] = f'[project]\nname = "kitshot"\nversion = "{version}"\n'
        self.zip = source_zip(tmp_path / f"release-{version}.zip", files)
        self.urls: list[str] = []

    def __call__(self, url: str, dest: Path) -> None:
        self.urls.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.zip, dest)


def run(
    tmp_path: Path, root: Path, *, latest: str = "v1.0.0", archive: Any = None, **kw: Any
) -> tuple[int, str]:
    out = io.StringIO()
    steps = Updater(
        root=root,
        fetch=lambda url: [release(latest)],
        fetch_archive=archive or Archive(tmp_path),
        running=kw.pop("running", lambda data: False),
        sleep=kw.pop("sleep", lambda s: None),
        now=lambda: 5000.0,
        **kw,
    )
    code = update.run_update(out, tmp_path / "data", steps=steps)
    return code, out.getvalue()


def test_an_update_puts_the_newest_release_over_the_folder(tmp_path: Path) -> None:
    root = installed(tmp_path / "app")
    archive = Archive(tmp_path)
    code, said = run(tmp_path, root, archive=archive)
    assert code == update.UPDATED, said
    assert "Updated Kitshot 0.9.0 to 1.0.0" in said
    assert archive.urls == ["https://github.com/junepaykim/kitshot/archive/refs/tags/v1.0.0.zip"]
    assert update.installed_version(root) == "1.0.0"
    assert (root / "data/facegen.db").is_file()  # the app's own data folder is not root/data
    # The work folder keeps only the backup; the check is recorded as up to date.
    work = root / "data" / "update"
    assert not (tmp_path / "data/update").exists()
    assert sorted(p.name for p in work.iterdir()) == ["backup-0.9.0"]
    record = update.load_record(tmp_path / "data")
    assert record is not None and record.latest is not None and record.latest.version == "1.0.0"


def test_interrupted_replacement_is_recovered_before_version_comparison(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = installed(tmp_path / "app")
    original_replace = os.replace

    def interrupt_after_version(source: Path, destination: Path) -> None:
        original_replace(source, destination)
        if destination == root / "pyproject.toml":
            # Publishing the version must be the final file change.
            assert (root / "uv.lock").read_bytes() == b"lock 1.0.0\n"
            assert not (root / "src/kitshot/old_module.py").exists()
            raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", interrupt_after_version)
        with pytest.raises(KeyboardInterrupt):
            run(tmp_path, root)
    assert update.installed_version(root) == "1.0.0"
    code, message = run(tmp_path, root)
    assert code == update.UPDATED and "Restored the previous installation" in message
    assert "Updated Kitshot 0.9.0 to 1.0.0" in message
    assert (root / "data/facegen.db").read_bytes() == b"the database"


def test_another_installation_sharing_settings_cannot_overwrite_pending_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kitshot.setup.install_transaction import recover_update

    first, second = installed(tmp_path / "a"), installed(tmp_path / "b")
    (first / "README.md").write_bytes(b"first installation")
    (second / "README.md").write_bytes(b"second installation")
    original_replace = os.replace

    def interrupt(source: Path, destination: Path) -> None:
        original_replace(source, destination)
        if destination == first / "pyproject.toml":
            raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", interrupt)
        with pytest.raises(KeyboardInterrupt):
            run(tmp_path, first)
    assert run(tmp_path, second)[0] == update.UPDATED
    assert recover_update(first)
    assert (first / "README.md").read_bytes() == b"first installation"
    assert update.installed_version(first) == "0.9.0"
    assert update.installed_version(second) == "1.0.0"


def test_bootstrap_can_undo_an_interruption_without_importing_the_installed_app(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = installed(tmp_path / "app")
    stage, files = staged(tmp_path)
    original_replace = os.replace

    def interrupt_before_source(source: Path, destination: Path) -> None:
        if destination == root / "src/kitshot/new_module.py":
            raise KeyboardInterrupt
        original_replace(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", interrupt_before_source)
        with pytest.raises(KeyboardInterrupt):
            update.apply_payload(root, stage, files, tmp_path / "backup")
    helper = root / "data/update-recovery/repair.py"
    repaired = run_quiet(
        [sys.executable, "-E", "-B", "-S", str(helper), str(root)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert repaired.returncode == 0, repaired.stderr
    assert update.installed_version(root) == "0.9.0"
    assert (root / "src/kitshot/old_module.py").read_bytes() == b"OLD = True\n"
    assert not helper.with_name("pending.json").exists()


@pytest.mark.parametrize("interrupt", ["removing", "writing", "version"])
def test_file_directory_transitions_can_be_rolled_back_and_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupt: str
) -> None:
    from kitshot.setup import install_transaction

    root = installed(tmp_path / "app")
    (root / "src/kitshot/flat").write_bytes(b"old file")
    (root / "src/kitshot/tree").mkdir()
    (root / "src/kitshot/tree/old.py").write_bytes(b"old child")
    archive = Archive(
        tmp_path, **{"src/kitshot/flat/new.py": "new child", "src/kitshot/tree": "new file"}
    )
    before = {p.relative_to(root): p.read_bytes() for p in (root / "src").rglob("*") if p.is_file()}
    original_replace, original_unlink = os.replace, Path.unlink

    def replace(source: Path, destination: Path) -> None:
        original_replace(source, destination)
        if destination == root / {
            "writing": "src/kitshot/flat/new.py",
            "version": "pyproject.toml",
        }.get(interrupt, "-"):
            raise KeyboardInterrupt

    def unlink(path: Path, *args: Any, **kwargs: Any) -> None:
        original_unlink(path, *args, **kwargs)
        if interrupt == "removing" and path == root / "src/kitshot/flat":
            raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", replace)
        patch.setattr(Path, "unlink", unlink)
        with pytest.raises(KeyboardInterrupt):
            run(tmp_path, root, archive=archive)
    assert install_transaction.recover_update(root)
    after = {p.relative_to(root): p.read_bytes() for p in (root / "src").rglob("*") if p.is_file()}
    assert after == before
    assert run(tmp_path, root, archive=archive)[0] == update.UPDATED
    assert (root / "src/kitshot/tree").read_bytes() == b"new file"
    assert (root / "src/kitshot/flat/new.py").read_bytes() == b"new child"


def test_a_directory_with_unmanaged_contents_is_kept_on_failed_replacement(tmp_path: Path) -> None:
    root = installed(tmp_path / "app")
    cache = root / "src/kitshot/gone/__pycache__/cache.pyc"
    cache.parent.mkdir()
    cache.write_bytes(b"local")
    archive = Archive(tmp_path, **{"src/kitshot/gone": "new file"})
    code, message = run(tmp_path, root, archive=archive)
    assert code == update.FAILED and "nothing changed" in message
    assert cache.read_bytes() == b"local"
    assert (root / "src/kitshot/gone/only.py").read_bytes() == b"x\n"


def test_apps_and_other_updates_cannot_enter_an_updating_installation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kitshot.desktop import shell
    from kitshot.platform.locking import installation_lock

    root = installed(tmp_path / "app")
    monkeypatch.setattr(shell, "PROJECT_ROOT", root)
    second = Updater(root=root, fetch=lambda _: pytest.fail("contending update fetched a release"))
    archive = Archive(tmp_path)

    def download_while_contended(url: str, destination: Path) -> None:
        # A second configuration for this installation can point at another data folder.
        assert update.run_update(io.StringIO(), tmp_path / "other", wait=0, steps=second) == (
            update.STILL_RUNNING
        )
        with pytest.raises(RuntimeError, match="updating"):
            shell.run("app", argparse.Namespace())
        archive(url, destination)

    # A second app can still acquire a read lock and forward its window.
    with installation_lock(root, app=True), installation_lock(root, app=True):
        assert update.run_update(io.StringIO(), tmp_path / "other", wait=0, steps=second) == (
            update.STILL_RUNNING
        )
    code, message = run(tmp_path, root, archive=download_while_contended)
    assert code == update.UPDATED, message


@pytest.mark.skipif(os.name != "nt", reason="native Windows batch startup")
def test_start_bat_stops_before_setup_while_an_update_owns_the_installation(tmp_path: Path) -> None:
    from kitshot.platform.locking import installation_lock

    root = installed(tmp_path / "app")
    shutil.copyfile(ROOT / "Start.bat", root / "Start.bat")
    with installation_lock(root):
        result = run_quiet(
            ["cmd.exe", "/d", "/c", "Start.bat"],
            cwd=root,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=10,
        )
    assert result.returncode != 0
    assert b"Installing uv" not in result.stdout


def test_the_newest_version_is_left_alone(tmp_path: Path) -> None:
    root = installed(tmp_path / "app")
    archive = Archive(tmp_path)
    code, said = run(tmp_path, root, latest="v0.9.0", archive=archive)
    assert code == update.UPDATED and "0.9.0 is the newest version" in said
    assert archive.urls == []


def test_a_git_checkout_is_not_updated_in_place(tmp_path: Path) -> None:
    root = installed(tmp_path / "app")
    (root / ".git").mkdir()
    code, said = run(tmp_path, root)
    assert code == update.CHECKOUT and "git pull" in said
    assert update.installed_version(root) == "0.9.0"


def test_the_update_waits_for_kitshot_to_quit(tmp_path: Path) -> None:
    root = installed(tmp_path / "app")
    answers = iter([True, True, True, False])
    code, said = run(tmp_path, root, running=lambda data: next(answers))
    assert code == update.UPDATED and "Waiting for Kitshot to quit" in said

    clock = iter(range(0, 1000, 60))
    code, said = run(
        tmp_path, installed(tmp_path / "app2"), running=lambda data: True, clock=lambda: next(clock)
    )
    assert code == update.STILL_RUNNING and "Quit it from the tray icon" in said


def test_a_failed_update_leaves_the_folder_as_it_was(tmp_path: Path) -> None:
    root = installed(tmp_path / "app")
    # The archive says another version than its tag.
    code, said = run(tmp_path, root, archive=Archive(tmp_path, version="2.0.0"))
    assert code == update.FAILED and "says it is version 2.0.0" in said
    assert update.installed_version(root) == "0.9.0"
    assert (root / "src/kitshot/old_module.py").is_file()

    def offline(url: str) -> Any:
        raise UpdateError("could not reach GitHub: [Errno -3] name resolution")

    out = io.StringIO()
    code = update.run_update(
        out, tmp_path / "data", steps=Updater(root=root, fetch=offline, running=lambda d: False)
    )
    assert code == update.FAILED and "could not reach GitHub" in out.getvalue()


def test_kitshot_update_on_this_checkout_says_to_use_git(tmp_path: Path) -> None:
    """The real command on this repository: a checkout, so it changes nothing."""
    from kitshot.cli import main

    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    out = io.StringIO()
    code = main(["update", "--wait", "0", "--log", str(tmp_path / "start.log")], out=out)
    assert code == update.CHECKOUT and "git pull" in out.getvalue()
    assert "git pull" in (tmp_path / "start.log").read_text(encoding="utf-8")


# --- the installer --------------------------------------------------------------------------


def load_stage() -> Any:
    import importlib.util

    spec = importlib.util.spec_from_file_location("installer_stage", ROOT / "installer/stage.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_installer_is_staged_from_the_same_payload(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    stage = load_stage()
    archive = source_zip(tmp_path / "s.zip", SOURCE, top="kitshot")
    uv_zip = tmp_path / "uv.zip"
    with zipfile.ZipFile(uv_zip, "w") as zf:
        zf.writestr("uv.exe", b"MZ fake uv")
    sums = tmp_path / "uv.sha256"
    sums.write_text(f"{stage.sha256_of(uv_zip)}  {stage.UV_ZIP}\n", encoding="utf-8")
    stage.UV_SUMS = sums
    out = tmp_path / "stage"
    assert stage.main(["--archive", str(archive), "--uv-zip", str(uv_zip), "--out", str(out),
                       "--tag", "v1.0.0"]) == 0  # fmt: skip
    assert capsys.readouterr().out.strip().endswith("version=1.0.0")
    assert (out / ".bin" / "uv.exe").read_bytes() == b"MZ fake uv"
    assert (out / stage.ICO).is_file() and stage.ICO == "kitshot.ico"
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()) == sorted(
        [*(str(f) for f in update.unpack_payload(archive, tmp_path / "again")),
         ".bin/uv.exe", "kitshot.ico"]
    )  # fmt: skip
    with pytest.raises(SystemExit, match="must be v1.0.0"):
        stage.main(["--archive", str(archive), "--out", str(out), "--tag", "v1.0.1"])
    sums.write_text(f"{'0' * 64}  {stage.UV_ZIP}\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="SHA-256"):
        stage.main(["--archive", str(archive), "--uv-zip", str(uv_zip), "--out", str(out)])


def test_the_pinned_uv_is_the_one_start_bat_installs() -> None:
    stage = load_stage()
    assert len(stage.expected_sum(stage.UV_ZIP)) == 64
    workflow = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
    start = (ROOT / "Start.bat").read_bytes().decode("ascii")
    assert 'UV_VERSION: "0.10.0"' in workflow and "astral.sh/uv/0.10.0/install.ps1" in start


def test_the_installer_script_agrees_with_the_app() -> None:
    from kitshot.cli import build_parser
    from kitshot.desktop import app_exe, shell, shortcuts

    raw = (ROOT / "installer/kitshot.iss").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")  # UTF-8 with BOM, for the Korean texts
    text = raw.decode("utf-8-sig")
    assert "PrivilegesRequired=lowest" in text
    # New installs go to Kitshot; an upgrade keeps the folder it is in.
    assert r"DefaultDirName={localappdata}\Kitshot" in text and "UsePreviousAppDir=yes" in text
    assert app_exe.APP_EXE == "kitshot-app.exe"
    assert shell.APP_MUTEX == "kitshot-app"
    assert f"AppMutex={shell.APP_MUTEX}" in text.splitlines()
    # The uninstaller's commands exist (its cleanup window, 2026-11-29; remove-pack stays for
    # the older uninstaller a copy updated in place keeps), its item keys are the cleanup's,
    # and the shortcut name is the one the app refreshes.
    assert "'-m kitshot.setup.cleanup --out \"' + ListFile + '\"'" in text
    assert "'-m kitshot.setup.cleanup --remove ' + Keys + ' --yes --out \"'" in text
    cleanup.build_parser().parse_args(["--out", "list.txt"])
    cleanup.build_parser().parse_args(["--remove", ",".join(cleanup.REMOVABLE), "--yes"])
    keys = re.findall(r"Item: Result := '([a-z-]+)';|Result := '(python-cache)';", text)
    assert {a or b for a, b in keys} == set(cleanup.KEYS)
    build_parser().parse_args(["remove-pack", "--yes"])
    assert shortcuts.LINK_NAME == "Kitshot.lnk" and r'Name: "{userprograms}\Kitshot";' in text
    # The Kitshot name and icon (Phase 17c); the folder and AppId stay for upgrades.
    assert "AppName=Kitshot" in text and "UninstallDisplayName=Kitshot" in text
    assert "OutputBaseFilename=Kitshot-setup-{#Version}" in text
    workflow = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
    verifier = runpy.run_path(str(ROOT / "scripts/verify_release.py"))
    version = update.project_version((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    key = "OutputBaseFilename="
    (template,) = [line.removeprefix(key) for line in text.splitlines() if line.startswith(key)]
    assert verifier["installer_name"](version) == template.replace("{#Version}", version) + ".exe"
    assert "-m scripts.verify_release package" in workflow
    assert "-m scripts.verify_release publish" in workflow
    assert "AppId={{328123DD-8BAD-4773-B1A0-9BC0E40350F2}" in text
    stage = load_stage()
    assert f"SetupIconFile={{#Stage}}\\{stage.ICO}" in text
    assert f"UninstallDisplayIcon={{app}}\\{stage.ICO}" in text
    installs = text.split("[InstallDelete]")[1].split("[Files]")[0]
    assert r'Type: filesandordirs; Name: "{app}\src"' in installs
    removes = text.split("[UninstallDelete]")[1].split("[Code]")[0]
    for folder in ("{userstartup}", "{userdesktop}", "{userprograms}"):
        assert f'Name: "{folder}\\{shortcuts.LINK_NAME}"' in removes
    # Uninstalling keeps data unless asked, and never deletes the data folder by itself.
    assert r'Name: "{app}\data"' not in text.split("[UninstallDelete]")[1].split("[Code]")[0]


def test_the_installer_checks_the_runtime_the_app_names() -> None:
    """BUG-012: setup installs the Visual C++ runtime only where System32 lacks it, and never
    in a silent install; the files and the link are the app's."""
    from kitshot.setup import hardware

    text = (ROOT / "installer/kitshot.iss").read_text(encoding="utf-8-sig")
    check = text.split("function RuntimeMissing(): Boolean;")[1].split("end;")[0]
    assert set(re.findall(r"\{sys\}\\([a-z0-9_]+\.dll)", check)) == set(hardware.VC_RUNTIME_DLLS)
    assert f"RuntimeUrl = '{hardware.VC_RUNTIME_URL}';" in text
    assert "if (CurPageID <> wpReady) or WizardSilent() or not RuntimeMissing() then" in text
    assert text.count("ShellExec('runas'") == 1
    for lang in ("en", "ko"):
        for key in ("RuntimeTitle", "RuntimeNote", "RuntimeFailed"):
            assert f"{lang}.{key}=" in text


def test_the_app_holds_one_installer_mutex(monkeypatch: pytest.MonkeyPatch) -> None:
    import ctypes
    from unittest.mock import Mock

    from kitshot.desktop import shell

    kernel = Mock()
    kernel.CreateMutexW.return_value = 41
    monkeypatch.setattr(ctypes, "WinDLL", Mock(return_value=kernel), raising=False)
    release = shell.hold_app_mutex("nt")
    kernel.CreateMutexW.assert_called_once_with(None, False, "kitshot-app")
    kernel.CloseHandle.assert_not_called()
    release()
    kernel.CloseHandle.assert_called_once_with(41)


def test_launch_refreshes_the_minimized_startup_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    from kitshot.desktop import shortcuts
    from kitshot.setup import launch

    app = shortcuts.AppPaths(r"C:\Kitshot", r"C:\Kitshot\Scripts\kitshot-app.exe", r"C:\app.ico")
    monkeypatch.setattr(sys, "executable", r"C:\Kitshot\Scripts\python.exe")
    monkeypatch.setattr(shortcuts, "windows_folders", lambda: {"startup": r"C:\Startup"})
    monkeypatch.setattr(shortcuts, "this_app", lambda data_dir, config: app)
    refresh = Mock(return_value=[])
    monkeypatch.setattr(shortcuts, "refresh", refresh)
    launch.refresh_shortcuts(tmp_path, None, io.StringIO(), os_name="nt")
    refresh.assert_called_once()
    [link], replacing = refresh.call_args.args
    assert link.path == r"C:\Startup\Kitshot.lnk" and link.target == app.program
    assert link.arguments == "-m kitshot.desktop app --minimized" and link.minimized
    assert replacing == [str(ROOT / "Start.bat"), r"C:\Kitshot\Scripts\pythonw.exe"]


def test_start_bat_updates_from_a_block_it_has_read_in_full() -> None:
    text = (ROOT / "Start.bat").read_bytes().decode("ascii")
    assert text.count("\r\n") == text.count("\n")
    block = text[text.index(":update\r\n") :]
    block = block[block.index("(\r\n") : block.index("\r\n)\r\n")]
    lines = [line.strip() for line in block.splitlines()[1:]]
    assert lines == [
        '"%PY%" -m kitshot.cli update --log "%LOG%"',
        "if errorlevel 1 pause",
        "endlocal",
        'call "%~f0"',
        "exit /b",
    ]
    # --update skips asking a running Kitshot for its window: the update waits for it to quit.
    assert text.index("if defined UPDATE goto update") < text.index("launch --open-running")


def test_the_check_record_is_plain_json(tmp_path: Path) -> None:
    update.save_record(tmp_path, update.CheckRecord(1.5, None, "offline", failed_at=2.5))
    assert json.loads(update.check_path(tmp_path).read_text(encoding="utf-8")) == {
        "checked_at": 1.5,
        "failed_at": 2.5,
        "latest": None,
        "error": "offline",
        "dismissed": None,
    }


def test_latest_only_update_preserves_external_database_recovery(tmp_path):
    import sqlite3
    from contextlib import closing

    from fixtures.db import bridge, v18
    from fixtures.db.supported import populate_fixture

    from kitshot.persistence import db, db_backup

    root = installed(tmp_path / "app")
    external = tmp_path / "data"
    external.mkdir()
    path = external / "facegen.db"
    with closing(sqlite3.connect(path)) as conn:
        v18.install_v18(conn)
        populate_fixture(conn)
    bridge.convert(path, 39)
    local = root / "config/local.toml"
    local.write_text(f'[paths]\ndata_dir = "{external.as_posix()}"\n', encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    # The response contains only the newest version, skipping intermediate releases.
    recovery_module = "src/kitshot/persistence/db_backup.py"
    artifacts = {
        "README.md": readme,
        recovery_module: (ROOT / recovery_module).read_text(encoding="utf-8"),
    }
    archive = Archive(tmp_path, "2.0.0", **artifacts)
    code, said = run(tmp_path, root, latest="v2.0.0", archive=archive)
    assert code == update.UPDATED, said
    assert archive.urls == [update.archive_url("v2.0.0")]
    assert local.read_text(encoding="utf-8") == f'[paths]\ndata_dir = "{external.as_posix()}"\n'
    assert "recovery-backup --standard" in (root / "README.md").read_text(encoding="utf-8")
    assert (root / recovery_module).read_text(encoding="utf-8") == artifacts[recovery_module]
    with closing(sqlite3.connect(path)) as original:
        assert db.schema_version(original) == 39
    before = path.read_bytes()
    with pytest.raises(db.UnsupportedSchemaError, match="recovery-backup --standard"):
        db.connect(path)
    assert path.read_bytes() == before
    saved = db_backup.recovery_backup(path)
    disposable = tmp_path / "bridge-copy.db"
    shutil.copyfile(saved, disposable)
    run_quiet(
        [sys.executable, "-I", "-S", bridge.__file__, str(disposable)], check=True, timeout=20
    )
    with closing(db.connect(disposable)) as converted:
        assert db.schema_version(converted) == 43
        assert converted.execute("SELECT name FROM players").fetchone()[0] == "Fixture Player"
    # A later update prunes the original application's rollback directory. The
    # separately configured database and its verified recovery copy survive.
    rollback = root / "data/update/backup-0.9.0"
    assert rollback.is_dir()
    code, said = run(
        tmp_path, root, latest="v3.0.0", archive=Archive(tmp_path, "3.0.0", **artifacts)
    )
    assert code == update.UPDATED, said
    assert not rollback.exists()
    db_backup.verify_copy(saved, 39)
    db_backup.verify_copy(path, 39)
