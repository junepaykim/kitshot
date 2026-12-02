"""kitshot-app.exe in a venv's Scripts folder: when it is made, kept or given up
(desktop/app_exe.py). The Win32 resource step itself runs in opt_in/test_windows_app_exe.py."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest
from support.pe import IMAGE_SIZE, synthetic_pe

from kitshot.desktop import app_exe
from kitshot.desktop.app_exe import APP_EXE, STAMP, AppExeError


class Maker:
    """Stands in for `make`: writes the copy, or fails as told."""

    def __init__(self) -> None:
        self.calls: list[tuple[Path, bytes, bytes, str]] = []
        self.fail: Exception | None = None

    def __call__(self, target: Path, launcher: bytes, ico: bytes, version: str) -> None:
        self.calls.append((target, launcher, ico, version))
        target.write_bytes(b"|".join((launcher, ico, version.encode("ascii"))))
        if self.fail is not None:
            raise self.fail


@pytest.fixture
def venv(tmp_path: Path) -> Path:
    (tmp_path / "Scripts").mkdir()
    (tmp_path / "pyvenv.cfg").write_text("home = C:\\Python312\n", encoding="utf-8")
    (tmp_path / "Scripts" / "pythonw.exe").write_bytes(b"launcher")
    (tmp_path / "kitshot.ico").write_bytes(b"icon")
    return tmp_path


def ensure(venv: Path, maker: Maker, version: str = "0.1.2", **kw: object) -> Path | None:
    kw.setdefault("os_name", "nt")
    return app_exe.ensure(venv / "Scripts", venv / "kitshot.ico", version, maker=maker, **kw)  # type: ignore[arg-type]


def leftovers(venv: Path) -> list[str]:
    return sorted(
        p.name for p in (venv / "Scripts").iterdir() if p.name.startswith(".") or p.suffix == ".old"
    )


def deny_overwrite(
    monkeypatch: pytest.MonkeyPatch, target: Path, install_error: BaseException | None = None
) -> None:
    """A running Windows image refuses replacement until it has been renamed."""
    replace = os.replace

    def replace_when_free(src: Path, dst: Path) -> None:
        if dst == target:
            if dst.exists():
                raise PermissionError("running image")
            if install_error is not None:
                raise install_error
        replace(src, dst)

    monkeypatch.setattr(app_exe, "in_use", lambda path: path == target)
    monkeypatch.setattr(os, "replace", replace_when_free)


def test_the_copy_is_made_once_and_stamped(
    venv: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="kitshot")
    maker = Maker()
    exe = ensure(venv, maker)
    assert exe == venv / "Scripts" / APP_EXE and exe.read_bytes() == b"launcher|icon|0.1.2"
    [(part, launcher, ico, version)] = maker.calls
    assert part == venv / "Scripts" / f".kitshot-app-{os.getpid()}.exe"
    assert (launcher, ico, version) == (b"launcher", b"icon", "0.1.2")
    assert (venv / "Scripts" / STAMP).read_text(encoding="ascii").strip() == (
        app_exe.stamp_key(b"launcher", b"icon", "0.1.2")
    )
    assert leftovers(venv) == []
    monkeypatch.setattr(app_exe, "in_use", lambda path: pytest.fail("matching stamp probed in_use"))
    caplog.clear()
    assert ensure(venv, maker) == exe and len(maker.calls) == 1  # up to date: kept
    assert "is in use" not in caplog.text


@pytest.mark.parametrize("change", ["launcher", "icon", "version", "stamp", "copy"])
def test_the_copy_is_made_again_when_what_it_came_from_changed(
    venv: Path, change: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    maker = Maker()
    ensure(venv, maker)
    version = "0.1.2"
    if change == "launcher":
        (venv / "Scripts" / "pythonw.exe").write_bytes(b"new launcher")
    elif change == "icon":
        (venv / "kitshot.ico").write_bytes(b"new icon")
    elif change == "version":
        version = "0.1.3"
    elif change == "stamp":
        (venv / "Scripts" / STAMP).unlink()
    else:
        (venv / "Scripts" / APP_EXE).unlink()
    monkeypatch.setattr(os, "rename", lambda *args: pytest.fail("an idle update renamed a backup"))
    exe = ensure(venv, maker, version)
    assert exe == venv / "Scripts" / APP_EXE
    launcher = (venv / "Scripts" / "pythonw.exe").read_bytes()
    icon = (venv / "kitshot.ico").read_bytes()
    assert exe.read_bytes() == b"|".join((launcher, icon, version.encode("ascii")))
    assert (exe.parent / STAMP).read_text(encoding="ascii") == (
        app_exe.stamp_key(launcher, icon, version) + "\n"
    )
    assert len(maker.calls) == 2
    assert leftovers(venv) == []


def test_nothing_is_made_off_windows_or_outside_a_venv(venv: Path) -> None:
    maker = Maker()
    backup = venv / "Scripts" / f"{APP_EXE}.old"
    backup.write_bytes(b"untouched")
    assert ensure(venv, maker, os_name="posix") is None
    (venv / "pyvenv.cfg").unlink()  # the base interpreter's own folder, say
    assert ensure(venv, maker) is None
    (venv / "pyvenv.cfg").write_text("home = C:\\Python312\n", encoding="utf-8")
    (venv / "Scripts" / "pythonw.exe").unlink()
    assert ensure(venv, maker) is None
    assert maker.calls == [] and not (venv / "Scripts" / APP_EXE).exists()
    assert backup.read_bytes() == b"untouched"


def test_a_copy_that_cannot_be_made_leaves_pythonw(
    venv: Path, caplog: pytest.LogCaptureFixture
) -> None:
    maker = Maker()
    maker.fail = AppExeError("kitshot-app.exe did not start Python")
    with caplog.at_level(logging.WARNING, logger="kitshot"):
        assert ensure(venv, maker) is None
    assert "did not start Python" in caplog.text and leftovers(venv) == []
    assert not (venv / "Scripts" / STAMP).exists()


def test_a_failed_remake_keeps_the_working_copy(
    venv: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    maker = Maker()
    exe = ensure(venv, maker)
    assert exe is not None
    stamp = exe.with_name(STAMP).read_bytes()
    maker.fail = OSError("disk full")
    monkeypatch.setattr(os, "rename", lambda *args: pytest.fail("renamed before verifying"))
    monkeypatch.setattr(os, "replace", lambda *args: pytest.fail("installed before verifying"))
    assert ensure(venv, maker, "0.1.3") == exe
    assert exe.read_bytes() == b"launcher|icon|0.1.2" and exe.with_name(STAMP).read_bytes() == stamp
    assert leftovers(venv) == []


@pytest.mark.parametrize("primary_locked", [False, True], ids=["first-backup", "locked-backup"])
def test_a_running_copy_is_updated_and_its_backup_cleaned_on_the_next_start(
    venv: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    primary_locked: bool,
) -> None:
    maker = Maker()
    exe = ensure(venv, maker)
    assert exe is not None
    deny_overwrite(monkeypatch, exe)
    primary = exe.with_name(f"{APP_EXE}.old")
    backup = primary
    if primary_locked:
        primary.write_bytes(b"an older running copy")
        backup = exe.with_name(f"{APP_EXE}.{os.getpid()}.old")
    locked = {primary, backup}
    unlink = Path.unlink

    def unlink_if_stopped(path: Path, missing_ok: bool = False) -> None:
        if path in locked and path.exists():
            raise PermissionError("running image")
        unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink_if_stopped)
    caplog.set_level(logging.INFO, logger="kitshot")
    assert ensure(venv, maker, "0.1.3") == exe
    assert exe.read_bytes() == b"launcher|icon|0.1.3"
    assert exe.with_name(STAMP).read_text(encoding="ascii") == (
        app_exe.stamp_key(b"launcher", b"icon", "0.1.3") + "\n"
    )
    assert backup.read_bytes() == b"launcher|icon|0.1.2"
    if primary_locked:
        assert primary.read_bytes() == b"an older running copy"
    assert "is in use" not in caplog.text

    locked.remove(backup)
    assert ensure(venv, maker, "0.1.3") == exe
    assert not backup.exists()
    if primary_locked:
        assert primary.read_bytes() == b"an older running copy"
        locked.clear()
        assert ensure(venv, maker, "0.1.3") == exe
    assert len(maker.calls) == 2 and "is in use" not in caplog.text
    assert leftovers(venv) == []


def test_cleanup_only_removes_our_backups(venv: Path) -> None:
    maker = Maker()
    exe = ensure(venv, maker)
    assert exe is not None
    backups = [f"{APP_EXE}.old", f"{APP_EXE}.5432.old", f"{APP_EXE}.4321.1.old"]
    keep = ["other.exe.old", f"{APP_EXE}-other.old", f".kitshot-app-{os.getpid() + 1}.exe"]
    for name in backups + keep:
        exe.with_name(name).write_bytes(b"file")
    assert ensure(venv, maker) == exe
    assert all(not exe.with_name(name).exists() for name in backups)
    assert all(exe.with_name(name).read_bytes() == b"file" for name in keep)


def test_a_copy_that_cannot_be_renamed_stays_for_a_later_start(
    venv: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    maker = Maker()
    exe = ensure(venv, maker)
    assert exe is not None
    stamp = exe.with_name(STAMP).read_bytes()
    deny_overwrite(monkeypatch, exe)

    def deny_rename(src: Path, dst: Path) -> None:
        assert src == exe
        raise PermissionError("rename denied")

    monkeypatch.setattr(os, "rename", deny_rename)
    caplog.set_level(logging.INFO, logger="kitshot")
    assert ensure(venv, maker, "0.1.3") == exe
    assert exe.read_bytes() == b"launcher|icon|0.1.2" and exe.with_name(STAMP).read_bytes() == stamp
    assert len(maker.calls) == 2 and leftovers(venv) == []
    assert "is in use" in caplog.text and "rename denied" in caplog.text


@pytest.mark.parametrize("install_error", [PermissionError, OSError, KeyboardInterrupt])
def test_rollback_restores_the_running_copy_after_install_failure(
    venv: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    install_error: type[BaseException],
) -> None:
    maker = Maker()
    exe = ensure(venv, maker)
    assert exe is not None
    stamp = exe.with_name(STAMP).read_bytes()
    deny_overwrite(monkeypatch, exe, install_error("second replace failed"))
    if install_error is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt, match="second replace failed"):
            ensure(venv, maker, "0.1.3")
    else:
        caplog.set_level(logging.INFO, logger="kitshot")
        assert ensure(venv, maker, "0.1.3") == exe
        assert "second replace failed" in caplog.text
    assert exe.read_bytes() == b"launcher|icon|0.1.2" and exe.with_name(STAMP).read_bytes() == stamp
    assert leftovers(venv) == []


def test_failed_rollback_returns_none_and_preserves_the_backup(
    venv: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    maker = Maker()
    exe = ensure(venv, maker)
    assert exe is not None
    stamp = exe.with_name(STAMP).read_bytes()
    deny_overwrite(monkeypatch, exe, PermissionError("second replace denied"))
    rename = os.rename

    def deny_restore(src: Path, dst: Path) -> None:
        if dst == exe:
            raise PermissionError("restore denied")
        rename(src, dst)

    monkeypatch.setattr(os, "rename", deny_restore)
    assert ensure(venv, maker, "0.1.3") is None
    assert "restore denied" in caplog.text
    assert not exe.exists() and exe.with_name(STAMP).read_bytes() == stamp
    assert leftovers(venv) == [f"{APP_EXE}.old"]
    assert exe.with_name(f"{APP_EXE}.old").read_bytes() == b"launcher|icon|0.1.2"


def test_rollback_keeps_a_launcher_installed_by_another_process(
    venv: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    maker = Maker()
    exe = ensure(venv, maker)
    assert exe is not None
    stamp = exe.with_name(STAMP).read_bytes()

    def another_install(src: Path, dst: Path) -> None:
        assert dst == exe
        if not dst.exists():
            dst.write_bytes(b"other launcher")
        raise PermissionError("running image")

    monkeypatch.setattr(os, "replace", another_install)
    assert ensure(venv, maker, "0.1.3") == exe
    assert exe.read_bytes() == b"other launcher" and exe.with_name(STAMP).read_bytes() == stamp
    assert not maker.calls[-1][0].exists()


def test_transient_sharing_violation_discards_the_backup_immediately(
    venv: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    maker = Maker()
    exe = ensure(venv, maker)
    assert exe is not None
    deny_overwrite(monkeypatch, exe)
    assert ensure(venv, maker, "0.1.3") == exe
    assert exe.read_bytes() == b"launcher|icon|0.1.3" and leftovers(venv) == []


def test_a_file_nobody_holds_is_not_in_use(tmp_path: Path) -> None:
    free = tmp_path / "kitshot-app.exe"
    free.write_bytes(b"copy")
    assert not app_exe.in_use(free)
    assert not app_exe.in_use(tmp_path / "missing.exe")


def test_make_appends_what_followed_the_sections_and_checks_the_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    changed: list[tuple[bytes, bytes, str]] = []

    def replace_resources(path: Path, ico: bytes, version: str) -> None:
        changed.append((path.read_bytes(), ico, version))

    monkeypatch.setattr(app_exe, "replace_resources", replace_resources)
    target = tmp_path / ".kitshot-app-1.exe"
    launcher = synthetic_pe(extra=b"metadata", cert=b"S" * 16)
    app_exe.make(target, launcher, b"icon", "0.1.2", starts=lambda exe: exe == target)
    [(image, ico, version)] = changed
    assert len(image) == IMAGE_SIZE and (ico, version) == (b"icon", "0.1.2")
    assert target.read_bytes() == image + b"metadata"

    with pytest.raises(AppExeError, match="did not start Python"):
        app_exe.make(target, launcher, b"icon", "0.1.2", starts=lambda exe: False)
    assert not target.exists()
