import stat
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from kitshot.platform.locking import LockBusy
from kitshot.platform.retention_locks import SLOTS, retention_slot


def test_slot_collision_defers_only_that_slot_and_install(tmp_path: Path):
    installation = tmp_path / "first"
    entered = Event()
    release = Event()

    def hold():
        with retention_slot(installation, 5):
            entered.set()
            assert release.wait(5)

    with ThreadPoolExecutor(1) as pool:
        thread = pool.submit(hold)
        try:
            assert entered.wait(5)
            with pytest.raises(LockBusy), retention_slot(installation, 5 + SLOTS):
                pytest.fail("same slot admitted another thread")
            with retention_slot(installation, 6), retention_slot(tmp_path / "second", 5):
                pass
        finally:
            release.set()
        thread.result()
    for image_id in range(2 * SLOTS):
        with retention_slot(installation, image_id):
            pass
    assert len(list((installation / "locks").iterdir())) == SLOTS


def test_slot_collision_between_processes(tmp_path: Path):
    import sys

    from kitshot.platform.procs import run_quiet

    script = """
import sys
from pathlib import Path
from kitshot.platform.locking import LockBusy
from kitshot.platform.retention_locks import retention_slot
try:
    with retention_slot(Path(sys.argv[1]), 65):
        pass
except LockBusy:
    sys.exit(42)
"""
    with retention_slot(tmp_path, 1):
        result = run_quiet([sys.executable, "-c", script, str(tmp_path)], timeout=10)
    assert result.returncode == 42


def test_slot_under_symlinked_parent(tmp_path: Path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(workspace, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")

    with retention_slot(alias / "data", 1):
        assert (workspace / "data/locks/retention-1.lock").is_file()


@pytest.mark.parametrize("component", ["data", "data/locks"])
@pytest.mark.parametrize(
    ("tag", "redirects"),
    [
        pytest.param(0x9000001A, False, id="cloud"),
        pytest.param(0xA0000003, True, id="junction"),
        pytest.param(0xA000000C, True, id="symlink"),
    ],
)
def test_slot_checks_windows_reparse_tag(tmp_path: Path, monkeypatch, component, tag, redirects):
    data = tmp_path / "data"
    locks = data / "locks"
    locks.mkdir(parents=True)
    tagged = tmp_path / component
    lstat = Path.lstat

    def tagged_lstat(path):
        info = lstat(path)
        if path == tagged:
            return SimpleNamespace(
                st_mode=info.st_mode,
                st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT,
                st_reparse_tag=tag,
            )
        return info

    monkeypatch.setattr(Path, "lstat", tagged_lstat)
    lock_file = locks / "retention-1.lock"
    if redirects:
        with pytest.raises(ValueError, match="Redirected"), retention_slot(data, 1):
            pytest.fail("opened a lock through a redirect")
        assert not lock_file.exists()
    else:
        with retention_slot(data, 1):
            assert lock_file.is_file()


@pytest.mark.parametrize("redirect_folder", [False, True])
def test_redirected_slot_refused(tmp_path: Path, redirect_folder: bool):
    private = tmp_path / "data"
    folder = private / "locks"
    private.mkdir()
    target = tmp_path / "elsewhere"
    target.mkdir()
    try:
        if redirect_folder:
            folder.symlink_to(target, target_is_directory=True)
        else:
            folder.mkdir()
            (folder / "retention-1.lock").symlink_to(target / "lock")
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")
    with pytest.raises(ValueError, match="Redirected"), retention_slot(private, 1):
        pytest.fail("opened redirected lock")
    assert not list(target.iterdir())


def test_redirected_data_dir_cannot_create_any_lock(tmp_path: Path):
    target = tmp_path / "cache"
    target.mkdir()
    data = tmp_path / "data"
    try:
        data.symlink_to(target, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")
    with pytest.raises(ValueError, match="Redirected"), retention_slot(data, 1):
        pytest.fail("followed redirected install directory")
    assert not list(target.iterdir())
