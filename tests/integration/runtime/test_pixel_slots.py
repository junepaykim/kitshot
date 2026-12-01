from __future__ import annotations

import errno
import mmap
import os
from pathlib import Path
from threading import Event

import pytest
from PIL import Image

from kitshot.platform.fm_paths import UnsafeOutputPath
from kitshot.runtime.pixel_slots import PixelSlots, write_slot


def test_full_disk_allocating_a_slot_releases_its_capacity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    slots = PixelSlots(tmp_path)

    def disk_full(fd: int, offset: int, length: int) -> None:
        assert offset == 0 and length == 18
        raise OSError(errno.ENOSPC, "disk full")

    with monkeypatch.context() as patch:
        patch.setattr(os, "posix_fallocate", disk_full, raising=False)
        with pytest.raises(OSError) as exc:
            slots.acquire("job:1", "master", 2, 3, Event())
        assert exc.value.errno == errno.ENOSPC
        assert not list((tmp_path / "worker-slots").iterdir())

    name = slots.acquire("job:2", "master", 2, 3, Event(), wait_for_capacity=False)
    assert name is not None
    slots.release(name)


@pytest.mark.parametrize("available", [True, False], ids=["unsupported-filesystem", "no-fallocate"])
def test_sparse_slot_fallback_writes_without_a_memory_mapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, available: bool
) -> None:
    def unsupported(fd: int, offset: int, length: int) -> None:
        raise OSError(errno.EOPNOTSUPP, "filesystem does not support preallocation")

    if available:
        monkeypatch.setattr(os, "posix_fallocate", unsupported, raising=False)
    else:
        monkeypatch.delattr(os, "posix_fallocate", raising=False)
    monkeypatch.setattr(mmap, "mmap", lambda *args, **kwargs: pytest.fail("sparse writable mmap"))
    slots = PixelSlots(tmp_path)
    image = Image.new("RGB", (13, 7), "salmon")
    name = slots.acquire("job:1", "candidate", *image.size, Event())
    assert name is not None
    write_slot(tmp_path, name, image)
    assert (tmp_path / name).read_bytes() == image.tobytes()
    slots.release(name)


def test_new_companion_fences_orphaned_rgb_writer_and_recovers_scratch(tmp_path: Path) -> None:
    image = Image.new("RGB", (13, 7), "salmon")
    previous = PixelSlots(tmp_path)
    stale = previous.acquire("job:1", "candidate", *image.size, Event())
    unrelated = tmp_path / "worker-slots" / "user.rgb"
    unrelated.write_bytes(b"keep")
    # Simulate an abrupt exit with an acquired but unsubmitted slot.
    active = PixelSlots(tmp_path)
    name = active.acquire("job:2", "candidate", *image.size, Event())
    assert name != stale
    with pytest.raises(FileNotFoundError):
        write_slot(tmp_path, stale, image)
    with pytest.raises(ValueError, match="size"):
        write_slot(tmp_path, name, Image.new("RGB", (1, 1)))
    write_slot(tmp_path, name, image)
    active.submit("job:2", name, "candidate")
    with active.read(name) as snapshot:
        assert snapshot.mode == "RGB" and snapshot.tobytes() == image.tobytes()
    active.release(name)
    assert list(unrelated.parent.iterdir()) == [unrelated] and unrelated.read_bytes() == b"keep"


def test_rgb_handoff_rejects_a_link_to_another_file(tmp_path: Path) -> None:
    owner = PixelSlots(tmp_path)
    name = owner.acquire("job:1", "master", 2, 3, Event())
    target = tmp_path / "user-file"
    original = bytes(18)
    target.write_bytes(original)
    local = tmp_path / name
    local.unlink()
    os.link(target, local)
    with pytest.raises(ValueError, match="private regular file"):
        write_slot(tmp_path, name, Image.new("RGB", (2, 3), "red"))
    owner.discard_unsubmitted("job:1")
    assert target.read_bytes() == original


def test_rgb_scratch_must_be_outside_fm_and_under_kitshot_data(tmp_path: Path) -> None:
    fm = tmp_path / "fm"
    games = fm / "games"
    games.mkdir(parents=True)
    with pytest.raises(UnsafeOutputPath):
        PixelSlots(games, fm)
    assert not list(games.iterdir())
    data = tmp_path / "data"
    data.mkdir()
    try:
        (data / "worker-slots").symlink_to(games, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")
    with pytest.raises(ValueError, match="inside Kitshot data"):
        PixelSlots(data, fm)
    assert not list(games.iterdir())
