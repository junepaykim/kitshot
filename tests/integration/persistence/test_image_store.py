from __future__ import annotations

import os
from pathlib import Path

import pytest
from PIL import Image

from kitshot.persistence import image_store


@pytest.mark.parametrize("stage", ["encode", "replace"])
@pytest.mark.parametrize("suffix", ["png", "webp"])
def test_failed_atomic_replacement_preserves_original_and_removes_partial_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str, stage: str
) -> None:
    image = Image.new("RGB", (16, 24), "teal")
    path = tmp_path / f"portrait.{suffix}"

    def write():
        if suffix == "png":
            image_store.save_png(path, image, {"seed": 1})
        else:
            image_store.save_webp(path, image)

    write()
    original = path.read_bytes()
    if stage == "encode":

        def failed_save(self, temp, **kwargs):
            temp.write_bytes(b"partial")
            raise OSError("encode")

        monkeypatch.setattr(Image.Image, "save", failed_save)
    else:

        def failed_replace(temp, dest):
            assert temp.is_file() and temp.parent == dest.parent
            raise OSError("replace")

        monkeypatch.setattr(image_store.os, "replace", failed_replace)
    with pytest.raises(OSError, match=stage):
        write()
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == original


def test_recovery_cleans_only_kitshot_partial_images(tmp_path: Path) -> None:
    data = tmp_path / "data"
    saved = data / "masters" / "career" / "7" / "v001.png"
    saved.parent.mkdir(parents=True)
    saved.write_bytes(b"completed")
    partial = image_store.worker_temp_path(saved)
    partial.write_bytes(b"incomplete")
    unrelated = saved.with_suffix(".part")
    unrelated.write_bytes(b"keep")
    manual = saved.with_name(f".{saved.stem}-pick-a0c2.png.{'a' * 32}.part")
    manual.write_bytes(b"interrupted pick")
    mask = data / "masks" / "model" / "a.png"
    mask.parent.mkdir(parents=True)
    mask_temp = image_store.worker_temp_path(mask)
    mask_temp.touch()
    other = data / partial.name
    other.touch()
    image_store.cleanup_interrupted_encodes(data, None)
    assert not partial.exists() and not mask_temp.exists() and not manual.exists()
    assert saved.read_bytes() == b"completed" and unrelated.exists() and other.exists()


def test_worker_start_recovers_manual_pick_interrupted_without_a_worker(tmp_path: Path) -> None:
    import sys

    from kitshot.platform.procs import run_quiet

    saved = tmp_path / "masters" / "career" / "7" / "v001-pick-a0c2.png"
    saved.parent.mkdir(parents=True)
    saved.write_bytes(b"completed")
    child = run_quiet(
        [
            sys.executable,
            "-c",
            """\
import os, sys
from pathlib import Path
from kitshot.persistence.image_store import atomic_image, manual_encode_session
with manual_encode_session(Path(sys.argv[1]), None):
    with atomic_image(Path(sys.argv[2]), worker_file=False) as partial:
        partial.write_bytes(b"incomplete")
        os._exit(42)
""",
            str(tmp_path),
            str(saved),
        ],
        timeout=10,
    )
    assert child.returncode == 42
    assert len(list(saved.parent.glob("*.part"))) == 1
    image_store.begin_encode_session(tmp_path, None)
    assert list(saved.parent.iterdir()) == [saved]
    assert saved.read_bytes() == b"completed"


def test_archive_recovery_waits_for_an_active_manual_pick(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    started = Event()

    def recover() -> None:
        started.set()
        image_store.begin_encode_session(tmp_path, None)

    saved = tmp_path / "masters" / "v001-pick-a0c2.png"
    with ThreadPoolExecutor(1) as pool:
        with (
            image_store.manual_encode_session(tmp_path, None),
            image_store.atomic_image(saved, worker_file=False) as partial,
        ):
            partial.write_bytes(b"picked")
            recovery = pool.submit(recover)
            assert started.wait(2)
            with pytest.raises(TimeoutError):
                recovery.result(timeout=0.1)
        recovery.result(timeout=5)
    assert saved.read_bytes() == b"picked"


def test_partial_cleanup_refuses_paths_in_fm(tmp_path: Path) -> None:
    from kitshot.platform.fm_paths import UnsafeOutputPath

    data = tmp_path / "data"
    fm = data / "masters" / "fm"
    games = fm / "games"
    games.mkdir(parents=True)
    partial = image_store.worker_temp_path(games / "portrait.png")
    partial.write_bytes(b"preserve")
    with pytest.raises(UnsafeOutputPath):
        image_store.cleanup_interrupted_encodes(data, fm)
    assert partial.read_bytes() == b"preserve"


def test_companion_walks_archive_only_after_an_unclean_session(config_file, monkeypatch):
    from contextlib import closing
    from unittest.mock import Mock

    from kitshot.persistence.settings import load_paths
    from kitshot.runtime.companion import Companion

    paths = load_paths(config_file)
    cleanup = Mock(wraps=image_store.cleanup_interrupted_encodes)
    monkeypatch.setattr(image_store, "cleanup_interrupted_encodes", cleanup)
    with closing(Companion(paths.db_path, config_file)):
        cleanup.assert_not_called()

    # A killed encoder leaves both its active marker and a partial master.
    image_store.begin_encode_session(paths.data_dir, paths.fm_user_dir)
    partial = image_store.worker_temp_path(paths.data_dir / "masters" / "v001.png")
    partial.parent.mkdir()
    partial.touch()
    with closing(Companion(paths.db_path, config_file)):
        cleanup.assert_called_once_with(paths.data_dir, paths.fm_user_dir)
        assert not partial.exists()
    with closing(Companion(paths.db_path, config_file)):
        cleanup.assert_called_once()


@pytest.mark.skipif(os.name != "nt", reason="Windows path resolution")
def test_worker_accepts_candidate_when_another_writer_creates_its_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kitshot.pipeline.draw_files import master_output_path

    name = "masters/career/9/v001-candidates/a0c2.webp"
    target = tmp_path.resolve() / name
    original_resolve = Path.resolve

    def resolve(path: Path, strict: bool = False) -> Path:
        resolved = original_resolve(path, strict=strict)
        if path == target and not target.parent.exists():
            target.parent.mkdir(parents=True)
            # Windows can retain the extended prefix if the parent appeared mid-lookup.
            spelling = resolved.as_posix()
            return Path(
                "//?/UNC/" + spelling[2:] if spelling.startswith("//") else "//?/" + spelling
            )
        return resolved

    monkeypatch.setattr(Path, "resolve", resolve)
    assert master_output_path(tmp_path, name) == target
    assert target.parent.is_dir()


def test_redirected_worker_output_cannot_replace_a_selected_master(tmp_path: Path) -> None:
    from kitshot.pipeline.draw_files import master_output_path

    folder = tmp_path / "masters" / "career" / "9"
    folder.mkdir(parents=True)
    selected = folder / "v001.png"
    selected.write_bytes(b"selected")
    path = folder / "v002.png"
    try:
        path.symlink_to(selected)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")
    with pytest.raises(ValueError, match="master output"):
        master_output_path(tmp_path, path.relative_to(tmp_path).as_posix())
    assert selected.read_bytes() == b"selected"
