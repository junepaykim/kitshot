from __future__ import annotations

import os
import stat
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from kitshot.core.settings_values import IMAGE_MODELS
from kitshot.persistence import encode_journal, image_store, masks


@pytest.mark.parametrize(
    ("primary", "target", "current_model", "current_gender", "present", "adapter", "problem"),
    [
        ("zimage_turbo", "realvis", "realvis", "woman", True, True, None),
        (
            "realvis",
            "zimage_turbo",
            "realvis",
            "woman",
            True,
            True,
            "Z-Image-Turbo takes no reference picture",
        ),
        (
            "realvis",
            "animagine",
            "realvis",
            "woman",
            True,
            True,
            "the current picture was drawn by SG161222/RealVisXL_V5.0",
        ),
        ("realvis", "animagine", "animagine", "man", True, True, "the current picture is of a man"),
        (
            "zimage_turbo",
            "realvis",
            "realvis",
            "woman",
            False,
            True,
            "picture file missing: master.png",
        ),
        ("realvis", "animagine", None, "woman", False, True, "no current picture"),
        (
            "realvis",
            "animagine",
            "animagine",
            "woman",
            True,
            False,
            "Animagine XL 4.0 takes no reference picture",
        ),
    ],
)
def test_reference_problem_uses_target_model_and_existing_reasons(
    settings, tmp_path, primary, target, current_model, current_gender, present, adapter, problem
):
    settings = replace(
        settings,
        style=replace(settings.style, model=primary),
        paths=replace(settings.paths, data_dir=tmp_path),
    )
    if present:
        (tmp_path / "master.png").touch()
    master = (
        {
            "master_path": "master.png",
            "gender": current_gender,
            "model": IMAGE_MODELS[current_model].repo,
        }
        if current_model is not None
        else None
    )
    assert (
        image_store.reference_problem(
            settings, master, gender="woman", model_key=target, adapter=adapter
        )
        == problem
    )


def test_reference_problem_keeps_renderer_override_separate_from_model_capability(
    settings, tmp_path
):
    settings = replace(settings, paths=replace(settings.paths, data_dir=tmp_path))
    master = {"master_path": "master.png", "gender": "woman", "model": "fixture/renderer"}
    (tmp_path / "master.png").touch()
    assert (
        image_store.reference_problem(
            settings, master, gender="woman", model_key="realvis", renderer_model="fixture/renderer"
        )
        is None
    )
    assert (
        image_store.reference_problem(
            settings,
            master,
            gender="woman",
            model_key="zimage_turbo",
            renderer_model="fixture/renderer",
        )
        == "Z-Image-Turbo takes no reference picture"
    )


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


def test_recovery_cleans_only_registered_outputs_without_a_walk(
    tmp_path: Path, monkeypatch
) -> None:
    data = tmp_path / "data"
    saved = data / "masters" / "career" / "7" / "v001.png"
    saved.parent.mkdir(parents=True)
    saved.write_bytes(b"completed")
    partial = image_store.worker_temp_path(saved)
    with encode_journal.generated_output(data):
        encode_journal.register(saved, partial)
    partial.write_bytes(b"incomplete")
    unrelated = saved.with_suffix(".part")
    unrelated.write_bytes(b"keep")
    manual = saved.with_name(f".{saved.stem}-pick-a0c2.png.{'a' * 32}.part")
    manual.write_bytes(b"unregistered legacy pick")
    mask = data / "masks" / "model" / ("a" * 64 + ".png")
    mask.parent.mkdir(parents=True)
    mask_temp = image_store.worker_temp_path(mask)
    with image_store.mask_output_session(data):
        encode_journal.register(mask, mask_temp)
        mask_temp.touch()
    other = data / partial.name
    other.touch()
    with monkeypatch.context() as patch:
        patch.setattr(os, "scandir", lambda *args: pytest.fail("portrait tree walk"))
        patch.setattr(Path, "rglob", lambda *args: pytest.fail("portrait tree walk"))
        image_store.begin_encode_session(data, None)
    assert not partial.exists() and not mask_temp.exists() and manual.exists()
    assert saved.read_bytes() == b"completed" and unrelated.exists() and other.exists()


def test_encode_sessions_and_recovery_under_a_symlinked_parent(tmp_path: Path) -> None:
    from kitshot.pipeline.draw_files import master_output_path

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    link = tmp_path / "linked-workspace"
    try:
        link.symlink_to(workspace, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")
    data = link / "data"
    pick = data / "masters/career/7/v001-pick-a0c1.png"
    with image_store.manual_encode_lock(data, None) as marker:
        with (
            image_store.mark_manual_encoding(marker, image_id=1),
            image_store.atomic_image(pick, worker_file=False) as part,
        ):
            part.write_bytes(b"manual pick")
        assert encode_journal.pending(data)
    assert not encode_journal.pending(data)

    master = master_output_path(data, "masters/career/7/v002.png")
    with encode_journal.generated_output(data), image_store.atomic_image(master) as part:
        part.write_bytes(b"interrupted draw")
    assert encode_journal.pending(data)
    assert image_store.begin_encode_session(data, None).is_file()
    assert not encode_journal.pending(data)
    assert not master.exists()
    assert pick.read_bytes() == b"manual pick"


@pytest.mark.parametrize(
    ("tag", "expected"),
    [
        pytest.param(0x9000001A, nullcontext(), id="cloud"),
        pytest.param(0xA0000003, pytest.raises(ValueError, match="lock"), id="junction"),
        pytest.param(0xA000000C, pytest.raises(ValueError, match="lock"), id="symlink"),
    ],
)
def test_mask_output_lock_checks_the_reparse_tag(tmp_path, monkeypatch, tag, expected):
    lock = tmp_path / "mask-output.lock"
    lock.touch()
    original = Path.lstat

    def reparse(path):
        info = original(path)
        if path == lock:
            return SimpleNamespace(
                st_mode=info.st_mode,
                st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT,
                st_reparse_tag=tag,
            )
        return info

    monkeypatch.setattr(Path, "lstat", reparse)
    with expected, masks.output_lock(tmp_path):
        pass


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


def test_archive_recovery_waits_for_an_active_manual_pick(tmp_path: Path, monkeypatch) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import contextmanager
    from threading import Event

    from kitshot.platform.locking import LockBusy, file_lock

    blocked = Event()

    @contextmanager
    def observe_recovery_lock(path, *, blocking):
        assert path == tmp_path / "manual-encodes.lock" and blocking
        with pytest.raises(LockBusy), file_lock(path, blocking=False):
            pass
        blocked.set()
        with file_lock(path, blocking=blocking):
            yield

    saved = tmp_path / "masters/career/7/v001-pick-a0c2.png"
    with ThreadPoolExecutor(1) as pool:
        with (
            image_store.manual_encode_session(tmp_path, None),
            image_store.atomic_image(saved, worker_file=False) as partial,
        ):
            partial.write_bytes(b"picked")
            with monkeypatch.context() as patch:
                patch.setattr(image_store, "file_lock", observe_recovery_lock)
                recovery = pool.submit(image_store.begin_encode_session, tmp_path, None)
                assert blocked.wait(5)
                assert not recovery.done() and partial.read_bytes() == b"picked"
        recovery.result(timeout=5)
    assert saved.read_bytes() == b"picked"


def test_partial_cleanup_refuses_paths_in_fm(tmp_path: Path) -> None:
    from kitshot.platform.fm_paths import UnsafeOutputPath

    data = tmp_path / "data"
    fm = data / "masters" / "fm"
    games = fm / "games"
    games.mkdir(parents=True)
    partial = image_store.worker_temp_path(games / "portrait.png")
    with encode_journal.output_session(data, "manual"):
        encode_journal.register(games / "portrait.png", partial)
        partial.write_bytes(b"preserve")
    with pytest.raises(UnsafeOutputPath):
        image_store.cleanup_interrupted_encodes(data, fm)
    assert partial.read_bytes() == b"preserve"


def test_companion_recovers_named_outputs_only_after_an_unclean_session(config_file, monkeypatch):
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
    saved = paths.data_dir / "masters" / "career" / "7" / "v001.png"
    partial = image_store.worker_temp_path(saved)
    partial.parent.mkdir(parents=True)
    with encode_journal.generated_output(paths.data_dir):
        encode_journal.register(saved, partial)
        partial.touch()
    with closing(Companion(paths.db_path, config_file)):
        cleanup.assert_called_once_with(paths.data_dir, paths.fm_user_dir, database=paths.db_path)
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


@pytest.mark.parametrize("cut", ["unbound", "rolled_back", "committed", "acknowledged"])
def test_recovery_keeps_only_committed_draw_files_across_cutover(conn, tmp_path: Path, cut):
    from kitshot.persistence import db

    owner = "masters/career/7/v001"
    master = owner + ".png"
    candidate = owner + "-candidates/a0c0-23.webp"
    extra = owner + "-candidates/a1c1-45.webp"
    crop = owner + "-reference.webp"
    modified = owner + "-candidates/a1c2-55.webp"
    names = [candidate, extra, crop, master, modified]
    with encode_journal.generated_output(tmp_path):
        for name in names:
            with image_store.atomic_image(tmp_path / name) as part:
                part.write_bytes(b"portrait")
        # The interrupted attempt had installed this extra candidate twice on retries.
        with image_store.atomic_image(tmp_path / extra) as part:
            part.write_bytes(b"retry")

    # Recovery must never delete a path later replaced with another file.
    other = tmp_path / "other"
    other.write_bytes(b"replacement")
    os.replace(other, tmp_path / modified)
    conn.execute(
        "INSERT INTO careers(id,key,display_name,fingerprint,created_at,updated_at)"
        " VALUES(1,'career','Career','x','0','0')"
    )
    if cut != "unbound":
        with db.transaction(conn, rollback=cut == "rolled_back"):
            # The logical UID can already differ from the immutable folder after repair.
            image_id = conn.execute(
                "INSERT INTO images(career_id,unique_id,version,reason,group_name,model,"
                "prompt,negative_prompt,seed,created_at,master_path)"
                " VALUES(1,77,1,'initial','a','m','p','n',1,'0',?)",
                (master,),
            ).lastrowid
            batch = encode_journal.bind_draw(
                tmp_path,
                master,
                image_id,
                {"candidates": [{"path": candidate}]},
                {"reference": {"crop": crop, "master": extra}},
            )
        if cut == "acknowledged":
            encode_journal.finish_draw(tmp_path, conn, batch, image_id, lambda: None)
            assert not (tmp_path / extra).exists()
    with image_store.direct_encode_session(tmp_path, None, conn):
        for name in names:
            keep = name == modified or (
                cut in ("committed", "acknowledged") and name in (candidate, master, crop)
            )
            assert (tmp_path / name).exists() is keep
    assert not encode_journal.pending(tmp_path)
    assert not (tmp_path / "worker-encodes.active").exists()


def test_failed_recovery_retries_named_output_after_sharing_violation(tmp_path, monkeypatch):
    name = tmp_path / "masters" / "career" / "7" / "v001-reference.webp"
    with encode_journal.generated_output(tmp_path), image_store.atomic_image(name) as partial:
        partial.write_bytes(b"orphan")
    unlink = Path.unlink

    def locked(path, **kwargs):
        if path == name:
            raise PermissionError(13, "sharing violation")
        return unlink(path, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", locked)
        with pytest.raises(PermissionError):
            image_store.begin_encode_session(tmp_path, None)
    assert name.is_file() and encode_journal.pending(tmp_path)
    image_store.begin_encode_session(tmp_path, None)
    assert not name.exists() and not encode_journal.pending(tmp_path)


def test_crash_during_batch_promotion_cleans_only_this_draw(tmp_path, monkeypatch):
    from kitshot.pipeline import draw_files

    batch = "masters/career/8/v002"
    names = [batch + f"-candidates/a0c{i}-{i}.webp" for i in range(3)]
    for name in names:
        draw_files.save_candidate(tmp_path, name, Image.new("RGB", (4, 4)), "1:1")
    old = tmp_path / batch.replace("v002", "v001.png")
    old.parent.mkdir(parents=True)
    old.write_bytes(b"prior selection")
    move = os.replace

    def interrupted(source, dest):
        if dest.name == "a0c1-1.webp":
            raise PermissionError("sharing violation")
        return move(source, dest)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", interrupted)
        with pytest.raises(PermissionError):
            encode_journal.promote_candidates(
                tmp_path, batch + ".png", {"candidates": [{"path": n} for n in names]}
            )
    assert (tmp_path / names[0]).is_file()
    assert encode_journal.candidate_staging_path(tmp_path, names[1]).is_file()
    image_store.begin_encode_session(tmp_path, None)
    assert not encode_journal.pending(tmp_path)
    assert not any((tmp_path / n).exists() for n in names)
    assert old.read_bytes() == b"prior selection"
