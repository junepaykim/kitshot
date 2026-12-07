"""Ownership and retry safety of real files under a temporary Kitshot installation."""

import json
import os
import stat
from contextlib import closing
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace

import pytest

from kitshot.persistence import db, masks
from kitshot.pipeline import retention_paths as paths
from kitshot.platform.locking import LockBusy


@pytest.fixture
def installation(tmp_path):
    with closing(db.connect(tmp_path / "portraits.db")) as conn:
        conn.execute(
            "INSERT INTO careers(id,key,display_name,fingerprint,created_at,updated_at)"
            " VALUES(1,'career','career','[]','now','now')"
        )
        with closing(db.connect(tmp_path / "portraits.db")) as foreground:
            yield conn, foreground, tmp_path


def _image(conn, uid=11, version=1, master=None, check=None, render=None):
    if master is None:
        master = f"masters/career/{uid}/v{version:03d}.png"
    return conn.execute(
        "INSERT INTO images(career_id,unique_id,version,reason,group_name,model,prompt,"
        "negative_prompt,seed,master_path,check_result,render,created_at)"
        " VALUES(1,?,?,'initial','a','model','prompt','','1',?,?,?,'now')",
        (uid, version, master, json.dumps(check or {}), json.dumps(render or {})),
    ).lastrowid


def _put(root, name, contents=b"old file"):
    dest = root / name
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.write_bytes(contents)
    return dest


def _detach(conn, image_id, root):
    master = conn.execute("SELECT master_path FROM images WHERE id=?", (image_id,)).fetchone()[0]
    owned = paths.owned_paths(conn, image_id)
    entries = paths.identify_paths(root, owned)
    with db.transaction(conn):
        conn.execute(
            "UPDATE images SET master_path=NULL,render=NULL,storage_state='purged' WHERE id=?",
            (image_id,),
        )
        conn.execute("DELETE FROM image_masks WHERE image_id=?", (image_id,))
        conn.execute(
            "INSERT INTO portrait_cleanup(image_id,action,phase,eligible_at,scheduled_at,token,"
            "manifest) VALUES(?,'delete_version','sweeping',0,0,'token',?)",
            (image_id, json.dumps({"paths": owned, "remaining": entries, "master_path": master})),
        )
    return {entry["path"]: entry for entry in entries}


def test_exact_rekeyed_version_owns_candidates_picks_and_crop(installation, monkeypatch):
    conn, _, root = installation
    old = "masters/career/10/v001"
    prefix = "masters/career/10/v002"
    selected = prefix + "-pick-a0c1.png"
    crop = prefix + "-reference.webp"
    auto = prefix + ".png"
    candidate = prefix + "-candidates/a0c1-51.webp"
    _image(conn, version=1, master=old + ".png")
    victim = _image(
        conn,
        version=2,
        master=selected,
        check={
            "auto": {"master": auto},
            "candidates": [
                {"attempt": 0, "index": 1, "seed": 51, "path": candidate},
                {"attempt": 1, "index": 0, "seed": 99, "path": prefix + "-candidates/a1c0-99.webp"},
            ],
        },
        render={"reference": {"crop": crop, "master": old + ".png"}},
    )
    fm = _put(root, "FM/graphics/kitshot/10/v002.png")
    conn.execute("UPDATE images SET published_path=? WHERE id=?", (str(fm), victim))
    personal = [
        old + ".png",
        prefix + "0.png",
        prefix + "-pick-a0c11.png",
        prefix + "-candidates/a0c10-51.webp",
        "custom_portraits/career/11.png",
        "models/model-cache/model.bin",
    ]
    owned = {
        selected,
        auto,
        crop,
        candidate,
        prefix + "-pick-a1c0.png",
        prefix + "-candidates/a1c0-99.webp",
    }
    for name in [*owned, *personal]:
        _put(root, name)
    for method in ["rglob", "glob", "iterdir"]:
        monkeypatch.setattr(Path, method, lambda *_: pytest.fail("walked portrait directory"))
    entries = _detach(conn, victim, root)
    assert set(entries) == {*owned, prefix + "-candidates"}
    for entry in entries.values():
        paths.sweep_path(conn, root, victim, "token", entry, fm_user_dir=root / "FM")
    assert all(not (root / name).exists() for name in owned)
    assert all((root / name).read_bytes() == b"old file" for name in personal)
    assert fm.read_bytes() == b"old file"
    assert (root / (prefix + "-candidates")).is_dir()


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("master_path", "/tmp/masters/career/11/v001.png"),
        ("master_path", r"C:\masters\career\11\v001.png"),
        ("master_path", "masters/career/11/../12/v001.png"),
        ("master_path", "masters/career/11/v0001.png"),
        ("master_path", "masters/career/9223372036854775808/v001.png"),
        ("master_path", "masters/career/11/v010.png"),
        ("master_path", "masters/another-career/11/v001.png"),
        ("master_path", "custom_portraits/career/11/v001.png"),
        ("master_path", "graphics/kitshot/career/11/v001.png"),
        ("master_path", "models/career/11/v001.png"),
        ("check_result", '{"auto":{"master":"masters/career/12/v001.png"}}'),
        ("check_result", '{"candidates":[{"path":"masters/career/11/v010.webp"}]}'),
        ("render", '{"reference":{"crop":"masters/career/11/v002-reference.webp"}}'),
    ],
)
def test_reject_bad_metadata_before_detachment(installation, column, value):
    conn, foreground, _ = installation
    image = _image(conn)
    foreground.execute(f"UPDATE images SET {column}=? WHERE id=?", (value, image))
    with pytest.raises(paths.InvalidOwnership):
        paths.owned_paths(conn, image)
    assert foreground.execute("SELECT storage_state FROM images").fetchone()[0] == "full"


def test_ambiguous_physical_version_and_late_reattachment(installation):
    conn, foreground, root = installation
    master = "masters/career/10/v001.png"
    file = _put(root, master)
    image = _image(conn, master=master)
    other = _image(foreground, uid=12, master="masters/career/10/v001-pick-a0c1.png")
    with pytest.raises(paths.InvalidOwnership, match="Ambiguous"):
        paths.owned_paths(conn, image)
    foreground.execute(
        "UPDATE images SET master_path='masters/career/12/v001.png',check_result=? WHERE id=?",
        (json.dumps({"auto": {"master": master.replace("/", "\\").upper()}}), other),
    )
    with pytest.raises(paths.InvalidOwnership, match="Ambiguous"):
        paths.owned_paths(conn, image)
    foreground.execute("DELETE FROM images WHERE id=?", (other,))
    entries = _detach(conn, image, root)
    _image(foreground, uid=12, master=master)
    paths.sweep_path(conn, root, image, "token", entries[master])
    assert file.read_bytes() == b"old file"


@pytest.mark.parametrize(
    "component", ["masters", "masters/career/11", "masters/career/11/v001.png"]
)
def test_redirects_keep_external_target_intact(installation, component):
    conn, _, root = installation
    external = root / "FM/graphics/kitshot"
    external.mkdir(parents=True)
    old = _put(external, "v001.png", b"external")
    link = root / component
    link.parent.mkdir(exist_ok=True, parents=True)
    try:
        if link.suffix:
            link.symlink_to(old)
        else:
            link.symlink_to(external, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"Cannot create test link: {exc}")
    image = _image(conn)
    with pytest.raises(paths.InvalidOwnership):
        paths.identify_paths(root, paths.owned_paths(conn, image))
    assert old.read_bytes() == b"external"


def _mock_reparse(monkeypatch, target, tag):
    original = Path.lstat

    def reparse(path):
        info = original(path)
        if path == target:
            return SimpleNamespace(
                st_mode=info.st_mode,
                st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT,
                st_reparse_tag=tag,
            )
        return info

    monkeypatch.setattr(Path, "lstat", reparse)


def test_windows_reparse_flag_and_fm_root_are_rejected(installation, monkeypatch):
    conn, _, root = installation
    image = _image(conn)
    master = _put(root, "masters/career/11/v001.png")
    with monkeypatch.context() as patch:
        _mock_reparse(patch, master.parent, 0xA0000003)
        with pytest.raises(paths.InvalidOwnership):
            paths.identify_paths(root, paths.owned_paths(conn, image))
    with pytest.raises(ValueError, match="outside FM"):
        paths.identify_paths(root, paths.owned_paths(conn, image), fm_user_dir=root.parent)
    assert master.read_bytes() == b"old file"


def test_retention_accepts_cloud_placeholder_parent(installation, monkeypatch):
    conn, _, root = installation
    image = _image(conn)
    name = "masters/career/11/v001.png"
    master = _put(root, name)
    _mock_reparse(monkeypatch, master.parent, 0x9000001A)
    entries = paths.identify_paths(root, paths.owned_paths(conn, image))
    assert [entry["path"] for entry in entries] == [name]


def test_retries_verify_token_identity_and_missing_files(installation):
    conn, foreground, root = installation
    image = _image(conn)
    master = "masters/career/11/v001.png"
    path = _put(root, master)
    entries = _detach(conn, image, root)
    with pytest.raises(paths.InvalidOwnership, match="Stale"):
        paths.sweep_path(conn, root, image, "expired", entries[master])
    replacement = _put(root, "replacement", b"new")
    os.replace(replacement, path)
    paths.sweep_path(conn, root, image, "token", entries[master])
    assert path.read_bytes() == b"new"
    bad = {**entries[master], "path": "../outside.png"}
    with pytest.raises(paths.InvalidOwnership):
        paths.sweep_path(conn, root, image, "token", bad)
    path.unlink()
    paths.sweep_path(conn, root, image, "token", entries[master])
    foreground.execute("DELETE FROM portrait_cleanup")
    with pytest.raises(paths.InvalidOwnership, match="Stale"):
        paths.sweep_path(conn, root, image, "token", entries[master])


def _matte(conn, image, source, digest):
    name = f"masks/{masks.MODEL}/{digest}.png"
    conn.execute(
        "INSERT INTO image_masks(image_id,master_path,model,source_sha256,mask_path,status)"
        " VALUES(?,?,?,?,?,'done')",
        (image, source, masks.MODEL, digest, name),
    )
    return name


def test_mask_reverse_index_shared_recipe_and_inflight_writer(installation):
    conn, foreground, root = installation
    master = "masters/career/11/v001.png"
    victim = _image(conn)
    digest = "a" * 64
    matte = _matte(conn, victim, master, digest)
    output = _put(root, matte)
    entries = _detach(conn, victim, root)
    survivor = _image(foreground, uid=12)
    _matte(foreground, survivor, "masters/career/12/v001.png", digest)
    paths.sweep_path(conn, root, victim, "token", entries[matte])
    assert output.is_file()
    with db.transaction(foreground):
        foreground.execute("DELETE FROM image_masks WHERE image_id=?", (survivor,))
        foreground.execute(
            "UPDATE images SET master_path=NULL,storage_state='archived',render=? WHERE id=?",
            (json.dumps({"appearance": {"mask_path": matte}}), survivor),
        )
    statements = []
    conn.set_trace_callback(statements.append)
    paths.sweep_path(conn, root, victim, "token", entries[matte])
    assert output.is_file()
    conn.set_trace_callback(None)
    plans = [
        " ".join(r[-1] for r in conn.execute("EXPLAIN QUERY PLAN " + statement))
        for statement in statements
        if statement.startswith("SELECT 1")
    ]
    assert any(
        "SEARCH image_masks USING" in plan and "retention_mask_path" in plan for plan in plans
    )
    assert any("SEARCH images USING INDEX retention_recipe_mask" in plan for plan in plans)
    foreground.execute("UPDATE images SET render=NULL WHERE id=?", (survivor,))
    acquired, release = Event(), Event()

    def writer():
        with masks.output_lock(root):
            acquired.set()
            assert release.wait(5)
            _matte(foreground, survivor, "masters/career/12/v001.png", digest)

    thread = Thread(target=writer)
    thread.start()
    try:
        assert acquired.wait(5)
        with pytest.raises(LockBusy):
            paths.sweep_path(conn, root, victim, "token", entries[matte])
        assert output.is_file()
    finally:
        release.set()
        thread.join(5)
    paths.sweep_path(conn, root, victim, "token", entries[matte])
    assert output.is_file()
    foreground.execute("DELETE FROM image_masks WHERE image_id=?", (survivor,))
    paths.sweep_path(conn, root, victim, "token", entries[matte])
    assert not output.exists()


def test_candidate_directory_recovery_ignores_adjacent_versions(installation):
    conn, _, root = installation
    prefix = "masters/career/11/v001"
    cdir = prefix + "-candidates"
    name = cdir + "/a0c0-1.webp"
    image = _image(
        conn, check={"candidates": [{"path": name, "attempt": 0, "index": 0, "seed": 1}]}
    )
    _put(root, name)
    neighbor = _put(root, prefix + "0-candidates/a0c0-1.webp")
    entries = _detach(conn, image, root)
    assert list(entries) == [name, cdir]
    paths.sweep_path(conn, root, image, "token", entries[name])
    assert (root / cdir).is_dir()
    # Resume after the last file's unlink and before removing its empty directory.
    paths.sweep_path(conn, root, image, "token", entries[cdir])
    paths.sweep_path(conn, root, image, "token", entries[cdir])
    assert not (root / cdir).exists()
    assert neighbor.read_bytes() == b"old file"


def test_preserve_windows_mask_alias_in_full_and_archived_recipe(installation):
    conn, foreground, root = installation
    image = _image(conn)
    digest = "b" * 64
    matte = _matte(conn, image, "masters/career/11/v001.png", digest)
    output = _put(root, matte)
    entry = _detach(conn, image, root)[matte]
    neighbor_master = "masters/career/12/v001.png"
    neighbor = _image(foreground, uid=12)
    _matte(foreground, neighbor, neighbor_master, digest)
    alternate = matte.replace("/", "\\").upper()
    foreground.execute("UPDATE image_masks SET mask_path=? WHERE image_id=?", (alternate, neighbor))
    paths.sweep_path(conn, root, image, "token", entry)
    assert output.exists()
    foreground.execute("DELETE FROM image_masks WHERE image_id=?", (neighbor,))
    for state in ("full", "archived"):
        foreground.execute(
            "UPDATE images SET render=?,storage_state=? WHERE id=?",
            (json.dumps({"appearance": {"mask_path": alternate}}), state, neighbor),
        )
        paths.sweep_path(conn, root, image, "token", entry)
        assert output.exists()


def test_mask_install_holds_fence_until_finish_commits(installation, monkeypatch):
    from PIL import Image

    from kitshot.pipeline.masking import MaskProcessor

    conn, writer, root = installation
    victim = _image(conn)
    master = "masters/career/12/v001.png"
    active = _image(writer, uid=12, master=master)
    writer.execute("UPDATE images SET is_current=1 WHERE id=?", (active,))
    png = _put(root, master)
    Image.new("RGB", (8, 8), "red").save(png)
    digest = masks.digest(png)
    matte = _matte(conn, victim, "masters/career/11/v001.png", digest)
    output = _put(root, matte)
    entry = _detach(conn, victim, root)[matte]
    masks.enqueue_new(writer, active, master)
    task = masks.claim(writer, 1, active)
    assert task
    installed, finish = Event(), Event()
    finish_mask = masks.finish

    def before_commit(*args, **kwargs):
        installed.set()
        assert finish.wait(5)
        return finish_mask(*args, **kwargs)

    monkeypatch.setattr(masks, "finish", before_commit)

    def alpha(rgb):
        mask = Image.new("L", rgb.size)
        mask.putpixel((2, 3), 255)
        return mask

    processor = MaskProcessor(lambda _: alpha)
    thread = Thread(
        target=processor.process, args=(writer, 1, root, task, lambda: False, lambda *_: None)
    )
    thread.start()
    try:
        assert installed.wait(5)
        assert not masks.is_referenced(conn, matte)
        with pytest.raises(LockBusy):
            paths.sweep_path(conn, root, victim, "token", entry)
    finally:
        finish.set()
        thread.join(5)
    assert masks.is_referenced(conn, matte)
    paths.sweep_path(conn, root, victim, "token", entry)
    with Image.open(output) as current:
        assert current.getpixel((2, 3)) == 255


def test_old_physical_uid_reserved_retry_blocks_cleanup(installation):
    conn, foreground, _ = installation
    victim = _image(conn, uid=22, version=3, master="masters/career/11/v003.png")
    foreground.execute(
        "INSERT INTO jobs(career_id,unique_id,kind,group_name,tier,rank,status,reason,created_at,"
        "updated_at,reserved_portrait_version) VALUES(1,11,'initial','a',1,1,'queued','draw','now','now',3)"
    )
    with pytest.raises(LockBusy):
        paths.owned_paths(conn, victim)
    foreground.execute("UPDATE jobs SET reserved_portrait_version=4")
    assert "masters/career/11/v003.png" in paths.owned_paths(conn, victim)


def test_legacy_candidate_identities_resolve_only_inside_own_version(installation):
    conn, _, _ = installation
    prefix = "masters/career/11/v001"
    candidate = prefix + "-candidates/a0c2-20.webp"
    victim = _image(
        conn,
        check={"candidates": [{"path": candidate}, {"attempt": 1, "index": 0, "seed": 42}]},
    )
    assert set(paths.owned_paths(conn, victim)) == {
        prefix + ".png",
        prefix + "-candidates",
        candidate,
        prefix + "-pick-a0c2.png",
        prefix + "-candidates/a1c0-42.webp",
        prefix + "-pick-a1c0.png",
    }


def test_sweeping_revalidates_parent_after_restart(installation):
    conn, _, root = installation
    name = "masters/career/11/v001.png"
    portrait = _put(root, name)
    image = _image(conn)
    entry = _detach(conn, image, root)[name]
    protected = _put(root, "FM/graphics/kitshot/v001.png", b"FM copy")
    old = portrait.parent.with_name("old")
    portrait.parent.rename(old)
    try:
        portrait.parent.symlink_to(protected.parent, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"Cannot create test link: {exc}")
    with pytest.raises(paths.InvalidOwnership):
        paths.sweep_path(conn, root, image, "token", entry, fm_user_dir=root / "FM")
    assert protected.read_bytes() == b"FM copy"
    assert (old / portrait.name).is_file()


def test_selected_only_manual_pick_owns_its_original(installation):
    conn, _, _ = installation
    prefix = "masters/career/11/v001"
    selected = {"attempt": 1, "index": 2, "seed": 42}
    victim = _image(
        conn,
        master=prefix + "-pick-a1c2.png",
        check={"selected": selected, "candidates": [selected]},
    )
    assert set(paths.owned_paths(conn, victim)) == {
        prefix + ".png",
        prefix + "-candidates",
        prefix + "-pick-a1c2.png",
        prefix + "-candidates/a1c2-42.webp",
    }
