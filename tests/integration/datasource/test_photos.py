"""photos.py: who FM27 shows a photo for, from its catalog and the user's facepacks."""

from __future__ import annotations

import gc
import multiprocessing
import os
import re
import sqlite3
import tracemalloc
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest
from support.paths import ROOT
from support.photos import catalog, config_xml

from kitshot.datasource import photos
from kitshot.datasource.photos import CATALOG_DIR, facepack_ids, game_photo_ids, scan
from kitshot.persistence import photo_index
from kitshot.persistence.settings import Paths

# Frozen pre-optimization parser and aggregate used as the compatibility and memory baseline.
_REFERENCE_MAPPING = re.compile(
    rb"""\bto\s*=\s*["']graphics/pictures/person/(?:r-)?([0-9]{1,10})/portrait["']""", re.IGNORECASE
)


def reference_ids(contents: bytes) -> frozenset[int]:
    return frozenset(int(raw) for raw in _REFERENCE_MAPPING.findall(contents))


def reference_aggregate(paths: Paths, configs: list[list]) -> frozenset[int]:
    ids = set()
    for rel, size, mtime, file_id in configs:
        path = paths.graphics_dir / rel
        contents = path.read_bytes()
        after = path.stat()
        if (after.st_size, after.st_mtime_ns, after.st_ino) != (size, mtime, file_id):
            raise OSError(f"facepack mapping changed while reading {path}")
        ids.update(reference_ids(contents))
    return frozenset(ids)


# --- parsing --------------------------------------------------------------------------------


def test_game_photo_ids_reads_person_keys_only() -> None:
    assert game_photo_ids(catalog(29084521, 2000109162, 37084661)) == {
        29084521,
        2000109162,
        37084661,
    }
    assert game_photo_ids(b"") == frozenset()


def test_facepack_ids_reads_portrait_mappings() -> None:
    assert facepack_ids(config_xml(1, 22, 2000000001)) == {1, 22, 2000000001}
    assert facepack_ids(config_xml(5, quote="'")) == {5}


def test_facepack_ids_ignores_other_mappings() -> None:
    xml = (
        b'<record from="logo" to="graphics/pictures/club/7/logo"/>'
        b'<record from="9" to="graphics/pictures/person/9/icon"/>'
    )
    assert facepack_ids(xml) == frozenset()


def test_facepack_ids_reads_the_target_not_the_file_name() -> None:
    xml = b'<record to="graphics/pictures/person/123/portrait" from="faces/abc"/>'
    assert facepack_ids(xml) == {123}


# --- scanning -------------------------------------------------------------------------------


@pytest.fixture
def paths(tmp_path: Path) -> Paths:
    p = Paths(
        fm_user_dir=tmp_path / "fm",
        data_dir=tmp_path / "data",
        fm_install_dir=tmp_path / "install",
    )
    p.graphics_dir.mkdir(parents=True)
    return p


def install_catalog(paths: Paths, *ids: int, digest: str = "abc") -> None:
    folder = paths.fm_install_dir / CATALOG_DIR
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "catalog_info.bin").write_bytes(catalog(*ids))
    (folder / "catalog_info.hash").write_text(digest)


def write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


@pytest.mark.parametrize("have_catalog", [True, False])
def test_public_parser_and_multifile_scan_match_reference(paths: Paths, have_catalog: bool) -> None:
    if have_catalog:
        install_catalog(paths, 42)
    fixtures = [
        b"",
        b"\xffmalformed XML <record from='1' broken",
        b"""<record TO = 'GRAPHICS/Pictures/person/R-00017/PORTRAIT'/>
            to = "graphics/pictures/person/17/portrait"
            to\t=\n"graphics/pictures/person/0/portrait"
            to='graphics/pictures/person/4294967295/portrait"
            to="graphics/pictures/person/12345678901/portrait"
            unto="graphics/pictures/person/8/portrait"
            to="graphics/pictures/club/9/logo"
            to="graphics/pictures/person/10/icon" """,
        config_xml(17, 42, 42, quote="'"),
    ]
    for i, contents in enumerate(fixtures):
        parsed = facepack_ids(contents)
        assert type(parsed) is frozenset and parsed == reference_ids(contents)
        write(paths.graphics_dir / str(i) / "config.xml", contents)
    write(paths.graphics_dir / "KitShot" / "nested" / "config.xml", config_xml(1234))
    with patch.object(photos, "_facepack_ids", reference_aggregate):
        expected = scan(paths)
    actual = scan(paths)
    assert actual == expected
    assert actual.index.facepack == {0, 17, 42, 4294967295}
    assert type(actual.index.facepack) is frozenset
    assert bool(actual.index.warnings) == (not have_catalog)


def measured_scan(paths: Paths, reference: bool) -> tuple[photos.PhotoScan, int, int]:
    """Measure one complete scan in a fresh interpreter, returning bytes traced at return."""
    aggregate = reference_aggregate if reference else photos._facepack_ids
    with patch.object(photos, "_facepack_ids", aggregate):
        gc.collect()
        tracemalloc.start()
        try:
            result = scan(paths)
            retained, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    return result, retained, peak


def test_large_scan_reduces_peak_allocations(paths: Paths, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(ROOT)  # Spawned workers import pytest's full test module name.
    ids = range(2_000_000_000, 2_000_300_000)
    install_catalog(paths, 1)
    mapping = paths.graphics_dir / "large" / "config.xml"
    write(mapping, config_xml(*ids))
    # Both interpreters read the same bytes on disk; input generation is outside tracing.
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1
    ) as pool:
        before, old_retained, old_peak = pool.submit(measured_scan, paths, True).result()
        after, new_retained, new_peak = pool.submit(measured_scan, paths, False).result()
    assert before == after
    assert after.index.facepack == frozenset(ids)
    assert new_peak < old_peak
    print(
        f"IDs={len(ids)} XML bytes={mapping.stat().st_size}; "
        f"reference peak={old_peak} retained={old_retained}; "
        f"optimized peak={new_peak} retained={new_retained}"
    )


def test_scan_reads_the_catalog_and_every_facepack_but_ours(paths: Paths) -> None:
    install_catalog(paths, 1, 2)
    g = paths.graphics_dir
    write(g / "megapack" / "config.xml", config_xml(2, 3))
    write(g / "faces" / "newgens" / "config.xml", config_xml(4))
    write(g / "kitshot" / "career" / "config.xml", config_xml(99))  # ours: never counts
    write(g / "facegen" / "career" / "config.xml", config_xml(98))
    result = scan(paths)
    assert result.index is not None
    assert result.index.game == {1, 2}
    assert result.index.facepack == {2, 3, 4, 98}
    assert result.index.warnings == ()
    assert [c[0] for c in result.state["configs"]] == [
        "facegen/career/config.xml",
        "faces/newgens/config.xml",
        "megapack/config.xml",
    ]


def test_an_unchanged_scan_reads_nothing_again(
    paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_catalog(paths, 1)
    write(paths.graphics_dir / "pack" / "config.xml", config_xml(2))
    first = scan(paths)
    monkeypatch.setattr(Path, "read_bytes", lambda path: pytest.fail(f"unexpected read: {path}"))
    second = scan(paths, first.state)
    assert second.index is None
    assert photos.fingerprint(second.state) == photos.fingerprint(first.state)


def test_a_changed_facepack_or_catalog_is_read_again(paths: Paths) -> None:
    install_catalog(paths, 1)
    config = paths.graphics_dir / "pack" / "config.xml"
    write(config, config_xml(2))
    state = scan(paths).state

    write(config, config_xml(2, 3, 4))
    changed = scan(paths, state)
    assert changed.index is not None and changed.index.facepack == {2, 3, 4}

    install_catalog(paths, 1, 5, digest="def")
    updated = scan(paths, changed.state)
    assert updated.index is not None and updated.index.game == {1, 5}

    config.unlink()
    removed = scan(paths, updated.state)
    assert removed.index is not None and removed.index.facepack == frozenset()


def test_a_new_facepack_folder_is_found(paths: Paths) -> None:
    install_catalog(paths, 1)
    state = scan(paths).state
    write(paths.graphics_dir / "new" / "deep" / "config.xml", config_xml(7))
    result = scan(paths, state)
    assert result.index is not None and result.index.facepack == {7}


def test_a_new_facepack_is_found_when_empty_root_metadata_is_unchanged(
    paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_catalog(paths, 1)
    graphics = paths.graphics_dir
    stat = Path.stat
    stamp = graphics.stat()
    monkeypatch.setattr(
        Path, "stat", lambda path, **kw: stamp if path == graphics else stat(path, **kw)
    )
    initial = scan(paths)
    assert initial.index is not None and initial.index.facepack == frozenset()

    write(graphics / "new" / "deep" / "config.xml", config_xml(7))
    refreshed = scan(paths, initial.state)
    assert refreshed.index is not None and refreshed.index.facepack == {7}

    monkeypatch.setattr(photos.os, "scandir", lambda path: pytest.fail(f"unexpected list: {path}"))
    monkeypatch.setattr(Path, "read_bytes", lambda path: pytest.fail(f"unexpected read: {path}"))
    assert scan(paths, refreshed.state).index is None


def test_atomic_pack_replacement_with_preserved_archive_times(paths: Paths) -> None:
    mapping = paths.graphics_dir / "pack" / "config.xml"
    write(mapping, config_xml(1))
    initial = scan(paths)
    old = mapping.stat()
    replacement = mapping.with_suffix(".incoming")
    write(replacement, config_xml(2))
    if replacement.stat().st_ino == old.st_ino:
        pytest.skip("filesystem does not expose distinct file IDs")
    os.utime(replacement, ns=(old.st_atime_ns, old.st_mtime_ns))
    replacement.replace(mapping)
    assert mapping.stat().st_mtime_ns == old.st_mtime_ns and mapping.stat().st_size == old.st_size
    assert scan(paths, initial.state).index.facepack == {2}


def test_an_unchanged_folder_is_not_listed_again(
    paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_catalog(paths, 1)
    pack = paths.graphics_dir / "pack"
    write(pack / "config.xml", config_xml(2))
    for i in range(5):
        write(pack / f"{i}.png", b"")
    state = scan(paths).state

    listed: list[str] = []
    real = os.scandir

    def spy(path: os.PathLike[str] | str) -> object:
        listed.append(str(path))
        return real(path)

    monkeypatch.setattr(photos.os, "scandir", spy)
    assert scan(paths, state).index is None
    assert listed == []

    # A file added to the pack changes its folder's time: that one folder is listed again.
    write(pack / "5.png", b"")
    os.utime(pack, ns=(1, 1))
    scan(paths, state)
    assert listed == [str(pack)]


def test_a_missing_catalog_leaves_game_photos_unknown(paths: Paths) -> None:
    write(paths.graphics_dir / "pack" / "config.xml", config_xml(2))
    result = scan(paths)
    assert result.index is not None
    assert result.index.game is None
    assert result.index.facepack == {2}
    assert "could not be read" in result.index.warnings[0]


def test_a_catalog_without_person_keys_is_unknown_not_empty(paths: Paths) -> None:
    install_catalog(paths)
    result = scan(paths)
    assert result.index is not None and result.index.game is None
    assert "names no photos" in result.index.warnings[0]


def test_no_graphics_folder_means_no_facepacks(tmp_path: Path) -> None:
    paths = Paths(tmp_path / "fm", tmp_path / "data", tmp_path / "install")
    install_catalog(paths, 1)
    result = scan(paths)
    assert result.index is not None and result.index.facepack == frozenset()


# --- the database ---------------------------------------------------------------------------


def test_store_writes_the_ids_and_status(conn: sqlite3.Connection, paths: Paths) -> None:
    assert photo_index.status(conn) is None
    install_catalog(paths, 1, 2)
    write(paths.graphics_dir / "pack" / "config.xml", config_xml(2, 3))
    assert photo_index.store(conn, scan(paths))
    rows = conn.execute("SELECT unique_id, game, facepack FROM photos ORDER BY 1").fetchall()
    assert [tuple(r) for r in rows] == [(1, 1, 0), (2, 1, 1), (3, 0, 1)]
    s = photo_index.status(conn)
    assert s is not None
    assert (s.game_known, s.game, s.facepack, s.facepack_files) == (True, 2, 2, 1)


def test_an_unchanged_scan_keeps_the_stored_ids(conn: sqlite3.Connection, paths: Paths) -> None:
    install_catalog(paths, 1)
    photo_index.store(conn, scan(paths))
    changed_at = conn.execute("SELECT changed_at FROM photo_scan").fetchone()[0]
    again = scan(paths, photo_index.stored_state(conn))
    assert not photo_index.store(conn, again)
    assert conn.execute("SELECT COUNT(*) FROM photos").fetchone()[0] == 1
    assert conn.execute("SELECT changed_at FROM photo_scan").fetchone()[0] == changed_at


def test_concurrent_save_scan_cannot_replace_a_newer_facepack_index(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    install_catalog(paths, 1)
    mapping = paths.graphics_dir / "pack" / "config.xml"
    write(mapping, config_xml(2))
    slow = scan(paths, {})
    write(mapping, config_xml(3, 4))
    assert photo_index.store(conn, scan(paths, {}))
    assert not photo_index.store(conn, slow)
    assert [r[0] for r in conn.execute("SELECT unique_id FROM photos ORDER BY 1")] == [1, 3, 4]


def test_an_unreadable_catalog_is_stored_as_unknown(conn: sqlite3.Connection, paths: Paths) -> None:
    photo_index.store(conn, scan(paths))
    s = photo_index.status(conn)
    assert s is not None and not s.game_known and s.warnings


@pytest.mark.parametrize("fail_at", ["read_bytes", "stat", "scandir"])
def test_transient_pack_failure_preserves_the_index_until_retry(
    conn: sqlite3.Connection, paths: Paths, monkeypatch: pytest.MonkeyPatch, fail_at: str
) -> None:
    install_catalog(paths, 1)
    pack = paths.graphics_dir / "pack"
    mapping = pack / "config.xml"
    write(mapping, config_xml(2))
    assert photo_index.store(conn, scan(paths))
    before = photo_index.status(conn)
    write(mapping, config_xml(3, 4))
    os.utime(pack, ns=(1, 1))  # Exercise fresh folder enumeration as well as file reads.

    owner, name, target = (
        (os, "scandir", pack) if fail_at == "scandir" else (Path, fail_at, mapping)
    )
    original = getattr(owner, name)

    def locked(path, *args, **kwargs):
        if path == target:
            raise PermissionError(f"mapping locked: {path}")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(owner, name, locked)
        failed = scan(paths, photo_index.stored_state(conn))
        assert not photo_index.store(conn, failed)
    during = photo_index.status(conn)
    assert during.game_known and (during.game, during.facepack) == (1, 1)
    assert during.changed_at == before.changed_at and "mapping locked" in during.warnings[0]
    assert [r[0] for r in conn.execute("SELECT unique_id FROM photos ORDER BY 1")] == [1, 2]

    # Removing the lock does not touch the file. The failed fingerprint must still be retried.
    assert photo_index.store(conn, scan(paths, photo_index.stored_state(conn)))
    assert [r[0] for r in conn.execute("SELECT unique_id FROM photos ORDER BY 1")] == [1, 3, 4]
    assert photo_index.status(conn).warnings == ()
    assert scan(paths, photo_index.stored_state(conn)).index is None

    mapping.unlink()
    assert photo_index.store(conn, scan(paths, photo_index.stored_state(conn)))
    assert [r[0] for r in conn.execute("SELECT unique_id FROM photos")] == [1]


@pytest.mark.parametrize("failure", ["unreadable", "size", "mtime", "identity"])
def test_late_mapping_failure_discards_earlier_ids_until_retry(
    conn: sqlite3.Connection, paths: Paths, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    install_catalog(paths, 1)
    first = paths.graphics_dir / "a" / "config.xml"
    last = paths.graphics_dir / "z" / "config.xml"
    write(first, config_xml(2))
    write(last, config_xml(3))
    assert photo_index.store(conn, scan(paths))
    write(first, config_xml(20, 21))
    write(last, config_xml(30))
    read = Path.read_bytes
    reads = []

    def stale(path: Path) -> bytes:
        reads.append(path)
        if path != last:
            return read(path)
        if failure == "unreadable":
            raise PermissionError("late lock")
        contents = read(path)
        info = path.stat()
        if failure == "identity":
            incoming = last.with_suffix(".incoming")
            write(incoming, config_xml(31))
            if incoming.stat().st_ino == info.st_ino:
                pytest.skip("filesystem does not expose distinct file IDs")
            os.utime(incoming, ns=(info.st_atime_ns, info.st_mtime_ns))
            incoming.replace(last)
        elif failure == "mtime":
            os.utime(path, ns=(info.st_atime_ns, 1_000_000_000))
        else:
            path.write_bytes(contents + b" ")
            os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
        return contents

    with monkeypatch.context() as patcher:
        patcher.setattr(Path, "read_bytes", stale)
        failed = scan(paths, photo_index.stored_state(conn))
    assert reads == [first, last]
    assert failed.error and failed.index is None
    assert not photo_index.store(conn, failed)
    assert not photo_index.status(conn).facepack_complete
    assert [r[0] for r in conn.execute("SELECT unique_id FROM photos ORDER BY 1")] == [1, 2, 3]
    assert photo_index.store(conn, scan(paths, photo_index.stored_state(conn)))
    expected = [1, 20, 21, 31 if failure == "identity" else 30]
    assert [r[0] for r in conn.execute("SELECT unique_id FROM photos ORDER BY 1")] == expected
    assert photo_index.status(conn).coverage_known


def test_incomplete_first_scan_reports_unknown_until_retry(
    conn: sqlite3.Connection, paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_catalog(paths, 1)
    pack = paths.graphics_dir / "pack" / "config.xml"
    write(pack, config_xml(2))
    real_read = Path.read_bytes
    native_reads = 0

    def locked(path: Path) -> bytes:
        nonlocal native_reads
        if path == pack:
            raise PermissionError("locked mapping")
        if path.name == photos.CATALOG_FILE:
            native_reads += 1
        return real_read(path)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_bytes", locked)
        assert photo_index.store(conn, scan(paths))
        assert not photo_index.store(conn, scan(paths, photo_index.stored_state(conn)))
        assert native_reads == 1
    status = photo_index.status(conn)
    assert (
        status.game_known and status.game == 1 and not status.facepack_complete and status.warnings
    )
    assert [tuple(r) for r in conn.execute("SELECT * FROM photos")] == [(1, 1, 0)]
    assert photo_index.store(conn, scan(paths, photo_index.stored_state(conn)))
    assert photo_index.status(conn).game_known
    assert photo_index.status(conn).facepack == 1


def test_legacy_scan_rereads_generated_person_mappings(paths: Paths) -> None:
    install_catalog(paths, 1)
    write(
        paths.graphics_dir / "pack" / "config.xml",
        config_xml(2, 3).replace(b"person/3/portrait", b"person/r-3/portrait"),
    )
    legacy_state = scan(paths).state
    del legacy_state["format"]
    upgraded = scan(paths, legacy_state)
    assert upgraded.index.facepack == {2, 3}
    assert scan(paths, upgraded.state).index is None
