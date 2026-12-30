"""Publishing into FM27's folder. Guards AGENTS.md hard rule 2: only graphics/kitshot/."""

from __future__ import annotations

import io
import json
import sqlite3
from collections.abc import Iterable, Iterator
from pathlib import Path

import pytest
from PIL import Image

from kitshot.persistence.settings import Settings, load_settings
from kitshot.pipeline.publish import (
    PublishError,
    config_xml,
    deactivate_packs,
    pack_dir,
    publish_active,
    publish_career,
    publish_pack,
    published_bytes,
    published_pictures,
    remove_packs,
    unpublish,
    write_config,
)

SIZES = {"a": 1024, "b": 768, "c": 512}


@pytest.fixture
def pack_settings(config_file: Path) -> Settings:
    return load_settings(defaults_path=config_file)


def _link_directory(path: Path, target: Path) -> None:
    try:
        path.symlink_to(target, target_is_directory=True)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows does not grant this process symlink creation privileges")
        raise


def test_config_xml_maps_database_and_generated_people() -> None:
    assert config_xml([29141735, 2002069100, 29141735]) == (
        "<record>\n"
        '\t<boolean id="preload" value="false"/>\n'
        '\t<boolean id="amap" value="false"/>\n'
        '\t<list id="maps">\n'
        '\t\t<record from="29141735" to="graphics/pictures/person/29141735/portrait"/>\n'
        '\t\t<record from="29141735" to="graphics/pictures/person/r-29141735/portrait"/>\n'
        '\t\t<record from="2002069100" to="graphics/pictures/person/2002069100/portrait"/>\n'
        '\t\t<record from="2002069100" to="graphics/pictures/person/r-2002069100/portrait"/>\n'
        "\t</list>\n"
        "</record>\n"
    )


def test_pack_dir_stays_inside_graphics_kitshot(tmp_path: Path) -> None:
    fm = tmp_path / "fm"
    assert pack_dir(fm, "ca0a7bbf751") == fm / "graphics" / "kitshot" / "ca0a7bbf751"
    for bad in ("", ".", "..", "../games", "a/b", "a\\b", "c:x"):
        with pytest.raises(PublishError):
            pack_dir(fm, bad)


def test_publish_pack_refuses_paths_outside(
    conn: sqlite3.Connection, pack_settings: Settings, tmp_path: Path
) -> None:
    fm = tmp_path / "fm"
    master = tmp_path / "m.png"
    Image.new("RGB", (64, 64)).save(master)
    _career(conn)
    _image(conn, 1, "a", str(master))
    for key in ("../../games", "../other-pack"):
        with pytest.raises(PublishError):
            publish_pack(conn, pack_settings, 1, key)
    assert not (fm / "games").exists()
    assert not (fm / "graphics").exists()


def test_publish_pack_refuses_a_redirected_pack_root(
    conn: sqlite3.Connection, pack_settings: Settings, tmp_path: Path
) -> None:
    graphics = tmp_path / "fm" / "graphics"
    graphics.mkdir(parents=True)
    other_pack = graphics / "other-pack"
    other_pack.mkdir()
    _link_directory(graphics / "kitshot", other_pack)
    master = tmp_path / "m.png"
    Image.new("RGB", (64, 64)).save(master)
    _career(conn)
    _image(conn, 1, "a", str(master))

    with pytest.raises(PublishError):
        publish_pack(conn, pack_settings, 1, "k")
    assert not list(other_pack.iterdir())


def test_publish_pack_downscales_to_3_4(
    conn: sqlite3.Connection, pack_settings: Settings, tmp_path: Path
) -> None:
    master = tmp_path / "m.png"
    Image.new("RGB", (1296, 1728), (10, 20, 30)).save(master)
    _career(conn)
    _image(conn, 42, "b", str(master))
    report = publish_pack(conn, pack_settings, 1, "k")
    assert report.written == 1
    dest = tmp_path / "fm" / "graphics" / "kitshot" / "k" / "42.png"
    with Image.open(dest) as im:
        assert im.size == (576, 768) and im.format == "PNG"
    assert not list(dest.parent.glob(".*part"))  # no temporary files left


def test_failed_atomic_replacement_keeps_the_previous_portrait_until_retry(
    conn: sqlite3.Connection,
    pack_settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    master = tmp_path / "m.png"
    Image.new("RGB", (48, 64)).save(master)
    _career(conn)
    _image(conn, 42, "b", str(master))
    folder = tmp_path / "fm" / "graphics" / "kitshot" / "k"
    folder.mkdir(parents=True)
    dest = folder / "42.png"
    old = master.read_bytes()
    dest.write_bytes(old)
    (folder / ".42.png.part").write_bytes(b"interrupted previous write")

    def fail_replace(src: Path, dst: Path) -> None:
        assert src.parent == dst.parent and dst == dest
        with Image.open(src) as im:
            assert im.size == (576, 768)
        raise OSError("could not replace the portrait")

    with monkeypatch.context() as patch:
        patch.setattr("kitshot.pipeline.pack_files.os.replace", fail_replace)
        with pytest.raises(OSError, match="could not replace the portrait"):
            publish_pack(conn, pack_settings, 1, "k")
    assert dest.read_bytes() == old
    assert list(folder.iterdir()) == [dest]
    assert conn.execute("SELECT published_path FROM images").fetchone()[0] is None

    assert publish_pack(conn, pack_settings, 1, "k").written == 1
    with Image.open(dest) as im:
        assert im.size == (576, 768)


def test_a_square_master_from_before_3_4_is_cropped_around_its_centre(
    conn: sqlite3.Connection, pack_settings: Settings, tmp_path: Path
) -> None:
    master = tmp_path / "m.png"
    img = Image.new("RGB", (1024, 1024), (255, 0, 0))  # red sides
    img.paste((0, 0, 255), (128, 0, 896, 1024))  # a blue 3:4 middle
    img.save(master)
    _career(conn)
    _image(conn, 1, "a", str(master))
    report = publish_pack(conn, pack_settings, 1, "k")
    with Image.open(report.folder / "1.png") as im:
        assert im.size == (768, 1024)
        assert im.getpixel((0, 0)) == im.getpixel((767, 1023)) == (0, 0, 255)


def test_write_config_only_when_changed(tmp_path: Path) -> None:
    fm = tmp_path / "fm"
    folder = pack_dir(fm, "k")
    assert write_config(folder, [1, 2], fm)
    mtime = (folder / "config.xml").stat().st_mtime_ns
    assert not write_config(folder, [2, 1], fm)
    assert (folder / "config.xml").stat().st_mtime_ns == mtime
    assert write_config(folder, [1], fm)


def test_write_config_refuses_paths_outside(tmp_path: Path) -> None:
    fm = tmp_path / "fm"
    with pytest.raises(PublishError):
        write_config(fm / "graphics", [1], fm)


def _career(conn: sqlite3.Connection) -> None:
    conn.execute(
        "INSERT INTO careers (id, key, display_name, fingerprint, created_at, updated_at)"
        " VALUES (1, 'k', 'K', '[]', '', '')"
    )


def _image(
    conn: sqlite3.Connection,
    uid: int,
    group: str,
    master: str,
    current: int = 1,
    *,
    passed: bool = True,
) -> None:
    conn.execute(
        "INSERT INTO images (career_id, unique_id, version, reason, group_name, model, prompt,"
        " negative_prompt, seed, master_path, is_current, created_at, check_result)"
        " VALUES (1, ?, (SELECT COALESCE(MAX(version), 0) + 1 FROM images WHERE unique_id = ?),"
        " 'initial', ?, 'm', 'p', 'n', 1, ?, ?, '', ?)",
        (uid, uid, group, master, current, json.dumps({"passed": passed})),
    )


def test_publish_career_is_idempotent(conn: sqlite3.Connection, tmp_path: Path) -> None:
    fm, data = tmp_path / "fm", tmp_path / "data"
    (data / "masters").mkdir(parents=True)
    for name in ("a.png", "b.png"):
        Image.new("RGB", (1024, 1024), (1, 2, 3)).save(data / "masters" / name)
    _career(conn)
    _image(conn, 10, "a", "masters/a.png")
    _image(conn, 20, "b", "masters/b.png")
    _image(conn, 30, "a", "masters/missing.png")
    _image(conn, 40, "a", "masters/a.png", current=0, passed=False)

    first = publish_career(conn, 1, "k", fm, SIZES, data_dir=data)
    folder = fm / "graphics" / "kitshot" / "k"
    assert (first.written, first.unchanged, first.missing, first.mapped) == (2, 0, (30,), 2)
    assert first.config_changed and first.changed
    assert sorted(p.name for p in folder.iterdir()) == ["10.png", "20.png", "config.xml"]
    with Image.open(folder / "20.png") as im:
        assert im.size == (576, 768)
    assert 'from="40"' not in (folder / "config.xml").read_text()
    assert "person/r-20/portrait" in (folder / "config.xml").read_text()

    before = {p.name: p.stat().st_mtime_ns for p in folder.iterdir()}
    second = publish_career(conn, 1, "k", fm, SIZES, data_dir=data)
    assert (second.written, second.unchanged, second.changed) == (0, 2, False)
    assert {p.name: p.stat().st_mtime_ns for p in folder.iterdir()} == before

    # A published file deleted by hand is put back.
    (folder / "10.png").unlink()
    third = publish_career(conn, 1, "k", fm, SIZES, data_dir=data)
    assert third.written == 1 and (folder / "10.png").is_file()


def test_batch_republish_under_existing_lock(conn, pack_settings, tmp_path, monkeypatch):
    from kitshot.pipeline import publish

    _career(conn)
    for uid in (10, 20):
        master = tmp_path / f"{uid}.png"
        Image.new("RGB", (64, 64)).save(master)
        _image(conn, uid, "a", str(master), current=0)
    writes = []
    original_write = publish.write_config

    def write(folder, ids, fm_user_dir, **kwargs):
        writes.append(tuple(ids))
        assert not conn.in_transaction
        return original_write(folder, ids, fm_user_dir, **kwargs)

    monkeypatch.setattr(publish, "write_config", write)
    with publish.publish_lock(pack_settings.paths.data_dir):
        with conn:
            conn.execute("UPDATE images SET is_current=1")
        report = publish.publish_pack_locked(conn, pack_settings, 1, "k")
    assert report.written == report.mapped == 2
    assert writes == [(10, 20)]
    assert (report.folder / "config.xml").read_text() == config_xml([10, 20])


def test_nothing_to_publish_writes_nothing(conn: sqlite3.Connection, tmp_path: Path) -> None:
    _career(conn)
    report = publish_career(conn, 1, "k", tmp_path / "fm", SIZES, data_dir=tmp_path)
    assert not report.changed and not (tmp_path / "fm").exists()


def test_scope_change_preserves_both_published_portrait_mappings(
    conn: sqlite3.Connection, pack_settings: Settings, config_file: Path, tmp_path: Path
) -> None:
    from factories import ABROAD, NEWGEN, player, snapshot

    from kitshot.pipeline import settings_history
    from kitshot.pipeline.sync import run_sync

    people = snapshot([player(NEWGEN, ca=195, club_id=ABROAD)])
    career = run_sync(conn, people, pack_settings, save_file="career.fm").career
    master = tmp_path / "master.png"
    Image.new("RGB", (64, 64), (10, 20, 30)).save(master)
    _image(conn, NEWGEN, "a", str(master))
    published = publish_pack(conn, pack_settings, career.id, career.key)
    png = published.folder / f"{NEWGEN}.png"
    mappings = published.folder / "config.xml"
    previous = (master.read_bytes(), png.read_bytes(), mappings.read_bytes())
    assert mappings.read_text() == config_xml([NEWGEN])

    scope = settings_history.save(conn, {"cutoffs.scope": "my_club"}, defaults_path=config_file)
    assert scope.report and scope.report.before["a"] == 1 and scope.report.after["a"] == 0
    later = publish_pack(conn, scope.settings, career.id, career.key)
    assert later.mapped == later.unchanged == 1
    assert (master.read_bytes(), png.read_bytes(), mappings.read_bytes()) == previous


def test_publish_repairs_old_mappings_without_redrawing_or_reencoding(
    conn: sqlite3.Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import xml.etree.ElementTree as ET

    fm, data = tmp_path / "fm", tmp_path / "data"
    data.mkdir()
    Image.new("RGB", (48, 64)).save(data / "master.png")
    _career(conn)
    # Both a low database ID and a high generated-person ID use the same publisher;
    # there need not be any player classification row (staff/media included).
    ids = (10, 2_002_200_001)
    for uid in ids:
        _image(conn, uid, "b", "master.png")
    publish_career(conn, 1, "k", fm, SIZES, data_dir=data)
    folder = pack_dir(fm, "k")
    config = folder / "config.xml"
    legacy = "\n".join(line for line in config.read_text().splitlines() if "/r-" not in line)
    config.write_text(legacy)
    before = {p.name: p.read_bytes() for p in folder.glob("*.png")}

    def no_encoding(items: list[tuple[Path, int]]) -> Iterator[bytes]:
        assert not items, "repairing a mapping must reuse the published pictures"
        return iter(())

    monkeypatch.setattr("kitshot.pipeline.pack_plan.published_pictures", no_encoding)
    report = publish_career(conn, 1, "k", fm, SIZES, data_dir=data)
    assert (report.written, report.unchanged, report.mapped) == (0, 2, 2)
    assert report.config_changed
    maps = {r.attrib["to"]: r.attrib["from"] for r in ET.parse(config).findall("./list/record")}
    assert maps == {
        f"graphics/pictures/person/{prefix}{uid}/portrait": str(uid)
        for uid in ids
        for prefix in ("", "r-")
    }
    assert {p.name: p.read_bytes() for p in folder.glob("*.png")} == before
    assert not publish_career(conn, 1, "k", fm, SIZES, data_dir=data).changed


def test_unpublish_removes_file_and_mapping(conn: sqlite3.Connection, tmp_path: Path) -> None:
    fm, data = tmp_path / "fm", tmp_path / "data"
    (data / "masters").mkdir(parents=True)
    Image.new("RGB", (64, 64)).save(data / "masters" / "a.png")
    _career(conn)
    _image(conn, 10, "a", "masters/a.png")
    _image(conn, 20, "a", "masters/a.png")
    publish_career(conn, 1, "k", fm, SIZES, data_dir=data)
    assert unpublish(conn, 1, "k", 10, fm)
    folder = fm / "graphics" / "kitshot" / "k"
    assert not (folder / "10.png").exists() and (data / "masters" / "a.png").exists()
    text = (folder / "config.xml").read_text()
    assert 'from="10"' not in text and 'from="20"' in text
    assert "person/r-10/portrait" not in text and "person/r-20/portrait" in text
    # Publishing again does not bring it back: the picture is no longer current.
    assert publish_career(conn, 1, "k", fm, SIZES, data_dir=data).written == 0


def test_bulk_removal_preflight_checks_all_paths_before_unlink(tmp_path):
    from kitshot.pipeline import publish

    fm = tmp_path / "fm"
    folder = publish.pack_dir(fm, "k")
    folder.mkdir(parents=True)
    first = folder / "10.png"
    first.write_bytes(b"synthetic first")
    (folder / "20.png").mkdir()
    originals = {}
    with pytest.raises(PublishError, match="Invalid portrait pack file"):
        publish._prepare_bulk_removal(folder, fm, [10, 20], originals)
    assert first.read_bytes() == b"synthetic first"


def test_bulk_removal_preflight_collects_case_variants_and_aliases(tmp_path):
    from kitshot.pipeline import publish

    fm = tmp_path / "fm"
    folder = publish.pack_dir(fm, "k")
    folder.mkdir(parents=True)
    for name in ("10.PNG", "R-10.PnG", "20.png", "r-20.png", "30.png"):
        (folder / name).write_bytes(b"synthetic")
    if not (folder / "10.png").exists():
        (folder / "10.png").write_bytes(b"synthetic duplicate")
    originals = {}
    paths = publish._prepare_bulk_removal(folder, fm, [10, 20], originals)
    expected = {p for p in folder.iterdir() if p.name != "30.png"}
    assert set(paths) == expected
    assert set(originals) == expected | {folder / "config.xml"}
    assert originals[folder / "config.xml"] is None


def test_unpublish_in_a_caller_transaction_recovers_only_after_commit(
    conn, pack_settings, monkeypatch
):
    from kitshot.persistence import db, publication
    from kitshot.pipeline import publish

    fm, data = pack_settings.paths.fm_user_dir, pack_settings.paths.data_dir
    _career(conn)
    _masters(data, [7])
    _image(conn, 7, "c", "masters/7.png")
    folder = publish_pack(conn, pack_settings, 1, "k").folder
    png = folder / "7.png"

    def no_pack_scan(*_):
        pytest.fail("deferred removal scanned the pack under the caller's write lock")

    for rollback in (True, False):
        with db.transaction(conn, rollback=rollback), monkeypatch.context() as patch:
            patch.setattr(publish, "_folder_entries", no_pack_scan)
            assert not unpublish(conn, 1, "k", 7, fm)
            assert png.is_file() and publication.worker_generation(conn, 1) == 1
        assert publication.worker_due(conn) != rollback
    assert publish_pack(conn, pack_settings, 1, "k").withdrawn == 1
    assert not png.exists() and not publication.worker_due(conn)


@pytest.mark.parametrize("remove", ["withdraw", "unpublish"])
def test_uppercase_numeric_png_is_reused_replaced_and_removed(conn, pack_settings, remove):
    fm, data = pack_settings.paths.fm_user_dir, pack_settings.paths.data_dir
    _career(conn)
    _masters(data, [7])
    _image(conn, 7, "c", "masters/7.png")
    _attach_mask(conn, data, 7)  # The in-place check must read this PNG's header.
    folder = publish_career(conn, 1, "k", fm, SIZES, data_dir=data).folder
    png = (folder / "7.png").rename(folder / "7.PNG")
    if remove == "withdraw":
        conn.execute("UPDATE images SET published_path=? WHERE unique_id=7", (str(png),))

    same = publish_career(conn, 1, "k", fm, SIZES, data_dir=data)
    assert (same.written, same.unchanged) == (0, 1)
    cutout = publish_career(conn, 1, "k", fm, SIZES, data_dir=data, background="cutout")
    assert cutout.written == 1
    assert {p.name for p in folder.iterdir()} == {"config.xml", "7.PNG"}
    with Image.open(png) as image:
        assert image.mode == "RGBA"

    if remove == "unpublish":
        assert unpublish(conn, 1, "k", 7, fm)
    else:
        conn.execute("INSERT INTO photos VALUES (7,1,0)")
        assert publish_career(conn, 1, "k", fm, SIZES, data_dir=data).withdrawn == 1
    assert not png.exists() and (folder / "config.xml").read_text() == config_xml([])


@pytest.mark.parametrize(
    ("source", "media_role"),
    [("facepack", None), ("game", None), ("never", None), ("facepack", "journalist")],
)
def test_protection_withdraws_both_aliases_and_preserves_the_master(
    conn: sqlite3.Connection, tmp_path: Path, source: str, media_role: str | None
) -> None:
    fm, data = tmp_path / "fm", tmp_path / "data"
    (data / "masters").mkdir(parents=True)
    Image.new("RGB", (64, 64)).save(data / "masters" / "a.png")
    _career(conn)
    for uid in (10, 20):
        _image(conn, uid, "a", "masters/a.png")
        conn.execute(
            "INSERT INTO players (career_id, unique_id, name, ca, is_newgen, in_scope, at_my_club,"
            " in_my_league, in_continental, academy, group_name, why, media_role)"
            " VALUES (1, ?, 'P', 100, 0, 1, 1, 1, 0, 0, 'a', '[]', ?)",
            (uid, media_role if uid == 10 else None),
        )
    publish_career(conn, 1, "k", fm, SIZES, data_dir=data)
    folder = pack_dir(fm, "k")
    if source == "never":
        conn.execute("UPDATE players SET pin = 'never' WHERE unique_id = 10")
    else:
        conn.execute(
            "INSERT INTO photos VALUES (10, ?, ?)", (source == "game", source == "facepack")
        )
    # The old group and reason still say A. Display protection uses actual facts.

    report = publish_career(conn, 1, "k", fm, SIZES, data_dir=data)
    assert (report.facepack_kept, report.withdrawn, report.mapped) == (
        int(source == "facepack"),
        1,
        1,
    )
    assert not (folder / "10.png").exists() and (folder / "20.png").is_file()
    assert 'from="10"' not in (folder / "config.xml").read_text()
    assert (data / "masters" / "a.png").is_file()
    row = conn.execute(
        "SELECT published_path, is_current FROM images WHERE unique_id = 10"
    ).fetchone()
    assert (row["published_path"], row["is_current"]) == (None, 1)  # kept, not shown
    assert not publish_career(conn, 1, "k", fm, SIZES, data_dir=data).changed
    # Removing a coach from the roster (whose stored at_my_club can still be true)
    # or transferring a player takes away the managed-club opt-in.
    for present, at_club in ((0, 1), (1, 0)):
        conn.execute(
            "UPDATE players SET present = ?, at_my_club = ? WHERE unique_id = 10",
            (present, at_club),
        )
        assert not publish_career(
            conn, 1, "k", fm, SIZES, data_dir=data, ignore_at_my_club=True
        ).changed
    # An interrupted write can leave an old PNG with no recorded publication.
    (folder / "10.png").write_bytes(b"orphan")
    assert publish_career(conn, 1, "k", fm, SIZES, data_dir=data).withdrawn == 1
    assert not (folder / "10.png").exists()
    # Removing someone else's picture keeps it out too.
    assert unpublish(conn, 1, "k", 20, fm)
    assert 'from="10"' not in (folder / "config.xml").read_text()

    if media_role == "journalist":
        conn.execute("DELETE FROM photos WHERE unique_id = 10")
    else:
        conn.execute("UPDATE players SET pin = 'b' WHERE unique_id = 10")
    back = publish_career(conn, 1, "k", fm, SIZES, data_dir=data)
    assert back.written == 1 and (folder / "10.png").is_file()
    assert 'from="10"' in (folder / "config.xml").read_text()
    assert "person/10/portrait" in (folder / "config.xml").read_text()
    assert "person/r-10/portrait" in (folder / "config.xml").read_text()


# --- per-career packs: only the active career's pack maps anything (spec section 8) ---------


def _mapped(fm: Path, key: str) -> set[int]:
    import re

    text = (fm / "graphics" / "kitshot" / key / "config.xml").read_text()
    return {int(x) for x in re.findall(r'from="(\d+)"', text)}


def _two_careers(conn: sqlite3.Connection, data: Path) -> None:
    """Careers 1 ('k') and 2 ('k2'), each with a current picture of player 10 (newgen IDs
    repeat between careers)."""
    (data / "masters").mkdir(parents=True)
    Image.new("RGB", (64, 64), (1, 2, 3)).save(data / "masters" / "a.png")
    _career(conn)
    conn.execute(
        "INSERT INTO careers (id, key, display_name, fingerprint, created_at, updated_at)"
        " VALUES (2, 'k2', 'K2', '[]', '', '')"
    )
    _image(conn, 10, "a", "masters/a.png")
    _image(conn, 11, "b", "masters/a.png")
    conn.execute(
        "INSERT INTO images (career_id, unique_id, version, reason, group_name, model, prompt,"
        " negative_prompt, seed, master_path, is_current, created_at, check_result)"
        " VALUES (2, 10, 1, 'initial', 'a', 'm', 'p', 'n', 1, 'masters/a.png', 1, '',"
        " '{\"passed\":true}')"
    )


def test_an_inactive_pack_has_its_pictures_but_maps_nothing(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    fm, data = tmp_path / "fm", tmp_path / "data"
    _two_careers(conn, data)
    report = publish_career(conn, 1, "k", fm, SIZES, data_dir=data, active=False)
    assert (report.written, report.mapped, report.active) == (2, 0, False)
    folder = fm / "graphics" / "kitshot" / "k"
    assert (folder / "10.png").is_file() and _mapped(fm, "k") == set()
    # Activating it later only rewrites config.xml.
    again = publish_career(conn, 1, "k", fm, SIZES, data_dir=data)
    assert (again.written, again.unchanged, again.mapped) == (0, 2, 2)
    assert _mapped(fm, "k") == {10, 11}


def test_deactivate_packs_unmaps_every_other_pack(tmp_path: Path) -> None:
    fm = tmp_path / "fm"
    for key in ("k", "k2", "k3"):
        write_config(pack_dir(fm, key), [1, 2], fm)
    (fm / "graphics" / "kitshot" / "no-config").mkdir()
    (fm / "graphics" / "kitshot" / "stray.txt").write_text("x")
    assert deactivate_packs(fm, keep="k2") == ("k", "k3")
    assert _mapped(fm, "k") == set() and _mapped(fm, "k2") == {1, 2}
    assert not (fm / "graphics" / "kitshot" / "no-config" / "config.xml").exists()
    assert deactivate_packs(fm, keep="k2") == ()  # nothing left to change
    assert deactivate_packs(tmp_path / "nowhere", keep=None) == ()


def test_deactivate_packs_does_not_follow_symlinks(tmp_path: Path) -> None:
    # Nothing outside graphics/kitshot/ is touched, even through a link.
    fm = tmp_path / "fm"
    folder = fm / "graphics" / "kitshot"
    folder.mkdir(parents=True)
    outside = tmp_path / "other-pack"  # stands in for someone else's pack
    outside.mkdir()
    (outside / "config.xml").write_text(config_xml([5]))
    _link_directory(folder / "link", outside)
    deactivate_packs(fm, keep=None)
    assert 'from="5"' in (outside / "config.xml").read_text()


def test_remove_packs_refuses_a_graphics_folder_that_leads_elsewhere(tmp_path: Path) -> None:
    # FM27's graphics folder moved to another disk and linked back: publishing refuses to
    # write there, so the Kitshot folder found there is someone else's.
    fm, elsewhere = tmp_path / "fm", tmp_path / "other-disk" / "graphics"
    fm.mkdir()
    (elsewhere / "kitshot" / "theirs").mkdir(parents=True)
    (elsewhere / "kitshot" / "theirs" / "1.png").write_bytes(b"png")
    _link_directory(fm / "graphics", elsewhere)
    with pytest.raises(PublishError, match="refusing to delete outside"):
        remove_packs(fm, tmp_path / "data")
    assert (elsewhere / "kitshot" / "theirs" / "1.png").is_file()
    with pytest.raises(PublishError, match="refusing to write outside"):
        pack_dir(fm, "k")  # as publishing does


def test_remove_packs_removes_a_linked_kitshot_folder_but_not_its_target(tmp_path: Path) -> None:
    fm, outside = tmp_path / "fm", tmp_path / "other-pack"
    (fm / "graphics").mkdir(parents=True)
    outside.mkdir()
    (outside / "1.png").write_bytes(b"png")
    _link_directory(fm / "graphics" / "kitshot", outside)
    assert remove_packs(fm, tmp_path / "data")
    assert not (fm / "graphics" / "kitshot").exists() and (outside / "1.png").is_file()
    assert not remove_packs(fm, tmp_path / "data")  # nothing left to remove


def test_remove_packs_deletes_our_own_folder(tmp_path: Path) -> None:
    fm = tmp_path / "fm"
    write_config(pack_dir(fm, "k"), [1], fm)
    (fm / "graphics" / "theirs").mkdir()
    other = fm / "graphics" / "facegen" / "config.xml"
    other.parent.mkdir()
    other.write_text(config_xml([2]))
    assert remove_packs(fm, tmp_path / "data")
    assert not (fm / "graphics" / "kitshot").exists() and (fm / "graphics" / "theirs").is_dir()
    assert other.read_text() == config_xml([2])


def test_remove_packs_leaves_other_packs_at_a_redirected_graphics_folder(
    tmp_path: Path,
) -> None:
    fm, elsewhere = tmp_path / "fm", tmp_path / "other-disk" / "graphics"
    fm.mkdir()
    (elsewhere / "facegen" / "theirs").mkdir(parents=True)
    _link_directory(fm / "graphics", elsewhere)
    assert not remove_packs(fm, tmp_path / "data")
    assert (elsewhere / "facegen" / "theirs").is_dir()


def test_publish_pack_follows_the_newest_save(
    conn: sqlite3.Connection, pack_settings: Settings
) -> None:
    from kitshot.persistence import publication

    fm, data = pack_settings.paths.fm_user_dir, pack_settings.paths.data_dir
    assert fm is not None
    _two_careers(conn, data)
    conn.execute("UPDATE careers SET last_save_mtime = 100 WHERE id = 1")
    conn.execute("UPDATE careers SET last_save_mtime = 200 WHERE id = 2")
    publication.mark_pending(conn)
    for career in (1, 2):
        publication.mark_worker_due(conn, career)

    # Career 1's worker publishes, but career 2's save is newer: pictures only, no mapping.
    one = publish_pack(conn, pack_settings, 1, "k")
    assert not one.active and one.written == 2 and _mapped(fm, "k") == set()
    assert publication.worker_generation(conn, 1) is None
    assert publication.worker_generation(conn, 2) == 1 and publication.pending(conn)
    two = publish_active(conn, pack_settings)
    assert two is not None and two.active and two.folder.name == "k2"
    assert _mapped(fm, "k2") == {10}
    assert not publication.worker_due(conn) and not publication.pending(conn)

    # Career 1 is saved again: it becomes the active one and career 2's pack is unmapped.
    conn.execute("UPDATE careers SET last_save_mtime = 300 WHERE id = 1")
    switched = publish_active(conn, pack_settings)
    assert switched is not None and switched.folder.name == "k"
    assert switched.deactivated == ("k2",) and switched.written == 0 and switched.changed
    assert _mapped(fm, "k") == {10, 11} and _mapped(fm, "k2") == set()
    assert (fm / "graphics" / "kitshot" / "k2" / "10.png").is_file()  # kept for later
    assert not publish_active(conn, pack_settings).changed  # type: ignore[union-attr]


def test_publish_active_without_a_career(conn: sqlite3.Connection, pack_settings: Settings) -> None:
    assert publish_active(conn, pack_settings) is None


def test_unpublish_from_an_inactive_pack_keeps_it_unmapped(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    fm, data = tmp_path / "fm", tmp_path / "data"
    _two_careers(conn, data)
    publish_career(conn, 1, "k", fm, SIZES, data_dir=data, active=False)
    assert unpublish(conn, 1, "k", 10, fm, active=False)
    assert not (fm / "graphics" / "kitshot" / "k" / "10.png").exists()
    assert _mapped(fm, "k") == set()


def test_publish_lock_lets_one_writer_in_at_a_time(tmp_path: Path) -> None:
    import threading

    from kitshot.pipeline.publish import publish_lock

    entered = threading.Event()

    def other() -> None:
        with publish_lock(tmp_path):
            entered.set()

    with publish_lock(tmp_path):
        t = threading.Thread(target=other)
        t.start()
        assert not entered.wait(0.2)  # blocked while this thread holds it
    t.join(5)
    assert entered.is_set()


# --- the pictures are written outside the publish transaction (2026-11-25) ------------------


def _masters(data: Path, uids: Iterable[int]) -> None:
    (data / "masters").mkdir(parents=True, exist_ok=True)
    for uid in uids:
        Image.new("RGB", (48, 64), (uid, 0, 0)).save(data / "masters" / f"{uid}.png")


def _published(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT COUNT(*) FROM images WHERE published_path IS NOT NULL").fetchone()[
        0
    ]


def test_worker_settings_change_during_staging_cannot_republish_a_protected_face(
    conn: sqlite3.Connection, pack_settings: Settings
) -> None:
    from dataclasses import replace

    _masters(pack_settings.paths.data_dir, [7])
    _career(conn)
    _image(conn, 7, "c", "masters/7.png")
    conn.execute(
        "INSERT INTO players (career_id, unique_id, name, ca, is_newgen, in_scope, at_my_club,"
        " in_my_league, in_continental, academy) VALUES (1, 7, 'P', 100, 0, 1, 1, 1, 0, 0)"
    )
    conn.execute("INSERT INTO photos VALUES (7, 1, 0)")
    ignored = replace(
        pack_settings, facepacks=replace(pack_settings.facepacks, ignore_at_my_club=True)
    )
    protected = replace(
        pack_settings, facepacks=replace(pack_settings.facepacks, ignore_at_my_club=False)
    )
    current = iter([ignored, protected])
    report = publish_pack(conn, ignored, 1, "k", read_settings=lambda: next(current))
    assert report.withdrawn == 1 and report.mapped == 0
    assert not (report.folder / "7.png").exists()
    assert "person/7/portrait" not in (report.folder / "config.xml").read_text()
    assert _published(conn) == 0


def test_pictures_are_written_without_holding_the_database_write_lock(
    pack_settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On 2026-11-24 a publish of 1490 pictures held SQLite's write lock for ten minutes, and
    three syncs failed behind it ("database is locked"). While pictures are encoded and
    written, another process can write at once; the mapping follows in a short transaction."""
    from kitshot.persistence import db
    from kitshot.pipeline import publish

    conn = db.connect(tmp_path / "state.db")
    other = db.connect(tmp_path / "state.db", busy_timeout_ms=0)  # no waiting for the lock
    uids = range(1, 12)  # more than one chunk
    _masters(pack_settings.paths.data_dir, uids)
    _career(conn)
    for uid in uids:
        _image(conn, uid, "c", f"masters/{uid}.png")
    real, writes = publish._write_atomic, []

    def write(path: Path, data: bytes) -> None:
        if path.suffix == ".png":
            with db.transaction(other):  # raises at once while the publish holds the lock
                other.execute("UPDATE careers SET updated_at = ?", (path.name,))
            writes.append(path.name)
        real(path, data)

    monkeypatch.setattr(publish, "_write_atomic", write)
    report = publish_pack(conn, pack_settings, 1, "k")
    fm = pack_settings.paths.fm_user_dir
    assert fm is not None and len(writes) == 11
    assert (report.written, report.unchanged, report.mapped) == (11, 0, 11)
    assert _mapped(fm, "k") == set(uids) and _published(conn) == 11
    again = publish_pack(conn, pack_settings, 1, "k")
    assert (again.written, again.unchanged, again.changed) == (0, 11, False)
    conn.close()
    other.close()


def test_a_picture_picked_while_the_pack_is_written_is_published_as_picked(
    pack_settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pick and Restore change a picture without the publish lock. A picture changed while it
    is written is not recorded as published, and the same publish writes it as it is now."""
    from kitshot.persistence import db
    from kitshot.pipeline import publish

    conn = db.connect(tmp_path / "state.db")
    other = db.connect(tmp_path / "state.db")
    data = pack_settings.paths.data_dir
    _masters(data, (7,))
    Image.new("RGB", (48, 64), (0, 0, 255)).save(data / "masters" / "picked.png")
    _career(conn)
    _image(conn, 7, "c", "masters/7.png")
    real, picked = publish._write_atomic, []

    def write(path: Path, data: bytes) -> None:
        if path.name == "7.png" and not picked:
            other.execute(
                "UPDATE images SET master_path = 'masters/picked.png', published_path = NULL"
            )
            picked.append(path)
        real(path, data)

    monkeypatch.setattr(publish, "_write_atomic", write)
    report = publish_pack(conn, pack_settings, 1, "k")
    assert picked and report.written == 1 and _published(conn) == 1
    with Image.open(report.folder / "7.png") as im:
        assert im.convert("RGB").getpixel((0, 0)) == (0, 0, 255)
    conn.close()
    other.close()


def test_pictures_written_before_a_failure_stay_recorded(
    conn: sqlite3.Connection,
    pack_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each chunk is recorded as it is written: a failure later on (a full disk) does not
    leave the pictures already in place to be written again."""
    from kitshot.pipeline import publish

    uids = range(1, 11)
    _masters(pack_settings.paths.data_dir, uids)
    _career(conn)
    for uid in uids:
        _image(conn, uid, "c", f"masters/{uid}.png")
    real = publish._write_atomic

    def write(path: Path, data: bytes) -> None:
        if path.name == "10.png":
            raise OSError("no space left on the device")
        real(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(publish, "_write_atomic", write)
        with pytest.raises(OSError, match="no space"):
            publish_pack(conn, pack_settings, 1, "k")
    assert _published(conn) == publish._CHUNK == 8  # the first chunk; 9.png waits
    assert publish_pack(conn, pack_settings, 1, "k").written == 2


def test_square_pictures_are_published_square_next_to_portraits(
    conn: sqlite3.Connection, pack_settings: Settings, tmp_path: Path
) -> None:
    """Phase 16g: each picture in its own shape. A 1:1 picture is published 1:1 at its group's
    height, beside 3:4 pictures; the pre-V5 squares marked 3:4 are still cropped to 3:4."""
    portrait, square, old = tmp_path / "p.png", tmp_path / "s.png", tmp_path / "o.png"
    Image.new("RGB", (1296, 1728), (10, 20, 30)).save(portrait)
    Image.new("RGB", (1536, 1536), (40, 50, 60)).save(square)
    Image.new("RGB", (1024, 1024), (70, 80, 90)).save(old)
    _career(conn)
    _image(conn, 1, "a", str(portrait))
    _image(conn, 2, "a", str(square))
    _image(conn, 3, "b", str(old))
    conn.execute("UPDATE images SET aspect = '1:1' WHERE unique_id = 2")
    assert publish_pack(conn, pack_settings, 1, "k").written == 3
    folder = tmp_path / "fm" / "graphics" / "kitshot" / "k"
    sizes = {}
    for uid in (1, 2, 3):
        with Image.open(folder / f"{uid}.png") as im:
            sizes[uid] = im.size
    assert sizes == {1: (768, 1024), 2: (1024, 1024), 3: (576, 768)}


@pytest.mark.parametrize("rust", [False, True])
def test_published_bytes_in_each_shape(tmp_path: Path, rust: bool) -> None:
    from kitshot.platform import native

    if rust and native.ext is None:
        pytest.skip("the native extension is not built")
    master = tmp_path / "m.png"
    Image.new("RGB", (1344, 1728), (5, 6, 7)).save(master)
    for shape, size in (("3:4", (384, 512)), ("1:1", (512, 512))):
        data = published_bytes(master, 512, shape, rust=rust)
        with Image.open(io.BytesIO(data)) as im:
            assert im.size == size, shape
    assert list(published_pictures([(master, 512, "1:1"), (master, 512)], rust=rust)) == [
        published_bytes(master, 512, "1:1", rust=rust),
        published_bytes(master, 512, rust=rust),
    ]


def _attach_mask(conn: sqlite3.Connection, data: Path, uid: int) -> tuple[Path, Path]:
    """Record a soft mask for this exact RGB master without loading any image model."""
    from kitshot.persistence import masks

    image_id, name = conn.execute(
        "SELECT id, master_path FROM images WHERE unique_id=?", (uid,)
    ).fetchone()
    master = data / name
    stat = master.stat()
    sha = masks.digest(master)
    relative = f"masks/{masks.MODEL}/{sha}.png"
    target = data / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(master) as original:
        alpha = Image.new("L", original.size)
        alpha.paste(255, (5, 8, original.width - 5, original.height - 8))
    alpha.save(target)
    conn.execute(
        "INSERT INTO image_masks (image_id,master_path,model,status,source_sha256,"
        " source_size,source_mtime_ns,mask_path) VALUES (?,?,?,'done',?,?,?,?)",
        (image_id, name, masks.MODEL, sha, stat.st_size, stat.st_mtime_ns, relative),
    )
    return master, target


def test_background_switch_republishes_existing_masks_without_worker_or_watcher(config_file):
    from contextlib import closing

    from kitshot.persistence import db, publication
    from kitshot.pipeline import settings_history
    from kitshot.runtime.sync_service import SyncService

    settings = load_settings(defaults_path=config_file)
    data = settings.paths.data_dir
    # The CPU publisher's recovery API also serves settings changes with --no-watch/--no-worker.
    syncer = SyncService(
        settings.paths.db_path,
        source_factory=lambda: pytest.fail("read a save"),
        defaults_path=config_file,
    )
    with closing(db.connect(settings.paths.db_path)) as conn:
        _career(conn)
        _masters(data, [7, 8])
        for uid in (7, 8):
            _image(conn, uid, "c", f"masters/{uid}.png")
        master, matte = _attach_mask(conn, data, 7)
        sources = master.read_bytes(), matte.read_bytes()
        report = publish_active(conn, settings)
        dest = report.folder / "7.png"
        xml = (report.folder / "config.xml").read_bytes()
        with Image.open(dest) as plain:
            assert plain.mode == "RGB"
        for setting, mode in (("cutout", "RGBA"), ("studio", "RGB")):
            settings_history.save(conn, {"picture.background": setting}, defaults_path=config_file)
            assert publication.pending(conn)
            syncer.recover_if_pending()
            syncer.join(10)
            assert not publication.pending(conn), syncer.status()
            with Image.open(dest) as current:
                assert current.mode == mode
                if mode == "RGBA":
                    assert current.getpixel((0, 0))[3] == 0
                    assert current.getpixel((current.width // 2, current.height // 2))[3] == 255
            with Image.open(report.folder / "8.png") as without_mask:
                assert without_mask.mode == "RGB"
            assert list(conn.execute("SELECT * FROM jobs")) == []
            assert conn.execute("SELECT status FROM image_masks").fetchone()[0] == "done"
            assert (report.folder / "config.xml").read_bytes() == xml
        assert (master.read_bytes(), matte.read_bytes()) == sources


def test_staged_cutout_yields_to_new_settings_and_recovers_after_interrupted_file_replace(
    conn, pack_settings, monkeypatch
):
    from dataclasses import replace

    from kitshot.pipeline import publish

    data = pack_settings.paths.data_dir
    _career(conn)
    _masters(data, [7])
    _image(conn, 7, "c", "masters/7.png")
    _attach_mask(conn, data, 7)
    studio = pack_settings
    cutout = replace(studio, picture=replace(studio.picture, background="cutout"))
    report = publish_pack(conn, studio, 1, "k")
    path = report.folder / "7.png"
    # A concurrent settings edit commits after staging and before the final transaction.
    current = iter([cutout, studio])
    publish_pack(conn, cutout, 1, "k", read_settings=lambda: next(current))
    with Image.open(path) as im:
        assert im.mode == "RGB"
    # A process can also stop between the file replacement and its marker commit.
    real = publish._write_atomic

    def stop_after_write(dest, payload):
        real(dest, payload)
        raise OSError("interrupted before recording")

    with monkeypatch.context() as patch:
        patch.setattr(publish, "_write_atomic", stop_after_write)
        with pytest.raises(OSError, match="interrupted before recording"):
            publish_pack(conn, cutout, 1, "k")
    with Image.open(path) as im:
        assert im.mode == "RGBA"
    assert conn.execute("SELECT published_background FROM images").fetchone()[0] == "studio"
    publish_pack(conn, studio, 1, "k")
    with Image.open(path) as im:
        assert im.mode == "RGB"


def test_picked_master_uses_its_own_mask_and_restoring_reuses_original(conn, pack_settings):
    from dataclasses import replace

    data = pack_settings.paths.data_dir
    settings = replace(pack_settings, picture=replace(pack_settings.picture, background="cutout"))
    _career(conn)
    _masters(data, [7, 8])
    _image(conn, 7, "c", "masters/7.png")
    _attach_mask(conn, data, 7)
    dest = publish_pack(conn, settings, 1, "k").folder / "7.png"
    for source, mode in (("masters/8.png", "RGB"), ("masters/7.png", "RGBA")):
        # Candidate picks retain the row ID and version but replace the selected master.
        conn.execute("UPDATE images SET master_path=?, published_path=NULL", (source,))
        publish_pack(conn, settings, 1, "k")
        with Image.open(dest) as im:
            assert im.mode == mode


def test_mask_completed_while_staging_republishes_the_checked_source(
    conn, pack_settings, monkeypatch
):
    from dataclasses import replace

    from kitshot.pipeline import publish

    data = pack_settings.paths.data_dir
    _career(conn)
    _masters(data, [7])
    _image(conn, 7, "c", "masters/7.png")
    settings = replace(pack_settings, picture=replace(pack_settings.picture, background="cutout"))
    real = publish._write_atomic
    first = True

    def finish_mask(path, payload):
        nonlocal first
        if first and path.name == "7.png":
            first = False
            _attach_mask(conn, data, 7)
        real(path, payload)

    monkeypatch.setattr(publish, "_write_atomic", finish_mask)
    report = publish_pack(conn, settings, 1, "k")
    with Image.open(report.folder / "7.png") as final:
        assert final.mode == "RGBA" and final.getpixel((0, 0))[3] == 0
    assert conn.execute("SELECT published_background FROM images").fetchone()[0] == "cutout"


@pytest.mark.parametrize("active", [False, True], ids=["publish-pack", "publish-active"])
def test_each_publish_plans_once_including_its_new_portraits(
    conn, pack_settings, monkeypatch, active
):
    from kitshot.pipeline import publish

    _career(conn)
    _masters(pack_settings.paths.data_dir, [7, 8])
    _image(conn, 7, "c", "masters/7.png")
    plan = publish._plan
    scans = 0

    def count_scan(*args, **kwargs):
        nonlocal scans
        assert not conn.in_transaction
        scans += 1
        return plan(*args, **kwargs)

    monkeypatch.setattr(publish, "_plan", count_scan)
    for expected_scans, (written, unchanged) in enumerate(((1, 0), (0, 1), (1, 1)), start=1):
        if expected_scans == 3:
            _image(conn, 8, "c", "masters/8.png")
        report = (
            publish_active(conn, pack_settings)
            if active
            else publish_pack(conn, pack_settings, 1, "k")
        )
        assert report and (report.written, report.unchanged) == (written, unchanged)
        assert scans == expected_scans


def test_unrelated_writes_during_staging_and_finalization_publish_in_one_pass(
    pack_settings, tmp_path, monkeypatch
):
    from contextlib import closing

    from kitshot.persistence import db, publication
    from kitshot.pipeline import publish

    database = tmp_path / "state.db"
    with (
        closing(db.connect(database)) as conn,
        closing(db.connect(database, busy_timeout_ms=0)) as other,
    ):
        _career(conn)
        _masters(pack_settings.paths.data_dir, [7])
        _image(conn, 7, "c", "masters/7.png")
        publication.mark_pending(conn)
        publication.mark_worker_due(conn, 1)
        calls = []

        def interleave(name, sql):
            original = getattr(publish, name)

            def commit_and_continue(*args, **kwargs):
                calls.append(name)
                with db.transaction(other):
                    other.execute(sql)
                return original(*args, **kwargs)

            monkeypatch.setattr(publish, name, commit_and_continue)

        interleave("_plan", "UPDATE careers SET updated_at='saved'")
        interleave(
            "_write_atomic",
            "INSERT INTO jobs (career_id, unique_id, kind, group_name, tier, rank, status,"
            " reason, created_at, updated_at) VALUES (1, 7, 'initial','c', 1, 0, 'done','','','')",
        )
        interleave(
            "write_config",
            "INSERT INTO traits (career_id, unique_id, version, base_seed, sheet, created_at)"
            " VALUES (1, 7, 1, 9, '{}', '')",
        )
        interleave(
            "deactivate_packs",
            "INSERT INTO sync_runs (career_id, started_at, save_file) VALUES (1, '', 'save')",
        )
        report = publish_active(conn, pack_settings)
        assert report and (report.written, report.mapped) == (1, 1)
        assert calls == ["_plan", "_write_atomic", "write_config", "deactivate_packs"]
        assert not publication.pending(conn) and not publication.worker_due(conn)
        assert (report.folder / "config.xml").read_text() == config_xml([7])


def test_concurrent_writer_during_disk_finalization_is_covered_before_acknowledgement(
    pack_settings, tmp_path, monkeypatch
):
    from contextlib import closing

    from kitshot.persistence import db, publication
    from kitshot.pipeline import publish

    database = tmp_path / "state.db"
    with (
        closing(db.connect(database)) as conn,
        closing(db.connect(database, busy_timeout_ms=0)) as other,
    ):
        _career(conn)
        _masters(pack_settings.paths.data_dir, [7, 8, 9])
        for uid in (7, 8):
            _image(conn, uid, "c", f"masters/{uid}.png")
        folder = publish_pack(conn, pack_settings, 1, "k").folder
        conn.execute("UPDATE images SET check_result = NULL WHERE unique_id = 7")
        _image(conn, 9, "c", "masters/9.png")
        publication.mark_pending(conn)
        publication.mark_worker_due(conn, 1)
        configs = []
        deactivations = []
        unlinks = []
        png_writes = []
        acknowledged = []

        def write_xml(dest, ids, fm, **kwargs):
            assert not conn.in_transaction
            ids = tuple(ids)
            changed = write_config(dest, ids, fm, **kwargs)
            if dest == folder:
                assert publication.pending(other)
                if not configs:
                    with db.transaction(other):
                        other.execute("UPDATE images SET check_result = NULL WHERE unique_id = 8")
                        publication.mark_worker_due(other, 1)
                configs.append(ids)
            return changed

        def deactivate(fm, key):
            assert not conn.in_transaction
            if not deactivations:
                with db.transaction(other):
                    other.execute("UPDATE careers SET updated_at = 'concurrent save'")
            deactivations.append(key)
            return deactivate_packs(fm, key)

        unlink = Path.unlink

        def unlink_png(path, *args, **kwargs):
            if path.suffix == ".png" and path.parent == folder:
                assert not conn.in_transaction
                unlinks.append(path.name)
            return unlink(path, *args, **kwargs)

        atomic = publish._write_atomic

        def write_png(path, payload):
            assert not conn.in_transaction
            png_writes.append(path.name)
            atomic(path, payload)

        finish = publication.finish

        def acknowledge(owner):
            assert owner.in_transaction and configs[-1] == (9,)
            acknowledged.append(True)
            finish(owner)

        monkeypatch.setattr(publish, "write_config", write_xml)
        monkeypatch.setattr(publish, "deactivate_packs", deactivate)
        monkeypatch.setattr(publish, "_write_atomic", write_png)
        monkeypatch.setattr(Path, "unlink", unlink_png)
        monkeypatch.setattr(publication, "finish", acknowledge)
        report = publish_active(conn, pack_settings)
        assert report and report.mapped == 1 and configs == [(8, 9), (9,)]
        assert set(unlinks) == {"7.png", "8.png"} and png_writes == ["9.png"]
        assert acknowledged == [True] and len(deactivations) == 2
        assert publication.worker_generation(conn, 1) == 2 and not publication.pending(conn)
        assert (folder / "config.xml").read_text() == config_xml([9])
        assert _published(conn) == 1


def test_withdrawal_of_an_unrecorded_link_still_checks_the_pack_boundary(conn, pack_settings):
    fm = pack_settings.paths.fm_user_dir
    folder = pack_dir(fm, "k")
    folder.mkdir(parents=True)
    other = fm / "graphics" / "other-pack"
    other.mkdir()
    png = other / "7.png"
    png.write_bytes(b"another pack's picture")
    try:
        (folder / "7.png").symlink_to(png)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows does not grant this process symlink creation privileges")
        raise
    _career(conn)
    _image(conn, 7, "c", "masters/7.png", passed=False)
    with pytest.raises(PublishError):
        publish_pack(conn, pack_settings, 1, "k")
    assert (folder / "7.png").is_symlink() and png.read_bytes() == b"another pack's picture"


def _seed_large_pack(conn, pack_settings):
    from PIL.PngImagePlugin import PngInfo

    _career(conn)
    folder = pack_dir(pack_settings.paths.fm_user_dir, "k")
    folder.mkdir(parents=True)
    uids = range(1, 385)
    pixel = Image.new("RGB", (3, 4), "blue")
    output = io.BytesIO()
    pixel.save(output, format="PNG")
    data = pack_settings.paths.data_dir
    for uid in uids:
        # Candidate paths include the UID, giving every automatic master its own QC evidence.
        base = Path("masters") / "large-pack" / str(uid)
        name = "v001-pick-a0c0.png" if uid == 1 else "v001.png"
        master = (base / name).as_posix()
        dest = folder / f"{uid}.png"
        chosen = {"attempt": 0, "index": 0, "seed": 1}
        candidate = {
            **chosen,
            "passed": True,
            "path": (base / "v001-candidates/a0c0-1.webp").as_posix(),
        }
        check = {"passed": True, "chosen": chosen, "candidates": [candidate]}
        if uid == 1:
            check["auto"] = {}
            picked_master = data / master
            picked_master.parent.mkdir(parents=True)
            info = PngInfo()
            info.add_text(
                "facegen",
                json.dumps(
                    {
                        "picked": {"attempt": 0, "index": 0},
                        "seed": 1,
                        "model": "m",
                        "prompt": "p",
                        "negative": "n",
                    }
                ),
            )
            pixel.save(picked_master, pnginfo=info)
        dest.write_bytes(output.getvalue())
        _image(conn, uid, "c", master)
        conn.execute(
            "UPDATE images SET published_path=?, check_result=?, render='{}' WHERE unique_id=?",
            (str(dest), json.dumps(check), uid),
        )

    # Known-bad rows have no pack file. Neither render JSON decoding nor file stats are needed.
    for uid in range(385, 449):
        _image(conn, uid, "c", f"masters/large-pack/{uid}/v001.png", passed=False)
    conn.execute("UPDATE images SET render='invalid-render' WHERE unique_id >= 385")

    return folder, uids, picked_master


@pytest.fixture
def large_pack(pack_settings, tmp_path):
    from contextlib import ExitStack, closing

    from kitshot.persistence import db, image_checks
    from kitshot.pipeline import pack_plan

    with ExitStack() as stack, closing(db.connect(tmp_path / "large.db")) as conn:
        for cache in (image_checks._evidence, pack_plan._png_background):
            cache.cache_clear()
            stack.callback(cache.cache_clear)
        with db.transaction(conn):
            folder, uids, picked_master = _seed_large_pack(conn, pack_settings)
        yield conn, folder, uids, picked_master


def test_large_pack_reuses_qc_and_directory_entries_but_rechecks_changes_and_picks(
    large_pack, pack_settings, monkeypatch, record_property
):
    import os
    from contextlib import contextmanager
    from functools import wraps
    from time import perf_counter_ns
    from types import SimpleNamespace

    from kitshot.pipeline import pack_plan, publish

    conn, folder, uids, picked_master = large_pack
    parses = 0
    parse = json.loads

    def count_parses(raw, *args, **kwargs):
        nonlocal parses
        assert raw != "invalid-render"
        parses += 1
        return parse(raw, *args, **kwargs)

    monkeypatch.setattr(json, "loads", count_parses)
    assert publish_pack(conn, pack_settings, 1, "k").mapped == len(uids)
    assert parses >= len(uids) * 2

    class StudioEntry:
        def __init__(self, entry):
            self.name = entry.name
            self.is_file = entry.is_file

        def stat(self):
            pytest.fail(f"unnecessary DirEntry.stat on {self.name}")

    scans = 0

    @contextmanager
    def studio_entries(path):
        nonlocal scans
        assert path == folder and not conn.in_transaction
        scans += 1
        with os.scandir(path) as entries:
            yield (StudioEntry(entry) for entry in entries)

    stat = Path.stat

    def track_stat(path, *args, **kwargs):
        assert not conn.in_transaction, path
        assert not (path.parent == folder and path.suffix == ".png"), path
        return stat(path, *args, **kwargs)

    def outside_transaction(operation):
        @wraps(operation)
        def checked(*args, **kwargs):
            assert not conn.in_transaction, operation.__name__
            return operation(*args, **kwargs)

        return checked

    transaction = publish.transaction
    lock_ms = []
    locked_sql = []

    @contextmanager
    def timed_transaction(owner):
        with transaction(owner) as locked:
            began = perf_counter_ns()
            owner.set_trace_callback(locked_sql.append)
            try:
                yield locked
            finally:
                owner.set_trace_callback(None)
        lock_ms.append((perf_counter_ns() - began) / 1_000_000)

    with monkeypatch.context() as patch:
        patch.setattr(pack_plan, "os", SimpleNamespace(scandir=studio_entries))
        patch.setattr(Path, "stat", track_stat)
        patch.setattr(Path, "open", outside_transaction(Path.open))
        patch.setattr(publish, "write_config", outside_transaction(publish.write_config))
        patch.setattr(publish, "deactivate_packs", outside_transaction(publish.deactivate_packs))
        patch.setattr(publish, "transaction", timed_transaction)
        samples = []
        for scan in range(1, 4):
            parses = 0
            lock_ms.clear()
            locked_sql.clear()
            report = publish_pack(conn, pack_settings, 1, "k")
            assert report.unchanged == len(uids) and not report.changed
            assert scans == scan and parses == 1  # the hand-picked PNG's metadata
            # An unchanged pack takes the write lock only to confirm its metadata.
            assert all(
                sql == "PRAGMA DATA_VERSION" or sql.startswith("SELECT ID FROM CAREERS ")
                for sql in (statement.upper() for statement in locked_sql)
            ), locked_sql
            samples.append(max(lock_ms))
    record_property("steady_state_max_write_lock_ms", max(samples))

    # Every part of the cache key affects these previously accepted rows. The hand pick
    # also changes on disk alone, while all its SQLite fields retain their original values.
    picked_master.write_bytes((folder / "1.png").read_bytes())
    conn.execute("""UPDATE images SET check_result='{"passed":true,"result":{"passed":false}}'
                    WHERE unique_id=2""")
    conn.execute("""UPDATE images SET render='{"detail":{"used":true,"check":{"passed":false}}}'
                    WHERE unique_id=3""")
    conn.execute("UPDATE images SET master_path='masters/large-pack/4/v002.png' WHERE unique_id=4")
    conn.execute("UPDATE images SET version=2 WHERE unique_id=5")
    conn.execute("UPDATE images SET seed=2 WHERE unique_id=6")
    parses = 0
    report = publish_pack(conn, pack_settings, 1, "k")
    assert report.withdrawn == 6 and report.unchanged == len(uids) - 6
    assert parses <= 12
    assert (folder / "config.xml").read_text() == config_xml(range(7, 385))
    assert all(not (folder / f"{uid}.png").exists() for uid in range(1, 7))


def test_publish_active_stages_a_switched_career_and_acknowledges_its_own_generation(
    conn, pack_settings, monkeypatch
):
    from kitshot.persistence import publication
    from kitshot.pipeline import publish

    _two_careers(conn, pack_settings.paths.data_dir)
    conn.execute("UPDATE careers SET last_save_mtime = 10 WHERE id = 1")
    for career in (1, 2):
        publication.mark_worker_due(conn, career)
    publication.mark_pending(conn)
    stage = publish.stage_pictures
    plans = []
    plan = publish._plan

    def track_plan(owner, career_id, *args, **kwargs):
        plans.append(career_id)
        return plan(owner, career_id, *args, **kwargs)

    def switch_after_first_stage(owner, career_id, *args, **kwargs):
        staged = stage(owner, career_id, *args, **kwargs)
        assert isinstance(staged, frozenset)
        if career_id == 1:
            owner.execute("UPDATE careers SET last_save_mtime = 20 WHERE id = 2")
            publication.mark_worker_due(owner, 2)
        return staged

    monkeypatch.setattr(publish, "_plan", track_plan)
    monkeypatch.setattr(publish, "stage_pictures", switch_after_first_stage)
    report = publish_active(conn, pack_settings)
    assert report and report.active and report.folder.name == "k2"
    assert plans == [1, 2] and (report.written, report.mapped) == (1, 1)
    assert (report.folder / "config.xml").read_text() == config_xml([10])
    assert publication.worker_generation(conn, 1) == 1
    assert publication.worker_generation(conn, 2) is None and not publication.pending(conn)


@pytest.mark.parametrize("active", [False, True], ids=["publish-pack", "publish-active"])
def test_career_renamed_during_xml_write_is_published_under_its_current_key(
    conn, pack_settings, monkeypatch, active
):
    from kitshot.persistence import publication
    from kitshot.pipeline import publish

    _career(conn)
    _masters(pack_settings.paths.data_dir, [7])
    _image(conn, 7, "c", "masters/7.png")
    publication.mark_worker_due(conn, 1)
    folders = []

    def rename_after_write(folder, *args, **kwargs):
        changed = write_config(folder, *args, **kwargs)
        folders.append(folder.name)
        if folder.name == "k":
            conn.execute("UPDATE careers SET key='renamed' WHERE id=1")
        return changed

    monkeypatch.setattr(publish, "write_config", rename_after_write)
    report = (
        publish_active(conn, pack_settings) if active else publish_pack(conn, pack_settings, 1, "k")
    )
    assert report and report.folder.name == "renamed" and report.mapped == 1
    assert folders == ["k", "renamed"] and not publication.worker_due(conn)
    assert _mapped(pack_settings.paths.fm_user_dir, "k") == set()
    assert (report.folder / "config.xml").read_text() == config_xml([7])


def test_repeated_commits_during_xml_writes_leave_intent_for_a_later_retry(
    conn, pack_settings, monkeypatch
):
    from kitshot.persistence import publication
    from kitshot.pipeline import publish

    _career(conn)
    _masters(pack_settings.paths.data_dir, [7])
    _image(conn, 7, "c", "masters/7.png")
    publication.mark_pending(conn)
    publication.mark_worker_due(conn, 1)
    writes = 0

    def race(*args, **kwargs):
        nonlocal writes
        writes += 1
        assert writes <= 16 and not conn.in_transaction
        result = write_config(*args, **kwargs)
        conn.execute("UPDATE images SET prompt=? WHERE unique_id=7", (str(writes),))
        return result

    with monkeypatch.context() as patch:
        patch.setattr(publish, "write_config", race)
        with pytest.raises(publish.PublishConflictError):
            publish_active(conn, pack_settings)
    assert writes > 1 and publication.pending(conn) and publication.worker_due(conn)
    assert publish_active(conn, pack_settings).mapped == 1
    assert not publication.pending(conn) and not publication.worker_due(conn)


def test_height_changed_on_last_xml_attempt_leaves_only_the_staged_portrait_due(
    conn, pack_settings, config_file, monkeypatch
):
    from kitshot.persistence import publication
    from kitshot.pipeline import publish

    _career(conn)
    _masters(pack_settings.paths.data_dir, [7, 8])
    _image(conn, 7, "c", "masters/7.png")
    folder = publish_pack(conn, pack_settings, 1, "k").folder
    _image(conn, 8, "c", "masters/8.png")
    publication.mark_pending(conn)
    publication.mark_worker_due(conn, 1)

    def resize_after_xml(*args, **kwargs):
        changed = write_config(*args, **kwargs)
        conn.execute("INSERT INTO settings VALUES ('groups.c.published_long_edge', '256', '')")
        return changed

    with monkeypatch.context() as race:
        race.setattr(publish, "write_config", resize_after_xml)
        race.setattr(publish, "_MAX_ATTEMPTS", 1)
        with pytest.raises(publish.PublishConflictError):
            publish_active(
                conn, pack_settings, read_settings=lambda: load_settings(conn, config_file)
            )
    assert publication.pending(conn) and publication.worker_due(conn)
    paths = dict(conn.execute("SELECT unique_id, published_path FROM images"))
    assert paths == {7: str(folder / "7.png"), 8: None}
    report = publish_active(conn, load_settings(conn, config_file))
    assert report and (report.unchanged, report.written) == (1, 1)
    with Image.open(folder / "7.png") as prior, Image.open(folder / "8.png") as staged:
        assert prior.height == pack_settings.groups.c.published_long_edge and staged.height == 256
    assert not publication.pending(conn) and not publication.worker_due(conn)


@pytest.mark.parametrize("setting", ["size", "data_dir"])
def test_changed_publish_settings_apply_to_the_pixels_staged_by_the_first_pass(
    conn, pack_settings, tmp_path, monkeypatch, setting
):
    from dataclasses import replace

    from kitshot.pipeline import publish

    _career(conn)
    _masters(pack_settings.paths.data_dir, [7, 8])
    _image(conn, 8, "c", "masters/8.png")
    previous = publish_pack(conn, pack_settings, 1, "k").folder / "8.png"
    previous_bytes = previous.read_bytes()
    _image(conn, 7, "c", "masters/7.png")
    if setting == "size":
        groups = pack_settings.groups
        updated = replace(
            pack_settings,
            groups=replace(groups, c=replace(groups.c, published_long_edge=256)),
        )
        expected_pixel = (7, 0, 0)
    else:
        new_data = tmp_path / "moved-data"
        (new_data / "masters").mkdir(parents=True)
        Image.new("RGB", (48, 64), "blue").save(new_data / "masters/7.png")
        updated = replace(pack_settings, paths=replace(pack_settings.paths, data_dir=new_data))
        expected_pixel = (0, 0, 255)
    current = iter([pack_settings, updated])
    writes = []
    atomic = publish._write_atomic

    def write_staged(dest, data):
        writes.append(dest.name)
        atomic(dest, data)

    monkeypatch.setattr(publish, "_write_atomic", write_staged)
    report = publish_pack(conn, pack_settings, 1, "k", read_settings=lambda: next(current))
    assert writes == ["7.png", "7.png"]
    assert report.written == 1 and report.unchanged == 1 and report.mapped == 2
    assert previous.read_bytes() == previous_bytes
    with Image.open(report.folder / "7.png") as final:
        assert final.height == updated.groups.c.published_long_edge
        assert final.getpixel((0, 0)) == expected_pixel


@pytest.mark.parametrize("repair_table", ["press_officer_pack_repairs", "journalist_pack_repairs"])
def test_media_repair_arriving_with_the_plan_is_finished_before_staging(
    conn, pack_settings, monkeypatch, repair_table
):
    from kitshot.pipeline import publish

    _career(conn)
    _image(conn, 8, "c", "missing-master.png")
    folder = pack_dir(pack_settings.paths.fm_user_dir, "k")
    folder.mkdir(parents=True)
    old = folder / "7.png"
    Image.new("RGB", (3, 4), "red").save(old)
    original = old.read_bytes()
    conn.execute("UPDATE images SET published_path=?", (str(old),))
    metadata = publish._pack_metadata
    queued = False

    def queue_repair(*args, **kwargs):
        nonlocal queued
        if not queued:
            queued = True
            conn.execute(f"INSERT INTO {repair_table} SELECT career_id, 7, 8, id FROM images")
        return metadata(*args, **kwargs)

    monkeypatch.setattr(publish, "_pack_metadata", queue_repair)
    report = publish_pack(conn, pack_settings, 1, "k")
    assert report.unchanged == 1 and report.mapped == 1
    assert (folder / "8.png").read_bytes() == original and not old.exists()
    assert conn.execute(f"SELECT 1 FROM {repair_table}").fetchone() is None


@pytest.mark.parametrize("missing", [False, True], ids=["on-disk", "needs-blob"])
def test_custom_portrait_replaced_then_restored_during_finalization(
    conn, pack_settings, monkeypatch, missing
):
    import hashlib

    from kitshot.persistence import publication
    from kitshot.pipeline import publish

    def save_custom(color):
        png = io.BytesIO()
        Image.new("RGB", (3, 4), color).save(png, format="PNG")
        digest = hashlib.sha256(png.getvalue()).hexdigest()
        conn.execute(
            "INSERT OR REPLACE INTO custom_portraits (career_id, unique_id, digest, png)"
            " VALUES (1, 221, ?, ?)",
            (digest, png.getvalue()),
        )
        return f"221-{digest}"

    _career(conn)
    _masters(pack_settings.paths.data_dir, [7])
    _image(conn, 7, "c", "masters/7.png")
    original = save_custom("blue")
    folder = publish_pack(conn, pack_settings, 1, "k").folder
    custom = folder.parent / publish.CUSTOM_PACK
    if missing:
        (custom / f"{original}.png").unlink()
    publication.mark_pending(conn)
    swapped = False

    def swap_after_career_xml(dest, ids, fm, **kwargs):
        nonlocal swapped
        if dest == custom:
            assert all(
                (custom / f"{name}.png").is_file() for name in kwargs["custom_names"].values()
            )
        changed = write_config(dest, ids, fm, **kwargs)
        if dest == folder and not swapped:
            swapped = True
            save_custom("red")
        return changed

    def restore_before_acknowledgement(fm, key):
        save_custom("blue")
        return deactivate_packs(fm, key)

    monkeypatch.setattr(publish, "write_config", swap_after_career_xml)
    monkeypatch.setattr(publish, "deactivate_packs", restore_before_acknowledgement)
    report = publish_active(conn, pack_settings)
    assert report and report.mapped == 2 and not publication.pending(conn)
    assert [p.stem for p in custom.glob("*.png")] == [original]
    assert (custom / "config.xml").read_text() == config_xml([221], custom_names={221: original})


def test_worker_reconciles_shared_packs_if_active_career_changes_during_deactivation(
    conn, pack_settings, monkeypatch
):
    import hashlib

    from kitshot.persistence import publication
    from kitshot.pipeline import publish

    fm = pack_settings.paths.fm_user_dir
    _two_careers(conn, pack_settings.paths.data_dir)
    roots = {career: pack_dir(fm, key) for career, key in [(1, "k"), (2, "k2")]}
    for career in roots:
        png = io.BytesIO()
        Image.new("RGB", (3, 4), (100 * career, 0, 0)).save(png, format="PNG")
        conn.execute(
            "INSERT INTO custom_portraits (career_id, unique_id, digest, png) VALUES (?,?,?,?)",
            (career, 200 + career, hashlib.sha256(png.getvalue()).hexdigest(), png.getvalue()),
        )
    conn.execute("UPDATE careers SET last_save_mtime=20 WHERE id=2")
    assert publish_active(conn, pack_settings).folder == roots[2]
    custom = roots[2].parent / publish.CUSTOM_PACK
    expected_custom_files = {p.name: p.read_bytes() for p in custom.iterdir()}

    conn.execute("UPDATE careers SET last_save_mtime=30 WHERE id=1")
    publication.mark_pending(conn)
    for career in roots:
        publication.mark_worker_due(conn, career)

    def switch_during_deactivation(user_dir, key):
        assert not conn.in_transaction
        if key == "k":
            conn.execute("UPDATE careers SET last_save_mtime=40 WHERE id=2")
        return deactivate_packs(user_dir, key)

    monkeypatch.setattr(publish, "deactivate_packs", switch_during_deactivation)
    report = publish_pack(conn, pack_settings, 1, "k")
    assert not report.active and report.mapped == 0
    assert (roots[1] / "config.xml").read_text() == config_xml([])
    assert (roots[2] / "config.xml").read_text() == config_xml([10])
    assert {p.name: p.read_bytes() for p in custom.iterdir()} == expected_custom_files
    assert publication.worker_generation(conn, 1) is None
    assert publication.worker_generation(conn, 2) == 1 and publication.pending(conn)


def test_redirecting_the_pack_while_encoding_cannot_write_into_another_pack(
    conn, pack_settings, monkeypatch
):
    from kitshot.pipeline import pack_plan

    fm = pack_settings.paths.fm_user_dir
    folder = pack_dir(fm, "k")
    folder.mkdir(parents=True)
    elsewhere = fm / "graphics" / "other-pack"
    elsewhere.mkdir()
    _career(conn)
    _masters(pack_settings.paths.data_dir, [7])
    _image(conn, 7, "c", "masters/7.png")
    encode = pack_plan.published_pictures

    def redirect(items):
        for payload in encode(items):
            folder.rename(folder.with_name("moved-k"))
            _link_directory(folder, elsewhere)
            yield payload

    monkeypatch.setattr(pack_plan, "published_pictures", redirect)
    with pytest.raises(PublishError):
        publish_pack(conn, pack_settings, 1, "k")
    assert not list(elsewhere.iterdir()) and _published(conn) == 0


# --- 건조폼 cards (FEAT-006) -------------------------------------------------------------


def _card_kits(monkeypatch: pytest.MonkeyPatch) -> None:
    from kitshot.core.kit_values import ClubKits, Kit, KitTable
    from kitshot.pipeline import pack_plan

    red = ClubKits(Kit(("red", "white")), Kit(("green",), goalkeeper=True))
    grey = ClubKits(Kit(("grey",)), Kit(("grey",), goalkeeper=True))
    kits = KitTable(clubs={5: red}, fallback=grey)
    monkeypatch.setattr(pack_plan, "card_kits", lambda data_dir, install_dir: kits)


def test_cards_follow_the_name_club_and_mask_and_switch_back_without_redrawing(
    conn: sqlite3.Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kitshot.core.card import CARD_TEXT_KEY

    _card_kits(monkeypatch)
    fm, data = tmp_path / "fm", tmp_path / "data"
    _career(conn)
    _masters(data, [7])
    _image(conn, 7, "c", "masters/7.png")
    conn.execute("""UPDATE images SET render='{"card_style":"legacy_bordered"}'""")
    conn.execute(
        "INSERT INTO players (career_id, unique_id, name, ca, club_id, is_newgen, in_scope,"
        " at_my_club, in_my_league, in_continental, academy)"
        " VALUES (1, 7, 'Card Person', 100, 5, 0, 1, 1, 1, 0, 0)"
    )
    dest = fm / "graphics" / "kitshot" / "k" / "7.png"
    seen: list[str] = []

    def publish(background: str = "gunzo") -> int:
        report = publish_career(conn, 1, "k", fm, SIZES, data_dir=data, background=background)
        recorded = conn.execute(
            "SELECT published_background FROM images WHERE unique_id = 7"
        ).fetchone()[0]
        with Image.open(dest) as im:
            assert im.size == (384, 512)
            if background == "gunzo":
                assert im.mode == "RGBA" and im.getpixel((0, 0))[3] == 0
                assert im.text[CARD_TEXT_KEY] == recorded and recorded.startswith("gunzo:")
            else:
                assert CARD_TEXT_KEY not in im.text and recorded == background
                assert im.mode == ("RGBA" if background == "cutout" else "RGB")
        seen.append(recorded)
        return report.written

    assert publish() == 1
    assert publish() == 0  # unchanged
    conn.execute("UPDATE players SET name = 'Renamed Person' WHERE unique_id = 7")
    assert publish() == 1
    conn.execute("UPDATE players SET club_id = NULL WHERE unique_id = 7")
    assert publish() == 1  # the neutral frame
    _attach_mask(conn, data, 7)
    assert publish() == 1  # the cutout on the diagonal backdrop
    masked = seen[-1]
    assert len(set(seen)) == 4
    assert publish("cutout") == 1
    assert publish("studio") == 1
    assert publish() == 1 and seen[-1] == masked
    assert conn.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 1


def test_a_new_card_drawing_replaces_published_cards_from_their_masters(
    conn: sqlite3.Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BUG-021: cards published by an older drawing, such as names drawn as boxes, are drawn
    again from the same master and mask on the next publish."""
    from kitshot.core import card
    from kitshot.core.card import CARD_TEXT_KEY

    _card_kits(monkeypatch)
    fm, data = tmp_path / "fm", tmp_path / "data"
    _career(conn)
    _masters(data, [7])
    _image(conn, 7, "c", "masters/7.png")
    conn.execute("""UPDATE images SET render='{"card_style":"legacy_bordered"}'""")
    _attach_mask(conn, data, 7)
    conn.execute(
        "INSERT INTO players (career_id, unique_id, name, ca, club_id, is_newgen, in_scope,"
        " at_my_club, in_my_league, in_continental, academy)"
        " VALUES (1, 7, '손흥민', 100, 5, 0, 1, 1, 1, 0, 0)"
    )
    master = (data / "masters" / "7.png").read_bytes()
    current = card.CARD_VERSION
    monkeypatch.setattr(card, "CARD_VERSION", current - 1)
    assert publish_career(conn, 1, "k", fm, SIZES, data_dir=data, background="gunzo").written == 1
    old = conn.execute("SELECT published_background FROM images").fetchone()[0]
    monkeypatch.setattr(card, "CARD_VERSION", current)
    report = publish_career(conn, 1, "k", fm, SIZES, data_dir=data, background="gunzo")
    assert report.written == 1
    new = conn.execute("SELECT published_background FROM images").fetchone()[0]
    assert new != old and new.startswith("gunzo:")
    with Image.open(fm / "graphics" / "kitshot" / "k" / "7.png") as im:
        assert im.text[CARD_TEXT_KEY] == new
    assert (data / "masters" / "7.png").read_bytes() == master
    assert publish_career(conn, 1, "k", fm, SIZES, data_dir=data, background="gunzo").written == 0


def test_a_card_left_by_an_interrupted_publish_is_replaced(
    conn: sqlite3.Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kitshot.core.card import CARD_TEXT_KEY

    _card_kits(monkeypatch)
    fm, data = tmp_path / "fm", tmp_path / "data"
    _career(conn)
    _masters(data, [7])
    _image(conn, 7, "c", "masters/7.png")
    publish_career(conn, 1, "k", fm, SIZES, data_dir=data, background="gunzo")
    # The card's file replaced, its row not yet recorded: a cutout is due instead.
    conn.execute("UPDATE images SET published_background = 'cutout'")
    _attach_mask(conn, data, 7)
    report = publish_career(conn, 1, "k", fm, SIZES, data_dir=data, background="cutout")
    assert report.written == 1
    with Image.open(fm / "graphics" / "kitshot" / "k" / "7.png") as im:
        assert im.mode == "RGBA" and CARD_TEXT_KEY not in im.text


# --- existing photos ignored at every club (BUG-020) ------------------------------------------


@pytest.mark.parametrize("source", ["game", "facepack"])
def test_all_club_photo_override_keeps_other_clubs_pictures_published(
    conn: sqlite3.Connection, pack_settings: Settings, source: str
) -> None:
    from dataclasses import replace

    from kitshot.pipeline.pack_plan import publication_needs_reconciliation, withheld_reason

    data = pack_settings.paths.data_dir
    _masters(data, [7])
    _career(conn)
    _image(conn, 7, "b", "masters/7.png")
    conn.execute(
        "INSERT INTO players (career_id, unique_id, name, ca, is_newgen, in_scope, at_my_club,"
        " in_my_league, in_continental, academy, group_name, why)"
        " VALUES (1, 7, 'P', 100, 0, 1, 0, 1, 0, 0, 'b', '[]')"
    )
    conn.execute("INSERT INTO photos VALUES (7, ?, ?)", (source == "game", source == "facepack"))
    facepacks = pack_settings.facepacks
    everywhere = replace(pack_settings, facepacks=replace(facepacks, ignore_everywhere=True))
    protected = replace(pack_settings, facepacks=replace(facepacks, ignore_at_my_club=True))

    report = publish_pack(conn, everywhere, 1, "k")
    assert (report.mapped, report.withdrawn, report.facepack_kept) == (1, 0, 0)
    assert (report.folder / "7.png").is_file()
    assert withheld_reason(conn, 1, 7, False, data, ignore_everywhere=True) is None
    assert not publication_needs_reconciliation(
        conn, 1, False, data_dir=data, ignore_everywhere=True
    )
    # The my-club override alone does not reach another club's player.
    assert withheld_reason(conn, 1, 7, True, data) == ("game_photo" if source == "game" else source)
    assert publication_needs_reconciliation(conn, 1, True, data_dir=data)
    report = publish_pack(conn, protected, 1, "k")
    assert report.withdrawn == 1 and not (report.folder / "7.png").exists()
    assert (data / "masters" / "7.png").is_file()
    assert publish_pack(conn, everywhere, 1, "k").mapped == 1
    # Never draw still withdraws the copy.
    conn.execute("UPDATE players SET pin = 'never' WHERE unique_id = 7")
    assert withheld_reason(conn, 1, 7, False, data, ignore_everywhere=True) == "pin_never"
    assert publish_pack(conn, everywhere, 1, "k").withdrawn == 1


@pytest.mark.parametrize("starting_background", ["studio", "cutout", "legacy", "new"])
def test_gunzo_upgrade_and_switch_resolve_per_image_style(
    conn, tmp_path, monkeypatch, starting_background
):
    from kitshot.core.card import NEUTRAL, CardSpec, CardStyle
    from kitshot.pipeline import pack_plan
    from kitshot.pipeline.pack_encoding import card_bytes

    _card_kits(monkeypatch)
    fm, data = tmp_path / "fm", tmp_path / "data"
    _career(conn)
    _masters(data, [7])
    _image(conn, 7, "c", "masters/7.png")
    master = data / "masters/7.png"
    dest = fm / "graphics/kitshot/k/7.png"

    def publish(background):
        return publish_career(conn, 1, "k", fm, SIZES, data_dir=data, background=background)

    if starting_background == "legacy":
        # Simulate pre-upgrade publication with its old key and no explicit metadata.
        legacy = CardSpec("", *NEUTRAL)
        dest.parent.mkdir(parents=True)
        original = card_bytes(master, 512, "3:4", legacy)
        dest.write_bytes(original)
        key = legacy.published_background(False)
        conn.execute("UPDATE images SET published_path=?,published_background=?", (str(dest), key))
        with monkeypatch.context() as patch:
            patch.setattr(
                pack_plan, "card_bytes", lambda *_a, **_kw: pytest.fail("legacy re-encoded")
            )
            assert publish("gunzo").written == 0
        assert dest.read_bytes() == original
        assert publish("studio").written == 1
        assert publish("gunzo").written == 1
        assert dest.read_bytes() == original
        expected_style = CardStyle.LEGACY_BORDERED
    else:
        if starting_background == "cutout":
            _attach_mask(conn, data, 7)
        if starting_background != "new":
            assert publish(starting_background).written == 1
        else:
            conn.execute(
                """UPDATE images SET render='{"card_style":"classic","crop_box":[4,3,44,43]}'"""
            )
        assert publish("gunzo").written == 1
        expected_style = CardStyle.CLASSIC
    row = conn.execute("SELECT * FROM images").fetchone()
    render = json.loads(row["render"])
    assert render["card_style"] == expected_style
    card = render["selected_appearance"]["card"]
    assert card.get("style", "legacy_bordered") == expected_style
    if starting_background == "new":
        assert card["crop_box"] == [4, 3, 44, 43]
    assert publish("gunzo").written == 0
    assert conn.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 1


def test_classic_late_mask_changes_crop_once_and_keeps_photo(conn, tmp_path, monkeypatch):
    from PIL import ImageDraw

    from kitshot.pipeline.archive_appearance import selected_raster

    _card_kits(monkeypatch)
    fm, data = tmp_path / "fm", tmp_path / "data"
    _career(conn)
    _masters(data, [7])
    _image(conn, 7, "c", "masters/7.png")
    master = data / "masters/7.png"
    Image.new("RGB", (100, 140), (120, 40, 30)).save(master)

    def publish():
        return publish_career(conn, 1, "k", fm, SIZES, data_dir=data, background="gunzo")

    assert publish().written == 1
    row = conn.execute("SELECT * FROM images").fetchone()
    first_key = row["published_background"]
    assert json.loads(row["render"])["selected_appearance"]["card"]["crop_box"] is None

    _, mask = _attach_mask(conn, data, 7)
    matte = Image.new("L", (100, 140))
    draw = ImageDraw.Draw(matte)
    draw.ellipse((35, 10, 65, 50), fill=255)
    draw.rectangle((18, 45, 82, 139), fill=255)
    matte.save(mask)
    assert publish().written == 1
    row = conn.execute("SELECT * FROM images").fetchone()
    recipe = json.loads(row["render"])["selected_appearance"]
    assert recipe["card"]["crop_box"] is not None
    assert row["published_background"] != first_key
    assert "mask_path" not in recipe  # the photograph and resolved crop suffice for the archive
    with Image.open(row["published_path"]) as card:
        assert card.getpixel((card.width // 5, card.height // 5)) == (120, 40, 30, 255)
        assert selected_raster(data, row)[0].tobytes() == card.tobytes()
    assert publish().written == 0
