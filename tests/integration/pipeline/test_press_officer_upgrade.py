"""An existing Kitshot pack and database from before the press officer ID correction."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest
from factories import MY_CLUB, media_person, snapshot
from fixtures.db.supported import finish_fixture, install_supported
from PIL import Image

from kitshot.core.identity import fingerprint
from kitshot.persistence import db
from kitshot.persistence.image_store import ImageStore
from kitshot.persistence.jobs import load_career
from kitshot.persistence.settings import load_settings
from kitshot.pipeline.publish import config_xml, pack_dir, publish_active
from kitshot.pipeline.sync import run_sync

STORED_ID = 2_002_070_999
GAME_ID = 2_002_071_000


def test_a_press_officer_id_cannot_replace_a_journalist(
    conn: sqlite3.Connection, config_file: Path
) -> None:
    reporter = media_person(GAME_ID)
    officer = media_person(GAME_ID, role="press officer", club_id=MY_CLUB)
    settings = load_settings(defaults_path=config_file)
    run_sync(conn, snapshot(media=[reporter, officer]), settings, save_file="club.fm")
    role = conn.execute("SELECT media_role FROM players WHERE unique_id = ?", (GAME_ID,))
    assert role.fetchone()[0] == "journalist"


def _legacy_database(path: Path, published: Path, master: Path | str) -> None:
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        install_supported(conn)
        conn.execute("DROP TABLE journalist_pack_repairs")
        conn.execute("DROP TABLE press_officer_pack_repairs")
        conn.executemany(
            "INSERT INTO careers (id, key, display_name, fingerprint, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, '', '')",
            [
                (1, "club", "Club", json.dumps(fingerprint((), None, "club.fm"))),
                (2, "other", "Other career", "[]"),
            ],
        )
        # The same number can identify a different person in another career.
        conn.executemany(
            "INSERT INTO players (career_id, unique_id, name, ca, is_newgen, in_scope,"
            " at_my_club, in_my_league, in_continental, academy, media_role, pin,"
            " active_traits_version, first_seen_sync, last_seen_sync)"
            " VALUES (?, ?, ?, 0, 0, 1, 1, 0, 0, 0, ?, 'b', 1, 1, 1)",
            [(1, STORED_ID, "Alex Reed", "press officer"), (2, STORED_ID, "Sam Lee", "journalist")],
        )
        conn.execute(
            "INSERT INTO traits (career_id, unique_id, version, base_seed, sheet, created_at)"
            " VALUES (1, ?, 1, 123, '{}', '')",
            (STORED_ID,),
        )
        conn.execute(
            "INSERT INTO images (career_id, unique_id, version, reason, group_name, traits_version,"
            " model, prompt, negative_prompt, seed, master_path, published_path, is_current,"
            " created_at, check_result) VALUES (1, ?, 1, 'initial', 'b', 1, 'm', 'p', '',"
            " 123, ?, ?, 1, '', '{\"passed\":true}')",
            (STORED_ID, str(master), str(published)),
        )
        conn.executemany(
            "INSERT INTO jobs (career_id, unique_id, kind, group_name, tier, rank, status, manual,"
            " reason, created_at, updated_at) VALUES (1, ?, ?, 'b', 1, 1, ?, ?, '', '', '')",
            [(STORED_ID, "initial", "done", 0), (STORED_ID, "redraw", "queued", 1)],
        )

        finish_fixture(conn)


@pytest.mark.parametrize("manually_renamed", [False, True])
def test_upgrade_keeps_press_officer_portrait_at_its_in_game_id(
    tmp_path: Path, config_file: Path, manually_renamed: bool
) -> None:
    settings = load_settings(defaults_path=config_file)
    folder = pack_dir(tmp_path / "fm", "club")
    folder.mkdir(parents=True)
    old = folder / f"{STORED_ID}.png"
    corrected = folder / f"{GAME_ID}.png"
    master = tmp_path / "master.png"
    Image.new("RGB", (48, 64), "red").save(master)
    old.write_bytes(master.read_bytes())
    config = folder / "config.xml"
    config.write_text(config_xml([STORED_ID]), encoding="utf-8")
    path = tmp_path / "legacy.db"
    _legacy_database(path, old, master)
    if manually_renamed:
        old.rename(corrected)
        config.write_text(config_xml([GAME_ID]), encoding="utf-8")
        master.unlink()  # The manually corrected published copy is the only one left.

    officer = replace(
        media_person(GAME_ID, role="press officer", club_id=MY_CLUB), name="Alex Reed"
    )
    snap = snapshot(media=[officer], file_name="club.fm")
    for _ in range(2):
        with closing(db.connect(path)) as conn:
            report = run_sync(conn, snap, settings, save_file="club.fm")
            assert report.career.id == 1
            assert publish_active(conn, settings) is not None

            media = conn.execute(
                "SELECT career_id, unique_id, pin, active_traits_version FROM players"
                " WHERE media_role IS NOT NULL ORDER BY career_id"
            )
            # The other career's journalist moves to the next ID too (test_journalist_upgrade).
            assert list(map(tuple, media)) == [(1, GAME_ID, "b", 1), (2, GAME_ID, "b", 1)]
            traits = conn.execute("SELECT unique_id, base_seed FROM traits")
            assert list(map(tuple, traits)) == [(GAME_ID, 123)]
            jobs = conn.execute("SELECT unique_id, kind, status FROM jobs ORDER BY id")
            assert list(map(tuple, jobs)) == [
                (GAME_ID, "initial", "done"),
                (GAME_ID, "redraw", "queued"),
            ]
            images = conn.execute("SELECT unique_id, version, published_path FROM images")
            assert list(map(tuple, images)) == [(GAME_ID, 1, str(corrected))]
        assert not old.exists()
        assert config.read_text(encoding="utf-8") == config_xml([GAME_ID])
        with Image.open(corrected) as portrait:
            assert portrait.getpixel((0, 0)) == (255, 0, 0)


@pytest.mark.parametrize(
    ("reporter_id", "officer_migrated"),
    [
        pytest.param(STORED_ID - 1, False, id="reporter-first"),
        pytest.param(STORED_ID + 1, False, id="officer-first"),
        pytest.param(STORED_ID - 1, True, id="officer-pack-move-pending"),
    ],
)
def test_upgrade_preserves_adjacent_press_officer_and_journalist(
    tmp_path: Path, config_file: Path, reporter_id: int, officer_migrated: bool
) -> None:
    settings = load_settings(defaults_path=config_file)
    folder = pack_dir(tmp_path / "fm", "club")
    folder.mkdir(parents=True)
    officer_png = folder / f"{STORED_ID}.png"
    reporter_png = folder / f"{reporter_id}.png"
    Image.new("RGB", (48, 64), "red").save(officer_png)
    Image.new("RGB", (48, 64), "blue").save(reporter_png)
    config = folder / "config.xml"
    config.write_text(config_xml(sorted([STORED_ID, reporter_id])), encoding="utf-8")
    path = tmp_path / "legacy.db"
    # The pack holds the only surviving copies of both portraits.
    _legacy_database(path, officer_png, tmp_path / "missing-officer.png")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("UPDATE careers SET last_save_mtime = 1 WHERE id = 1")
        conn.execute(
            "UPDATE players SET career_id = 1, unique_id = ? WHERE career_id = 2",
            (reporter_id,),
        )
        conn.execute(
            "INSERT INTO images (career_id, unique_id, version, reason, group_name, model,"
            " prompt, negative_prompt, seed, master_path, published_path, is_current,"
            " created_at, check_result) SELECT career_id, ?, version, reason, group_name,"
            " model, prompt, negative_prompt, 456, ?, ?, is_current, created_at, check_result"
            " FROM images WHERE unique_id = ?",
            (reporter_id, str(tmp_path / "missing-reporter.png"), str(reporter_png), STORED_ID),
        )
        if officer_migrated:
            # The previous version committed this repair, then exited before publishing.
            conn.execute(
                "CREATE TABLE press_officer_pack_repairs (career_id INTEGER NOT NULL REFERENCES careers(id),"
                " old_uid INTEGER NOT NULL, new_uid INTEGER, image_id INTEGER NOT NULL,"
                " PRIMARY KEY (career_id, old_uid))"
            )
            conn.execute(
                "INSERT INTO press_officer_pack_repairs SELECT career_id, unique_id, ?, id"
                " FROM images WHERE unique_id = ?",
                (GAME_ID, STORED_ID),
            )
            for table in ("players", "images", "traits", "jobs"):
                conn.execute(
                    f"UPDATE {table} SET unique_id = ? WHERE career_id = 1 AND unique_id = ?",
                    (GAME_ID, STORED_ID),
                )

    for attempt in range(2):
        with closing(db.connect(path)) as conn:
            if officer_migrated and attempt == 0:
                queue = conn.execute(
                    "SELECT r.old_uid, r.new_uid, i.unique_id FROM press_officer_pack_repairs r"
                    " JOIN images i ON i.id = r.image_id WHERE r.career_id = 1"
                )
                assert list(map(tuple, queue)) == [(STORED_ID, GAME_ID, GAME_ID)]
            assert publish_active(conn, settings) is not None
            people = conn.execute("SELECT name, unique_id, present FROM players ORDER BY name")
            assert list(map(tuple, people)) == [
                ("Alex Reed", GAME_ID, 1),
                ("Sam Lee", reporter_id + 1, 1),
            ]
            images = conn.execute("SELECT seed, unique_id, is_current FROM images ORDER BY seed")
            assert list(map(tuple, images)) == [(123, GAME_ID, 1), (456, reporter_id + 1, 1)]
        assert config.read_text(encoding="utf-8") == config_xml(sorted([GAME_ID, reporter_id + 1]))
        for uid, colour in [(GAME_ID, (255, 0, 0)), (reporter_id + 1, (0, 0, 255))]:
            with Image.open(folder / f"{uid}.png") as portrait:
                assert portrait.getpixel((0, 0)) == colour


def test_upgrade_keeps_a_player_already_using_the_corrected_id(
    tmp_path: Path, config_file: Path
) -> None:
    settings = load_settings(defaults_path=config_file)
    folder = pack_dir(tmp_path / "fm", "club")
    folder.mkdir(parents=True)
    old = folder / f"{STORED_ID}.png"
    Image.new("RGB", (48, 64), "red").save(old)
    config = folder / "config.xml"
    config.write_text(config_xml([STORED_ID]), encoding="utf-8")
    path = tmp_path / "legacy.db"
    _legacy_database(path, old, tmp_path / "officer-master.png")
    master = tmp_path / "captain.png"
    Image.new("RGB", (48, 64), "blue").save(master)
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        conn.execute("UPDATE careers SET last_save_mtime = 1 WHERE id = 1")
        conn.execute(
            "INSERT INTO players (career_id, unique_id, name, ca, is_newgen, in_scope,"
            " at_my_club, in_my_league, in_continental, academy, pin)"
            " VALUES (1, ?, 'Club captain', 150, 0, 1, 1, 1, 0, 0, 'a')",
            (GAME_ID,),
        )
        conn.execute(
            "INSERT INTO images (career_id, unique_id, version, reason, group_name, model,"
            " prompt, negative_prompt, seed, master_path, is_current, created_at, check_result)"
            " VALUES (1, ?, 1, 'initial', 'a', 'm', 'captain portrait', '', 456, ?, 1, '',"
            " '{\"passed\":true}')",
            (GAME_ID, str(master)),
        )
    with closing(db.connect(path)) as conn:
        media = conn.execute(
            "SELECT unique_id, present, in_scope FROM players WHERE career_id = 1 ORDER BY unique_id"
        )
        assert list(map(tuple, media)) == [(STORED_ID, 0, 0), (GAME_ID, 1, 1)]
        player = conn.execute(
            "SELECT name, media_role, pin FROM players WHERE career_id = 1 AND unique_id = ?",
            (GAME_ID,),
        )
        assert list(map(tuple, player)) == [("Club captain", None, "a")]
        pictures = conn.execute(
            "SELECT unique_id, seed, is_current FROM images WHERE career_id = 1 ORDER BY unique_id"
        )
        assert list(map(tuple, pictures)) == [(STORED_ID, 123, 0), (GAME_ID, 456, 1)]
        jobs = conn.execute("SELECT unique_id, status FROM jobs ORDER BY id")
        assert list(map(tuple, jobs)) == [(STORED_ID, "done"), (STORED_ID, "cancelled")]
        assert publish_active(conn, settings) is not None
    assert config.read_text(encoding="utf-8") == config_xml([GAME_ID])
    with Image.open(folder / f"{GAME_ID}.png") as portrait:
        assert portrait.getpixel((0, 0)) == (0, 0, 255)


def test_unrelated_worker_writes_do_not_retry_an_officer_move(tmp_path, config_file, monkeypatch):
    from kitshot.pipeline import publish

    settings = load_settings(defaults_path=config_file)
    folder = pack_dir(settings.paths.fm_user_dir, "club")
    folder.mkdir(parents=True)
    old = folder / f"{STORED_ID}.png"
    corrected = folder / f"{GAME_ID}.png"
    Image.new("RGB", (48, 64), "red").save(old)
    original = old.read_bytes()
    path = tmp_path / "legacy.db"
    _legacy_database(path, old, tmp_path / "missing-master.png")
    with (
        closing(db.connect(path)) as conn,
        closing(db.connect(path, busy_timeout_ms=0)) as worker,
    ):
        check_png = publish._published_png
        checks = []

        def check_during_work(png):
            if png == corrected:
                with db.transaction(worker):
                    worker.execute("UPDATE traits SET base_seed = base_seed + 1")
                    worker.execute("UPDATE jobs SET rank = rank + 1")
                checks.append(png)
            return check_png(png)

        monkeypatch.setattr(publish, "_published_png", check_during_work)
        publish.publish_pack(conn, settings, 1, "club")
        assert checks == [corrected]
        assert conn.execute("SELECT published_path FROM images").fetchone()[0] == str(corrected)
        assert conn.execute("SELECT 1 FROM press_officer_pack_repairs").fetchone() is None
        assert corrected.read_bytes() == original and not old.exists()


def test_removing_an_officer_before_the_pending_id_move_retires_the_old_png(tmp_path, config_file):
    from kitshot.pipeline.publish import unpublish

    settings = load_settings(defaults_path=config_file)
    fm = settings.paths.fm_user_dir
    folder = pack_dir(fm, "club")
    folder.mkdir(parents=True)
    old = folder / f"{STORED_ID}.png"
    Image.new("RGB", (48, 64), "red").save(old)
    (folder / "config.xml").write_text(config_xml([STORED_ID]))
    path = tmp_path / "legacy.db"
    _legacy_database(path, old, tmp_path / "missing-master.png")
    with closing(db.connect(path)) as conn:
        assert unpublish(conn, 1, "club", GAME_ID, fm)
        assert conn.execute("SELECT 1 FROM press_officer_pack_repairs").fetchone() is None
    assert not old.exists() and (folder / "config.xml").read_text() == config_xml([])


def test_reusing_the_officers_old_id_preserves_its_master(tmp_path: Path) -> None:
    relative = f"masters/club/{STORED_ID}/v001.png"
    master = tmp_path / relative
    master.parent.mkdir(parents=True)
    Image.new("RGB", (48, 64), "red").save(master)
    path = tmp_path / "legacy.db"
    _legacy_database(path, tmp_path / f"{STORED_ID}.png", relative)

    with closing(db.connect(path)) as conn:
        career = load_career(conn, "club")
        assert career is not None
        images = ImageStore(conn, tmp_path, career)
        assert images.current_reference(GAME_ID)["master_path"] == relative
        assert images.next_version(STORED_ID) == 2
