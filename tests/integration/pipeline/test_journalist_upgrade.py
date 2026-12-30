"""An existing Kitshot pack and database from before the journalist ID correction.

FM27 shows a journalist under the ID after the one stored in the save, and journalists'
stored IDs run on without gaps: most of them move into a neighbour's old ID.
"""

from __future__ import annotations

import hashlib
import io
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from factories import media_person, snapshot
from fixtures.db.supported import finish_fixture, install_supported
from PIL import Image

from kitshot.core.identity import fingerprint
from kitshot.persistence import db, publication
from kitshot.persistence.image_store import ImageStore
from kitshot.persistence.jobs import load_career
from kitshot.persistence.settings import load_settings
from kitshot.pipeline.custom_portraits import set_portrait
from kitshot.pipeline.publish import CUSTOM_PACK, config_xml, pack_dir, publish_active
from kitshot.pipeline.sync import run_sync

FIRST = 2_002_097_970
# Three adjacent journalists from my club's country, each drawn once, then one from abroad.
COLOURS = {FIRST: (255, 0, 0), FIRST + 1: (0, 255, 0), FIRST + 2: (0, 0, 255)}
ABROAD = FIRST + 3


def _legacy_database(path: Path, folder: Path, masters: Path) -> None:
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        install_supported(conn)
        conn.execute("DROP TABLE journalist_pack_repairs")
        conn.execute("DROP TABLE press_officer_pack_repairs")
        conn.execute(
            "INSERT INTO careers (id, key, display_name, fingerprint, created_at, updated_at)"
            " VALUES (1, 'club', 'Club', ?, '', '')",
            (json.dumps(fingerprint((), None, "club.fm")),),
        )
        conn.executemany(
            "INSERT INTO players (career_id, unique_id, name, ca, is_newgen, in_scope,"
            " at_my_club, in_my_league, in_continental, academy, media_role, local_media,"
            " group_name, active_traits_version, first_seen_sync, last_seen_sync)"
            " VALUES (1, ?, ?, 0, 0, 1, 0, 0, 0, 0, 'journalist', ?, ?, ?, 1, 1)",
            [(uid, f"Reporter {uid}", 1, "b", 1) for uid in COLOURS]
            + [(ABROAD, "Reporter abroad", 0, None, None)],
        )
        for uid, colour in COLOURS.items():
            master = masters / f"{uid}.png"
            Image.new("RGB", (48, 64), colour).save(master)
            (folder / f"{uid}.png").write_bytes(master.read_bytes())
            conn.execute(
                "INSERT INTO traits (career_id, unique_id, version, base_seed, sheet, created_at)"
                " VALUES (1, ?, 1, ?, '{}', '')",
                (uid, uid % 1000),
            )
            conn.execute(
                "INSERT INTO images (career_id, unique_id, version, reason, group_name,"
                " traits_version, model, prompt, negative_prompt, seed, master_path,"
                " published_path, is_current, created_at, check_result) VALUES (1, ?, 1,"
                " 'initial', 'b', 1, 'm', 'p', '', ?, ?, ?, 1, '', '{\"passed\":true}')",
                (uid, uid % 1000, str(master), str(folder / f"{uid}.png")),
            )
            conn.execute(
                "INSERT INTO jobs (career_id, unique_id, kind, group_name, tier, rank, status,"
                " manual, reason, created_at, updated_at)"
                " VALUES (1, ?, 'initial', 'b', 3, 0, 'done', 0, '', '', '')",
                (uid,),
            )

        finish_fixture(conn)


def test_upgrade_moves_each_journalist_portrait_to_its_in_game_id(
    tmp_path: Path, config_file: Path
) -> None:
    settings = load_settings(defaults_path=config_file)
    folder = pack_dir(tmp_path / "fm", "club")
    folder.mkdir(parents=True)
    masters = tmp_path / "masters"
    masters.mkdir()
    config = folder / "config.xml"
    config.write_text(config_xml(list(COLOURS)), encoding="utf-8")
    path = tmp_path / "legacy.db"
    _legacy_database(path, folder, masters)

    # The reader now gives each journalist the ID FM27 shows.
    media = [media_person(uid + 1) for uid in COLOURS] + [media_person(ABROAD + 1, nation=2)]
    snap = snapshot(media=media, file_name="club.fm")
    moved = [uid + 1 for uid in COLOURS]
    for _ in range(2):
        with closing(db.connect(path)) as conn:
            report = run_sync(conn, snap, settings, save_file="club.fm")
            assert report.career.id == 1
            assert publish_active(conn, settings) is not None

            people = conn.execute(
                "SELECT unique_id, name, local_media FROM players"
                " WHERE media_role = 'journalist' ORDER BY unique_id"
            )
            assert list(map(tuple, people)) == [
                *((uid, f"Journalist {uid}", 1) for uid in moved),
                (ABROAD + 1, f"Journalist {ABROAD + 1}", 0),
            ]
            traits = conn.execute("SELECT unique_id, base_seed FROM traits ORDER BY unique_id")
            assert list(map(tuple, traits)) == [(uid + 1, uid % 1000) for uid in COLOURS]
            jobs = conn.execute("SELECT unique_id, status FROM jobs ORDER BY unique_id")
            assert list(map(tuple, jobs)) == [(uid, "done") for uid in moved]
            images = conn.execute(
                "SELECT unique_id, seed, published_path FROM images ORDER BY unique_id"
            )
            assert list(map(tuple, images)) == [
                (uid + 1, uid % 1000, str(folder / f"{uid + 1}.png")) for uid in COLOURS
            ]
        assert not (folder / f"{FIRST}.png").exists()
        assert config.read_text(encoding="utf-8") == config_xml(moved)
        for uid, colour in COLOURS.items():
            with Image.open(folder / f"{uid + 1}.png") as portrait:
                assert portrait.getpixel((0, 0)) == colour


def test_upgrade_republishes_a_journalist_with_only_a_custom_portrait(
    tmp_path: Path, config_file: Path
) -> None:
    settings = load_settings(defaults_path=config_file)
    path = tmp_path / "legacy.db"
    folder = tmp_path / "fm" / "graphics" / "kitshot" / CUSTOM_PACK
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), "blue").save(buffer, format="PNG")
    png = buffer.getvalue()
    digest = hashlib.sha256(png).hexdigest()
    old_name = f"{FIRST}-{digest}"
    new_uid = FIRST + 1
    new_name = f"{new_uid}-{digest}"

    with closing(db.connect(path)) as conn:
        snap = snapshot(media=[media_person(FIRST)])
        career = run_sync(conn, snap, settings, save_file="career.fm").career
        set_portrait(conn, settings, career.id, FIRST, png)
        assert (folder / f"{old_name}.png").read_bytes() == png
        assert (folder / "config.xml").read_text() == config_xml(
            [FIRST], custom_names={FIRST: old_name}
        )
        assert not publication.pending(conn)
        # This installed build had the press officer correction but not the journalist correction.
        conn.execute("DROP TABLE journalist_pack_repairs")

    with closing(db.connect(path)) as conn:
        assert publication.pending(conn)
        row = conn.execute("SELECT unique_id, published FROM custom_portraits").fetchone()
        assert tuple(row) == (new_uid, 0)
        assert publish_active(conn, settings) is not None
        assert not publication.pending(conn)
        assert conn.execute("SELECT published FROM custom_portraits").fetchone()[0] == 1

    with closing(db.connect(path)) as conn:
        assert not publication.pending(conn)
        assert not publish_active(conn, settings).changed
    assert not (folder / f"{old_name}.png").exists()
    assert (folder / f"{new_name}.png").read_bytes() == png
    assert (folder / "config.xml").read_text() == config_xml(
        [new_uid], custom_names={new_uid: new_name}
    )


def test_a_journalist_takes_over_a_neighbours_master_folder(tmp_path: Path) -> None:
    folder = tmp_path / "pack"
    folder.mkdir()
    masters = tmp_path / "masters"
    masters.mkdir()
    path = tmp_path / "legacy.db"
    _legacy_database(path, folder, masters)
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        conn.execute("UPDATE images SET master_path = 'masters/club/' || unique_id || '/v001.png'")
    for uid in COLOURS:
        master = tmp_path / f"masters/club/{uid}/v001.png"
        master.parent.mkdir(parents=True, exist_ok=True)
        master.write_bytes(b"png")

    with closing(db.connect(path)) as conn:
        career = load_career(conn, "club")
        assert career is not None
        images = ImageStore(conn, tmp_path, career)
        # Each journalist keeps the master drawn under their old ID. A new picture for whoever
        # now owns that folder is numbered past it instead of overwriting it.
        reference = images.current_reference(FIRST + 1)
        assert reference["master_path"] == f"masters/club/{FIRST}/v001.png"
        assert images.next_version(FIRST + 1) == 2
        assert images.next_version(FIRST) == 2
