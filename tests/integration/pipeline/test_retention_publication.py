"""Recover the shared pack using compact private history and media ID repair evidence."""

import json
from contextlib import ExitStack, closing
from dataclasses import replace

import pytest
from factories import ABROAD, player, snapshot
from PIL import Image

from kitshot.core.identity import fingerprint
from kitshot.core.retention import RETENTION_GRACE_SECONDS
from kitshot.persistence import db
from kitshot.persistence.portrait_versions import reserve_version
from kitshot.persistence.retention import reconcile_retention
from kitshot.persistence.settings import load_settings
from kitshot.pipeline import publish
from kitshot.pipeline.retention_cleanup import run_due_batch
from kitshot.pipeline.sync import run_sync

UID = 812
MEDIA_REPAIRS = [(repair.role, repair.table) for repair in db.MEDIA_ID_REPAIRS]


def _person(conn, *, archive=False, role=None):
    conn.execute(
        "INSERT INTO careers(id,key,display_name,fingerprint,created_at,updated_at)"
        " VALUES(1,'career','Career','[]','0','0')"
    )
    conn.execute(
        "INSERT INTO players(career_id,unique_id,name,ca,is_newgen,in_scope,at_my_club,"
        " in_my_league,in_continental,academy,media_role) VALUES(1,?,'Pat',1,1,1,0,0,0,0,?)",
        (UID, role),
    )
    conn.execute(
        "INSERT INTO portrait_retention_owners(id,career_id,unique_id,is_archive_tier)"
        " VALUES(1,1,?,?)",
        (UID, archive),
    )


def _portrait(conn, data, version, *, current=False, sequence=None, color="red"):
    master = data / "masters" / "career" / str(UID) / f"v{version:03d}.png"
    master.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (24, 32), color).save(master)
    return conn.execute(
        "INSERT INTO images(career_id,unique_id,retention_owner,version,reason,group_name,model,"
        " prompt,negative_prompt,seed,created_at,master_path,is_current,apply_seq,check_result)"
        """ VALUES(1,?,1,?,'initial','c','m','p','n',0,'0',?,?,?,'{"passed":true}') RETURNING id""",
        (UID, version, master.relative_to(data).as_posix(), current, sequence),
    ).fetchone()[0]


def _replace_with_new_versions(conn, data):
    # v2 was never applied. v3 became the previous selection when v4 replaced it.
    with db.transaction(conn):
        conn.execute("UPDATE images SET is_current=0 WHERE is_current=1")
        _portrait(conn, data, 2)
        _portrait(conn, data, 3, sequence=2)
        _portrait(conn, data, 4, current=True, sequence=3)
        conn.execute("UPDATE portrait_retention_owners SET last_apply_seq=3")
        reconcile_retention(conn, 1, changed=(1, 2, 3, 4), now=0)


@pytest.mark.parametrize(("role", "repair"), MEDIA_REPAIRS)
@pytest.mark.parametrize("generated_filename", [False, True])
def test_media_rekey_archives_and_deletes_from_original_physical_folder(
    conn, config_file, role, repair, generated_filename
):
    settings = load_settings(defaults_path=config_file)
    data, fm = settings.paths.data_dir, settings.paths.fm_user_dir
    _person(conn, archive=True, role=role)
    _portrait(conn, data, 1, current=True, sequence=1)
    _replace_with_new_versions(conn, data)
    folder = publish.publish_pack(conn, settings, 1, "career").folder
    old = folder / f"{UID}.png"
    if generated_filename:
        old = old.rename(folder / f"r-{UID}.png")
        conn.execute("UPDATE images SET published_path=? WHERE is_current=1", (str(old),))
    published = old.read_bytes()
    with db.transaction(conn):
        conn.execute(f"DROP TABLE {repair}")
        db._repair_media_ids(conn)
    assert tuple(conn.execute(f"SELECT old_uid,new_uid,image_id FROM {repair}").fetchone()) == (
        UID,
        UID + 1,
        4,
    )
    report = publish.publish_active(conn, settings)
    assert report is not None and (report.written, report.unchanged) == (0, 1)
    assert (folder / "config.xml").read_text() == publish.config_xml([UID + 1])
    assert not old.exists()
    assert (folder / f"{UID + 1}.png").read_bytes() == published
    assert dict(conn.execute("SELECT folder_uid,last_version FROM portrait_version_floor")) == {
        UID: 4,
        UID + 1: 4,
    }

    old_folder = data / "masters" / "career" / str(UID)
    new_folder = old_folder.with_name(str(UID + 1))
    new_folder.mkdir()
    sentinel = new_folder / "v001.png"
    sentinel.write_bytes(b"unrelated physical file")
    assert run_due_batch(conn, data, fm_user_dir=fm, clock=lambda: RETENTION_GRACE_SECONDS) == 2
    assert conn.execute("SELECT count(*) FROM portrait_cleanup").fetchone()[0] == 0
    assert tuple(
        conn.execute(
            "SELECT id,unique_id,is_archive_tier FROM portrait_retention_owners"
        ).fetchone()
    ) == (1, UID + 1, 1)
    assert [
        tuple(row)
        for row in conn.execute(
            "SELECT id,retention_owner,unique_id,storage_state FROM images ORDER BY id"
        )
    ] == [(1, 1, UID + 1, "archived"), (3, 1, UID + 1, "full"), (4, 1, UID + 1, "full")]
    archive = conn.execute("SELECT archive_path FROM images WHERE id=1").fetchone()[0]
    with Image.open(data / archive) as image:
        image.load()
        assert image.format == "WEBP" and image.size == (24, 32)
    assert {p.name for p in old_folder.iterdir()} == {"v003.png", "v004.png"}
    assert sentinel.read_bytes() == b"unrelated physical file"
    with db.transaction(conn):
        assert reserve_version(conn, 1, UID) == 5
        assert reserve_version(conn, 1, UID + 1) == 5


def test_two_installations_with_the_same_pack_only_clean_their_own_files(tmp_path, config_file):
    base = load_settings(defaults_path=config_file)
    fm = base.paths.fm_user_dir
    with ExitStack() as stack:
        installs = []
        for name, color in (("install-a", (255, 0, 0)), ("install-b", (0, 0, 255))):
            data = tmp_path / name
            conn = stack.enter_context(closing(db.connect(data / "portraits.db")))
            settings = replace(base, paths=replace(base.paths, data_dir=data))
            _person(conn, archive=True)
            _portrait(conn, data, 1, current=True, sequence=1, color=color)
            folder = publish.publish_pack(conn, settings, 1, "career").folder
            _replace_with_new_versions(conn, data)
            installs.append((conn, data, color))

        # The last publisher owns the live pixels. Both databases still point at the
        # same PNG, but each cleanup must use only its own earlier selected master.
        png = folder / f"{UID}.png"
        with Image.open(png) as im:
            assert im.getpixel((0, 0)) == (0, 0, 255)

        def pack_state():
            return {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.iterdir()}

        shared = pack_state()
        assert shared["config.xml"][0].decode() == publish.config_xml([UID])

        def check_pack_during_cleanup():
            assert pack_state() == shared
            return False

        for index, (conn, data, color) in enumerate(installs):
            for processed in (2, 0):
                assert (
                    run_due_batch(
                        conn,
                        data,
                        fm_user_dir=fm,
                        clock=lambda: RETENTION_GRACE_SECONDS,
                        stopping=check_pack_during_cleanup,
                    )
                    == processed
                )
                assert pack_state() == shared
            assert conn.execute("SELECT count(*) FROM portrait_cleanup").fetchone()[0] == 0
            assert (
                conn.execute("SELECT deleted_versions FROM portrait_cleanup_totals").fetchone()[0]
                == 1
            )
            archive = conn.execute("SELECT archive_path FROM images WHERE id=1").fetchone()[0]
            with Image.open(data / archive) as im:
                assert im.getpixel((0, 0)) == pytest.approx(color, abs=5)
            if index == 0:
                other = installs[1][1] / "masters" / "career" / str(UID)
                assert {p.name for p in other.iterdir()} == {f"v{v:03}.png" for v in range(1, 5)}


@pytest.mark.parametrize("known_cutoffs", [True, False])
def test_media_rekey_at_a_vacated_uid_preserves_the_closed_lifetimes_cleanup(
    conn, config_file, known_cutoffs
):
    settings = load_settings(defaults_path=config_file)
    data = settings.paths.data_dir
    _person(conn, archive=True)
    _portrait(conn, data, 1, sequence=1)
    _portrait(conn, data, 2, sequence=2)
    with db.transaction(conn):
        # The prior occupant's most recent portrait is protected. An occasional
        # journalist now occupies this slot and has never had a portrait or an owner.
        conn.execute("UPDATE portrait_retention_owners SET current_identity=0,last_apply_seq=2")
        conn.execute("UPDATE players SET media_role='journalist',name='Another person'")
        conn.execute(
            "UPDATE careers SET fingerprint=?", (json.dumps(fingerprint((), None, "one.fm")),)
        )
        if known_cutoffs:
            conn.execute(
                "UPDATE portrait_retention_owners SET identity_evidence=?",
                (json.dumps({"closed_history": {"job_after_id": 1, "traits_after_version": 1}}),),
            )
        conn.executemany(
            "INSERT INTO jobs(career_id,unique_id,kind,group_name,tier,rank,status,reason,"
            " traits_version,created_at,updated_at) VALUES(1,?,'initial','b',0,0,?,'draw',?,'0','0')",
            [(UID, "failed", 1), (UID, "cancelled", 2), (UID, "queued", 2)],
        )
        conn.executemany(
            "INSERT INTO traits(career_id,unique_id,version,base_seed,sheet,created_at)"
            " VALUES(1,?,?,0,'{}','0')",
            [(UID, 1), (UID, 2)],
        )
        conn.execute(
            "INSERT INTO manager_import_history(career_id,unique_id,digest,png,applied_at,apply_seq)"
            " VALUES(1,?,'closed',X'01','0',1)",
            (UID,),
        )
        reconcile_retention(conn, 1, changed=(1, 2), now=0)
        conn.execute("DROP TABLE journalist_pack_repairs")
        db._repair_media_ids(conn)
    assert conn.execute("SELECT unique_id FROM players").fetchone()[0] == UID + 1
    assert list(map(tuple, conn.execute("SELECT unique_id,retention_owner FROM images"))) == [
        (UID, 1),
        (UID, 1),
    ]
    kept_uid = UID + 1 if known_cutoffs else UID
    assert list(
        map(tuple, conn.execute("SELECT unique_id,traits_version,status FROM jobs ORDER BY id"))
    ) == [
        (UID, 1, "failed"),
        (kept_uid, 2, "cancelled"),
        (UID + 1, 2 if known_cutoffs else None, "queued"),
    ]
    assert list(
        map(tuple, conn.execute("SELECT unique_id,version FROM traits ORDER BY version"))
    ) == [(UID, 1), (kept_uid, 2)]
    assert tuple(
        conn.execute("SELECT unique_id,digest,png FROM manager_import_history").fetchone()
    ) == (UID, "closed", b"\x01")
    # The next Standard occupant gets its own job/sheet boundary before its first
    # portrait. Ambiguous history left at this slot cannot become its fallback.
    snap = snapshot([player(UID, club_id=ABROAD)], file_name="one.fm")
    run_sync(conn, snap, settings, save_file="one.fm")
    new = conn.execute(
        "SELECT is_archive_tier,identity_evidence FROM portrait_retention_owners"
        " WHERE career_id=1 AND unique_id=? AND current_identity=1",
        (UID,),
    ).fetchone()
    evidence = json.loads(new["identity_evidence"])
    assert new["is_archive_tier"] == 0 and evidence["import_after_seq"] == 2
    assert (
        evidence["job_after_id"] == evidence["traits_after_version"] == (1 if known_cutoffs else 2)
    )
    publish.publish_active(conn, settings)
    assert (
        run_due_batch(
            conn,
            data,
            fm_user_dir=settings.paths.fm_user_dir,
            clock=lambda: RETENTION_GRACE_SECONDS,
        )
        == 1
    )
    archived = conn.execute("SELECT storage_state,archive_path FROM images WHERE id=1").fetchone()
    assert archived[0] == "archived" and (data / archived[1]).is_file()
    assert conn.execute("SELECT COUNT(*) FROM portrait_cleanup").fetchone()[0] == 0


@pytest.mark.parametrize(("role", "repair"), [(None, None), *MEDIA_REPAIRS])
@pytest.mark.parametrize("alias_only", [False, True], ids=["both-filenames", "only-r-filename"])
def test_interrupted_withdrawal_recovers_after_tombstone_compaction(
    conn, config_file, monkeypatch, role, repair, alias_only
):
    settings = load_settings(defaults_path=config_file)
    data, fm = settings.paths.data_dir, settings.paths.fm_user_dir
    _person(conn, role=role)
    # A legacy selection can have no surviving application timestamp or sequence.
    published = _portrait(conn, data, 1, current=True)
    last = _portrait(conn, data, 2)
    folder = publish.publish_pack(conn, settings, 1, "career").folder
    png = folder / f"{UID}.png"
    alias = folder / f"r-{UID}.png"
    alias.write_bytes(png.read_bytes())
    old_config = publish.config_xml([UID])
    if alias_only:
        png.unlink()
        old_config = old_config.replace(f'from="{UID}"', f'from="r-{UID}"')
        (folder / "config.xml").write_text(old_config, encoding="utf-8")
    unknown = folder / "r-999.png"
    unknown.write_bytes(b"unknown owner")

    with db.transaction(conn):
        conn.execute("UPDATE images SET is_current=0,published_path=NULL WHERE id=?", (published,))
        reconcile_retention(conn, 1, changed=(published, last), now=0)

    def interrupt(*_):
        raise OSError("interrupted before withdrawing PNGs")

    with monkeypatch.context() as patch:
        patch.setattr(publish, "_withdraw", interrupt)
        with pytest.raises(OSError, match="interrupted before withdrawing"):
            publish.publish_pack(conn, settings, 1, "career")
    assert run_due_batch(conn, data, fm_user_dir=fm, clock=lambda: RETENTION_GRACE_SECONDS) == 2
    assert conn.execute("SELECT count(*) FROM portrait_cleanup").fetchone()[0] == 0
    assert [tuple(row) for row in conn.execute("SELECT id,storage_state FROM images")] == [
        (last, "purged")
    ]
    assert (folder / "config.xml").read_text() == old_config
    assert alias.exists() and png.exists() == (not alias_only)

    if repair:
        with db.transaction(conn):
            conn.execute(f"DROP TABLE {repair}")
            db._repair_media_ids(conn)
        assert tuple(conn.execute(f"SELECT old_uid,new_uid,image_id FROM {repair}").fetchone()) == (
            UID,
            UID + 1,
            last,
        )
    publish.publish_pack(conn, settings, 1, "career")
    assert not png.exists() and not alias.exists() and unknown.read_bytes() == b"unknown owner"
    assert (folder / "config.xml").read_text() == publish.config_xml([])
    if repair:
        assert conn.execute(f"SELECT count(*) FROM {repair}").fetchone()[0] == 0
    assert not publish.publish_pack(conn, settings, 1, "career").changed
