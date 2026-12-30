"""Membership and lifetime evidence use the winning raw record in the sync transaction."""

import json
import sqlite3
from contextlib import closing
from dataclasses import replace
from datetime import date

from factories import (
    ABROAD,
    DEFAULT_CLUBS,
    MY_CLUB,
    NEWGEN,
    RIVAL,
    media_person,
    player,
    snapshot,
    staff_member,
)
from fakes import FakeRenderer, FakeTagger
from fixtures.db.supported import capture_retention_bounds, install_supported
from PIL import Image

from kitshot.core.identity import fingerprint
from kitshot.core.job_records import JobFilter
from kitshot.core.records import HUMAN_MANAGER_JOB, Appointment, MatchConference, OutletRecord
from kitshot.core.retention import RETENTION_GRACE_SECONDS
from kitshot.datasource.kits import load_kits
from kitshot.persistence import db
from kitshot.persistence.jobs import load_career
from kitshot.persistence.portrait_mutation import portrait_mutation
from kitshot.persistence.retention_backfill import run_backfill
from kitshot.persistence.settings import load_settings
from kitshot.pipeline import manual
from kitshot.pipeline.publish import publish_active
from kitshot.pipeline.retention_cleanup import run_due_batch
from kitshot.pipeline.sync import run_sync
from kitshot.pipeline.worker import Worker


def _sync(conn, settings, players=(), *, staff=(), media=(), career="one", dry=False):
    snap = snapshot(players, career=career, staff=staff, media=media, file_name=career + ".fm")
    return run_sync(conn, snap, settings, save_file=snap.meta.file_name, dry_run=dry)


def _owner(conn, uid, career=1):
    return conn.execute(
        "SELECT * FROM portrait_retention_owners WHERE career_id=? AND unique_id=? AND current_identity=1",
        (career, uid),
    ).fetchone()


def test_qualification_uses_winning_raw_slot_even_without_any_change_to_player_row(conn, settings):
    uid = 310
    senior = player(uid)
    unknown = replace(senior, team_slot=None)
    _sync(conn, settings, [senior, unknown])
    assert _owner(conn, uid) is None
    prior = tuple(conn.execute("SELECT * FROM players WHERE unique_id=?", (uid,)).fetchone())
    _sync(conn, settings, [unknown, senior], dry=True)
    assert _owner(conn, uid) is None
    _sync(conn, settings, [unknown, senior])
    owner = _owner(conn, uid)
    assert owner["is_archive_tier"] == 1
    assert prior == tuple(
        conn.execute("SELECT * FROM players WHERE unique_id=?", (uid,)).fetchone()
    )
    assert conn.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 0
    _sync(conn, settings, [replace(senior, club_id=ABROAD)])
    assert _owner(conn, uid)["id"] == owner["id"]
    assert _owner(conn, uid)["is_archive_tier"] == 1
    _sync(conn, settings, [unknown], career="two")
    assert _owner(conn, uid, career=2) is None


def test_staff_media_rotation_observations_ignore_the_seasonal_redraw_setting(conn, settings):
    assert not settings.outfits.seasonal
    _sync(
        conn,
        settings,
        [player(50, club_id=ABROAD, loan_parent=MY_CLUB), player(51, loan_parent=ABROAD)],
        staff=[
            staff_member(60, job="coach"),
            staff_member(61, human=True),
            replace(staff_member(62, job="coach"), appointments=(Appointment("head physio", 0),)),
            replace(staff_member(63), appointments=(Appointment("assistant manager", 0, 2),)),
            replace(
                staff_member(64),
                appointments=(Appointment("coach", 0, 0), Appointment("manager", 1, 12)),
            ),
            replace(staff_member(67), appointments=(Appointment("manager", 1),)),
            replace(
                staff_member(68),
                appointments=(Appointment("coach", 0, 0), Appointment("assistant manager", 0, 0)),
            ),
        ],
        media=[
            media_person(65, role="press officer", club_id=MY_CLUB),
            media_person(66),
            media_person(69, role="personal assistant", club_id=MY_CLUB),
        ],
    )
    assert [
        r[0]
        for r in conn.execute(
            "SELECT unique_id FROM portrait_retention_owners WHERE is_archive_tier=1 ORDER BY unique_id"
        )
    ] == [51, 62, 64, 65, 68, 69]
    assert _owner(conn, 61)["was_human_manager"] == 1
    assert _owner(conn, 61)["is_archive_tier"] == 0
    assert all(_owner(conn, uid) is None for uid in (50, 60, 63, 66, 67))
    # The staff reader cannot confirm the youth appointment. Its redraw cadence is
    # deferred, but its first verified observation remains attached to the same lifetime.
    owner = _owner(conn, 64)
    partial = snapshot(staff_read=False, media_read=False)
    run_sync(conn, partial, settings, save_file="one.fm")
    assert conn.execute("SELECT outfit_cadence FROM players WHERE unique_id=64").fetchone()[0] == 0
    assert tuple(_owner(conn, 64)) == tuple(owner)


def test_only_conflicting_known_dobs_split_owners_and_preserve_original_album(conn, settings):
    first = player(501)
    _sync(conn, settings, [first])
    old = _owner(conn, 501)["id"]
    # A spelling change with missing DOB cannot erase the original identity evidence.
    _sync(conn, settings, [replace(first, name="Renamed", birth_date=None)])
    assert _owner(conn, 501)["id"] == old
    assert json.loads(_owner(conn, 501)["identity_evidence"])["dob"] == first.birth_date.isoformat()
    with db.transaction(conn):
        conn.executemany(
            "INSERT INTO images(career_id,unique_id,version,retention_owner,reason,group_name,model,"
            "prompt,negative_prompt,seed,created_at,apply_seq,is_current,master_path) "
            "VALUES(1,501,?,?,'initial','b','m','p','n',0,'0',?,?,?)",
            ((v, old, v, v == 3, f"masters/c/501/v{v:03d}.png") for v in (1, 2, 3)),
        )
        conn.execute("UPDATE portrait_retention_owners SET last_apply_seq=3 WHERE id=?", (old,))
        conn.execute(
            "INSERT INTO portrait_cleanup(image_id,phase,action,eligible_at,scheduled_at) VALUES(1,'waiting','archive_version',100,110)"
        )
        conn.execute("INSERT INTO portrait_locks VALUES(1,501,3,'now')")
    recycled = replace(first, name="New person", birth_date=date(2010, 3, 4), team_slot=None)
    _sync(conn, settings, [recycled])
    current = _owner(conn, 501)
    assert current["id"] != old and current["is_archive_tier"] == 0
    assert current["last_apply_seq"] == 3
    assert (
        conn.execute(
            "SELECT current_identity FROM portrait_retention_owners WHERE id=?", (old,)
        ).fetchone()[0]
        == 0
    )
    assert [tuple(r) for r in conn.execute("SELECT retention_owner,is_current FROM images")] == [
        (old, 0)
    ] * 3
    assert tuple(
        conn.execute("SELECT action,scheduled_at FROM portrait_cleanup WHERE image_id=1").fetchone()
    ) == ("archive_version", 110)
    assert conn.execute("SELECT COUNT(*) FROM portrait_locks").fetchone()[0] == 0
    assert (
        json.loads(
            conn.execute(
                "SELECT identity_evidence FROM portrait_retention_owners WHERE id=?", (old,)
            ).fetchone()[0]
        )["locked_image"]
        == 3
    )


def test_confirmed_media_repair_moves_lifetime_and_retains_original_folder(conn, settings):
    from kitshot.persistence.retention import prior_manager_uploads

    uid = 812
    _sync(conn, settings, media=[media_person(uid, role="press officer", club_id=MY_CLUB)])
    owner = _owner(conn, uid)["id"]
    with db.transaction(conn):
        conn.execute("DROP TABLE press_officer_pack_repairs")
        conn.execute(
            "INSERT INTO portrait_retention_owners(career_id,unique_id,current_identity,last_apply_seq,"
            " was_human_manager) VALUES(1,?,0,2,1)",
            (uid,),
        )
        conn.execute(
            "UPDATE portrait_retention_owners SET identity_evidence=json_set(identity_evidence,"
            " '$.import_after_seq',2),last_apply_seq=3 WHERE id=?",
            (owner,),
        )
        conn.execute(
            "INSERT INTO manager_import_history(career_id,unique_id,digest,png,applied_at,apply_seq)"
            " VALUES(1,?,'old',X'02','100',1)",
            (uid,),
        )
        original = f"masters/c/{uid}/v008.png"
        conn.execute(
            "INSERT INTO images(career_id,unique_id,version,retention_owner,reason,group_name,model,"
            "prompt,negative_prompt,seed,created_at,master_path) VALUES(1,?,8,?,'initial','b','m','p','n',0,'0',?)",
            (uid, owner, original),
        )
        conn.execute(
            "INSERT INTO portrait_cleanup(image_id,phase,action,eligible_at,scheduled_at) VALUES(1,'waiting','delete_version',50,90)"
        )
        db._repair_media_ids(conn)
    assert _owner(conn, uid) is None and _owner(conn, uid + 1)["id"] == owner
    assert tuple(
        conn.execute("SELECT unique_id,retention_owner,master_path FROM images").fetchone()
    ) == (uid + 1, owner, original)
    assert dict(conn.execute("SELECT folder_uid,last_version FROM portrait_version_floor")) == {
        uid: 8,
        uid + 1: 8,
    }
    assert conn.execute("SELECT scheduled_at FROM portrait_cleanup").fetchone()[0] == 90
    _sync(conn, settings, staff=[staff_member(uid, human=True)])
    new_owner = _owner(conn, uid)
    assert new_owner["last_apply_seq"] == 2
    assert prior_manager_uploads(conn, 1, uid, 10, owner=new_owner["id"]) == []


def test_manager_role_transition_attributes_active_import_and_reused_uid_starts_new_history(
    conn, settings
):
    from kitshot.persistence.retention import prior_manager_uploads

    first = staff_member(520, job="coach")
    _sync(conn, settings, staff=[first])
    conn.execute(
        "INSERT INTO custom_portraits(career_id,unique_id,digest,updated_at,png) VALUES(1,520,'portrait','100',X'80')"
    )
    manager = replace(first, is_human_manager=True)
    _sync(conn, settings, staff=[manager])
    old = _owner(conn, 520)
    assert old["last_apply_seq"] == 1
    assert tuple(
        conn.execute("SELECT applied_at,apply_seq,png FROM manager_import_history").fetchone()
    ) == ("100", 1, bytes([128]))
    _sync(conn, settings, staff=[replace(manager, birth_date=date(1971, 1, 2))])
    current = _owner(conn, 520)
    assert current["was_human_manager"] and current["id"] != old["id"]
    assert prior_manager_uploads(conn, 1, 520, 10, owner=current["id"]) == []
    assert [r["digest"] for r in prior_manager_uploads(conn, 1, 520, 10, owner=old["id"])] == [
        "portrait"
    ]
    assert conn.execute("SELECT COUNT(*) FROM custom_portraits").fetchone()[0] == 0


def test_reading_a_missing_age_reprotects_the_prior_rejected_image_offered_by_review(
    conn, settings
):
    from kitshot.persistence.retention import reconcile_retention
    from kitshot.persistence.retention_owners import ensure_owner

    person = player(530, age=None, club_id=ABROAD)
    _sync(conn, settings, [person])
    with db.transaction(conn):
        owner = ensure_owner(conn, 1, 530)
        image = conn.execute(
            "INSERT INTO images(career_id,unique_id,version,retention_owner,reason,group_name,model,"
            "prompt,negative_prompt,seed,created_at,master_path) VALUES(1,530,1,?,'initial','b','m',"
            "'p','n',0,'0','masters/c/530/v001-rejected.png') RETURNING id",
            (owner,),
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO jobs(career_id,unique_id,kind,group_name,tier,rank,status,reason,error,created_at,updated_at)"
            " VALUES(1,530,'initial','b',0,0,'failed','manual','age unknown','a','b')"
        )
        reconcile_retention(conn, owner, changed=[image])
    assert conn.execute("SELECT image_id FROM portrait_cleanup").fetchone()[0] == image
    _sync(conn, settings, [replace(person, age=24)])
    assert conn.execute("SELECT COUNT(*) FROM portrait_cleanup").fetchone()[0] == 0


def test_recycled_journalist_on_incomplete_read_does_not_inherit_cadence_or_failed_job(
    conn, settings
):
    from kitshot.core.records import OutletRecord
    from kitshot.persistence.retention import REVIEWABLE_FAILURE_SQL
    from kitshot.pipeline.reclassification import job_and_image_states

    reporter = media_person(540)
    first = replace(
        snapshot(media=[reporter]),
        outlets=(OutletRecord(4, (), (MY_CLUB,), (540,), True),),
        outlets_read=True,
    )
    run_sync(conn, first, settings, save_file="one.fm")
    assert _owner(conn, 540)["is_archive_tier"] == 1
    run_sync(
        conn,
        replace(first, media=(replace(reporter, birth_date=None),), outlets=(), outlets_read=False),
        settings,
        save_file="one.fm",
    )
    assert (
        conn.execute("SELECT regular_journalist FROM players WHERE unique_id=540").fetchone()[0]
        == 1
    )
    conn.execute("UPDATE jobs SET status='failed',error='old draw' WHERE unique_id=540")
    recycled = replace(
        first,
        media=(replace(reporter, birth_date=date(1991, 4, 4)),),
        outlets=(),
        outlets_read=False,
    )
    run_sync(conn, recycled, settings, save_file="one.fm")
    assert _owner(conn, 540)["is_archive_tier"] == 0
    assert conn.execute("SELECT outfit_cadence FROM players WHERE unique_id=540").fetchone()[0] == 0
    assert (
        conn.execute(
            "SELECT COUNT(*) FROM jobs WHERE unique_id=540 AND status='failed'"
        ).fetchone()[0]
        == 1
    )
    _, _, failed = job_and_image_states(conn, 1, [540])
    assert failed == {}
    assert (
        conn.execute(
            "SELECT 1 FROM jobs j WHERE j.unique_id=540 AND " + REVIEWABLE_FAILURE_SQL
        ).fetchone()
        is None
    )


def test_first_team_evidence_survives_transfer_new_managed_club_and_absence(conn, config_file):
    # The separately registered B club has the same name as its parent. Every player
    # is a pinned, tracked academy graduate, including the B club's senior player.
    settings = load_settings(conn, defaults_path=config_file)
    clubs = {
        **DEFAULT_CLUBS,
        RIVAL: replace(DEFAULT_CLUBS[RIVAL], name=DEFAULT_CLUBS[MY_CLUB].name),
    }
    juniors = [
        player(NEWGEN + 11, team_slot=1, home_grown=(MY_CLUB,)),
        player(NEWGEN + 12, team_slot=2, home_grown=(MY_CLUB,)),
        player(NEWGEN + 13, club_id=RIVAL, home_grown=(MY_CLUB,)),
    ]
    other = player(70, club_id=ABROAD)
    base = snapshot([*juniors, other], clubs=clubs)
    run_sync(conn, base, settings, save_file="one.fm")
    uids = [person.unique_id for person in juniors]
    manual.set_pin(conn, 1, uids, "a", settings)
    assert [
        tuple(row)
        for row in conn.execute("SELECT pin,group_name,tracked,academy FROM players WHERE pin='a'")
    ] == [("a", "a", 1, 1)] * 3
    assert all(_owner(conn, uid) is None for uid in [*uids, other.unique_id])

    seniors = [replace(person, team_slot=0, club_id=MY_CLUB) for person in juniors]
    _sync(conn, settings, [*seniors, other])
    owners = {uid: _owner(conn, uid)["id"] for uid in uids}
    assert all(_owner(conn, uid)["is_archive_tier"] for uid in uids)
    manual.set_pin(conn, 1, uids, "c", settings)
    manual.set_pin(conn, 1, uids, "never", settings)
    assert conn.execute(
        "SELECT group_name,tracked FROM players WHERE unique_id=?", (uids[0],)
    ).fetchone()[:] == (None, 0)

    # The manager changes jobs; former seniors transfer to a third club. A senior at the
    # new managed club is observed for the first time, independently of the promoted alumni.
    moved = [replace(person, club_id=RIVAL) for person in seniors]
    changed = snapshot([*moved, other], managed=ABROAD)
    run_sync(conn, changed, settings, save_file="one.fm")
    assert _owner(conn, other.unique_id)["is_archive_tier"] == 1
    run_sync(conn, snapshot(managed=None), settings, save_file="one.fm")
    for uid, owner_id in owners.items():
        row = _owner(conn, uid)
        assert (row["id"], row["is_archive_tier"]) == (owner_id, 1)
        assert not conn.execute("SELECT present FROM players WHERE unique_id=?", (uid,)).fetchone()[
            0
        ]


def test_conference_and_outlet_regulars_keep_their_album_when_the_feed_disappears(
    conn, config_file
):
    settings = load_settings(conn, defaults_path=config_file)
    reporters = [media_person(uid) for uid in (75, 76, 77)]
    conferences = tuple(
        MatchConference(date(2026, 2, day), 0, frozenset({76} if day <= 3 else {77}))
        for day in range(1, 6)
    )
    snap = replace(
        snapshot(media=reporters),
        outlets=(OutletRecord(1, (), (MY_CLUB,), (75,), True),),
        outlets_read=True,
        match_conferences=conferences,
    )
    run_sync(conn, snap, settings, save_file="one.fm")
    manual.set_pin(conn, 1, [77], "a", settings)
    assert [
        tuple(row)
        for row in conn.execute(
            "SELECT unique_id,regular_journalist,conference_regular,outfit_cadence,group_name "
            "FROM players WHERE media_role='journalist' ORDER BY unique_id"
        )
    ] == [(75, 1, 0, 3, "a"), (76, 1, 1, 3, "a"), (77, 0, 0, 0, "a")]
    owners = {uid: tuple(_owner(conn, uid)) for uid in (75, 76)}
    assert all(_owner(conn, uid)["is_archive_tier"] for uid in owners)
    assert _owner(conn, 77) is None
    partial = replace(
        snap,
        media=tuple(replace(r, birth_date=None) for r in reporters),
        outlets=(),
        outlets_read=False,
        match_conferences=(),
    )
    for feed in (partial, replace(partial, media=(), media_read=False), snapshot(media=reporters)):
        run_sync(conn, feed, settings, save_file="one.fm")
        assert all(tuple(_owner(conn, uid)) == owner for uid, owner in owners.items())
        assert _owner(conn, 77) is None


def _portrait_version(conn, uid, version, *, applied):
    with db.transaction(conn), portrait_mutation(conn, 1, uid, creating_image=True) as change:
        if applied:
            conn.execute("UPDATE images SET is_current=0 WHERE career_id=1 AND unique_id=?", (uid,))
        image = conn.execute(
            "INSERT INTO images(career_id,unique_id,version,reason,group_name,model,prompt,negative_prompt,"
            "seed,created_at,is_current,master_path) VALUES(1,?,?,'initial','a','m','p','n',1,'0',?,?)"
            " RETURNING id",
            (uid, version, applied, f"masters/c/{uid}/v{version:03}.png"),
        ).fetchone()[0]
        if applied:
            change.applied(image, applied_at=str(version))
        else:
            change.include(image)
    return image


def test_promotion_converts_only_older_applied_versions_once_and_rolls_back_with_sync(
    conn, settings, monkeypatch
):
    clock = 100
    monkeypatch.setattr("kitshot.persistence.retention.time.time", lambda: clock)
    reserve = player(81, team_slot=None)
    _sync(conn, settings, [reserve])
    first, _, _, unused = [_portrait_version(conn, 81, v, applied=v < 4) for v in range(1, 5)]

    def pending():
        return [
            tuple(row)
            for row in conn.execute(
                "SELECT image_id,action,eligible_at,scheduled_at FROM portrait_cleanup ORDER BY image_id"
            )
        ]

    original = [
        (i, "delete_version", clock, clock + RETENTION_GRACE_SECONDS) for i in (first, unused)
    ]
    assert pending() == original
    standard = tuple(_owner(conn, 81))
    clock += 50
    senior = replace(reserve, team_slot=0)
    _sync(conn, settings, [senior], dry=True)
    assert tuple(_owner(conn, 81)) == standard
    assert pending() == original

    _sync(conn, settings, [senior])
    promoted = [(first, "archive_version", clock, clock + RETENTION_GRACE_SECONDS), original[1]]
    assert pending() == promoted
    clock += 600
    statements = []
    conn.set_trace_callback(statements.append)
    try:
        _sync(conn, settings, [senior])
    finally:
        conn.set_trace_callback(None)
    assert not any("portrait_cleanup" in sql for sql in statements)
    assert pending() == promoted


def test_promoted_person_with_no_job_or_image_archives_later_draws(conn, config_file):
    settings = load_settings(conn, defaults_path=config_file)
    tiers = replace(settings.cutoffs.my_club, first_team="-")
    settings = replace(
        settings,
        cutoffs=replace(settings.cutoffs, my_club=tiers),
        picture=replace(settings.picture, background="studio"),
    )
    uid = 82
    person = player(uid)
    _sync(conn, settings, [replace(person, team_slot=None)])
    assert _owner(conn, uid) is None
    _sync(conn, settings, [person])
    owner = _owner(conn, uid)
    assert owner["is_archive_tier"] == 1
    assert not conn.execute("SELECT 1 FROM jobs WHERE unique_id=?", (uid,)).fetchone()
    assert not conn.execute("SELECT 1 FROM images WHERE unique_id=?", (uid,)).fetchone()
    _sync(conn, settings, [replace(person, club_id=ABROAD)])
    worker = Worker(
        conn,
        settings,
        load_kits(),
        load_career(conn),
        renderer_factory=lambda _: FakeRenderer(),
        tagger_factory=FakeTagger,
        fm_check=lambda: False,
        log=lambda *_: None,
    )
    manual.generate(conn, 1, [uid], settings, group="c", now=100)
    for version in (1, 2, 3):
        if version > 1:
            manual.new_picture(conn, 1, uid, settings, now=100 + version)
        (job,) = [job for job in worker.runnable(JobFilter()) if job.unique_id == uid]
        assert worker.run_job(job).status == "done"
        publish_active(conn, settings)
    image, action, deadline = conn.execute(
        "SELECT image_id,action,scheduled_at FROM portrait_cleanup"
    ).fetchone()
    assert action == "archive_version"
    data_dir = settings.paths.data_dir
    assert (
        run_due_batch(
            conn, data_dir, fm_user_dir=settings.paths.fm_user_dir, clock=lambda: deadline
        )
        == 1
    )
    archived = conn.execute(
        "SELECT retention_owner,storage_state,archive_path FROM images WHERE id=?", (image,)
    ).fetchone()
    assert archived["retention_owner"] == owner["id"] and archived["storage_state"] == "archived"
    with Image.open(data_dir / archived["archive_path"]) as album:
        assert album.format == "WEBP"
        album.load()
    assert (
        conn.execute(
            "SELECT COUNT(*) FROM images WHERE retention_owner=? AND storage_state='full'",
            (owner["id"],),
        ).fetchone()[0]
        == 2
    )


def test_missing_dob_before_first_standard_portrait_keeps_evidence_for_a_later_uid_reuse(
    conn, settings
):
    original = player(83, club_id=ABROAD)
    _sync(conn, settings, [original])
    _sync(conn, settings, [replace(original, birth_date=None, name="Updated spelling")])
    assert _owner(conn, 83) is None
    image = _portrait_version(conn, 83, 1, applied=True)
    old = _owner(conn, 83)
    assert json.loads(old["identity_evidence"])["dob"] == original.birth_date.isoformat()
    _sync(conn, settings, [replace(original, birth_date=date(2010, 1, 2), club_id=MY_CLUB)])
    new = _owner(conn, 83)
    assert new["id"] != old["id"] and new["is_archive_tier"] == 1
    assert tuple(
        conn.execute(
            "SELECT retention_owner,is_current FROM images WHERE id=?", (image,)
        ).fetchone()
    ) == (old["id"], 0)


def test_first_sync_after_upgrade_preserves_previous_roles_before_roster_backfill(
    tmp_path, settings
):
    path = tmp_path / "upgrade.db"
    with closing(sqlite3.connect(path)) as legacy:
        install_supported(legacy)
        legacy.execute(
            "INSERT INTO careers(id,key,display_name,fingerprint,created_at,updated_at) VALUES(1,'c','one',?,'0','0')",
            (json.dumps(fingerprint((), None, "one.fm")),),
        )
        # Production startup consumes five sixteen-row batches before yielding to sync.
        legacy.executemany(
            "INSERT INTO players(career_id,unique_id,name,ca,is_newgen,in_scope,at_my_club,"
            " in_my_league,in_continental,academy) VALUES(1,?,'Other',0,0,0,0,0,0,0)",
            [(uid,) for uid in range(1000, 1100)],
        )
        legacy.executemany(
            "INSERT INTO players(career_id,unique_id,name,birth_date,is_staff,staff_job,outfit_cadence,"
            "ca,is_newgen,in_scope,at_my_club,in_my_league,in_continental,academy) "
            "VALUES(1,?,'Former role','1981-01-01',1,?,?,10,0,1,1,1,0,0)",
            [(84, "assistant manager", 3), (85, HUMAN_MANAGER_JOB, 0), (86, "coach", 0)],
        )
        capture_retention_bounds(legacy)
        legacy.commit()
    with closing(db.connect(path)) as upgraded:
        assert not upgraded.execute("SELECT 1 FROM portrait_retention_owners").fetchone()
        _sync(upgraded, settings, staff=[staff_member(uid, job="coach") for uid in (84, 85, 86)])
        run_backfill(upgraded)
        assert _owner(upgraded, 84)["is_archive_tier"] == 1
        assert _owner(upgraded, 85)["was_human_manager"] == 1
        assert _owner(upgraded, 85)["is_archive_tier"] == 0
        assert _owner(upgraded, 86) is None


def test_historical_roster_identity_survives_absence_and_reuse(conn, settings):
    # Most of the prior roster is historical when the UID returns. The owner and
    # original DOB must survive even though the incoming save omits the person twice.
    distant = [player(uid, club_id=ABROAD) for uid in range(10000, 12300)]
    original = player(12300)
    _sync(conn, settings, [*distant, original])
    old = _owner(conn, original.unique_id)["id"]
    _sync(conn, settings)
    _sync(conn, settings)
    assert conn.execute("SELECT COUNT(*) FROM players WHERE present=0").fetchone()[0] == 2301
    _sync(conn, settings, [replace(original, birth_date=None)])
    assert _owner(conn, original.unique_id)["id"] == old
    assert json.loads(_owner(conn, original.unique_id)["identity_evidence"])["dob"] == "2006-01-01"
    _sync(conn, settings, [replace(original, name="New occupant", birth_date=date(2010, 1, 2))])
    assert _owner(conn, original.unique_id)["id"] != old
    assert (
        conn.execute(
            "SELECT current_identity FROM portrait_retention_owners WHERE id=?", (old,)
        ).fetchone()[0]
        == 0
    )
