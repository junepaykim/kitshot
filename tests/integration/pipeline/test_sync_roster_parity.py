"""Public sync parity against the original full-previous-roster implementation."""

import json
from collections import Counter
from contextlib import closing
from dataclasses import replace
from datetime import date
from hashlib import sha256

import pytest
from factories import (
    ABROAD,
    CREATED_FROM,
    MY_CLUB,
    RIVAL,
    media_person,
    player,
    snapshot,
    staff_member,
)
from support.sync_planning import WriteCountingConnection, database_state

from kitshot.persistence import db, jobs, publication
from kitshot.persistence.settings import load_settings
from kitshot.pipeline import reclassification, sync


def _roster():
    # More than two traditional SQLite parameter-limit-sized batches, with ordered,
    # reversed and sparse inputs and roles at both ends of the UID range.
    players = [player(uid, club_id=ABROAD) for uid in range(10000, 12300)]
    players[0] = replace(players[0], club_id=MY_CLUB, fm_skin_tone=12, fm_hair_colour=3)
    players[-1] = replace(players[-1], club_id=MY_CLUB)
    staff = [
        staff_member(10000, job="manager"),
        staff_member(9000, female=True),
        staff_member(13000, club_id=RIVAL, job="manager"),
    ]
    media = [
        media_person(9000),
        media_person(14000),
        media_person(14001, role="press officer", club_id=MY_CLUB),
    ]
    return players, staff, media


def _run(conn, snap, settings, **kwargs):
    return sync.run_sync(conn, snap, settings, save_file=snap.meta.file_name, **kwargs)


def _digest(value):
    return sha256(repr(value).encode()).hexdigest()


def _signature(conn, report):
    # Whole persisted facts, including historical rows, retention identities, job IDs
    # and reasons, publication intent, revisions and fingerprint. Ignore no columns.
    state = database_state(conn)
    # These synthetic reads have no outlet data. Check the new marker in every
    # historical run, then remove only its exact serialized addition for the oracle.
    counts_index = [
        c[0] for c in conn.execute("SELECT * FROM sync_runs LIMIT 0").description
    ].index("counts")
    marker = ', "journalist_coverage_revision": 0'
    for i, row in enumerate(state["sync_runs"]):
        counts = row[counts_index]
        revisions = [
            value
            for key, value in json.loads(counts, object_pairs_hook=list)
            if key == "journalist_coverage_revision"
        ]
        assert len(revisions) == 1
        assert type(revisions[0]) is int and revisions[0] == 0
        assert counts.endswith(marker + "}") and counts.count(marker) == 1
        state["sync_runs"][i] = (
            *row[:counts_index],
            counts.replace(marker, "", 1),
            *row[counts_index + 1 :],
        )

    # Only the full English journalist reason changed. The frozen hashes still
    # check its presence, multiplicity, ordering and all other reasons.
    old_reason = "journalist from my club's country"
    new_reason = "press-conference journalist covering my club's country"
    reasons_index = [c[0] for c in conn.execute("SELECT * FROM players LIMIT 0").description].index(
        "reasons"
    )
    for i, row in enumerate(state["players"]):
        reasons = row[reasons_index]
        assert old_reason not in json.loads(reasons)
        state["players"][i] = (
            *row[:reasons_index],
            reasons.replace(json.dumps(new_reason), json.dumps(old_reason)),
            *row[reasons_index + 1 :],
        )
    queue = []
    for entry in report.queue:
        assert old_reason not in entry.player_reasons
        queue.append(
            replace(
                entry,
                player_reasons=tuple(
                    old_reason if reason == new_reason else reason
                    for reason in entry.player_reasons
                ),
            )
        )
    return _digest(state), _digest(replace(report, queue=queue))


# Recorded with the original full-roster preparation, fixed job clock and synthetic
# records. A separate oracle prevents the candidate ingest from blessing its own output.
_BASELINE = {
    "first": (
        "eab454adba05f679c57c6651d3d7d8b4a775e4aa43a431f8cec28c3a5718bb4f",
        "b325a4ca13ede37d5276121043c9432e11eb02bb3af3fc033628a9ded4ac5966",
    ),
    "unchanged": (
        "c3081d5a4d4f070e4de4e3a345239e6613fdc8353f3777f3cd41a80136b6bd08",
        "f488bfafd7e4413dc384bc77fe41689e64c395cf8fb92d12bf6d9782c141cb74",
    ),
    "partial": (
        "a5867be950647191a899004c8a273fa2fad6eacf5d5095ad865adb9f17f7245a",
        "bd481e9ca949353006f687d1c809aba333248bc8db3075b6ffdac8e29c931180",
    ),
    "returned": (
        "2d7cc5a7a9657e8e6a3f8997dabca8da0edb1ac278f7825847578762050b7913",
        "4350185b0993a383375728f2c2d0b8d99fb6213b4a279086d14a9e69f80aee5f",
    ),
    "all_changed": (
        "25ec69ba5672ded3ec08c3689ec72857764c3760039e14c8e77bc33dc3b3219e",
        "b3712b98be4fe49a36263de54d7d25e75b15d47489f8e33cd22d7be5c6807f42",
    ),
    "other": (
        "b45118c00cb3c70532a2e0c271939e28b4c41a974643b7df25d79dee9665a442",
        "1b5648491d56526620ab2034914804059933885c35c4c6a56f138cf55278c62f",
    ),
    "return_career": (
        "82dc213c5639d9300e2958d5a0a4dbb9cee661bf10a6f318231080b4e18fae0c",
        "ad98e3c05060f3432cc7aacbb9bc5c06627fafe817ebc8c50c3028a7138959dd",
    ),
    ("worker", 1): (
        "7e2fb499c623ff2885ff2ab18b12bf6704c0ff56b2bd66bc74bcee99028b5b93",
        "c33555dd46b5450c741d31d9ad642239e37650b21eef665cc2b27db9f4aa002a",
    ),
    ("settings", 1): (
        "4970608c4272d4d8c4596774ed493cc8679192124ac42638f8c63cbf8928f5f1",
        "3abcb43778171dcb5693ccd79d36cbd4b2ca6a9c2c91416e2bc2797a0f4a040b",
    ),
    ("roster", 1): (
        "c6c54e704a29366058a9ea727523e438147d591303c0e5674f3e54c47271152f",
        "b0f55bde936cb46069e1561ac8fbcf80137d1f4639ac7584ae6f4921795635a4",
    ),
    ("roster", 2): (
        "b942d7cfc3434eb5837818eefb34639dc1c5e07de047167516212764c818c3e3",
        "b0f55bde936cb46069e1561ac8fbcf80137d1f4639ac7584ae6f4921795635a4",
    ),
}


def test_roster_sequence_matches_original_full_rows(conn, settings, monkeypatch):
    monkeypatch.setattr(jobs, "now", lambda: "2026-03-01T12:00:00+00:00")
    players, staff, media = _roster()
    first = snapshot(players, staff=staff, media=media)
    reordered = replace(first, players=first.players[::-1])
    partial = snapshot(
        [
            replace(
                players[0],
                name="Corrected spelling",
                birth_date=None,
                fm_skin_tone=None,
                fm_hair_colour=None,
            ),
            *players[1:-1],
            player(9900),
        ],
        staff_read=False,
        media_read=False,
        competitions_read=False,
        media=[media_person(9000)],
        game_date=date(2026, 4, 1),
    )
    # A lower detected boundary must not replace the stored one. The old fingerprint
    # still matches after a rename, and a genuinely different career shares these UIDs.
    returned = replace(
        first,
        meta=replace(
            first.meta, file_name="renamed.fm", save_name="renamed", game_date=date(2026, 5, 1)
        ),
        players=first.players
        + (
            player(CREATED_FROM - 1),
            replace(players[0], birth_date=date(2010, 2, 3), name="Reused UID"),
        ),
        staff=tuple(staff),
    )
    all_changed = replace(
        returned,
        managed_club_id=RIVAL,
        players=tuple(replace(p, ca=p.ca + 1) for p in returned.players),
        staff=tuple(replace(s, name=s.name + " updated") for s in staff),
        media=tuple(replace(m, name=m.name + " updated") for m in media),
    )
    other = snapshot(players, career="other", staff=staff, media=media, file_name="other.fm")
    for label, snap in [
        ("first", first),
        ("unchanged", reordered),
        ("partial", partial),
        ("returned", returned),
        ("all_changed", all_changed),
        ("other", other),
        ("return_career", returned),
    ]:
        writes = Counter()
        report = _run(WriteCountingConnection(conn, writes), snap, settings)
        if label == "first":
            assert report.career.is_new and report.new_at_my_club == report.new_staff == 0
            assert report.career.newgen_min_id == CREATED_FROM
            publication.mark_pending(conn)
        if label == "unchanged":
            assert all(writes[table] == 0 for table in ("players", "clubs", "jobs"))
        if label == "partial":
            rows = {row["unique_id"]: row for row in conn.execute("SELECT * FROM players")}
            assert rows[10000]["birth_date"] == players[0].birth_date.isoformat()
            assert (rows[10000]["fm_skin_tone"], rows[10000]["fm_hair_colour"]) == (None, None)
            assert rows[10000]["is_staff"] == 0
            assert rows[9000]["is_staff"] == rows[9000]["female"] == 1
            assert rows[13000]["present"] == rows[14000]["present"] == 1
            assert rows[12299]["present"] == 0
            assert rows[9900]["is_newgen"] == 1
        if label == "returned":
            assert report.career.newgen_min_id == CREATED_FROM
            assert any("keeps its newgen boundary" in warning for warning in report.warnings)
        assert report.career.id == (2 if label == "other" else 1)
        assert publication.pending(conn)
        assert _signature(conn, report) == _BASELINE[label], label


@pytest.mark.parametrize(
    ("mode", "edits"), [("worker", 1), ("settings", 1), ("roster", 1), ("roster", 2)]
)
def test_interleaved_roster_sync_matches_prior_behavior(
    tmp_path, config_file, monkeypatch, mode, edits
):
    monkeypatch.setattr(jobs, "now", lambda: "2026-03-01T12:00:00+00:00")
    players, staff, media = _roster()
    first = snapshot(players, staff=staff, media=media)
    changed = replace(first, players=first.players[:-1])
    path = tmp_path / "state.db"
    with closing(db.connect(path)) as conn, closing(db.connect(path, busy_timeout_ms=0)) as editor:
        settings = load_settings(conn, config_file)
        _run(conn, first, settings)
        publication.mark_pending(conn)
        attempts = 0
        preview = reclassification.sync_candidates
        prepare = sync.prepare_ingest
        preparation_attempts = []

        def count_prepare(*args, **kwargs):
            preparation_attempts.append(conn.in_transaction)
            return prepare(*args, **kwargs)

        monkeypatch.setattr(sync, "prepare_ingest", count_prepare)

        def interleave(*args):
            nonlocal attempts
            result = preview(*args)
            attempts += 1
            if attempts <= edits:
                with db.transaction(editor):
                    if mode == "worker":
                        editor.execute("UPDATE jobs SET status='done' WHERE unique_id=10000")
                        editor.execute("""INSERT INTO images(career_id,unique_id,version,reason,group_name,
                                      model,prompt,negative_prompt,seed,is_current,created_at)
                                      VALUES(1,10000,1,'initial','a','fake','','',71,1,'finished')""")
                        publication.mark_worker_due(editor, 1)
                    elif mode == "settings":
                        editor.execute(
                            "INSERT INTO settings(key,value,updated_at) VALUES('staff.enabled','false','edited')"
                        )
                    else:
                        editor.execute(
                            "UPDATE players SET ca=1 WHERE unique_id=?", (10000 + attempts,)
                        )
                if mode == "roster":
                    uid = 10000 + attempts
                    assert (
                        editor.execute(
                            "SELECT ca FROM players WHERE unique_id=?", (uid,)
                        ).fetchone()[0]
                        == 1
                    )
                    assert (
                        conn.execute("SELECT ca FROM players WHERE unique_id=?", (uid,)).fetchone()[
                            0
                        ]
                        == 80
                    )
            return result

        monkeypatch.setattr(reclassification, "sync_candidates", interleave)
        report = _run(
            conn, changed, settings, read_settings=lambda: load_settings(conn, config_file)
        )
        assert attempts == (1 if mode == "worker" else 2)
        assert len(preparation_attempts) == (1 if mode == "worker" else 3 if edits == 2 else 2)
        assert all(preparation_attempts)
        assert publication.pending(conn)
        assert publication.worker_due(conn) == (mode == "worker")
        assert (tmp_path / "state.db-wal").stat().st_size == 0
        assert _signature(conn, report) == _BASELINE[mode, edits]
        monkeypatch.setattr(reclassification, "sync_candidates", preview)
        before = database_state(conn)
        assert _run(conn, first, settings, dry_run=True).dry_run
        assert database_state(conn) == before

        def fail():
            raise RuntimeError("before sync commit")

        with pytest.raises(RuntimeError, match="before sync commit"):
            _run(conn, first, settings, before_commit=fail)
        assert database_state(conn) == before
        assert publication.pending(conn)


def test_sparse_changes_keep_role_fallback_and_departure_evidence(conn, settings):
    players, staff, media = _roster()
    reporter = media[1]
    agent = replace(
        media_person(15000, role="agent"),
        agent_status=2,
        agent_client_count=14,
        agent_priority_client_count=14,
        agent_my_league_client_count=3,
    )
    missing_agent = replace(agent, unique_id=15001)
    first = replace(
        snapshot(players, staff=staff, media=[*media, agent, missing_agent]), agents_read=True
    )
    _run(conn, first, settings)
    # Duplicate player facts are resolved in encounter order even when the UIDs
    # straddle several batches. A disappearing player is not a confirmed departure.
    transfer = replace(players[1000], club_id=MY_CLUB)
    departure = replace(players[0], club_id=ABROAD)
    changed = replace(
        first,
        meta=replace(first.meta, game_date=date(2026, 4, 1)),
        players=tuple(p for p in first.players if p.unique_id not in (10000, 11000, 12299))
        + (departure, transfer, replace(players[1500], ca=1), players[1500]),
        media=(replace(agent, agent_priority_client_count=0, agent_my_league_client_count=0),),
        staff=(),
        staff_read=False,
        media_read=False,
        competitions_read=False,
        league_tables=(),
        fixture_counts={},
    )
    writes = Counter()
    report = _run(WriteCountingConnection(conn, writes), changed, settings)
    assert writes["players"] == 8
    assert report.club_changes == {
        "signings": 1,
        "loan_arrivals": 0,
        "loan_returns": 0,
        "departures": 1,
        "new_players": 0,
    }
    rows = {row["unique_id"]: row for row in conn.execute("SELECT * FROM players")}
    assert rows[11000]["club_id"] == MY_CLUB
    assert rows[10000]["club_id"] == ABROAD
    assert rows[12299]["present"] == 0
    assert rows[11500]["last_seen_sync"] == 1
    assert rows[reporter.unique_id]["present"] == rows[13000]["present"] == 1
    assert rows[agent.unique_id]["agent_priority_client_count"] == 14
    assert rows[agent.unique_id]["agent_my_league_client_count"] == 3
    assert rows[missing_agent.unique_id]["present"] == 0
