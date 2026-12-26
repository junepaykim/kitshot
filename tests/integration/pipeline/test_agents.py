"""Agent persistence, one-time portraits, queue priority and manual actions."""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest
from factories import MY_CLUB, NEWGEN, RIVAL, manual_cutoffs, media_person, player, snapshot
from fakes import FakeRenderer, FakeTagger
from PIL import Image

from kitshot.core.job_records import JobFilter
from kitshot.core.planner import TIER_A, TIER_B, TIER_B_AGENT, TIER_C
from kitshot.core.records import MediaRecord, Snapshot
from kitshot.core.settings_values import Settings
from kitshot.datasource.kits import load_kits
from kitshot.datasource.photos import PhotoIndex, PhotoScan
from kitshot.persistence import club_queries, jobs, league_stats
from kitshot.persistence.settings import load_settings
from kitshot.pipeline import manual, settings_history
from kitshot.pipeline.custom_portraits import clear_portrait, normalize_picture, set_portrait
from kitshot.pipeline.reclassification import reclassify, scope_tier_counts
from kitshot.pipeline.sync import run_sync, sync_of_save
from kitshot.pipeline.worker import Worker

HIGH = NEWGEN + 100
ELITE = NEWGEN + 101
TOP_INTERMEDIARY = NEWGEN + 102
NEAR = NEWGEN + 103
FAR = NEWGEN + 104
LOW_ABILITY = NEWGEN + 105
INTERMEDIARY = NEWGEN + 106
PLAYER_B = NEWGEN + 200
PLAYER_C = NEWGEN + 201
REPORTER = NEWGEN + 300


def agent(
    uid: int,
    *,
    role: str = "agent",
    status: int = 1,
    elite: int = 0,
    priority: int = 0,
    max_ca: int = 0,
    club_clients: int = 0,
    league_clients: int = 0,
) -> MediaRecord:
    return replace(
        media_person(uid, role=role, age=40, female=False),
        agent_status=status,
        agent_client_count=max(elite, priority, club_clients, league_clients),
        agent_elite_client_count=elite,
        agent_priority_client_count=priority,
        agent_max_client_ca=max_ca,
        agent_my_club_client_count=club_clients,
        agent_my_league_client_count=league_clients,
    )


def agents_snapshot(*people: MediaRecord) -> Snapshot:
    return replace(snapshot(media=people), agents_read=True)


def rows(conn: sqlite3.Connection) -> dict[int, sqlite3.Row]:
    return {
        r["unique_id"]: r
        for r in conn.execute(
            "SELECT rowid, * FROM players WHERE media_role IN ('agent','intermediary')"
        )
    }


def queue(conn: sqlite3.Connection) -> list[tuple[int, str, str, int, int]]:
    return [
        tuple(r)
        for r in conn.execute(
            "SELECT unique_id, kind, group_name, manual, tier FROM jobs"
            " WHERE status='queued' ORDER BY tier, rank, id"
        )
    ]


def image(conn: sqlite3.Connection, uid: int) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM images WHERE unique_id=? AND is_current=1", (uid,)
    ).fetchone()


def test_sync_agent_ranks_and_does_not_change_player_or_club_counts(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    configured = manual_cutoffs(settings)
    players = [
        player(PLAYER_B, club_id=RIVAL, ca=90, pa=152),
        player(PLAYER_C, club_id=RIVAL, ca=120, pa=125),
        player(1001, club_id=MY_CLUB),
    ]
    reporter = media_person(REPORTER)
    base = snapshot(players, media=[reporter])
    previous = run_sync(conn, base, configured, save_file="career.fm")
    cid = previous.career.id
    club_counts = club_queries.tab_counts(conn, cid)
    previous_stats = league_stats.load(conn, cid)
    snap = replace(
        base,
        media=(
            reporter,
            agent(HIGH, status=2, elite=4, priority=1, max_ca=195),
            agent(ELITE, elite=3, priority=7, max_ca=199),
            agent(TOP_INTERMEDIARY, role="intermediary", status=3),
            agent(NEAR, priority=5, max_ca=150, club_clients=1, league_clients=2),
            agent(FAR, priority=4, max_ca=150),
            agent(LOW_ABILITY, priority=4, max_ca=149, league_clients=1),
            agent(INTERMEDIARY, role="intermediary"),
        ),
        agents_read=True,
    )
    report = run_sync(conn, snap, configured, save_file="career.fm")
    assert report.career.id == cid
    assert {
        key: report.counts[key]
        for key in (
            "agents",
            "intermediaries",
            "super_agents",
            "top_intermediaries",
            "agents_picked",
        )
    } == {
        "agents": 5,
        "intermediaries": 2,
        "super_agents": 2,
        "top_intermediaries": 1,
        "agents_picked": 7,
    }
    assert report.counts["in_scope"] == previous.counts["in_scope"]
    assert report.counts["players"] == previous.counts["players"]
    assert report.counts["media_picked"] == previous.counts["media_picked"] + 7
    assert club_queries.tab_counts(conn, cid) == club_counts
    assert league_stats.load(conn, cid) == previous_stats
    for uid, row in rows(conn).items():
        assert row["club_id"] is None and row["club_since"] is None
        assert row["in_scope"] and row["present"]
        assert not any(
            row[k]
            for k in (
                "tracked",
                "is_staff",
                "is_newgen",
                "at_my_club",
                "in_my_league",
                "local_media",
                "outfit_cadence",
            )
        )
        assert row["group_name"] == ("a" if uid in (HIGH, ELITE, TOP_INTERMEDIARY) else "b")
    queued = queue(conn)
    assert [item[0] for item in queued if item[4] == TIER_A] == [HIGH, ELITE, TOP_INTERMEDIARY]
    assert {item[0] for item in queued if item[4] == TIER_B} == {PLAYER_B, REPORTER}
    assert [item[0] for item in queued if item[4] == TIER_B_AGENT] == [
        NEAR,
        FAR,
        LOW_ABILITY,
        INTERMEDIARY,
    ]
    assert [item[0] for item in queued if item[4] == TIER_C] == [PLAYER_C]
    assert all(item[1] == "initial" and not item[3] for item in queued)
    again = run_sync(conn, snap, configured, save_file="career.fm")
    assert not again.enqueued and not again.updated and not again.cancelled
    assert queue(conn) == queued


def test_agent_scope_preview_and_setting_reclassification(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    snap = agents_snapshot(
        agent(HIGH, status=2, club_clients=1, league_clients=1),
        agent(NEAR, league_clients=1),
        agent(FAR),
        agent(INTERMEDIARY, role="intermediary"),
    )
    all_settings = settings
    report = run_sync(conn, snap, all_settings, save_file="career.fm")
    cid = report.career.id
    expected = {
        "all": {"a": 1, "b": 3, "c": 0},
        "my_league": {"a": 1, "b": 1, "c": 0},
        "my_club": {"a": 1, "b": 0, "c": 0},
    }
    for scope, uids in (
        ("my_club", {HIGH}),
        ("my_league", {HIGH, NEAR}),
        ("all", {HIGH, NEAR, FAR, INTERMEDIARY}),
    ):
        current = replace(all_settings, cutoffs=replace(all_settings.cutoffs, scope=scope))
        reclassify(conn, cid, current)
        assert scope_tier_counts(conn, cid, current) == expected
        assert {r[0] for r in queue(conn)} == uids


def test_agent_and_other_media_reads_are_independent(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    reporter = media_person(REPORTER)
    original = agent(HIGH, status=2, priority=14, club_clients=2, league_clients=3, max_ca=190)
    snap = agents_snapshot(original, agent(NEAR), reporter)
    report = run_sync(conn, snap, settings, save_file="career.fm")
    retained = {uid: tuple(row) for uid, row in rows(conn).items()}
    incomplete = replace(
        snap, media=(reporter, replace(original, agent_status=1)), agents_read=False
    )
    run_sync(conn, incomplete, settings, save_file="career.fm")
    assert {uid: tuple(row) for uid, row in rows(conn).items()} == retained

    # The saved domestic league facts are retained during an incomplete competition read.
    league_failure = replace(
        snap,
        competitions_read=False,
        league_tables=(),
        fixture_counts={},
        media=(
            reporter,
            replace(original, agent_priority_client_count=0, agent_my_league_client_count=0),
            agent(NEAR),
        ),
    )
    run_sync(conn, league_failure, settings, save_file="career.fm")
    assert rows(conn)[HIGH]["agent_priority_client_count"] == 14
    assert rows(conn)[HIGH]["agent_my_league_client_count"] == 3

    # A complete agent read can retire an absent agent even when other media failed.
    other_failure = replace(snap, media=(original,), media_read=False)
    result = run_sync(conn, other_failure, settings, save_file="career.fm")
    assert result.career.id == report.career.id
    assert rows(conn)[HIGH]["present"] and not rows(conn)[NEAR]["present"]
    assert conn.execute("SELECT present FROM players WHERE unique_id=?", (REPORTER,)).fetchone()[0]
    assert {r[0] for r in queue(conn)} == {HIGH, REPORTER}
    assert result.counts["agents"] == 1


def test_agent_portrait_one_time_policy_and_manual_actions(
    conn: sqlite3.Connection, config_file: Path
) -> None:
    configured = load_settings(conn, defaults_path=config_file)
    basic = agent(NEAR, priority=1, max_ca=140, club_clients=1, league_clients=1)
    snap = agents_snapshot(basic, agent(HIGH, status=2))
    result = run_sync(conn, snap, configured, save_file="career.fm")
    cid = result.career.id
    career = jobs.load_career(conn)
    assert career is not None
    worker = Worker(
        conn,
        configured,
        load_kits(),
        career,
        renderer_factory=lambda _model: FakeRenderer(),
        tagger_factory=FakeTagger,
        fm_check=lambda: False,
        log=lambda *_: None,
    )
    worker.run(JobFilter(groups=frozenset({"b"})))
    portrait = image(conn, NEAR)
    assert portrait is not None and portrait["group_name"] == "b"
    portrait_id = portrait["id"]
    assert (configured.paths.data_dir / portrait["master_path"]).is_file()

    # A later elite client, new age band and seasonal setting do not redraw the agent.
    later = replace(
        snap,
        meta=replace(snap.meta, game_date=date(2028, 8, 1)),
        media=(replace(basic, agent_elite_client_count=3, age=56), agent(HIGH, status=2)),
    )
    seasonal = replace(configured, outfits=replace(configured.outfits, seasonal=True))
    run_sync(conn, later, seasonal, save_file="career.fm")
    assert rows(conn)[NEAR]["group_name"] == "a" and not rows(conn)[NEAR]["tracked"]
    assert image(conn, NEAR)["id"] == portrait_id
    assert all(r[0] != NEAR for r in queue(conn))

    # Settings changes cancel automatic outstanding work and keep the existing master.
    settings_history.save(conn, {"media.agents": False}, defaults_path=config_file)
    assert queue(conn) == []
    assert image(conn, NEAR)["id"] == portrait_id
    settings_history.undo(conn, defaults_path=config_file)
    assert [r[0] for r in queue(conn)] == [HIGH]
    settings_history.redo(conn, defaults_path=config_file)
    assert queue(conn) == []
    disabled = load_settings(conn, defaults_path=config_file)
    assert not disabled.media.agents

    # An explicit group pin is a manual quality request, so it may upgrade a B master.
    manual.set_pin(conn, cid, [NEAR], "a", disabled)
    assert queue(conn) == [(NEAR, "upgrade", "a", 1, 0)]
    assert not rows(conn)[NEAR]["tracked"]
    assert manual.new_picture(conn, cid, NEAR, disabled).queued == [NEAR]
    assert queue(conn) == [(NEAR, "redraw", "a", 1, 0)]
    assert manual.new_face(conn, cid, NEAR, disabled).queued == [NEAR]
    assert queue(conn) == [(NEAR, "reroll", "a", 1, 0)]
    manual.set_pin(conn, cid, [NEAR], "never", disabled)
    assert queue(conn) == []
    assert image(conn, NEAR)["id"] == portrait_id
    with pytest.raises(manual.ManualError, match="never"):
        manual.new_face(conn, cid, NEAR, disabled)

    # A no-group explicit Apply still uses the agent's natural tier with the toggle off.
    requested = manual.apply_players(conn, cid, [HIGH], disabled)
    assert requested.queued == [HIGH]
    assert queue(conn) == [(HIGH, "initial", "a", 1, 0)]


def test_agent_photo_protection_and_custom_portrait_precedence(
    conn: sqlite3.Connection, config_file: Path, tmp_path: Path
) -> None:
    configured = load_settings(conn, defaults_path=config_file)
    snap = agents_snapshot(agent(NEAR), agent(FAR))
    scan = PhotoScan(
        {"catalog": "v1", "configs": [], "folders": {}},
        PhotoIndex(frozenset({FAR}), frozenset({NEAR})),
    )
    result = run_sync(conn, snap, configured, save_file="career.fm", photos=scan)
    cid = result.career.id
    assert queue(conn) == []
    assert rows(conn)[NEAR]["group_name"] is None
    assert rows(conn)[FAR]["group_name"] is None
    assert manual.set_pin(conn, cid, [NEAR], "b", configured).queued == [NEAR]
    assert queue(conn) == [(NEAR, "initial", "b", 1, 0)]
    path = tmp_path / "custom.png"
    Image.new("RGB", (32, 32), "navy").save(path)
    set_portrait(conn, configured, cid, NEAR, normalize_picture(path.read_bytes()))
    assert queue(conn) == []
    with pytest.raises(manual.ManualError, match="custom portrait"):
        manual.new_face(conn, cid, NEAR, configured)
    clear_portrait(conn, configured, cid, NEAR)
    assert [r[0] for r in queue(conn)] == [NEAR]


def test_unchanged_save_from_before_agent_reader_is_replayed_once(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    old = snapshot(media=[media_person(REPORTER)])
    first = run_sync(conn, old, settings, save_file="career.fm", save_mtime=100)
    conn.execute("UPDATE sync_runs SET counts=json_remove(counts, '$.agents')")
    assert sync_of_save(conn, "career.fm", 100) is None
    with_agents = replace(old, media=(*old.media, agent(HIGH, status=2)), agents_read=True)
    replayed = run_sync(conn, with_agents, settings, save_file="career.fm", save_mtime=100)
    assert replayed.career.id == first.career.id
    assert replayed.counts["agents"] == 1
    assert rows(conn)[HIGH]["group_name"] == "a"
    assert sync_of_save(conn, "career.fm", 100) is not None
