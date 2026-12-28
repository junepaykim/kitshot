"""Agent persistence, one-time portraits, queue priority and manual actions."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest
from factories import (
    ABROAD,
    CONTINENTAL,
    CONTINENTAL_COMP,
    DEFAULT_CLUBS,
    MY_CLUB,
    MY_LEAGUE_COMP,
    NEWGEN,
    RIVAL,
    RIVAL_2,
    WOMENS,
    club,
    manual_cutoffs,
    media_person,
    player,
    snapshot,
)
from fakes import FakeRenderer, FakeTagger
from PIL import Image

from kitshot.core.job_records import JobFilter
from kitshot.core.planner import TIER_A, TIER_B, TIER_B_AGENT, TIER_C
from kitshot.core.records import (
    CompetitionRules,
    DivisionList,
    LeagueTableRecord,
    MediaRecord,
    Snapshot,
)
from kitshot.core.settings_values import Settings
from kitshot.datasource.kits import load_kits
from kitshot.datasource.photos import PhotoIndex, PhotoScan
from kitshot.persistence import club_queries, db, jobs, league_stats, photo_index
from kitshot.persistence.settings import load_settings
from kitshot.pipeline import manual, settings_history
from kitshot.pipeline.custom_portraits import clear_portrait, normalize_picture, set_portrait
from kitshot.pipeline.publish import publish_pack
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
    adjacent_clients: int = 0,
    continental_clients: int = 0,
    clients: tuple[tuple[int | None, int | None, int], ...] | None = None,
    nation: int | None = None,
) -> MediaRecord:
    return replace(
        media_person(uid, role=role, age=40, female=False),
        agent_status=status,
        agent_client_count=(
            len(clients)
            if clients is not None
            else max(
                elite, priority, club_clients, league_clients, adjacent_clients, continental_clients
            )
        ),
        agent_clients=clients,
        nation=nation,
        agent_elite_client_count=elite,
        agent_priority_client_count=priority,
        agent_max_client_ca=max_ca,
        agent_my_club_client_count=club_clients,
        agent_my_league_client_count=league_clients,
        agent_adjacent_client_count=adjacent_clients,
        agent_continental_client_count=continental_clients,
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
            agent(ELITE, elite=3, priority=7, max_ca=199, league_clients=1),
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
        "super_agents": 1,
        "top_intermediaries": 1,
        "agents_picked": 6,
    }
    assert report.counts["in_scope"] == previous.counts["in_scope"]
    assert report.counts["players"] == previous.counts["players"]
    assert report.counts["media_picked"] == previous.counts["media_picked"] + 6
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
                "outfit_cadence",
            )
        )
        assert bool(row["local_media"]) == (uid == INTERMEDIARY or uid == TOP_INTERMEDIARY)
        assert row["group_name"] == (
            "a" if uid in (HIGH, TOP_INTERMEDIARY) else None if uid == FAR else "b"
        )
    queued = queue(conn)
    assert [item[0] for item in queued if item[4] == TIER_A] == [HIGH, TOP_INTERMEDIARY]
    assert {item[0] for item in queued if item[4] == TIER_B} == {PLAYER_B, REPORTER}
    assert [item[0] for item in queued if item[4] == TIER_B_AGENT] == [
        ELITE,
        NEAR,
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
        agent(HIGH, status=2, elite=3, club_clients=1, league_clients=1),
        agent(NEAR, league_clients=1),
        agent(FAR),
        agent(INTERMEDIARY, role="intermediary"),
    )
    all_settings = settings
    report = run_sync(conn, snap, all_settings, save_file="career.fm")
    cid = report.career.id
    expected = {
        "all": {"a": 1, "b": 2, "c": 0},
        "my_league": {"a": 1, "b": 1, "c": 0},
        "my_club": {"a": 1, "b": 0, "c": 0},
    }
    for scope, uids in (
        ("my_club", {HIGH}),
        ("my_league", {HIGH, NEAR}),
        ("all", {HIGH, NEAR, INTERMEDIARY}),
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
    snap = agents_snapshot(basic, agent(HIGH, status=2, elite=3))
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
        media=(
            replace(basic, agent_status=2, agent_elite_client_count=3, age=56),
            agent(HIGH, status=2, elite=3),
        ),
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
    snap = agents_snapshot(agent(NEAR, club_clients=1), agent(FAR, league_clients=1))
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


@pytest.mark.parametrize("missing", ["agents", "agent_exposure_revision"])
@pytest.mark.parametrize("agents_read", [True, False])
def test_unchanged_save_from_before_agent_reader_is_replayed_once(
    conn: sqlite3.Connection, settings: Settings, missing: str, agents_read: bool
) -> None:
    old = snapshot(media=[media_person(REPORTER)])
    first = run_sync(conn, old, settings, save_file="career.fm", save_mtime=100)
    conn.execute("UPDATE sync_runs SET counts=json_remove(counts, ?)", (f"$.{missing}",))
    assert sync_of_save(conn, "career.fm", 100) is None
    with_agents = replace(
        old, media=(*old.media, agent(HIGH, status=2, elite=3)), agents_read=agents_read
    )
    replayed = run_sync(conn, with_agents, settings, save_file="career.fm", save_mtime=100)
    assert replayed.career.id == first.career.id
    assert replayed.counts["agents"] == int(agents_read)
    if agents_read:
        assert rows(conn)[HIGH]["group_name"] == "a"
    else:
        assert not rows(conn)
    assert sync_of_save(conn, "career.fm", 100) is not None


TOP_CLUB = 110
LOWER_CLUB = 120
DEEP_CLUB = 130
TOP_LEAGUE = 5100
LOWER_LEAGUE = 5101
DEEP_LEAGUE = 5102
MIXED = NEWGEN + 400
MEN_ONLY = NEWGEN + 401
WOMEN_ONLY = NEWGEN + 402
EMPTY = NEWGEN + 403
DOMESTIC_INTERMEDIARY = NEWGEN + 404
CONTINENTAL_INTERMEDIARY = NEWGEN + 405
FOREIGN_INTERMEDIARY = NEWGEN + 406


def exposure_snapshot(
    *people: MediaRecord, continental: bool = True, deep: bool = False
) -> Snapshot:
    clubs = {
        **DEFAULT_CLUBS,
        TOP_CLUB: club(TOP_CLUB),
        LOWER_CLUB: club(LOWER_CLUB),
        DEEP_CLUB: club(DEEP_CLUB),
    }
    clubs = {
        cid: replace(record, nation=765 if record.nation_id == 1 else 769)
        for cid, record in clubs.items()
    }
    return replace(
        snapshot(
            media=people,
            clubs=clubs,
            tables=(
                LeagueTableRecord(TOP_LEAGUE, (TOP_CLUB,)),
                LeagueTableRecord(MY_LEAGUE_COMP, (RIVAL, RIVAL_2) if deep else (MY_CLUB, RIVAL)),
                LeagueTableRecord(LOWER_LEAGUE, (LOWER_CLUB, MY_CLUB) if deep else (LOWER_CLUB,)),
                LeagueTableRecord(DEEP_LEAGUE, (DEEP_CLUB,)),
            ),
            competition_rules=CompetitionRules(
                division_lists=(
                    DivisionList(
                        765, False, (TOP_LEAGUE, MY_LEAGUE_COMP, LOWER_LEAGUE, DEEP_LEAGUE)
                    ),
                ),
            ),
            fixture_counts={CONTINENTAL_COMP: {MY_CLUB: 6, CONTINENTAL: 6}} if continental else {},
        ),
        agents_read=True,
    )


@pytest.mark.parametrize(
    ("football", "men", "women", "elite", "maximum"),
    [("men", True, False, 4, 160), ("women", False, True, 3, 190), ("all", True, True, 7, 190)],
)
@pytest.mark.parametrize("loans", [True, False])
def test_agent_client_counts_follow_chosen_football_and_loan_setting(
    conn: sqlite3.Connection,
    settings: Settings,
    football: str,
    men: bool,
    women: bool,
    elite: int,
    maximum: int,
    loans: bool,
) -> None:
    people = (
        agent(
            MIXED,
            status=2,
            clients=(
                (MY_CLUB, None, 149),
                (RIVAL, None, 150),
                (TOP_CLUB, None, 151),
                (LOWER_CLUB, None, 130),
                (ABROAD, MY_CLUB, 155),
                (CONTINENTAL, None, 160),
                (DEEP_CLUB, None, 100),
                (WOMENS, None, 190),
                (WOMENS, None, 180),
                (WOMENS, None, 170),
            ),
        ),
        agent(MEN_ONLY, clients=((MY_CLUB, None, 149),)),
        agent(WOMEN_ONLY, clients=((WOMENS, None, 149),)),
        agent(EMPTY, clients=()),
    )
    configured = replace(
        settings,
        eligibility=replace(
            settings.eligibility,
            football=football,
            loaned_out_at_my_club=loans,
            continental_competition_ids=frozenset({CONTINENTAL_COMP}),
        ),
    )
    result = run_sync(conn, exposure_snapshot(*people), configured, save_file="career.fm")
    actual = rows(conn)
    mixed = actual[MIXED]
    assert mixed["agent_client_count"] == 10  # Raw total is retained.
    assert mixed["in_scope"] and mixed["group_name"] == "a"
    assert mixed["agent_elite_client_count"] == elite
    assert mixed["agent_priority_client_count"] == (3 if men else 0)
    assert mixed["agent_max_client_ca"] == maximum
    assert mixed["agent_my_club_client_count"] == ((2 if loans else 1) if men else 0)
    assert mixed["agent_my_league_client_count"] == (2 if men else 0)
    assert mixed["agent_adjacent_client_count"] == (4 if men else 0)
    assert mixed["agent_continental_client_count"] == (2 if men else 0)
    assert bool(actual[MEN_ONLY]["in_scope"]) == men
    assert bool(actual[WOMEN_ONLY]["in_scope"]) == women
    assert bool(actual[EMPTY]["in_scope"]) == (football == "all")
    assert actual[WOMEN_ONLY]["group_name"] is None
    assert actual[MEN_ONLY]["group_name"] == ("b" if men else None)
    for uid in (MEN_ONLY, WOMEN_ONLY, EMPTY):
        if not actual[uid]["in_scope"]:
            assert actual[uid]["why"] == '[{"code": "not_mens"}]'
    assert result.counts["super_agents"] == 1
    assert result.counts["agents_picked"] == (2 if men else 1)
    assert not any(row["tracked"] for row in actual.values())


def test_intermediary_nation_and_continent_flags_and_incomplete_reads(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    snap = exposure_snapshot(
        agent(DOMESTIC_INTERMEDIARY, role="intermediary", status=1, nation=765),
        agent(CONTINENTAL_INTERMEDIARY, role="intermediary", status=2, nation=769),
        agent(FOREIGN_INTERMEDIARY, role="intermediary", status=2, nation=390),
        agent(TOP_INTERMEDIARY, role="intermediary", status=3, nation=390),
        agent(
            NEAR,
            clients=((MY_CLUB, None, 120), (TOP_CLUB, None, 130), (CONTINENTAL, None, 140)),
        ),
    )
    configured = replace(
        settings,
        eligibility=replace(
            settings.eligibility, continental_competition_ids=frozenset({CONTINENTAL_COMP})
        ),
    )
    report = run_sync(conn, snap, configured, save_file="career.fm")
    initial = rows(conn)
    assert [
        (
            initial[uid]["local_media"],
            initial[uid]["agent_in_my_continent"],
            initial[uid]["group_name"],
        )
        for uid in (
            DOMESTIC_INTERMEDIARY,
            CONTINENTAL_INTERMEDIARY,
            FOREIGN_INTERMEDIARY,
            TOP_INTERMEDIARY,
        )
    ] == [(1, 1, "b"), (0, 1, "b"), (0, 0, None), (0, 0, "a")]
    assert all(row["in_scope"] for row in initial.values())
    assert (
        initial[NEAR]["agent_adjacent_client_count"],
        initial[NEAR]["agent_continental_client_count"],
    ) == (2, 2)

    # With an incomplete competition read, retain the previous exposure facts even
    # if the resolved current clients are all elsewhere and the nation table is missing.
    incomplete = replace(
        snap,
        competitions_read=False,
        league_tables=(),
        fixture_counts={},
        competition_rules=None,
        clubs={cid: replace(record, nation=None) for cid, record in snap.clubs.items()},
        media=tuple(
            replace(m, nation=None, agent_clients=((ABROAD, None, 120),) * 3)
            if m.role == "agent"
            else replace(m, nation=None, nation_id=None)
            for m in snap.media
        ),
    )
    run_sync(conn, incomplete, configured, save_file="career.fm")
    kept = rows(conn)
    for uid in initial:
        for key in (
            "agent_priority_client_count",
            "agent_my_league_client_count",
            "agent_adjacent_client_count",
            "agent_continental_client_count",
            "agent_in_my_continent",
            "local_media",
        ):
            assert kept[uid][key] == initial[uid][key], (uid, key)
        assert kept[uid]["group_name"] == initial[uid]["group_name"]
    assert kept[NEAR]["agent_my_club_client_count"] == 0

    # A complete read with missing nation IDs alone also keeps valid continental facts.
    missing_nations = replace(
        snap,
        clubs=incomplete.clubs,
        media=tuple(replace(m, nation=None, nation_id=None) for m in snap.media),
    )
    run_sync(conn, missing_nations, configured, save_file="career.fm")
    assert rows(conn)[CONTINENTAL_INTERMEDIARY]["group_name"] == "b"
    assert rows(conn)[DOMESTIC_INTERMEDIARY]["group_name"] == "b"
    assert rows(conn)[FOREIGN_INTERMEDIARY]["group_name"] is None
    assert manual.apply_players(
        conn, report.career.id, [FOREIGN_INTERMEDIARY], configured
    ).queued == [FOREIGN_INTERMEDIARY]
    assert rows(conn)[FOREIGN_INTERMEDIARY]["pin"] == "b"


def test_agents_pick_up_on_promotion_and_continental_entry(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    people = (
        agent(NEAR, clients=((TOP_CLUB, None, 140),)),
        agent(FAR, clients=((CONTINENTAL, None, 140),)),
        agent(LOW_ABILITY, clients=((DEEP_CLUB, None, 130),)),
    )
    configured = replace(
        settings,
        eligibility=replace(
            settings.eligibility, continental_competition_ids=frozenset({CONTINENTAL_COMP})
        ),
    )
    before = exposure_snapshot(*people, continental=False, deep=True)
    first = run_sync(conn, before, configured, save_file="career.fm")
    assert {uid: row["group_name"] for uid, row in rows(conn).items()} == {
        NEAR: None,
        FAR: None,
        LOW_ABILITY: "b",
    }
    later = exposure_snapshot(*people, continental=True, deep=False)
    result = run_sync(conn, later, configured, save_file="career.fm")
    assert result.career.id == first.career.id
    assert {uid: row["group_name"] for uid, row in rows(conn).items()} == {
        NEAR: "b",
        FAR: "b",
        LOW_ABILITY: None,
    }
    assert {r[0] for r in queue(conn)} == {NEAR, FAR}
    assert result.enqueued["initial", "b"] == 2 and result.cancelled == 1


def test_schema_41_agent_upgrade_replans_queue_and_retains_published_art(
    config_file: Path,
    tmp_path: Path,
) -> None:
    database = tmp_path / "legacy.sqlite"
    drawn_far = NEWGEN + 500
    drawn_opposite = NEWGEN + 501
    pinned = NEWGEN + 502
    with closing(db.connect(database)) as conn:
        configured = load_settings(conn, defaults_path=config_file)
        original = agents_snapshot(
            agent(drawn_far, priority=100, club_clients=1),
            agent(drawn_opposite, priority=99, club_clients=1),
            agent(HIGH, status=2, elite=3),
            agent(FAR, league_clients=1),
            agent(pinned, league_clients=1),
        )
        first = run_sync(conn, original, configured, save_file="career.fm", save_mtime=100)
        cid = first.career.id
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
        worker.run(JobFilter(groups=frozenset({"b"})), limit=2)
        assert image(conn, drawn_far) is not None and image(conn, drawn_opposite) is not None
        assert manual.set_pin(conn, cid, [pinned], "b", configured).queued == [pinned]
        original_jobs = {
            uid: job_id
            for uid, job_id in conn.execute("SELECT unique_id, id FROM jobs WHERE status='queued'")
        }
        assert set(original_jobs) == {HIGH, FAR, pinned}
        original_rows = {uid: (row["rowid"], row["pin"]) for uid, row in rows(conn).items()}
        masters = {
            uid: (
                image(conn, uid)["id"],
                configured.paths.data_dir / image(conn, uid)["master_path"],
            )
            for uid in (drawn_far, drawn_opposite)
        }
        master_bytes = {uid: file.read_bytes() for uid, (_, file) in masters.items()}
        published = publish_pack(conn, configured, cid, first.career.key)
        assert published.mapped == 2
        pack_bytes = {
            file.name: file.read_bytes()
            for file in published.folder.iterdir()
            if file.suffix in (".xml", ".png")
        }

        # Populate the exact v41 table shape and v41's queued status-only super-agent
        # before reconnecting. Migration 42 only adds the three exposure columns.
        conn.execute("UPDATE players SET agent_elite_client_count=0 WHERE unique_id=?", (HIGH,))
        for column in (
            "agent_adjacent_client_count",
            "agent_continental_client_count",
            "agent_in_my_continent",
        ):
            conn.execute(f"ALTER TABLE players DROP COLUMN {column}")
        conn.execute("PRAGMA user_version=41")
        conn.execute("UPDATE sync_runs SET counts=json_remove(counts, '$.agent_exposure_revision')")
        assert db.schema_version(conn) == 41

    with closing(db.connect(database)) as conn:
        assert db.schema_version(conn) == 43
        assert {uid: (row["rowid"], row["pin"]) for uid, row in rows(conn).items()} == original_rows
        assert sync_of_save(conn, "career.fm", 100) is None
        changed = replace(
            original,
            media=(
                agent(drawn_far, clients=((ABROAD, None, 100),)),
                agent(drawn_opposite, clients=((WOMENS, None, 160),)),
                agent(HIGH, status=2, clients=((RIVAL, None, 160),)),
                agent(FAR, clients=((ABROAD, None, 110),)),
                agent(pinned, clients=((ABROAD, None, 120),)),
            ),
        )
        configured = load_settings(conn, defaults_path=config_file)
        result = run_sync(conn, changed, configured, save_file="career.fm", save_mtime=100)
        assert result.career.id == cid
        after = rows(conn)
        assert {uid: (row["rowid"], row["pin"]) for uid, row in after.items()} == original_rows
        assert after[drawn_far]["group_name"] is None and after[drawn_far]["in_scope"]
        assert after[drawn_opposite]["group_name"] is None and not after[drawn_opposite]["in_scope"]
        assert [
            (uid, group, manual_job, tier) for uid, _, group, manual_job, tier in queue(conn)
        ] == [(pinned, "b", 1, 0), (HIGH, "b", 0, TIER_B_AGENT)]
        assert dict(conn.execute("SELECT unique_id,id FROM jobs WHERE status='queued'")) == {
            HIGH: original_jobs[HIGH],
            pinned: original_jobs[pinned],
        }
        assert (
            conn.execute("SELECT status FROM jobs WHERE id=?", (original_jobs[FAR],)).fetchone()[0]
            == "cancelled"
        )
        assert result.cancelled == 1 and result.updated == 1
        assert photo_index.player_counts(conn, cid, include_groups=True)["super_agents"] == 0
        assert sync_of_save(conn, "career.fm", 100) is not None

        # Publication still sees both old images, including the now opposite-gender agent.
        repeated = publish_pack(conn, configured, cid, result.career.key)
        assert repeated.mapped == 2 and repeated.withdrawn == 0
        assert {
            file.name: file.read_bytes()
            for file in repeated.folder.iterdir()
            if file.suffix in (".xml", ".png")
        } == pack_bytes
        for uid, (image_id, master) in masters.items():
            assert image(conn, uid)["id"] == image_id
            assert master.read_bytes() == master_bytes[uid]
        assert manual.apply_players(conn, cid, [FAR], configured).queued == [FAR]
        assert after[FAR]["in_scope"] and not after[FAR]["tracked"]


def test_legacy_exposure_waits_for_complete_read_without_losing_queued_agents(
    tmp_path: Path,
    settings: Settings,
) -> None:
    database = tmp_path / "partial-legacy.sqlite"
    new_unexposed = NEWGEN + 510
    old_unexposed = NEWGEN + 511
    old_protected = NEWGEN + 512
    old = exposure_snapshot(
        agent(HIGH, status=2, clients=((RIVAL, None, 160),) * 3),
        agent(NEAR, clients=((TOP_CLUB, None, 140),)),
        agent(FAR, clients=((CONTINENTAL, None, 140),)),
        agent(old_unexposed, clients=((MY_CLUB, None, 140),)),
        agent(old_protected, clients=((MY_CLUB, None, 140),)),
        agent(CONTINENTAL_INTERMEDIARY, role="intermediary", status=2, nation=769),
        agent(FOREIGN_INTERMEDIARY, role="intermediary", status=2, nation=769),
        agent(DOMESTIC_INTERMEDIARY, role="intermediary", status=1, nation=765),
    )
    configured = replace(
        settings,
        eligibility=replace(
            settings.eligibility, continental_competition_ids=frozenset({CONTINENTAL_COMP})
        ),
    )
    with closing(db.connect(database)) as conn:
        result = run_sync(conn, old, configured, save_file="career.fm", save_mtime=100)
        cid = result.career.id
        expected = {
            HIGH: "a",
            NEAR: "b",
            FAR: "b",
            old_unexposed: "b",
            old_protected: "b",
            CONTINENTAL_INTERMEDIARY: "b",
            FOREIGN_INTERMEDIARY: "b",
            DOMESTIC_INTERMEDIARY: "b",
        }
        assert {uid: row["group_name"] for uid, row in rows(conn).items()} == expected
        conn.execute("UPDATE players SET agent_elite_client_count=0 WHERE unique_id=?", (HIGH,))
        for column in (
            "agent_adjacent_client_count",
            "agent_continental_client_count",
            "agent_in_my_continent",
        ):
            conn.execute(f"ALTER TABLE players DROP COLUMN {column}")
        conn.execute("PRAGMA user_version=41")
        conn.execute("UPDATE sync_runs SET counts=json_remove(counts, '$.agent_exposure_revision')")

    with closing(db.connect(database)) as conn:
        assert db.schema_version(conn) == 43
        assert sync_of_save(conn, "career.fm", 100) is None
        # Reclassification from saved facts before the migration replay cannot
        # distinguish real zeros from the v42 columns' default zeros.
        before_jobs = queue(conn)
        reclassify(conn, cid, configured)
        assert {uid: row["group_name"] for uid, row in rows(conn).items()} == expected
        assert [(u, g, manual_job, tier) for u, _, g, manual_job, tier in queue(conn)] == [
            (u, g, manual_job, tier) for u, _, g, manual_job, tier in before_jobs
        ]

        # Settings and explicit pins still apply during the pending period.
        reclassify(conn, cid, replace(configured, media=replace(configured.media, agents=False)))
        assert not queue(conn)
        reclassify(conn, cid, configured)
        assert {uid: row["group_name"] for uid, row in rows(conn).items()} == expected
        assert {r[0] for r in queue(conn)} == set(expected)
        photo_index.store(
            conn, PhotoScan({"configs": {}}, PhotoIndex(frozenset({old_protected}), frozenset()))
        )
        reclassify(conn, cid, configured)
        assert old_protected not in {r[0] for r in queue(conn)}
        assert rows(conn)[old_protected]["group_name"] is None
        photo_index.store(conn, PhotoScan({"configs": {}}, PhotoIndex(frozenset(), frozenset())))
        reclassify(conn, cid, configured)
        assert old_protected in {r[0] for r in queue(conn)}
        manual.set_pin(conn, cid, [old_protected], "never", configured)
        assert old_protected not in {r[0] for r in queue(conn)}

        changed = replace(
            old,
            media=(
                agent(HIGH, status=2, clients=((RIVAL, None, 160),)),
                *old.media[1:3],
                agent(old_unexposed, clients=((ABROAD, None, 140),)),
                old.media[4],
                old.media[5],
                replace(old.media[6], nation=390),
                old.media[7],
                agent(new_unexposed, status=2, clients=((ABROAD, None, 170),)),
            ),
        )
        partial = replace(
            changed,
            competitions_read=False,
            league_tables=(),
            fixture_counts={},
            competition_rules=None,
        )
        report = run_sync(conn, partial, configured, save_file="career.fm", save_mtime=100)
        assert report.career.id == cid
        state = rows(conn)
        assert state[NEAR]["agent_adjacent_client_count"] == 1
        assert state[FAR]["agent_continental_client_count"] == 1
        assert state[CONTINENTAL_INTERMEDIARY]["agent_in_my_continent"] == 1
        assert state[FOREIGN_INTERMEDIARY]["agent_in_my_continent"] == 0
        assert {uid: state[uid]["group_name"] for uid in expected if uid != old_protected} == {
            uid: group for uid, group in expected.items() if uid != old_protected
        }
        assert state[old_protected]["group_name"] is None
        assert state[new_unexposed]["group_name"] is None
        assert report.cancelled == 0
        # The watcher must not reread the same optional failure in a loop.
        assert sync_of_save(conn, "career.fm", 100) is not None
        assert (
            conn.execute(
                "SELECT json_extract(counts, '$.agent_exposure_revision') FROM sync_runs ORDER BY id DESC"
            ).fetchone()[0]
            == 0
        )

        unread_agents = replace(partial, agents_read=False, media=())
        run_sync(conn, unread_agents, configured, save_file="career.fm", save_mtime=100)
        assert {r[0] for r in queue(conn)} == set(expected) - {old_protected}
        assert sync_of_save(conn, "career.fm", 100) is not None

        # An explicit successful read of the same save resolves the pending
        # migration and replans all old agents, even unchanged numeric facts.
        final = run_sync(conn, changed, configured, save_file="career.fm", save_mtime=100)
        assert final.career.id == cid
        assert final.updated == 1 and final.cancelled == 2
        assert rows(conn)[HIGH]["group_name"] == "b"
        assert rows(conn)[FOREIGN_INTERMEDIARY]["group_name"] is None
        assert rows(conn)[old_unexposed]["group_name"] is None
        assert {r[0] for r in queue(conn)} == {
            HIGH,
            NEAR,
            FAR,
            CONTINENTAL_INTERMEDIARY,
            DOMESTIC_INTERMEDIARY,
        }
        assert (
            conn.execute(
                "SELECT json_extract(counts, '$.agent_exposure_revision') FROM sync_runs ORDER BY id DESC"
            ).fetchone()[0]
            == 1
        )
        assert sync_of_save(conn, "career.fm", 100) is not None
