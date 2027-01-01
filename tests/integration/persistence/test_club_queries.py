"""Integration tests for My Club workspace queries (persistence/club_queries.py)."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from contextlib import closing
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import pytest
from factories import (
    ABROAD,
    MANUAL,
    MY_CLUB,
    NEWGEN,
    RIVAL,
    WOMENS,
    manual_cutoffs,
    media_person,
    player,
    snapshot,
    staff_member,
)
from PIL import Image
from support import game_db

from kitshot.core.classify import Why
from kitshot.core.kit_values import estimated_kits
from kitshot.datasource import custom_kits, kits
from kitshot.persistence import club_queries as cq
from kitshot.persistence import db, photo_index, player_queries
from kitshot.persistence.jobs import load_career
from kitshot.persistence.settings import Paths, Settings, set_overrides
from kitshot.pipeline import manual, sync_ingest
from kitshot.pipeline.custom_portraits import normalize_picture, set_portrait
from kitshot.pipeline.reclassification import reclassify
from kitshot.pipeline.sync import run_sync
from kitshot.web.queries import kits as kits_reads


def _setup_world(
    conn: sqlite3.Connection, settings: Settings, tmp_path: Path
) -> tuple[int, dict[str, int]]:
    set_overrides(conn, MANUAL)
    s = replace(
        manual_cutoffs(settings),  # type: ignore[arg-type]
        paths=Paths(
            fm_user_dir=tmp_path / "fm",
            data_dir=tmp_path / "data",
            fm_install_dir=tmp_path / "fm-install",
        ),
    )
    ids = {
        "ft_applied": 1001,
        "ft_photo": 1002,
        "ft_unapplied": 1003,
        "ft_old_kit": 1004,
        "ft_custom": 1005,
        "youth_newgen": NEWGEN + 10,
        "youth_manual": NEWGEN + 11,
        "loan_player": 1020,
        "staff_coach": 1030,
        "press_officer": 1031,
        "journalist": 1032,
        "rival_staff": 1033,
        "alumni_newgen": NEWGEN + 20,
        "alumni_existing": 1040,
        "gone_player": 1050,
        "womens_player": 1060,
    }
    roster = snapshot(
        [
            player(ids["ft_applied"], name="Alpha First", ca=150, pa=160, age=25),
            player(ids["ft_photo"], name="Beta Protected", ca=145, pa=155, age=24),
            player(ids["ft_unapplied"], name="Gamma Unapplied", ca=140, pa=150, age=22),
            player(ids["ft_old_kit"], name="Delta_Kit", ca=135, pa=145, age=27),
            player(ids["ft_custom"], name="Epsilon Custom", ca=130, pa=140, age=21),
            player(ids["youth_newgen"], name="Youth Newgen", ca=80, pa=140, age=18, team_slot=1),
            player(ids["youth_manual"], name="Youth Manual", ca=70, pa=110, age=17, team_slot=1),
            player(
                ids["loan_player"],
                name="Loaned Out",
                club_id=RIVAL,
                loan_parent=MY_CLUB,
                ca=110,
                pa=130,
                age=20,
            ),
            player(
                ids["alumni_newgen"],
                name="Academy Grad",
                club_id=ABROAD,
                home_grown=(MY_CLUB,),
                ca=120,
                pa=140,
                age=23,
            ),
            player(
                ids["alumni_existing"],
                name="Not Newgen HG",
                club_id=ABROAD,
                home_grown=(MY_CLUB,),
                ca=120,
                pa=140,
                age=26,
            ),
            player(ids["womens_player"], name="Women Player", club_id=WOMENS, ca=150, pa=160),
            player(ids["gone_player"], name="Departed", club_id=MY_CLUB, ca=120, pa=130),
        ],
        staff=[
            staff_member(ids["staff_coach"], name="Coach One", ca=60, age=44),
            staff_member(ids["rival_staff"], name="Rival Coach", club_id=RIVAL, ca=80, age=50),
        ],
        media=[
            media_person(ids["press_officer"], role="press officer", club_id=MY_CLUB, age=38),
            media_person(ids["journalist"], role="journalist", nation=1, age=41),
        ],
    )
    run_sync(conn, roster, s, save_file="career.fm")  # type: ignore[arg-type]
    # Mark gone_player absent (`present = 0`).
    career = load_career(conn)
    assert career is not None
    cid = career.id

    # Mark ft_photo and ft_old_kit with FM photos; ignore_at_my_club=False so ft_photo is photo_protected.
    conn.execute(
        "INSERT INTO photos (unique_id, game, facepack) VALUES (?, 1, 0), (?, 0, 1)",
        (ids["ft_photo"], ids["loan_player"]),
    )
    conn.execute(
        "INSERT INTO photo_scan (id, state, game_known, game, facepack, facepack_files,"
        " warnings, scanned_at, changed_at) VALUES (1, '{}', 1, 1, 1, 1, '[]', '', '')",
    )
    updated = replace(set_overrides(conn, {"facepacks.ignore_at_my_club": False}), paths=s.paths)
    reclassify(conn, cid, updated)

    # Unapply ft_unapplied.
    manual.unapply(conn, cid, ids["ft_unapplied"], updated)

    # Set custom portrait on ft_custom.
    buf = BytesIO()
    Image.new("RGB", (32, 32), "blue").save(buf, "PNG")
    set_portrait(conn, updated, cid, ids["ft_custom"], normalize_picture(buf.getvalue()))

    # Add current images: ft_old_kit with fallback kit, alumni_newgen with fallback kit (to confirm
    # summary/old_kit_uids exclude alumni), youth_newgen flagged for review.
    conn.execute(
        "INSERT INTO images (career_id, unique_id, version, reason, group_name, model, prompt,"
        " negative_prompt, seed, master_path, render, is_current, created_at) VALUES"
        " (?, ?, 1, 'initial', 'a', 'm', 'p', 'np', 1, 'm1.png', ?, 1, ''),"
        " (?, ?, 1, 'initial', 'b', 'm', 'p', 'np', 1, 'm2.png', ?, 1, ''),"
        " (?, ?, 1, 'initial', 'b', 'm', 'p', 'np', 1, 'm3.png', ?, 1, '')",
        (
            cid,
            ids["ft_old_kit"],
            json.dumps({"kit_source": "fallback", "kit_known": 0}),
            cid,
            ids["alumni_newgen"],
            json.dumps({"kit_source": "bundled"}),
            cid,
            ids["youth_newgen"],
            json.dumps({"kit_source": "fm27", "kit_known": 1}),
        ),
    )
    conn.execute(
        "UPDATE images SET flagged_at = '2026-01-01T00:00:00Z'"
        " WHERE career_id = ? AND unique_id = ?",
        (cid, ids["youth_newgen"]),
    )
    conn.execute(
        "UPDATE jobs SET status = 'done' WHERE career_id = ? AND unique_id IN (?, ?, ?)",
        (cid, ids["youth_newgen"], ids["ft_old_kit"], ids["alumni_newgen"]),
    )
    # Give youth_manual a failed job so it is in review; cancel its active queued job if any.
    conn.execute(
        "UPDATE jobs SET status = 'cancelled' WHERE career_id = ? AND unique_id = ?",
        (cid, ids["youth_manual"]),
    )
    conn.execute(
        "INSERT INTO jobs (career_id, unique_id, kind, group_name, manual, tier, rank, reason,"
        " status, created_at, updated_at) VALUES (?, ?, 'initial', 'b', 0, 1, 0, 'r', 'failed', '', '')",
        (cid, ids["youth_manual"]),
    )
    # Make gone_player absent.
    conn.execute(
        "UPDATE players SET present = 0 WHERE career_id = ? AND unique_id = ?",
        (cid, ids["gone_player"]),
    )
    return cid, ids


def test_tab_partitions_counts_and_summary(
    conn: sqlite3.Connection, settings: Settings, tmp_path: Path
) -> None:
    cid, ids = _setup_world(conn, settings, tmp_path)

    club = cq.managed_club(conn, cid)
    assert club is not None and club[0] == MY_CLUB

    assert cq.tab_uids(conn, cid, "first_team") == [
        ids["ft_applied"],
        ids["ft_photo"],
        ids["ft_unapplied"],
        ids["ft_old_kit"],
        ids["ft_custom"],
    ]
    assert cq.tab_uids(conn, cid, "youth") == [ids["youth_newgen"], ids["youth_manual"]]
    assert cq.tab_uids(conn, cid, "loans") == [ids["loan_player"]]
    assert cq.tab_uids(conn, cid, "staff") == [ids["staff_coach"], ids["press_officer"]]
    assert cq.tab_uids(conn, cid, "alumni") == [ids["alumni_newgen"]]

    counts = cq.tab_counts(conn, cid)
    # first_team: ft_applied, ft_old_kit, ft_custom are grouped & not never (3); ft_photo & ft_unapplied are not (total 5)
    assert counts["first_team"] == cq.TabCount(applied=3, total=5)
    assert counts["youth"] == cq.TabCount(applied=2, total=2)
    # loan_player has external facepack & ignore_at_my_club=False -> group_name is NULL
    assert counts["loans"] == cq.TabCount(applied=0, total=1)
    assert counts["staff"] == cq.TabCount(applied=2, total=2)
    assert counts["alumni"] == cq.TabCount(applied=1, total=1)
    assert counts["all"] == cq.TabCount(applied=7, total=10)

    ranks = {MY_CLUB: 2, ABROAD: 2}
    summary = cq.club_summary(conn, cid, ranks)
    # Managed tabs total = 5 + 2 + 1 + 2 = 10 (alumni excluded!)
    assert summary.total == 10
    assert summary.applied == 7  # 3 + 2 + 0 + 2
    assert summary.unapplied == 3  # ft_photo + ft_unapplied + loan_player
    assert summary.review == 2  # youth_newgen (flagged) + youth_manual (failed)
    assert summary.old_kit == 1  # ft_old_kit only (alumni_newgen excluded)
    assert summary.queued > 0
    assert cq.old_kit_uids(conn, cid, ranks) == [ids["ft_old_kit"]]


def test_old_kit_agrees_across_roster_summary_and_redraw_targets(
    conn: sqlite3.Connection, settings: Settings, tmp_path: Path
) -> None:
    cid, ids = _setup_world(conn, settings, tmp_path)
    uid = ids["ft_old_kit"]
    # Loaned out: only the loan club's current kit can improve this picture.
    conn.execute(
        "UPDATE players SET club_id = ?, loan_parent_club_id = ? WHERE unique_id = ?",
        (RIVAL, MY_CLUB, uid),
    )
    f = cq.ClubFilter(tab="all", status="old_kit", q="Delta")

    def check(ranks: dict[int, int], expected: bool) -> None:
        targets = [uid] if expected else []
        assert cq.old_kit_uids(conn, cid, ranks) == targets
        assert cq.club_summary(conn, cid, ranks).old_kit == len(targets)
        assert cq.club_member(conn, cid, uid, ranks)["old_kit"] is expected
        assert [r["unique_id"] for r in cq.club_roster(conn, cid, f, ranks)] == targets
        assert cq.roster_membership(conn, cid, f, uid, ranks) == (len(targets), expected)

    estimate = {MY_CLUB: 2, RIVAL: 1}
    exact = {RIVAL: 2}
    check({MY_CLUB: 2}, False)
    check(estimate, True)
    conn.execute(
        "UPDATE images SET render = ? WHERE unique_id = ?", ('{"kit_source":"catalog"}', uid)
    )
    check(estimate, False)
    check(exact, True)
    for status in ("queued", "running", "failed"):
        conn.execute("UPDATE jobs SET status = ? WHERE unique_id = ?", (status, uid))
        check(exact, status == "failed")
    conn.execute("UPDATE images SET render = ? WHERE unique_id = ?", ('{"kit_source":"game"}', uid))
    check(exact, False)


def test_scoped_old_kit_output_agrees_with_complete_sources_on_every_tab(conn, settings, tmp_path):
    cid, ids = _setup_world(conn, settings, tmp_path)
    paths = Paths(
        fm_user_dir=tmp_path / "fm",
        data_dir=tmp_path / "data",
        fm_install_dir=tmp_path / "fm-install",
    )
    settings = replace(settings, paths=paths)
    game_db.install(paths.fm_install_dir, game_db.CLUBS)
    selected_ids = [
        ids[k]
        for k in (
            "ft_old_kit",
            "alumni_newgen",
            "youth_newgen",
            "loan_player",
            "staff_coach",
            "ft_applied",
            "press_officer",
        )
    ]
    club_ids = [688, 679, 1708, 9999991, 9999992, 9999993, 9999994]
    for uid, club_id in zip(selected_ids, club_ids, strict=True):
        conn.execute("UPDATE players SET club_id=? WHERE unique_id=?", (club_id, uid))
        conn.execute("UPDATE images SET is_current=0 WHERE unique_id=?", (uid,))
        conn.execute(
            """INSERT INTO images(career_id,unique_id,version,reason,group_name,model,
            prompt,negative_prompt,seed,is_current,created_at,render)
            VALUES(?,?,2,'initial','a','m','','',1,1,'then','{"kit_source":"fallback"}')""",
            (cid, uid),
        )
        conn.execute("UPDATE jobs SET status='done' WHERE unique_id=?", (uid,))
    report = kits.catalog_path(paths.data_dir)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        json.dumps(
            {
                "results": [
                    {
                        "club_id": 9999991,
                        "kind": "home",
                        "status": "estimated",
                        "primary": {"name": "sky"},
                    }
                ]
            }
        )
    )
    custom = estimated_kits("red", "white")
    custom_kits.save_custom_kit(paths.data_dir, 9999992, custom)
    conn.execute(
        "UPDATE images SET render=? WHERE unique_id=? AND is_current=1",
        (
            json.dumps({"kit_source": "custom", "kit_signature": custom.home.signature()}),
            ids["staff_coach"],
        ),
    )
    conn.execute(
        "UPDATE images SET render=? WHERE unique_id=? AND is_current=1",
        ('{"kit_source":"custom","kit_signature":"previous design"}', ids["press_officer"]),
    )
    full = kits.load_kits(data_dir=paths.data_dir, install_dir=paths.fm_install_dir)
    ranks = {"custom": 2, "table": 2, "game": 2, "bundled": 1, "catalog": 1, "fallback": 0}
    reference = player_queries.KitCheck(
        {club: ranks[full.kit_for(club, False)[1]] for club in club_ids},
        frozenset(full.custom),
        {
            club: tuple(full.kit_for(club, gk)[0].signature() for gk in (False, True))
            for club in (9999992, 9999994)
        },
    )
    actual = kits_reads.old_kit_ranks(conn, cid, settings, my_club=True)
    assert cq.club_summary(conn, cid, actual) == cq.club_summary(conn, cid, reference)
    assert cq.old_kit_uids(conn, cid, actual) == cq.old_kit_uids(conn, cid, reference)
    assert cq.club_summary(conn, cid, actual).old_kit > 0
    for tab in cq.TABS:
        for status in ("all", "old_kit"):
            filters = cq.ClubFilter(tab=tab, status=status)
            assert cq.club_roster(conn, cid, filters, actual) == cq.club_roster(
                conn, cid, filters, reference
            )


def test_kit_candidate_clubs_follow_portraits_and_roster_membership(conn, settings, tmp_path):
    cid, ids = _setup_world(conn, settings, tmp_path)
    uid = ids["ft_old_kit"]

    def scoped():
        return player_queries.kit_check_clubs(conn, cid, my_club=True)

    clubs, ranked, _ = scoped()
    assert {MY_CLUB, ABROAD} <= ranked <= clubs  # alumni also get badges on their own tab
    conn.execute(
        "UPDATE players SET club_id=?,at_my_club=0,academy=0 WHERE unique_id=?", (67890, uid)
    )
    assert 67890 not in scoped()[0] and 67890 in player_queries.kit_check_clubs(conn, cid)[1]
    conn.execute(
        "UPDATE players SET at_my_club=1,loan_parent_club_id=? WHERE unique_id=?", (MY_CLUB, uid)
    )
    assert 67890 in scoped()[1]
    conn.execute("UPDATE images SET render=? WHERE unique_id=?", ('{"kit_source":"custom"}', uid))
    clubs, ranked, drawn_custom = scoped()
    assert 67890 in drawn_custom and 67890 not in ranked
    assert player_queries.kit_check_clubs(conn, cid + 1, my_club=True) == (set(), set(), set())
    conn.execute("UPDATE images SET is_current=0 WHERE unique_id=?", (uid,))
    assert 67890 not in scoped()[0]


def test_all_roster_combines_active_sections_and_retains_each_members_tab(
    conn: sqlite3.Connection, settings: Settings, tmp_path: Path
) -> None:
    cid, ids = _setup_world(conn, settings, tmp_path)
    roster = cq.club_roster(conn, cid, cq.ClubFilter(tab="all"))
    assert [(row["unique_id"], row["tab"]) for row in roster] == [
        (ids["ft_applied"], "first_team"),
        (ids["ft_photo"], "first_team"),
        (ids["ft_unapplied"], "first_team"),
        (ids["ft_old_kit"], "first_team"),
        (ids["ft_custom"], "first_team"),
        (ids["loan_player"], "loans"),
        (ids["youth_newgen"], "youth"),
        (ids["youth_manual"], "youth"),
        (ids["staff_coach"], "staff"),
        (ids["press_officer"], "staff"),
    ]
    assert cq.tab_uids(conn, cid, "all") == [row["unique_id"] for row in roster]
    assert cq.roster_membership(conn, cid, cq.ClubFilter(tab="all"), ids["alumni_newgen"]) == (
        10,
        False,
    )

    f = cq.ClubFilter(tab="all", status="unapplied", origin="has_photo", q="o", sort="age")
    assert [row["unique_id"] for row in cq.club_roster(conn, cid, f)] == [
        ids["loan_player"],
        ids["ft_photo"],
    ]
    assert cq.roster_membership(conn, cid, f, ids["loan_player"]) == (2, True)
    assert cq.roster_membership(conn, cid, f, ids["ft_unapplied"]) == (2, False)


def test_empty_tabs_return_zeros(conn: sqlite3.Connection, settings: Settings) -> None:
    run_sync(conn, snapshot([]), settings, save_file="empty.fm")
    career = load_career(conn)
    assert career is not None
    counts = cq.tab_counts(conn, career.id)
    assert counts == {tab: cq.TabCount(0, 0) for tab in cq.TABS}
    assert cq.club_summary(conn, career.id) == cq.ClubSummary(0, 0, 0, 0, 0, 0)


def test_roster_filters_search_sort_and_member_lookup(
    conn: sqlite3.Connection, settings: Settings, tmp_path: Path
) -> None:
    cid, ids = _setup_world(conn, settings, tmp_path)

    # Status filters
    assert [r["unique_id"] for r in cq.club_roster(conn, cid, cq.ClubFilter(status="applied"))] == [
        ids["ft_applied"],
        ids["ft_old_kit"],
        ids["ft_custom"],
    ]
    assert [
        r["unique_id"] for r in cq.club_roster(conn, cid, cq.ClubFilter(status="unapplied"))
    ] == [
        ids["ft_photo"],
        ids["ft_unapplied"],
    ]
    assert [
        r["unique_id"] for r in cq.club_roster(conn, cid, cq.ClubFilter(status="photo_protected"))
    ] == [ids["ft_photo"]]
    assert [
        r["unique_id"]
        for r in cq.club_roster(conn, cid, cq.ClubFilter(status="old_kit"), {MY_CLUB: 1})
    ] == [ids["ft_old_kit"]]
    assert [
        r["unique_id"] for r in cq.club_roster(conn, cid, cq.ClubFilter(status="no_picture"))
    ] == [ids["ft_applied"], ids["ft_photo"], ids["ft_unapplied"]]
    assert [
        r["unique_id"]
        for r in cq.club_roster(conn, cid, cq.ClubFilter(tab="youth", status="review"))
    ] == [ids["youth_newgen"], ids["youth_manual"]]

    # Origin filters
    assert [
        r["unique_id"]
        for r in cq.club_roster(conn, cid, cq.ClubFilter(tab="youth", origin="newgen"))
    ] == [ids["youth_newgen"], ids["youth_manual"]]
    assert [
        r["unique_id"]
        for r in cq.club_roster(conn, cid, cq.ClubFilter(tab="first_team", origin="has_photo"))
    ] == [ids["ft_photo"]]
    assert [
        r["unique_id"]
        for r in cq.club_roster(conn, cid, cq.ClubFilter(tab="loans", origin="has_photo"))
    ] == [ids["loan_player"]]

    # Search by literal underscore and by ID
    assert [r["unique_id"] for r in cq.club_roster(conn, cid, cq.ClubFilter(q="Delta_Kit"))] == [
        ids["ft_old_kit"]
    ]
    assert [
        r["unique_id"] for r in cq.club_roster(conn, cid, cq.ClubFilter(q=str(ids["ft_photo"])))
    ] == [ids["ft_photo"]]

    # Sorting
    by_name = [r["name"] for r in cq.club_roster(conn, cid, cq.ClubFilter(sort="name"))]
    assert by_name == sorted(by_name, key=str.casefold)
    by_age = [r["age"] for r in cq.club_roster(conn, cid, cq.ClubFilter(sort="age"))]
    assert by_age == sorted(by_age)

    # Single-member lookup + manual_only flag
    updated = set_overrides(conn, {"cutoffs.my_club.loans": "-"})
    reclassify(conn, cid, updated)
    loan_row = cq.club_member(conn, cid, ids["loan_player"])
    assert loan_row is not None
    assert loan_row["tab"] == "loans"
    assert loan_row["loaned_out"] is True
    assert loan_row["manual_only"] is True
    assert loan_row["photo_protected"] is True
    assert loan_row["why"] == (Why("my_club_manual", part="loans"), Why("facepack"))

    # Absent or out-of-scope person has tab=None
    gone_row = cq.club_member(conn, cid, ids["gone_player"])
    assert gone_row is not None and gone_row["tab"] is None
    assert cq.club_member(conn, cid, 99999999) is None

    with pytest.raises(ValueError):
        cq.ClubFilter(tab="invalid")
    with pytest.raises(ValueError):
        cq.tab_uids(conn, cid, "invalid")


def test_applied_filters_include_published_or_queued_ungrouped_members(
    conn: sqlite3.Connection, settings: Settings, tmp_path: Path
) -> None:
    cid, ids = _setup_world(conn, settings, tmp_path)
    published, queued = ids["ft_old_kit"], ids["ft_applied"]
    conn.execute(
        "UPDATE players SET group_name = NULL WHERE career_id = ? AND unique_id IN (?, ?)",
        (cid, published, queued),
    )
    conn.execute(
        "UPDATE jobs SET status = 'cancelled' WHERE career_id = ? AND unique_id = ?",
        (cid, published),
    )
    conn.execute(
        "UPDATE images SET published_path = 'published.png' WHERE career_id = ? AND unique_id = ?",
        (cid, published),
    )
    f = cq.ClubFilter(status="applied")
    assert {published, queued} <= {p["unique_id"] for p in cq.club_roster(conn, cid, f)}
    assert cq.tab_counts(conn, cid)["first_team"] == cq.TabCount(applied=3, total=5)
    assert cq.club_summary(conn, cid).unapplied == 3
    assert cq.roster_membership(conn, cid, f, queued) == (3, True)
    assert cq.roster_membership(conn, cid, replace(f, tab="all"), queued) == (7, True)
    conn.execute(
        "UPDATE images SET published_path = NULL WHERE career_id = ? AND unique_id = ?",
        (cid, published),
    )
    conn.execute(
        "UPDATE players SET pin = 'never' WHERE career_id = ? AND unique_id = ?", (cid, queued)
    )
    assert cq.roster_membership(conn, cid, f, queued) == (1, False)
    assert cq.roster_membership(conn, cid, replace(f, tab="all"), queued) == (5, False)
    assert cq.tab_counts(conn, cid)["first_team"] == cq.TabCount(applied=1, total=5)
    assert cq.tab_counts(conn, cid)["all"] == cq.TabCount(applied=5, total=10)
    assert cq.club_summary(conn, cid).unapplied == 5


def _player_plans(conn: sqlite3.Connection, run_query: Callable[[], object]) -> list[str]:
    statements: list[str] = []
    conn.set_trace_callback(statements.append)
    try:
        run_query()
    finally:
        conn.set_trace_callback(None)
    plans = [
        "\n".join(r["detail"] for r in conn.execute("EXPLAIN QUERY PLAN " + sql))
        for sql in statements
        if "FROM players" in sql
    ]
    assert plans, "the call must exercise a players query"
    return plans


def test_my_club_queries_use_partial_index(
    conn: sqlite3.Connection, settings: Settings, tmp_path: Path
) -> None:
    cid, ids = _setup_world(conn, settings, tmp_path)
    uid = ids["ft_applied"]

    def run_queries() -> None:
        player_queries.kit_check_clubs(conn, cid, my_club=True)
        cq.tab_counts(conn, cid)
        cq.club_summary(conn, cid)
        cq.old_kit_uids(conn, cid)
        for tab in cq.TABS:
            cq.tab_uids(conn, cid, tab)
            for n, status in enumerate(cq.STATUS_FILTERS):
                # Include text and numeric searches, every sort and origin, and compound filters.
                f = cq.ClubFilter(
                    tab,
                    status,
                    cq.ORIGIN_FILTERS[n % len(cq.ORIGIN_FILTERS)],
                    ("", "Alpha", str(uid))[n % 3],
                    tuple(cq.SORTS)[n % len(cq.SORTS)],
                )
                cq.club_roster(conn, cid, f)
                cq.roster_membership(conn, cid, f, uid)

    for plan in _player_plans(conn, run_queries):
        assert "SEARCH p USING INDEX players_my_club (career_id=?)" in plan, plan


def test_dashboard_and_players_queries_keep_their_plans(
    conn: sqlite3.Connection, settings: Settings, tmp_path: Path
) -> None:
    cid, _ = _setup_world(conn, settings, tmp_path)

    def run_queries() -> None:
        photo_index.player_counts(conn, cid, include_groups=True)
        for f in (
            player_queries.PlayerFilter(),
            player_queries.PlayerFilter(shown="targets"),
            player_queries.PlayerFilter(group="none", sort="club"),
            player_queries.PlayerFilter(picture="review"),
        ):
            player_queries.players_page(conn, cid, f)

    with_index = _player_plans(conn, run_queries)
    assert all("players_my_club" not in plan for plan in with_index)
    conn.execute("DROP INDEX players_my_club")
    assert _player_plans(conn, run_queries) == with_index


def test_sync_upsert_keeps_its_primary_key_lookup(
    conn: sqlite3.Connection, settings: Settings, tmp_path: Path
) -> None:
    cid, ids = _setup_world(conn, settings, tmp_path)
    columns = ", ".join(sync_ingest._PLAYER_COLUMNS)
    values = tuple(
        conn.execute(
            f"SELECT {columns} FROM players WHERE career_id = ? AND unique_id = ?",
            (cid, ids["ft_applied"]),
        ).fetchone()
    )

    def plan(connection: sqlite3.Connection) -> list[str]:
        sql = sync_ingest._UPSERT_PLAYER
        details = [r["detail"] for r in connection.execute("EXPLAIN QUERY PLAN " + sql, values)]
        assert all("players_my_club" not in detail for detail in details)

        # INSERT ... VALUES can produce an empty query plan. Its NoConflict probe still
        # identifies the unique index that finds the existing player in the VM program.
        program = connection.execute("EXPLAIN " + sql, values).fetchall()
        (pk_root,) = connection.execute(
            "SELECT rootpage FROM sqlite_schema JOIN pragma_index_list('players') USING (name)"
            " WHERE origin = 'pk'"
        ).fetchone()
        marker = connection.execute(
            "SELECT rootpage FROM sqlite_schema WHERE type='table' AND name='dashboard_revisions'"
        ).fetchone()
        conflicts: dict[str, list[int]] = {}
        for instruction in program:
            if instruction["addr"] == 0:
                # Trigger subprograms restart at zero with their own cursor numbers.
                owner = instruction["p4"] or "upsert"
                cursors: dict[int, int] = {}
                conflicts[owner] = []
            opcode, cursor = instruction["opcode"], instruction["p1"]
            if opcode == "OpenWrite":
                cursors[cursor] = instruction["p2"]
            elif opcode == "Close":
                cursors.pop(cursor, None)
            elif opcode == "NoConflict":
                conflicts[owner].append(cursors[cursor])
        assert conflicts.pop("upsert") == [pk_root]
        probes = {name: roots for name, roots in conflicts.items() if roots}
        assert probes == (
            {
                "-- TRIGGER dashboard_player_insert": [marker[0]],
                "-- TRIGGER dashboard_player_update": [marker[0]],
            }
            if marker
            else {}
        )
        return details

    # Use separate connections so both EXPLAINs are prepared against their own schema.
    with closing(db.connect(":memory:")) as unindexed:
        conn.backup(unindexed)
        unindexed.execute("DROP INDEX players_my_club")
        assert plan(conn) == plan(unindexed)
