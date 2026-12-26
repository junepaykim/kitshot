"""Agent roster SQL, ability histogram isolation and Dashboard generation (FEAT-032)."""

import json
import sqlite3

from kitshot.datasource.photos import PhotoIndex, PhotoScan
from kitshot.persistence import club_queries, db, league_stats, photo_index, player_queries
from kitshot.persistence.player_queries import PlayerFilter
from kitshot.persistence.settings import load_settings
from kitshot.pipeline import settings_history
from kitshot.pipeline.reclassification import classify_and_plan


def test_agent_roles_search_photo_and_kit_filters_and_dashboard_counts(conn: sqlite3.Connection):
    conn.execute(
        "INSERT INTO careers(id,key,display_name,fingerprint,created_at,updated_at,managed_club_id)"
        " VALUES(1,'club','Club','[]','','',5)"
    )
    conn.execute(
        "INSERT INTO clubs(career_id,club_id,name,gender,in_my_league) VALUES (1,5,'Club','men',1)"
    )
    conn.executemany(
        "INSERT INTO players(career_id,unique_id,name,ca,pa,is_newgen,in_scope,at_my_club,"
        " in_my_league,in_continental,academy,club_id,is_staff,media_role,group_name,local_media,"
        " agent_status,agent_elite_client_count,agent_priority_client_count,agent_max_client_ca)"
        " VALUES(1,?,?,100,110,?,1,?,?,0,0,?,?,?,?,?,?,?,?,?)",
        [
            (1, "First team", 1, 1, 1, 5, 0, None, "a", 0, None, 0, 0, 0),
            (2, "Coach", 0, 1, 1, 5, 1, None, "a", 0, None, 0, 0, 0),
            (3, "Press officer", 0, 0, 0, 5, 0, "press officer", "b", 1, None, 0, 0, 0),
            (4, "Reporter", 0, 0, 0, None, 0, "journalist", "a", 1, None, 0, 0, 0),
            (5, "Player agent", 1, 0, 0, None, 0, "agent", "b", 0, 1, 2, 5, 165),
            (6, "International agent", 1, 0, 0, None, 0, "agent", "a", 0, 2, 0, 8, 168),
            (7, "Intermediary", 1, 0, 0, None, 0, "intermediary", "a", 0, 2, 0, 0, 0),
        ],
    )

    def ids(role: str, **kw):
        rows, total = player_queries.players_page(conn, 1, PlayerFilter(role=role, **kw))
        assert total == len(rows)
        return {row["unique_id"] for row in rows}

    assert ids("players") == {1}
    assert ids("staff") == {2}
    assert ids("media") == {3, 4}
    assert ids("agents") == {5, 6, 7}
    assert ids("agent") == {5, 6}
    assert ids("intermediary") == {7}
    assert ids("agents", q="International") == {6}
    assert ids("agents", q="7") == {7}
    (row,), total = player_queries.players_page(conn, 1, PlayerFilter(role="agent", q="6"))
    assert total == 1 and row["agent_status"] == 2
    detail = player_queries.player_row(conn, 1, 6)
    assert detail and detail["agent_priority_client_count"] == 8
    assert detail["agent_max_client_ca"] == 168
    assert set(club_queries.tab_uids(conn, 1, "all")) == {1, 2, 3}

    # Even a stale club/first-team flag cannot insert an agency member into My Club
    # or the player-only CA/PA candidate histogram.
    conn.execute(
        "UPDATE players SET club_id=5, at_my_club=1, in_my_league=1, youth_team=1 WHERE unique_id=5"
    )
    assert ids("youth") == set()
    assert set(club_queries.tab_uids(conn, 1, "all")) == {1, 2, 3}
    stats = league_stats.collect(conn, 1, {"league": (16,)})
    assert sum(stats["league"].newgen_ca.counts) == 1
    assert sum(stats["league"].newgen_pa.counts) == 1
    conn.execute(
        "INSERT INTO images(career_id,unique_id,version,reason,group_name,model,prompt,"
        " negative_prompt,seed,is_current,created_at,render) VALUES"
        " (1,5,1,'initial','b','','','',0,1,'',?)",
        (json.dumps({"kit_source": "fallback"}),),
    )
    rows, total = player_queries.players_page(
        conn, 1, PlayerFilter(role="agents", picture="old_kit"), kit_ranks={5: 2}
    )
    assert rows == [] and total == 0
    assert player_queries.kit_check_clubs(conn, 1) == (set(), set(), set())
    conn.execute(
        "UPDATE players SET club_id=NULL, at_my_club=0, in_my_league=0, youth_team=0 WHERE unique_id=5"
    )

    photo_index.store(conn, PhotoScan({"configs": {}}, PhotoIndex(frozenset({5}), frozenset())))
    assert photo_index.player_counts(conn, 1) == {
        "with_photo": 0,
        "without_photo": 0,
        "without_photo_picked": 0,
    }

    def counts():
        return photo_index.player_counts(conn, 1, include_groups=True)

    totals = counts()
    assert (totals["a"], totals["b"], totals["c"], totals["media"]) == (5, 2, 0, 2)
    assert (totals["agents"], totals["intermediaries"], totals["a_agents"]) == (2, 1, 2)
    assert (totals["super_agents"], totals["top_intermediaries"]) == (0, 0)
    before = photo_index.dashboard_revision(conn, 1)
    conn.execute("UPDATE players SET agent_elite_client_count=3 WHERE unique_id=5")
    assert counts()["super_agents"] == 0
    assert photo_index.dashboard_revision(conn, 1)[0] == before[0] + 1
    conn.execute("UPDATE players SET agent_elite_client_count=3 WHERE unique_id=6")
    assert counts()["super_agents"] == 1
    assert photo_index.dashboard_revision(conn, 1)[0] == before[0] + 2
    conn.execute("UPDATE players SET agent_status=3 WHERE unique_id=7")
    assert counts()["top_intermediaries"] == 1
    assert photo_index.dashboard_revision(conn, 1)[0] == before[0] + 3
    conn.execute("UPDATE players SET agent_priority_client_count=9 WHERE unique_id=6")
    assert photo_index.dashboard_revision(conn, 1)[0] == before[0] + 3
    conn.execute("UPDATE players SET group_name=NULL WHERE unique_id=7")
    assert counts()["intermediaries"] == 0 and counts()["a_agents"] == 1
    assert counts()["top_intermediaries"] == 0 and counts()["media"] == 2


def test_agent_setting_history_cancels_automatic_queue_in_every_career(conn: sqlite3.Connection):
    conn.executemany(
        "INSERT INTO careers(id,key,display_name,fingerprint,created_at,updated_at)"
        " VALUES(?,?,?,'[]','','')",
        [(1, "first", "First"), (2, "second", "Second")],
    )
    for career in (1, 2):
        conn.executemany(
            "INSERT INTO players(career_id,unique_id,name,ca,is_newgen,in_scope,at_my_club,"
            " in_my_league,in_continental,academy,media_role,age,agent_status,"
            " agent_my_club_client_count,local_media)"
            " VALUES(?,?,?,0,1,1,0,0,0,0,?,35,1,1,1)",
            [
                (career, 501, "Undrawn", "agent"),
                (career, 502, "Drawn", "agent"),
                (career, 503, "Manual", "intermediary"),
            ],
        )
        conn.execute(
            "INSERT INTO images(career_id,unique_id,version,reason,group_name,model,prompt,"
            " negative_prompt,seed,is_current,created_at) VALUES(?,502,1,'initial','b','','','',0,1,'')",
            (career,),
        )
        with db.transaction(conn):
            classify_and_plan(conn, career, load_settings(conn))
        conn.execute(
            "UPDATE jobs SET manual=1,tier=0,kind='redraw' WHERE career_id=? AND unique_id=503",
            (career,),
        )

    def queued():
        return {
            (row[0], row[1], row[2])
            for row in conn.execute(
                "SELECT career_id,unique_id,manual FROM jobs WHERE status='queued'"
            )
        }

    def pictures():
        return [
            tuple(row)
            for row in conn.execute(
                "SELECT career_id,unique_id,id,is_current FROM images ORDER BY career_id"
            )
        ]

    automatic = {(1, 501, 0), (2, 501, 0)}
    manual = {(1, 503, 1), (2, 503, 1)}
    assert queued() == automatic | manual
    saved = pictures()
    changed = settings_history.save(conn, {"media.agents": False})
    assert changed.settings.media.agents is False
    assert queued() == manual
    assert pictures() == saved
    assert (
        conn.execute(
            "SELECT COUNT(*) FROM jobs WHERE unique_id=501 AND status='cancelled'"
        ).fetchone()[0]
        == 2
    )
    assert settings_history.undo(conn).settings.media.agents is True
    assert queued() == automatic | manual
    assert settings_history.redo(conn).settings.media.agents is False
    assert queued() == manual and pictures() == saved
