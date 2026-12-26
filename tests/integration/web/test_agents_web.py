"""FEAT-032 agent roster, profile, gallery and live settings flow."""

from contextlib import closing
from dataclasses import replace
from io import StringIO
from pathlib import Path

from factories import media_person, snapshot
from support.web import KOREAN_WINDOWS, autosave, client_for, fake_worker, post_player_action

from kitshot.cli import cmd_status, format_report
from kitshot.persistence import db
from kitshot.persistence.settings import load_settings, set_overrides
from kitshot.pipeline.sync import run_sync

SUPER = 2000900101
REGULAR = 2000900102
INTERMEDIARY = 2000900103
REPORTER = 2000900104


def test_agents_web_roster_settings_counts_and_manual_actions(config_file: Path) -> None:
    roster = replace(
        snapshot(
            media=[
                replace(
                    media_person(SUPER, role="agent", age=55, female=False),
                    name="Super Agency",
                    agent_status=2,
                    agent_client_count=9,
                    agent_elite_client_count=3,
                    agent_priority_client_count=7,
                    agent_max_client_ca=177,
                    agent_my_club_client_count=2,
                    agent_my_league_client_count=4,
                ),
                replace(
                    media_person(REGULAR, role="agent", age=31),
                    name="Ordinary Agency",
                    agent_status=0,
                    agent_client_count=4,
                    agent_priority_client_count=1,
                ),
                replace(
                    media_person(INTERMEDIARY, role="intermediary", age=48),
                    name="Top Intermediary",
                    agent_status=3,
                ),
                media_person(REPORTER),
            ],
        ),
        agents_read=True,
    )
    db_path = load_settings(defaults_path=config_file).paths.db_path
    with closing(db.connect(db_path)) as conn:
        settings = set_overrides(
            conn,
            {
                "display.hide_abilities": False,
                "style.staff_gender": "female",
                "style.journalist_model": "realvis",
                "style.framing": "varied",
            },
            config_file,
        )
        report = run_sync(conn, roster, settings, save_file="agents.fm")
        assert report.counts["agents"] == 2
        assert report.counts["intermediaries"] == 1
        assert report.counts["agents_picked"] == 3
        assert "2 player agents (1 super-agents)" in format_report(report)
        output = StringIO()
        assert cmd_status(settings, conn, output) == 0
        assert "2 player agents (1 super-agents)" in output.getvalue()

    worker = fake_worker(config_file, db_path)
    with client_for(config_file, db_path, worker) as client:

        def people(role: str, **filters):
            response = client.get("/players", params={"role": role, "shown": "everyone", **filters})
            assert response.status_code == 200
            return {r["unique_id"] for r in response.context["rows"]}

        assert people("agents") == {SUPER, REGULAR, INTERMEDIARY}
        assert people("agent") == {SUPER, REGULAR}
        assert people("intermediary") == {INTERMEDIARY}
        assert people("agents", q="Super Agency") == {SUPER}
        assert people("agents", q=str(INTERMEDIARY)) == {INTERMEDIARY}
        assert people("media") == {REPORTER}
        assert not people("agents", group="tracked")
        page = client.get("/players?role=agents&shown=everyone", headers=KOREAN_WINDOWS)
        assert "거물 에이전트" in page.text and "중개인" in page.text
        for tab in ("all", "first_team", "staff", "youth", "loans", "alumni"):
            club = client.get(f"/club?tab={tab}")
            assert club.status_code == 200
            assert "Super Agency" not in club.text and "Top Intermediary" not in club.text

        for path in ("/", "/status"):
            dashboard = client.get(path)
            assert dashboard.status_code == 200
            counts = dashboard.context["counts"]
            assert (counts["agents"], counts["intermediaries"], counts["a_agents"]) == (2, 1, 2)
            assert (counts["super_agents"], counts["top_intermediaries"]) == (1, 1)
            assert "/players?role=agent&amp;group=grouped" in dashboard.text
            korean = client.get(path, headers=KOREAN_WINDOWS)
            assert "거물 에이전트 1명" in korean.text and "최상위 중개인 1명" in korean.text

        for path in ("/settings/basic", "/settings/advanced?tab=targets"):
            page = client.get(path)
            assert page.status_code == 200 and 'name="media.agents"' in page.text
            korean = client.get(path, headers=KOREAN_WINDOWS)
            assert "에이전트와 중개인" in korean.text
        assert 'name="media.agents" data-key checked' in client.get("/settings/basic").text

        profile = client.get(f"/players/{SUPER}")
        assert "super-agent" in profile.text and "Highest client CA" in profile.text
        assert "Clients with CA 150+" in profile.text and "FM agent status code" in profile.text
        assert "<dd>177</dd>" in profile.text and "<dd>9</dd>" in profile.text
        korean = client.get(f"/players/{SUPER}", headers=KOREAN_WINDOWS)
        assert "거물 에이전트" in korean.text and "담당 선수 최고 CA" in korean.text
        assert autosave(client, **{"display.hide_abilities": "on"})["ok"]
        hidden = client.get(f"/players/{SUPER}")
        assert "Highest client CA" not in hidden.text and "Clients with CA 150+" not in hidden.text
        assert "FM agent status code" not in hidden.text and "<dd>177</dd>" not in hidden.text
        assert "Clients in priority leagues" in hidden.text
        assert autosave(client, **{"display.hide_abilities": "off"})["ok"]

        # Let the two untracked A roles draw once, before the lower-tier agent.
        worker.step()
        worker.step()
        with closing(db.connect(db_path)) as conn:
            current = list(conn.execute("SELECT unique_id,prompt FROM images WHERE is_current=1"))
            assert {row["unique_id"] for row in current} == {SUPER, INTERMEDIARY}
            assert all("sports talent agent" in row["prompt"] for row in current)
            assert all("club" not in row["prompt"] for row in current)
        for role, expected in (
            ("agent", {SUPER}),
            ("intermediary", {INTERMEDIARY}),
            ("agents", {SUPER, INTERMEDIARY}),
        ):
            gallery = client.get("/gallery", params={"role": role})
            assert gallery.status_code == 200
            assert {r["unique_id"] for r in gallery.context["rows"]} == expected
        rendered_profile = client.get(f"/players/{SUPER}").text
        assert "sports talent agent" in rendered_profile and "Outfit:" in rendered_profile
        assert "(fallback kit)" not in rendered_profile
        for path in ("/", "/status"):
            for headers, label in (({}, "1 super-agents"), (KOREAN_WINDOWS, "거물 에이전트 1명")):
                after = client.get(path, headers=headers)
                assert after.status_code == 200
                assert after.context["counts"]["pictures"] == 2
                assert after.context["counts"]["review"] == 0
                assert label in after.text
        for headers, empty_text in (
            ({}, "No pinned pictures or failed draws."),
            (KOREAN_WINDOWS, "임시 고정한 그림이나 생성에 실패한 그림이 없습니다."),
        ):
            review = client.get("/review", headers=headers)
            assert review.status_code == 200 and empty_text in review.text

        # Both levels share the setting history, and disabling cancels unpinned automatic jobs.
        assert autosave(client, **{"media.agents": "off"})["ok"]
        assert 'name="media.agents" data-key checked' not in client.get("/settings/basic").text
        with closing(db.connect(db_path)) as conn:
            assert load_settings(conn, config_file).media.agents is False
            assert (
                conn.execute(
                    "SELECT COUNT(*) FROM images WHERE is_current=1 AND unique_id IN (?,?)",
                    (SUPER, INTERMEDIARY),
                ).fetchone()[0]
                == 2
            )
            assert (
                conn.execute(
                    "SELECT status FROM jobs WHERE unique_id=? ORDER BY id DESC LIMIT 1", (REGULAR,)
                ).fetchone()[0]
                == "cancelled"
            )
        assert client.post("/settings", data={"action": "undo"}).status_code == 303
        with closing(db.connect(db_path)) as conn:
            assert load_settings(conn, config_file).media.agents is True
            assert (
                conn.execute(
                    "SELECT status FROM jobs WHERE unique_id=? ORDER BY id DESC LIMIT 1", (REGULAR,)
                ).fetchone()[0]
                == "queued"
            )
        assert client.post("/settings", data={"action": "redo"}).status_code == 303
        profile = client.get(f"/players/{SUPER}")
        assert f'action="/players/{SUPER}/new-picture"' in profile.text
        assert f'action="/players/{SUPER}/new-face"' in profile.text
        for action, kind in (("new-picture", "redraw"), ("new-face", "reroll")):
            response = post_player_action(client, f"/players/{SUPER}/{action}")
            assert response.status_code == 303
            with closing(db.connect(db_path)) as conn:
                job = conn.execute(
                    "SELECT kind,manual,group_name FROM jobs WHERE unique_id=? AND status='queued'",
                    (SUPER,),
                ).fetchone()
                assert tuple(job) == (kind, 1, "a")


def test_disabled_undrawn_agents_suggest_their_natural_manual_tier(config_file: Path) -> None:
    roster = replace(
        snapshot(
            media=[
                replace(media_person(SUPER, role="agent"), agent_status=2),
                replace(media_person(REGULAR, role="agent"), agent_status=1),
                replace(media_person(INTERMEDIARY, role="intermediary"), agent_status=3),
            ],
        ),
        agents_read=True,
    )
    db_path = load_settings(defaults_path=config_file).paths.db_path
    with closing(db.connect(db_path)) as conn:
        settings = set_overrides(conn, {"media.agents": False}, config_file)
        run_sync(conn, roster, settings, save_file="agents.fm")
    with client_for(config_file, db_path) as client:
        for uid, group in ((SUPER, "a"), (REGULAR, "b"), (INTERMEDIARY, "a")):
            response = client.get(f"/players/{uid}")
            assert response.status_code == 200
            select = response.text.split('<select name="group">', 1)[1].split("</select>", 1)[0]
            assert f'<option value="{group}" selected>' in select
            assert (
                post_player_action(
                    client, f"/players/{uid}/generate", data={"group": group}
                ).status_code
                == 303
            )
        with closing(db.connect(db_path)) as conn:
            rows = conn.execute(
                "SELECT unique_id, group_name, manual FROM jobs WHERE status='queued'"
                " AND unique_id IN (?,?,?) ORDER BY unique_id",
                (SUPER, REGULAR, INTERMEDIARY),
            )
            assert [tuple(row) for row in rows] == [
                (SUPER, "a", 1),
                (REGULAR, "b", 1),
                (INTERMEDIARY, "a", 1),
            ]
