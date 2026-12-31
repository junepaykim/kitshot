"""FEAT-032 agent roster, profile, gallery and live settings flow."""

import re
from contextlib import closing
from dataclasses import replace
from io import StringIO
from pathlib import Path

from factories import (
    ABROAD,
    CONTINENTAL,
    CONTINENTAL_COMP,
    DEFAULT_CLUBS,
    MY_CLUB,
    RIVAL,
    WOMENS,
    media_person,
    snapshot,
)
from support.web import KOREAN_WINDOWS, autosave, client_for, fake_worker, post_player_action

from kitshot.cli import cmd_status, format_report
from kitshot.persistence import db
from kitshot.persistence.settings import load_settings, set_overrides
from kitshot.pipeline.sync import run_sync

SUPER = 2000900101
REGULAR = 2000900102
INTERMEDIARY = 2000900103
REPORTER = 2000900104


def assert_role_options(html: str, selected: str) -> None:
    select = html.split('<select name="role"', 1)[1].split("</select>", 1)[0]
    options = re.findall(r'<option value="([^"]+)"', select)
    assert options.count("agents") == 1
    assert ("agent" in options) == (selected == "agent")
    assert ("intermediary" in options) == (selected == "intermediary")
    assert f'<option value="{selected}" selected>' in select


def test_agents_web_roster_settings_counts_and_manual_actions(config_file: Path) -> None:
    roster = replace(
        snapshot(
            fixture_counts={CONTINENTAL_COMP: {MY_CLUB: 6, CONTINENTAL: 6}},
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
                    agent_clients=(
                        (MY_CLUB, None, 177),
                        (MY_CLUB, None, 160),
                        (RIVAL, None, 155),
                        (RIVAL, None, 110),
                        (CONTINENTAL, None, 120),
                        (CONTINENTAL, None, 90),
                        (ABROAD, None, 95),
                        (ABROAD, None, 80),
                        (ABROAD, None, 75),
                    ),
                ),
                replace(
                    media_person(REGULAR, role="agent", age=31),
                    name="Ordinary Agency",
                    agent_status=0,
                    agent_client_count=4,
                    agent_priority_client_count=1,
                    agent_clients=(
                        (MY_CLUB, None, 110),
                        (ABROAD, None, 100),
                        (ABROAD, None, 90),
                        (ABROAD, None, 80),
                    ),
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
                "eligibility.continental_competition_ids": [CONTINENTAL_COMP],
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
        formatted = format_report(report)
        assert "2 player agents (1 super-agents)" in formatted
        assert "1 intermediaries (1 top-tier)" in formatted
        output = StringIO()
        assert cmd_status(settings, conn, output) == 0
        assert "2 player agents (1 super-agents)" in output.getvalue()
        assert "1 intermediaries (1 top-tier)" in output.getvalue()

    worker = fake_worker(config_file, db_path)
    with client_for(config_file, db_path, worker) as client:

        def people(role: str, **filters):
            response = client.get("/players", params={"role": role, "shown": "everyone", **filters})
            assert response.status_code == 200
            assert_role_options(response.text, role)
            return {r["unique_id"] for r in response.context["rows"]}

        assert_role_options(client.get("/players").text, "any")
        assert people("agents") == {SUPER, REGULAR, INTERMEDIARY}
        assert people("agent") == {SUPER, REGULAR}
        assert people("intermediary") == {INTERMEDIARY}
        assert people("agents", q="Super Agency") == {SUPER}
        assert people("agents", q=str(INTERMEDIARY)) == {INTERMEDIARY}
        assert people("media") == {REPORTER}
        assert not people("agents", group="tracked")
        page = client.get("/players?role=agents&shown=everyone", headers=KOREAN_WINDOWS)
        assert "거물 에이전트" in page.text and "중개인" in page.text
        for uid, tag in ((SUPER, "거물 에이전트"), (INTERMEDIARY, "최상위 중개인")):
            name = page.text.split(f'<td class="col-name"><a href="/players/{uid}">', 1)[1]
            assert f'<span class="tag">{tag}</span>' in name.split("</td>", 1)[0]
        name = page.text.split(f'<td class="col-name"><a href="/players/{REGULAR}">', 1)[1]
        assert '<span class="tag">에이전트</span>' not in name.split("</td>", 1)[0]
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
            for role, key in (
                ("agents", None),
                ("agent", "agents"),
                ("intermediary", "intermediaries"),
            ):
                results = client.get(f"/players?role={role}&group=grouped")
                assert results.status_code == 200
                assert results.context["total"] == (counts[key] if key else 3)
            for headers, label, sync_label in (
                ({}, "3 agents &amp; intermediaries", "Agents read"),
                (KOREAN_WINDOWS, "에이전트·중개인 3명", "읽은 에이전트·중개인"),
            ):
                html = client.get(path, headers=headers).text if headers else dashboard.text
                card = html.split('<table class="kv kv-groups">', 1)[1].split("</table>", 1)[0]
                assert card.count("<tbody>") == 3
                assert card.count("/players?role=agents&amp;group=grouped") == 1
                assert label in card and sync_label not in html
                assert "/players?role=agent&amp;group=grouped" not in card
                assert "/players?role=intermediary&amp;group=grouped" not in card

        for path in ("/settings/basic", "/settings/advanced", "/settings/advanced/panels/targets"):
            for headers, agent_label, journalist_label, media_heading, raw_status in (
                (
                    {},
                    "Agents and intermediaries"
                    if path.endswith("basic")
                    else "Draw agents and intermediaries",
                    "Journalists" if path.endswith("basic") else "Draw journalists",
                    "Media and agents",
                    "FM status 2",
                ),
                (
                    KOREAN_WINDOWS,
                    "에이전트·중개인" if path.endswith("basic") else "에이전트·중개인 그리기",
                    "기자" if path.endswith("basic") else "기자 그리기",
                    "미디어·에이전트",
                    "FM 상태 코드",
                ),
            ):
                page = client.get(path, headers=headers)
                assert page.status_code == 200 and 'name="media.agents"' in page.text
                assert agent_label in page.text and journalist_label in page.text
                assert raw_status not in page.text
                if not path.endswith("basic"):
                    section = page.text.split('id="section-media">', 1)[1].split("</fieldset>", 1)[
                        0
                    ]
                    legend = section.split("</legend>", 1)[0]
                    assert media_heading in legend and 'class="info"' in legend
                    assert '<p class="muted small">' not in section
                    assert ("기자회견" if headers else "press-conference") in legend
                    if path == "/settings/advanced":
                        age = page.text.split('id="age-others">', 1)[1].split("</thead>", 1)[0]
                        assert media_heading in age
        assert 'name="media.agents" data-key checked' in client.get("/settings/basic").text

        profile = client.get(f"/players/{SUPER}")
        assert "super-agent" in profile.text and "Highest client CA" in profile.text
        assert "Clients with CA 150+" in profile.text and "FM agent status code" not in profile.text
        assert "<dd>177</dd>" in profile.text and "<dd>9</dd>" in profile.text
        assert "4 in my league or one level above or below" in profile.text
        assert "4 in my continental competitions" in profile.text
        korean = client.get(f"/players/{SUPER}", headers=KOREAN_WINDOWS)
        assert "거물 에이전트" in korean.text and "담당 선수 최고 CA" in korean.text
        assert "내 리그 및 한 단계 위·아래 4명" in korean.text
        assert "같은 대륙 대회 참가 구단 4명" in korean.text
        regular = client.get(f"/players/{REGULAR}").text
        assert "Client exposure" in regular
        assert "1 in my continental competitions" in regular
        assert "Client exposure" not in client.get(f"/players/{INTERMEDIARY}").text
        assert "Clients with CA 150+" not in regular
        assert "FM agent status code" not in regular
        assert autosave(client, **{"display.hide_abilities": "on"})["ok"]
        hidden = client.get(f"/players/{SUPER}")
        assert "Highest client CA" not in hidden.text and "Clients with CA 150+" not in hidden.text
        assert "FM agent status code" not in hidden.text and "<dd>177</dd>" not in hidden.text
        assert "in priority leagues" in hidden.text
        assert "CA 150" not in hidden.text and "FM status 2" not in hidden.text
        assert autosave(client, **{"display.hide_abilities": "off"})["ok"]

        # Let the two untracked A roles draw once, before the lower-tier agent.
        worker.step()
        worker.step()
        with closing(db.connect(db_path)) as conn:
            current = list(conn.execute("SELECT unique_id,prompt FROM images WHERE is_current=1"))
            assert {row["unique_id"] for row in current} == {SUPER, INTERMEDIARY}
            assert all("sports talent agent" in row["prompt"] for row in current)
            assert all("club" not in row["prompt"] for row in current)
        assert_role_options(client.get("/gallery").text, "any")
        for role, expected in (
            ("agent", {SUPER}),
            ("intermediary", {INTERMEDIARY}),
            ("agents", {SUPER, INTERMEDIARY}),
        ):
            gallery = client.get("/gallery", params={"role": role})
            assert gallery.status_code == 200
            assert_role_options(gallery.text, role)
            assert {r["unique_id"] for r in gallery.context["rows"]} == expected
        rendered_profile = client.get(f"/players/{SUPER}").text
        assert "sports talent agent" in rendered_profile and "Outfit:" in rendered_profile
        assert "(fallback kit)" not in rendered_profile
        for path in ("/", "/status"):
            for headers, label in (
                ({}, "3 agents &amp; intermediaries"),
                (KOREAN_WINDOWS, "에이전트·중개인 3명"),
            ):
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
                replace(
                    media_person(SUPER, role="agent"),
                    agent_status=2,
                    agent_clients=((MY_CLUB, None, 150), (MY_CLUB, None, 160), (RIVAL, None, 170)),
                ),
                replace(
                    media_person(REGULAR, role="agent"),
                    agent_status=1,
                    agent_clients=((MY_CLUB, None, 110),),
                ),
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


def test_filtered_agents_remain_searchable_and_manually_drawable(config_file: Path) -> None:
    status_only, elite_only, unrelated, other_continent, opposite, regional, domestic = range(
        2000900111, 2000900118
    )
    world = replace(
        snapshot(
            clubs={
                **DEFAULT_CLUBS,
                MY_CLUB: replace(DEFAULT_CLUBS[MY_CLUB], nation=765),
            },
            media=[
                replace(
                    media_person(status_only, role="agent"),
                    name="Status Only Agent",
                    agent_status=2,
                    agent_clients=((MY_CLUB, None, 120),),
                ),
                replace(
                    media_person(elite_only, role="agent"),
                    name="Elite Only Agent",
                    agent_status=1,
                    agent_clients=((MY_CLUB, None, 150), (RIVAL, None, 160), (RIVAL, None, 170)),
                ),
                replace(
                    media_person(unrelated, role="agent"),
                    name="Unrelated Agent",
                    agent_status=1,
                    agent_clients=((ABROAD, None, 120),),
                ),
                replace(
                    media_person(other_continent, role="intermediary", nation=2),
                    name="Other Region Broker",
                    nation=1651,
                    agent_status=2,
                ),
                replace(
                    media_person(opposite, role="agent"),
                    name="Opposite Football Agent",
                    agent_status=2,
                    agent_clients=((WOMENS, None, 175),),
                ),
                replace(
                    media_person(regional, role="intermediary", nation=2),
                    nation=771,
                    agent_status=2,
                ),
                replace(
                    media_person(domestic, role="intermediary", nation=1),
                    nation=765,
                    agent_status=1,
                ),
            ],
        ),
        agents_read=True,
    )
    db_path = load_settings(defaults_path=config_file).paths.db_path
    with closing(db.connect(db_path)) as conn:
        settings = set_overrides(conn, {"eligibility.football": "men"}, config_file)
        run_sync(conn, world, settings, save_file="filtered-agents.fm")
    with client_for(config_file, db_path) as client:
        roster = client.get(
            "/players", params={"role": "agents", "scope": "mens", "shown": "everyone"}
        )
        assert roster.status_code == 200
        rows = {row["unique_id"]: row for row in roster.context["rows"]}
        assert set(rows) == {
            status_only,
            elite_only,
            unrelated,
            other_continent,
            regional,
            domestic,
        }
        assert rows[status_only]["group_name"] == "b"
        assert rows[elite_only]["group_name"] == "b"
        assert rows[unrelated]["group_name"] is None
        assert rows[other_continent]["group_name"] is None
        assert rows[regional]["group_name"] == "b"
        assert rows[domestic]["group_name"] == "b"
        assert "super-agent" not in roster.text
        for uid, role_label in ((status_only, "Agent"), (regional, "Intermediary")):
            row = next(
                row
                for row in re.findall(r"<tr>.*?</tr>", roster.text, re.DOTALL)
                if f'href="/players/{uid}"' in row
            )
            name = row.split('class="col-name">', 1)[1].split("</td>", 1)[0]
            why = row.split('class="why">', 1)[1].split("</td>", 1)[0]
            assert f'<span class="tag">{role_label.lower()}</span>' not in name
            assert f'class="cell-main">{role_label.lower()}</span>' in row
            assert f">{role_label}</span>" not in why
            assert ">One-time portrait</span>" in why
        regular_profile = client.get(f"/players/{unrelated}").text
        assert "Client exposure" not in regular_profile
        assert "Clients with CA 150+" not in regular_profile
        assert "FM agent status code" not in regular_profile
        dashboard = client.get("/")
        assert dashboard.context["counts"]["agents"] == 2
        assert dashboard.context["counts"]["super_agents"] == 0
        assert dashboard.context["counts"]["intermediaries"] == 2

        for uid in (status_only, elite_only, unrelated, other_continent):
            profile = client.get(f"/players/{uid}")
            assert profile.status_code == 200
            assert f'action="/players/{uid}/generate"' in profile.text
            assert '<option value="b" selected>' in profile.text
        assert "My club’s continent" in client.get(f"/players/{regional}").text
        assert "My club’s nation" in client.get(f"/players/{domestic}").text
        assert "Elsewhere or unknown" in client.get(f"/players/{other_continent}").text
        assert (
            "다른 지역 또는 확인 불가"
            in client.get(f"/players/{other_continent}", headers=KOREAN_WINDOWS).text
        )
        assert (
            f'action="/players/{opposite}/generate"' not in client.get(f"/players/{opposite}").text
        )

        for uid in (unrelated, other_continent):
            assert (
                post_player_action(
                    client, f"/players/{uid}/generate", data={"group": "b"}
                ).status_code
                == 303
            )
        with closing(db.connect(db_path)) as conn:
            for uid in (unrelated, other_continent):
                assert tuple(
                    conn.execute(
                        "SELECT group_name, manual FROM jobs WHERE unique_id=? AND status='queued'",
                        (uid,),
                    ).fetchone()
                ) == ("b", 1)
