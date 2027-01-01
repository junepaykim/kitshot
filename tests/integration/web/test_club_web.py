"""Integration tests for the My Club workspace (`/club`) and per-player Apply/Unapply."""

from __future__ import annotations

import json
import re
import shutil
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, replace
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from factories import (
    ABROAD,
    MANUAL_MODE,
    MY_CLUB,
    NEWGEN,
    RIVAL,
    WOMENS,
    media_person,
    player,
    snapshot,
    staff_member,
)
from fakes import FakeRenderer, FakeTagger
from support import game_db
from support.paths import ROOT
from support.web import (
    BASE,
    KOREAN_WINDOWS,
    WorkerWebEnv,
    career_form,
    client_for,
    fake_worker,
    form_token,
    response_form_token,
)

from kitshot.core.records import PlayerRecord
from kitshot.datasource import game_kits, kits
from kitshot.datasource.photos import PhotoIndex, PhotoScan
from kitshot.persistence import db, publication
from kitshot.persistence.jobs import load_career
from kitshot.persistence.settings import Settings, load_settings, set_overrides
from kitshot.pipeline.manual import unapply
from kitshot.pipeline.reclassification import reclassify
from kitshot.pipeline.sync import run_sync
from kitshot.platform.procs import run_quiet
from kitshot.runtime.composition import ServerThread
from kitshot.runtime.contracts import SyncStatus
from kitshot.runtime.sync_service import SyncService
from kitshot.runtime.worker_service import WorkerService

FT_APPLIED = 1001
FT_PHOTO = 1002
FT_UNAPPLIED = 1003
YOUTH_PLAYER = NEWGEN + 10
LOAN_PLAYER = 1020
COACH = 1030
HUMAN_MGR = 1031
PRESS_OFFICER = 1032
ALUMNI_PLAYER = NEWGEN + 20
WOMENS_PLAYER = 1040


def club_world() -> list[PlayerRecord]:
    return [
        player(FT_APPLIED, name="Alpha Captain", ca=150, pa=160, age=25),
        player(FT_PHOTO, name="Beta Photo", ca=145, pa=155, age=24),
        player(FT_UNAPPLIED, name="Gamma Unapplied", ca=140, pa=150, age=22),
        player(YOUTH_PLAYER, name="Delta Youth", ca=80, pa=140, age=18, team_slot=1),
        player(
            LOAN_PLAYER,
            name="Epsilon Loanee",
            club_id=RIVAL,
            loan_parent=MY_CLUB,
            ca=110,
            pa=130,
            age=20,
        ),
        player(
            ALUMNI_PLAYER,
            name="Zeta Alumni",
            club_id=ABROAD,
            home_grown=(MY_CLUB,),
            ca=120,
            pa=140,
            age=23,
        ),
        player(WOMENS_PLAYER, name="Omega Womens", club_id=WOMENS, ca=150, pa=160),
    ]


def club_snapshot(*, career: str = "one", file_name: str = "career.fm"):
    return snapshot(
        club_world(),
        career=career,
        file_name=file_name,
        staff=[
            staff_member(COACH, name="Coach Carter", ca=60, age=44),
            staff_member(HUMAN_MGR, name="Human Boss", ca=0, age=38, human=True),
        ],
        media=[
            media_person(PRESS_OFFICER, role="press officer", club_id=MY_CLUB, age=40),
        ],
    )


@dataclass
class Env(WorkerWebEnv):
    settings: Settings
    config: Path
    career_id: int
    career_key: str


def install_club_kit(env: Env) -> None:
    install = env.settings.paths.fm_install_dir
    assert install is not None
    home = game_db.Entry(("FFFFFF", "FFFFFF", "FFFFFF"))
    game_db.install(install, [game_db.Club(MY_CLUB, kits=(home,))])


@pytest.fixture
def env(config_file: Path) -> Iterator[Env]:
    settings = load_settings(defaults_path=config_file)
    conn = db.connect(settings.paths.db_path)
    try:
        # Keep FT_PHOTO protected by FM27 photo (facepacks.ignore_at_my_club=False) and use manual
        # mode. The human manager stays out of automatic selection, so the counts are the staff's.
        updated = set_overrides(
            conn,
            {
                **MANUAL_MODE,
                "facepacks.ignore_at_my_club": False,
                "staff.include_human_manager": False,
            },
            config_file,
        )
        scan = PhotoScan(
            state={"catalog": "v1", "configs": [], "folders": {}},
            index=PhotoIndex(frozenset({FT_PHOTO}), frozenset()),
        )
        run_sync(conn, club_snapshot(), updated, save_file="career.fm", photos=scan)
        career = load_career(conn)
        assert career is not None
        unapply(conn, career.id, FT_UNAPPLIED, updated)
    finally:
        conn.close()

    worker = WorkerService(
        settings.paths.db_path,
        defaults_path=config_file,
        renderer_factory=FakeRenderer,
        tagger_factory=FakeTagger,
        fm_check=lambda: False,
    )
    client = client_for(config_file, settings.paths.db_path, worker)
    yield Env(client, settings.paths.db_path, worker, updated, config_file, career.id, career.key)
    client.close()


def _row_uids(page: str) -> list[int]:
    return [
        int(uid)
        for uid in re.findall(
            r'<article class="club-row[^"]*" data-club-row data-uid="(\d+)">', page
        )
    ]


def _row(page: str, uid: int) -> str:
    match = re.search(rf'<article [^>]*data-uid="{uid}"[^>]*>.*?</article>', page, re.DOTALL)
    assert match is not None, uid
    return match[0]


def _policy_forms(page: str) -> tuple[str, str]:
    wide, scoped = re.findall(
        r'<form\b[^>]*\bdata-club-policy aria-labelledby="club-(?:wide|section)-settings"[^>]*>.*?</form>',
        page,
        re.DOTALL,
    )
    return wide, scoped


def _tab_counts(page: str) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    for tab in ("all", "first_team", "youth", "loans", "staff", "alumni"):
        m = re.search(
            rf'data-club-tab="{tab}".*?<span data-tab-applied="{tab}">([\d,]+)</span>/'
            rf'<span data-tab-total="{tab}">([\d,]+)</span>',
            page,
            re.DOTALL,
        )
        assert m is not None, tab
        out[tab] = (int(m[1].replace(",", "")), int(m[2].replace(",", "")))
    return out


def _summary_chips(page: str) -> dict[str, str]:
    chips: dict[str, str] = {}
    for key in ("applied", "queued", "unapplied", "review"):
        m = re.search(rf'data-summary-chip="{key}">([^<]+)</a>', page)
        assert m is not None, key
        chips[key] = m[1]
    return chips


def test_empty_state_before_first_sync(config_file: Path) -> None:
    settings = load_settings(defaults_path=config_file)
    db.connect(settings.paths.db_path).close()
    worker = fake_worker(config_file, settings.paths.db_path)
    with client_for(config_file, settings.paths.db_path, worker) as client:
        en = client.get("/club")
        assert en.status_code == 200
        assert "No career synced yet" in en.text
        assert 'href="/"' in en.text
        assert en.headers["vary"] == "Accept"

        fragment = client.get("/club", headers={"Accept": "application/json"})
        assert fragment.status_code == 200
        assert fragment.headers["content-type"] == "application/json"
        assert fragment.headers["cache-control"] == "no-store"
        assert fragment.headers["vary"] == "Accept"
        assert fragment.json()["career_id"] is None

        ko = client.get("/club", headers=KOREAN_WINDOWS)
        assert ko.status_code == 200
        assert "아직 동기화된 커리어가 없습니다" in ko.text


def test_assistant_is_listed_once_in_staff_and_all_after_resync(env: Env) -> None:
    uid = 1033
    initial = env.client.get("/club?tab=staff")
    assert initial.status_code == 200 and "ersonal assistant" not in initial.text
    base = club_snapshot()
    assistant = replace(
        media_person(uid, role="personal assistant", club_id=MY_CLUB), name="Sam Youngs"
    )
    # A club contact belongs to the managed club even when its country is unknown.
    clubs = {**base.clubs, MY_CLUB: replace(base.clubs[MY_CLUB], nation_id=None)}
    snap = replace(base, clubs=clubs, media=(*base.media, assistant))
    with closing(db.connect(env.db_path)) as conn:
        for _ in range(2):
            run_sync(conn, snap, env.settings, save_file="career.fm")
        assert [
            tuple(r)
            for r in conn.execute(
                "SELECT unique_id, local_media, group_name, tracked FROM players"
                " WHERE career_id = ? AND media_role = 'personal assistant'",
                (env.career_id,),
            )
        ] == [(uid, 1, "a", 1)]

    for tab in ("staff", "all"):
        for headers, label in (({}, "personal assistant"), (KOREAN_WINDOWS, "개인 비서")):
            response = env.client.get(f"/club?tab={tab}", headers=headers)
            assert response.status_code == 200
            assert _row_uids(response.text).count(uid) == 1
            row = _row(response.text, uid)
            assert "Sam Youngs" in row and f'<span class="tag">{label}</span>' in row


def test_support_contacts_stay_in_localized_staff_rows_across_resyncs(env: Env) -> None:
    liaison = replace(
        media_person(1034, role="player liaison officer", club_id=MY_CLUB), name="Avery Lane"
    )
    spokesperson = replace(
        media_person(1035, role="supporter spokesperson", club_id=MY_CLUB), name="Riley Reid"
    )
    base = club_snapshot()
    snap = replace(base, media=(*base.media, liaison, spokesperson))
    contact_labels = (
        (liaison, "player liaison officer", "선수 연락 담당자", "Detailed", "정밀"),
        (spokesperson, "supporter spokesperson", "서포터 대변인", "Standard", "표준"),
    )
    with closing(db.connect(env.db_path)) as conn:
        for _ in range(2):
            run_sync(conn, snap, env.settings, save_file="career.fm")
        assert [
            tuple(row)
            for row in conn.execute(
                "SELECT unique_id, media_role, club_id, local_media, group_name, tracked FROM players"
                " WHERE career_id = ? AND unique_id IN (?, ?) ORDER BY unique_id",
                (env.career_id, liaison.unique_id, spokesperson.unique_id),
            )
        ] == [
            (liaison.unique_id, liaison.role, MY_CLUB, 1, "a", 1),
            (spokesperson.unique_id, spokesperson.role, MY_CLUB, 1, "b", 1),
        ]

    for headers, language in (({}, 0), (KOREAN_WINDOWS, 1)):
        for tab in ("staff", "all"):
            route = f"/club?tab={tab}"
            page = env.client.get(route, headers=headers)
            assert page.status_code == 200
            counts = _tab_counts(page.text)
            assert counts["staff"] == (4, 5) and counts["all"] == (7, 10)
            for person, en, ko, en_group, ko_group in contact_labels:
                uid = person.unique_id
                label = (en, ko)[language]
                assert _row_uids(page.text).count(uid) == 1
                row = _row(page.text, uid)
                assert f'<span class="tag">{label}</span>' in row
                assert (en_group, ko_group)[language] in row
                assert RowControls(row).available() == {"toggle"}
                expanded = env.client.get(f"{route}&actions={uid}", headers=headers)
                assert RowControls(_row(expanded.text, uid)).available() >= {
                    "toggle",
                    "group-a",
                    "group-b",
                    "group-c",
                }
                for term in (str(uid), person.name.split()[0]):
                    found = env.client.get(f"{route}&q={term}", headers=headers)
                    assert _row_uids(found.text) == [uid]
                card = env.client.get(f"/players/{uid}", headers=headers)
                assert card.status_code == 200 and card.text.count(label) >= 2

    staff = env.client.get("/players", params={"role": "staff", "shown": "everyone"})
    media = env.client.get("/players", params={"role": "media", "shown": "everyone"})
    for person, *_ in contact_labels:
        link = f'href="/players/{person.unique_id}"'
        assert link in staff.text and link not in media.text

    next_page = "/club?tab=staff"
    original = env.client.get(f"{next_page}&actions={spokesperson.unique_id}").text
    path, fields = RowControls(_row(original, spokesperson.unique_id)).native_post("group-c")
    assert env.client.post(path, data=fields, follow_redirects=False).status_code == 303
    assert env.one("SELECT pin FROM players WHERE unique_id=?", spokesperson.unique_id) == "c"

    moved = replace(snap, managed_club_id=RIVAL, media=())
    with closing(db.connect(env.db_path)) as conn:
        run_sync(conn, moved, env.settings, save_file="career.fm")
        assert load_career(conn).id == env.career_id
    assert env.one("SELECT pin FROM players WHERE unique_id=?", spokesperson.unique_id) == "c"
    for tab in ("staff", "all"):
        rows = _row_uids(env.client.get(f"/club?tab={tab}").text)
        assert not {liaison.unique_id, spokesperson.unique_id}.intersection(rows)


def test_players_and_my_club_show_a_press_officers_photo_protection(env: Env) -> None:
    scan = PhotoScan(
        state={"catalog": "v2", "configs": [], "folders": {}},
        index=PhotoIndex(frozenset({FT_PHOTO}), frozenset({PRESS_OFFICER})),
    )
    with closing(db.connect(env.db_path)) as conn:
        run_sync(conn, club_snapshot(), env.settings, save_file="career.fm", photos=scan)

    club = env.client.get("/club?tab=staff&status=photo_protected")
    assert _row_uids(club.text) == [PRESS_OFFICER]
    assert "Photo protected" in _row(club.text, PRESS_OFFICER)
    players = env.client.get("/players?shown=everyone&role=media&group=none&photo=facepack")
    assert f'href="/players/{PRESS_OFFICER}"' in players.text
    assert "Kitshot leaves their facepack picture in FM27" in players.text


def test_sub_tabs_counts_summary_and_visibility_of_protected_and_unapplied(env: Env) -> None:
    first = env.client.get("/club")
    assert first.status_code == 200
    assert _tab_counts(first.text) == {
        "all": (5, 8),
        "first_team": (1, 3),
        "youth": (1, 1),
        "loans": (1, 1),
        "staff": (2, 3),
        "alumni": (1, 1),
    }
    chips = _summary_chips(first.text)
    assert chips == {
        "applied": "Applied 5",
        "queued": "Queued 5",
        "unapplied": "Unapplied 3",
        "review": "In Review 0",
    }
    # Photo-protected and unapplied (pin='never') first-team players remain visible.
    assert _row_uids(first.text) == [FT_APPLIED, FT_PHOTO, FT_UNAPPLIED]
    assert "Photo protected" in first.text
    for uid, eligible in (
        (FT_PHOTO, {"toggle", "group-a", "group-b", "group-c"}),
        (FT_UNAPPLIED, {"toggle", "group-a", "group-b", "group-c", "auto"}),
    ):
        expanded = env.client.get(f"/club?actions={uid}").text
        assert RowControls(_row(expanded, uid)).available() == eligible
    assert "Unapplied" in first.text
    assert "Omega Womens" not in first.text

    expected_tabs = {
        "youth": [YOUTH_PLAYER],
        "loans": [LOAN_PLAYER],
        "staff": [COACH, PRESS_OFFICER, HUMAN_MGR],
        "alumni": [ALUMNI_PLAYER],
    }
    for tab, uids in expected_tabs.items():
        r = env.client.get(f"/club?tab={tab}")
        assert r.status_code == 200, tab
        assert set(_row_uids(r.text)) == set(uids), tab


def test_all_tab_lists_current_members_with_section_badges_and_filters(env: Env) -> None:
    page = env.client.get("/club?tab=all").text
    assert re.findall(r'data-club-tab="(\w+)"', page) == [
        "all",
        "first_team",
        "youth",
        "loans",
        "staff",
        "alumni",
    ]
    sections = {
        FT_APPLIED: "First Team",
        FT_PHOTO: "First Team",
        FT_UNAPPLIED: "First Team",
        YOUTH_PLAYER: "Youth",
        LOAN_PLAYER: "Loans",
        COACH: "Staff",
        HUMAN_MGR: "Staff",
        PRESS_OFFICER: "Staff",
    }
    assert sorted(_row_uids(page)) == sorted(sections)
    for uid, section in sections.items():
        assert f'<span class="tag club-section-tag">{section}</span>' in _row(page, uid)
    assert ">youth team<" not in _row(page, YOUTH_PLAYER)
    youth_tab = _row(env.client.get("/club?tab=youth").text, YOUTH_PLAYER)
    assert ">youth team<" in youth_tab
    assert "club-section-tag" not in youth_tab

    page = env.client.get("/club?tab=all&status=applied&sort=age").text
    assert _row_uids(page) == [YOUTH_PLAYER, LOAN_PLAYER, FT_APPLIED, PRESS_OFFICER, COACH]
    assert 'class="button filter-clear" href="/club?tab=all&amp;sort=age"' in page
    assert 'href="/club?tab=all&amp;status=queued&amp;sort=age">Queued</a>' in page
    assert _row_uids(env.client.get("/club?tab=all&origin=newgen&q=Delta").text) == [YOUTH_PLAYER]


def test_club_header_row_labels_and_group_controls(env: Env) -> None:
    page = env.client.get("/club").text
    assert f"<h1>Club {MY_CLUB}</h1>" in page
    header = re.search(r'<section class="card club-header"[^>]*>.*?</section>', page, re.DOTALL)
    assert header and f"Club {MY_CLUB}" not in header[0]
    assert "2026-03-01" in header[0]
    assert len(_summary_chips(header[0])) == 4
    assert 'class="club-kit-strip"' in header[0]
    labels = re.findall(r"<label\b[^>]*>(.*?)</label>", page, re.DOTALL)
    for name, expected in (("origin", "Origin"), ("sort", "Sort")):
        label = next(label for label in labels if f'<select name="{name}"' in label)
        assert re.sub(r"<[^>]*>", "", label.partition("<select")[0]).strip() == expected
    row = _row(page, FT_APPLIED)
    assert "club-override-auto" in row
    assert ">Auto</span>" in row
    assert "data-club-disclosure" in row and ">Group<" not in row
    assert "grp grp-a" not in row
    expanded = _row(env.client.get(f"/club?actions={FT_APPLIED}").text, FT_APPLIED)
    assert ">Group<" in expanded
    for key, group in (("a", "Detailed"), ("b", "Standard"), ("c", "Light")):
        assert re.search(
            rf'data-club-group-btn="{key}"[^>]*title="{group}"[^>]*>{group}<', expanded
        )
    assert "data-club-switch-text>Included<" in row
    assert "data-club-switch-text>Off<" in _row(page, FT_UNAPPLIED)


def test_no_photo_tag_only_on_rows_without_a_portrait(env: Env) -> None:
    page = env.client.get("/club").text
    assert ">no photo<" in _row(page, FT_APPLIED)
    assert ">no photo<" in _row(page, FT_UNAPPLIED)
    env.drain(limit=30)
    generated = _row(env.client.get("/club").text, FT_APPLIED)
    assert 'href="/pictures/' in generated and ">no photo<" not in generated

    # Use a fixture portrait as a custom upload on a player who has never had a master.
    png = (
        env.settings.paths.fm_user_dir
        / "graphics"
        / "kitshot"
        / env.career_key
        / f"{FT_APPLIED}.png"
    )
    uploaded = env.client.post(
        f"/custom-portraits/{FT_UNAPPLIED}",
        params={"career_id": env.career_id},
        content=png.read_bytes(),
    )
    assert uploaded.status_code == 200
    custom = _row(env.client.get("/club").text, FT_UNAPPLIED)
    assert f'href="/custom-portraits/{FT_UNAPPLIED}/image?' in custom
    assert ">no photo<" not in custom
    assert 'role="switch" aria-checked="false" disabled' in custom
    assert not RowControls(custom).buttons
    assert "data-club-disclosure" not in custom
    detail = env.client.get(
        f"/club?actions={FT_UNAPPLIED}", headers={"Accept": "application/json"}
    ).json()
    assert detail["html"] is None
    assert "data-club-editor" not in env.client.get(f"/club?actions={FT_UNAPPLIED}").text


def test_per_tab_filters_status_origin_search_and_sort(env: Env) -> None:
    assert _row_uids(env.client.get("/club?status=applied").text) == [FT_APPLIED]
    assert _row_uids(env.client.get("/club?status=unapplied").text) == [FT_PHOTO, FT_UNAPPLIED]
    assert _row_uids(env.client.get("/club?status=photo_protected").text) == [FT_PHOTO]
    assert _row_uids(env.client.get("/club?status=queued").text) == [FT_APPLIED]
    assert _row_uids(env.client.get("/club?status=no_picture").text) == [
        FT_APPLIED,
        FT_PHOTO,
        FT_UNAPPLIED,
    ]

    assert _row_uids(env.client.get("/club?origin=has_photo").text) == [FT_PHOTO]
    assert _row_uids(env.client.get("/club?origin=existing").text) == [
        FT_APPLIED,
        FT_PHOTO,
        FT_UNAPPLIED,
    ]
    assert _row_uids(env.client.get("/club?origin=newgen").text) == []
    assert _row_uids(env.client.get("/club?tab=youth&origin=newgen").text) == [YOUTH_PLAYER]

    assert _row_uids(env.client.get("/club?q=Beta").text) == [FT_PHOTO]
    assert _row_uids(env.client.get(f"/club?q={FT_UNAPPLIED}").text) == [FT_UNAPPLIED]
    assert _row_uids(env.client.get("/club?sort=age").text) == [
        FT_UNAPPLIED,
        FT_PHOTO,
        FT_APPLIED,
    ]
    assert _row_uids(env.client.get("/club?sort=name").text) == [
        FT_APPLIED,
        FT_PHOTO,
        FT_UNAPPLIED,
    ]
    assert _row_uids(env.client.get("/club?sort=pa").text) == [
        FT_APPLIED,
        FT_PHOTO,
        FT_UNAPPLIED,
    ]


def test_hidden_ca_and_pa_leave_my_club_rows_and_sorts(env: Env) -> None:
    """Hide CA/PA (user, 2026-11-29): no CA or PA under a name, no sort by them, by name instead."""
    page = env.client.get("/club").text
    assert re.search(r"<span>CA \d+</span>", page)
    assert '<option value="ca" selected>' in page
    assert env.client.post("/settings/save", data={"display.hide_abilities": "on"}).json()["ok"]
    page = env.client.get("/club").text
    assert not re.search(r"<span>(?:CA|PA) \d+</span>", page)
    sorts = re.search(r'<select name="sort"[^>]*>(.*?)</select>', page, re.DOTALL)
    assert sorts and re.findall(r'<option value="(\w+)"', sorts[1]) == ["name", "age"]
    assert '<option value="name" selected>' in sorts[1]
    by_name = [FT_APPLIED, FT_PHOTO, FT_UNAPPLIED]
    assert _row_uids(page) == _row_uids(env.client.get("/club?sort=pa").text) == by_name


def test_live_fragment_matches_filtered_page_and_committed_counts(env: Env) -> None:
    destination = "/club?tab=all&status=queued&sort=name"
    document = env.client.get(destination, headers={"Accept": "text/html,application/json,*/*"})
    assert document.status_code == 200
    assert document.headers["content-type"].startswith("text/html")
    assert document.headers["vary"] == "Accept"
    assert document.headers["cache-control"] == "no-store"
    initial = document.text
    assert f'data-refresh="{destination}"' in unescape(initial)
    revision = re.search(r'data-topic="club" data-rev="([^"]+)"', initial)[1]

    def fragment():
        response = env.client.get(destination, headers={"Accept": "application/json"})
        assert response.status_code == 200
        assert response.headers["content-type"] == "application/json"
        assert response.headers["cache-control"] == "no-store"
        assert response.headers["vary"] == "Accept"
        body = response.json()
        assert body["career_id"] == env.career_id
        assert body["rev"] == env.client.get("/events?mode=club&once=1").json()["club"]["rev"]
        current = env.client.get(destination).text
        assert all(html.strip() in current for html in body["rows"])
        assert _row_uids("".join(body["rows"])) == _row_uids(current)
        assert {
            key: (count["applied"], count["total"]) for key, count in body["tab_counts"].items()
        } == _tab_counts(current)
        return body

    before = fragment()
    assert before["rev"] == revision
    with closing(env.conn()) as conn:
        conn.execute("UPDATE jobs SET status='cancelled' WHERE unique_id=?", (FT_APPLIED,))
    after = fragment()
    assert after["rev"] != before["rev"]
    assert after["summary_counts"]["queued"] == before["summary_counts"]["queued"] - 1
    assert FT_APPLIED not in _row_uids("".join(after["rows"]))


def test_kit_strip_renders_when_fm_install_dir_is_missing(
    config_file: Path, tmp_path: Path
) -> None:
    # Both when fm_install_dir is unset (None) and when it points to a missing folder.
    from support.config import FM_INSTALL_LINE, write_config

    cfg_no_install = tmp_path / "no-install"
    cfg_no_install.mkdir()
    no_install_toml = write_config(cfg_no_install)
    no_install_toml.write_text(
        no_install_toml.read_text(encoding="utf-8").replace(
            f'fm_install_dir = "{(cfg_no_install / "fm-install").as_posix()}"',
            FM_INSTALL_LINE,
        ),
        encoding="utf-8",
    )
    s_none = load_settings(defaults_path=no_install_toml)
    assert s_none.paths.fm_install_dir is None
    conn = db.connect(s_none.paths.db_path)
    try:
        run_sync(conn, club_snapshot(), s_none, save_file="career.fm")
    finally:
        conn.close()
    w = fake_worker(no_install_toml, s_none.paths.db_path)
    with client_for(no_install_toml, s_none.paths.db_path, w) as c:
        page = c.get("/club")
        assert page.status_code == 200
        assert 'class="club-kit-strip"' in page.text
        assert "Fallback kit" in page.text or "Custom kit table" in page.text

    # Also when fm_install_dir points to a non-existent directory.
    s_missing = load_settings(defaults_path=config_file)
    assert (
        s_missing.paths.fm_install_dir is not None and not s_missing.paths.fm_install_dir.exists()
    )
    db.connect(s_missing.paths.db_path).close()
    w2 = fake_worker(config_file, s_missing.paths.db_path)
    with client_for(config_file, s_missing.paths.db_path, w2) as c2:
        assert c2.get("/club").status_code == 200


def test_toggle_json_and_form_with_publish_and_unpublish(env: Env) -> None:
    # Draw FT_APPLIED first so a master and published PNG + config.xml mapping exist.
    env.drain(limit=30)
    pack_dir = env.settings.paths.fm_user_dir / "graphics" / "kitshot" / env.career_key
    assert (pack_dir / f"{FT_APPLIED}.png").is_file()
    person_map = f'to="graphics/pictures/person/{FT_APPLIED}/portrait"'
    assert person_map in (pack_dir / "config.xml").read_text(encoding="utf-8")

    cid = env.career_field("/club")
    # 1. JSON unapply: removes published PNG + mapping, keeps master, updates counts.
    r = env.client.post(
        f"/club/player/{FT_APPLIED}/toggle",
        data=career_form(cid, mode="unapply"),
        headers={"Accept": "application/json"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["applied"] is False
    assert body["state"] == "unapplied"
    assert body["group"] is None
    assert body["pin"] == "never"
    assert body["published"] is False
    assert body["tab_counts"]["first_team"] == {"applied": 0, "total": 3}
    assert body["summary_counts"]["applied"] == 4
    assert body["summary_counts"]["unapplied"] == 4
    assert "Unapplied" in body["message"]
    assert not (pack_dir / f"{FT_APPLIED}.png").exists()
    assert person_map not in (pack_dir / "config.xml").read_text(encoding="utf-8")
    master_rel = env.one(
        "SELECT master_path FROM images WHERE unique_id = ? AND is_current = 1", FT_APPLIED
    )
    assert master_rel and (env.settings.paths.data_dir / master_rel).is_file()

    # 2. JSON apply without group: uses first_team's configured tier ("a"), republishes existing
    #    master immediately without queueing a redraw.
    r = env.client.post(
        f"/club/player/{FT_APPLIED}/toggle",
        data=career_form(cid, mode="apply"),
        headers={"Accept": "application/json"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["applied"] is True
    assert body["state"] == "published"
    assert "made · pack written" in body["row_html"]
    assert "생성됨 · 그래픽 팩에 기록됨" in env.client.get("/club", headers=KOREAN_WINDOWS).text
    assert body["group"] == "a"
    assert body["pin"] == "a"
    assert body["published"] is True
    assert body["job_status"] is None
    assert body["tab_counts"]["first_team"] == {"applied": 1, "total": 3}
    assert (pack_dir / f"{FT_APPLIED}.png").is_file()
    assert person_map in (pack_dir / "config.xml").read_text(encoding="utf-8")

    # 3. JSON apply with explicit group on photo-protected player queues a job.
    r = env.client.post(
        f"/club/player/{FT_PHOTO}/toggle",
        data=career_form(cid, mode="apply", group="c"),
        headers={"Accept": "application/json"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["applied"] is True
    assert body["group"] == "c"
    assert body["pin"] == "c"
    assert body["job_status"] == "queued"

    # 4. JSON auto resets pin to None (FT_PHOTO falls back to photo-protected).
    r = env.client.post(
        f"/club/player/{FT_PHOTO}/toggle",
        data=career_form(cid, mode="auto"),
        headers={"Accept": "application/json"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["applied"] is False
    assert body["pin"] is None
    assert body["state"] == "photo_protected"

    # 5. Non-JS form submission redirects to safe next target with flash message.
    r = env.client.post(
        f"/club/player/{FT_APPLIED}/toggle",
        data=career_form(cid, mode="unapply", next="/club?tab=first_team"),
    )
    assert r.status_code == 303
    assert r.headers["location"].startswith("/club?tab=first_team&msg=")
    assert env.one("SELECT pin FROM players WHERE unique_id = ?", FT_APPLIED) == "never"

    # Unsafe redirect target is rejected back to /club.
    r = env.client.post(
        f"/club/player/{FT_APPLIED}/toggle",
        data={"career_id": cid, "mode": "apply", "next": "//evil.example/steal"},
    )
    assert r.status_code == 303
    assert r.headers["location"].startswith("/club?msg=")


def test_redraw_controls_and_kit_banner_match_page_after_reapply(env: Env) -> None:
    install_club_kit(env)
    env.drain(limit=30)
    uid = FT_APPLIED
    conn = env.conn()
    try:
        conn.execute(
            "UPDATE images SET render = ? WHERE career_id = ? AND is_current = 1",
            (json.dumps({"kit_source": "game_db", "kit_known": True}), env.career_id),
        )
        conn.execute(
            "UPDATE images SET render = ? WHERE unique_id = ? AND is_current = 1",
            (json.dumps({"kit_source": "fallback", "kit_known": False}), uid),
        )
        conn.commit()
    finally:
        conn.close()

    destination = "/club?tab=all&q=Alpha&origin=existing"
    headers = {"Accept": "application/json"}
    fields = {"career_id": str(env.career_id), "next": destination}
    path = f"/club/player/{uid}/toggle"
    for mode in ("unapply", "apply"):
        body = env.client.post(path, data={**fields, "mode": mode}, headers=headers).json()
        page = env.client.get(destination).text
        assert body["row_html"].strip() in page
        assert body["row_count_label"] == "1 member"
        ready = mode == "apply"
        assert "data-club-editor" not in body["row_html"]
        actions = env.client.get(f"{destination}&actions={uid}", headers=headers).json()["html"]
        assert ('data-club-action="new-picture"' in actions) is ready
        assert ('data-club-action="new-face"' in actions) is ready
        assert ("data-old-kit-banner" in body["old_kit_html"]) is ready
        assert ("data-old-kit-banner" in page) is ready

    for action in ("new-picture", "new-face"):
        reply = env.client.post(
            "/club/action", data={**fields, "action": action, "uid": str(uid)}, headers=headers
        )
        assert reply.status_code == 200
        assert reply.json()["state"] == "queued"
        assert reply.json()["row_html"].strip() in env.client.get(destination).text
        env.drain(limit=30)


def test_running_job_disables_toggle_button(env: Env) -> None:
    conn = env.conn()
    try:
        conn.execute(
            "UPDATE jobs SET status = 'running' WHERE career_id = ? AND unique_id = ?",
            (env.career_id, FT_APPLIED),
        )
        conn.commit()
    finally:
        conn.close()

    page = env.client.get("/club").text
    row_match = re.search(
        rf'<article class="club-row[^"]*" data-club-row data-uid="{FT_APPLIED}">.*?</article>',
        page,
        re.DOTALL,
    )
    assert row_match is not None
    assert "is-running" in row_match[0]
    assert 'role="switch" aria-checked="true" disabled' in row_match[0]
    controls = RowControls(_row(env.client.get(f"/club?actions={FT_APPLIED}").text, FT_APPLIED))
    assert not controls.available()  # no portrait yet to flag
    assert all("disabled" in controls.buttons["group-" + group][0] for group in "abc")
    assert "disabled" in controls.buttons["auto"][0]

    cid = env.career_field("/club")
    r = env.client.post(
        f"/club/player/{FT_APPLIED}/toggle",
        data={"career_id": cid, "mode": "apply", "group": "b"},
        headers={"Accept": "application/json"},
    )
    assert r.status_code == 400
    assert r.json()["ok"] is False


def test_concurrent_first_rosters_reuse_selected_game_shirts(env: Env, monkeypatch):
    entry = game_db.Entry(("FFFFFF", "FFFFFF", "FFFFFF"))
    clubs = [game_db.Club(uid, kits=(entry,)) for uid in (MY_CLUB, *range(11000, 13000))]
    game_db.install(env.settings.paths.fm_install_dir, clubs)
    with closing(env.conn()) as conn:
        conn.execute(
            """INSERT INTO images(career_id,unique_id,version,reason,group_name,
            model,prompt,negative_prompt,seed,is_current,created_at,render)
            VALUES(?,?,1,'initial','a','m','','',1,1,'then','{"kit_source":"fallback"}')""",
            (env.career_id, FT_APPLIED),
        )
        conn.execute("UPDATE jobs SET status='done' WHERE unique_id=?", (FT_APPLIED,))
    decode = Mock(wraps=game_kits._row_shirts)
    read = Mock(wraps=game_kits.read_tables)
    monkeypatch.setattr(game_kits, "_row_shirts", decode)
    monkeypatch.setattr(game_kits, "read_tables", read)

    def no_full_catalog(*args, **kwargs):
        pytest.fail("default My Club opened the complete catalog")

    monkeypatch.setattr(kits, "load_game_kits", no_full_catalog)
    monkeypatch.setattr(kits, "_read_bundle", no_full_catalog)
    with ThreadPoolExecutor(max_workers=3) as threads:
        pages = list(threads.map(env.client.get, ["/club"] * 3))
    for response in pages:
        assert response.status_code == 200
        assert "1 club portrait was drawn with older kit info." in response.text
        assert "Old kit" in _row(response.text, FT_APPLIED)
    assert _row_uids(env.client.get("/club?status=old_kit").text) == [FT_APPLIED]
    assert read.call_count == decode.call_count == 1
    with closing(env.conn()) as conn:
        conn.execute(
            "UPDATE images SET render=? WHERE unique_id=?", ('{"kit_source":"game"}', FT_APPLIED)
        )
    assert "data-old-kit-banner" not in env.client.get("/club").text


def test_bulk_actions_and_redraw_old_kit(env: Env) -> None:
    cid = env.career_field("/club")

    # Bulk unapply
    r = env.client.post(
        "/club/action",
        data=career_form(cid, action="unapply", uid=[str(FT_APPLIED), str(FT_PHOTO)]),
    )
    assert r.status_code == 303
    assert "Unapplied 2 member(s)." in unescape(env.client.get(r.headers["location"]).text)
    assert env.one("SELECT pin FROM players WHERE unique_id = ?", FT_APPLIED) == "never"
    assert env.one("SELECT pin FROM players WHERE unique_id = ?", FT_PHOTO) == "never"

    # Bulk apply
    r = env.client.post(
        "/club/action",
        data=career_form(cid, action="apply", group="b", uid=[str(FT_APPLIED), str(FT_UNAPPLIED)]),
        headers={"Accept": "application/json"},
    )
    assert r.status_code == 200
    assert r.json()["ok"] is True
    assert env.one("SELECT pin FROM players WHERE unique_id = ?", FT_APPLIED) == "b"
    assert env.one("SELECT pin FROM players WHERE unique_id = ?", FT_UNAPPLIED) == "b"

    # Bulk auto resets pin
    r = env.client.post(
        "/club/action",
        data=career_form(cid, action="auto", uid=[str(FT_APPLIED), str(FT_PHOTO)]),
    )
    assert r.status_code == 303
    assert env.one("SELECT pin FROM players WHERE unique_id = ?", FT_APPLIED) is None
    assert env.one("SELECT pin FROM players WHERE unique_id = ?", FT_PHOTO) is None

    # Draw queued portraits, then test bulk new-picture & new-face
    env.drain(limit=30)
    r = env.client.post(
        "/club/action",
        data=career_form(cid, action="new-picture", uid=[str(FT_APPLIED)]),
    )
    assert r.status_code == 303
    assert (
        env.one("SELECT kind FROM jobs WHERE unique_id = ? AND status = 'queued'", FT_APPLIED)
        == "redraw"
    )

    env.drain(limit=30)
    r = env.client.post(
        "/club/action",
        data=career_form(cid, action="new-face", uid=[str(FT_APPLIED)]),
    )
    assert r.status_code == 303
    assert (
        env.one("SELECT kind FROM jobs WHERE unique_id = ? AND status = 'queued'", FT_APPLIED)
        == "reroll"
    )

    # Simulate old-kit portrait ONLY on FT_APPLIED and verify banner + redraw-old-kit
    env.drain(limit=30)
    conn = env.conn()
    try:
        conn.execute(
            "UPDATE images SET render = ? WHERE career_id = ? AND is_current = 1",
            (json.dumps({"kit_source": "fm27", "kit_known": 1}), env.career_id),
        )
        conn.execute(
            "UPDATE images SET render = ? WHERE career_id = ? AND unique_id = ? AND is_current = 1",
            (json.dumps({"kit_source": "catalog"}), env.career_id, FT_APPLIED),
        )
        conn.commit()
    finally:
        conn.close()

    players = "/players?picture=old_kit"
    assert "data-old-kit-banner" not in env.client.get("/club").text
    assert f'href="/players/{FT_APPLIED}"' not in env.client.get(players).text
    install_club_kit(env)
    page = env.client.get("/club").text
    assert "data-old-kit-banner" in page
    assert "1 club portrait was drawn with older kit info." in page

    r = env.client.post(
        "/club/action",
        data=career_form(cid, action="redraw-old-kit"),
        headers={"Accept": "application/json"},
    )
    assert r.status_code == 200
    assert r.json()["ok"] is True
    assert (
        env.one("SELECT status FROM jobs WHERE unique_id = ? AND status = 'queued'", FT_APPLIED)
        == "queued"
    )
    assert r.json()["summary_counts"]["old_kit"] == 0
    assert "data-old-kit-banner" not in env.client.get("/club").text
    assert f'href="/players/{FT_APPLIED}"' in env.client.get(players).text
    jobs = env.one("SELECT COUNT(*) FROM jobs")
    again = env.client.post(
        "/club/action",
        data=career_form(cid, action="redraw-old-kit"),
        headers={"Accept": "application/json"},
    )
    assert again.json()["message"] == "No old-kit portraits need redrawing."
    assert env.one("SELECT COUNT(*) FROM jobs") == jobs
    env.drain(limit=30)
    assert (
        env.one(
            "SELECT json_extract(render, '$.kit_source') FROM images WHERE unique_id = ? AND is_current = 1",
            FT_APPLIED,
        )
        == "game"
    )
    assert "data-old-kit-banner" not in env.client.get("/club").text
    assert f'href="/players/{FT_APPLIED}"' not in env.client.get(players).text


def test_all_tab_json_updates_follow_filters_across_sections(env: Env) -> None:
    dest = "/club?tab=all&status=unapplied"
    fields = {"career_id": str(env.career_id), "next": dest}
    headers = {"Accept": "application/json"}
    bulk = env.client.post(
        "/club/action",
        data={**fields, "uid": [str(LOAN_PLAYER), str(COACH)], "action": "unapply"},
        headers=headers,
    )
    assert bulk.status_code == 200
    counts = bulk.json()["tab_counts"]
    assert counts["all"] == {"applied": 3, "total": 8}
    assert counts["loans"] == {"applied": 0, "total": 1}
    assert counts["staff"] == {"applied": 1, "total": 3}

    toggle = env.client.post(
        f"/club/player/{YOUTH_PLAYER}/toggle", data={**fields, "mode": "unapply"}, headers=headers
    )
    assert toggle.status_code == 200
    body = toggle.json()
    assert body["tab_counts"]["all"] == {"applied": 2, "total": 8}
    assert body["row_count"] == 6
    assert body["row_html"].strip() == _row(env.client.get(dest).text, YOUTH_PLAYER)
    assert '<span class="tag club-section-tag">Youth</span>' in body["row_html"]
    assert '<span class="tag warn">Unapplied</span>' in body["row_html"]

    reset = env.client.post(
        "/club/action", data={**fields, "uid": str(YOUTH_PLAYER), "action": "auto"}, headers=headers
    )
    assert reset.status_code == 200
    body = reset.json()
    assert body["tab_counts"]["all"] == {"applied": 3, "total": 8}
    assert body["row_html"] is None
    assert body["row_count"] == len(_row_uids(env.client.get(dest).text)) == 5

    applied = env.client.post(
        "/club/action",
        data={**fields, "uid": [str(LOAN_PLAYER), str(COACH)], "action": "apply", "group": "c"},
        headers=headers,
    )
    assert applied.status_code == 200
    assert applied.json()["tab_counts"]["all"] == {"applied": 5, "total": 8}
    page = env.client.get("/club?tab=all&status=applied").text
    for uid in (LOAN_PLAYER, COACH):
        row = _row(page, uid)
        assert '<span class="tag">Manual</span>' in row
        assert 'class="grp grp-c"' in row


def test_all_policy_forms_separate_scopes_and_save_each_section(env: Env) -> None:
    page = env.client.get("/club?tab=all").text
    wide, scoped = _policy_forms(page)
    assert page.index(wide) < page.index('data-club-tab="all"') < page.index(scoped)
    for form in (wide, scoped):
        assert 'action="/club/policy"' in form
        assert f'name="csrf_token" value="{env.client.headers["X-CSRF-Token"]}"' in form
        assert f'name="career_id" value="{env.career_id}"' in form
        assert 'name="next" value="/club?tab=all"' in form
    assert "Club-wide settings" in wide and "Squad settings" in scoped
    assert 'href="/settings/advanced#cutoffs"' in wide
    shared = "facepacks.ignore_at_my_club"
    assert set(re.findall(r'name="original\.([^"]+)"', wide)) == {shared}
    assert f'name="{shared}"' in wide and shared not in scoped
    originals = dict(re.findall(r'name="original\.([^"]+)" value="([^"]*)"', scoped))
    assert originals == {
        "cutoffs.my_club.first_team": "a",
        "cutoffs.my_club.youth": "b",
        "cutoffs.my_club.loans": "b",
        "staff.enabled": "on",
    }
    assert all(f'name="{key}"' in scoped and key not in wide for key in originals)

    posted = {f"original.{key}": value for key, value in originals.items()}
    posted.update({key: "off" if key == "staff.enabled" else "-" for key in originals})
    response = env.client.post(
        "/club/policy",
        data={**posted, "career_id": str(env.career_id), "next": "/club?tab=all"},
        headers={"Accept": "application/json"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["reload"] is True
    counts = body["tab_counts"]
    assert counts["all"] == {"applied": 1, "total": 8}
    assert {
        tab: counts[tab]["applied"] for tab in ("first_team", "youth", "loans", "staff", "alumni")
    } == {"first_team": 0, "youth": 0, "loans": 0, "staff": 1, "alumni": 1}
    assert _row_uids(env.client.get("/club?tab=all&status=applied").text) == [PRESS_OFFICER]
    with closing(env.conn()) as conn:
        saved = load_settings(conn, env.config)
        assert (
            saved.cutoffs.my_club.first_team
            == saved.cutoffs.my_club.youth
            == saved.cutoffs.my_club.loans
            == "-"
        )
        assert saved.staff.enabled is False


@pytest.mark.parametrize(
    ("tab", "section_keys"),
    [
        ("staff", {"staff.enabled", "staff.include_human_manager", "outfits.seasonal"}),
        ("alumni", {"cutoffs.my_club.academy_alumni"}),
    ],
)
def test_staff_and_alumni_policy_forms_only_submit_their_scope(
    env: Env, tab: str, section_keys: set[str]
) -> None:
    page = env.client.get("/club", params={"tab": tab})
    assert page.status_code == 200
    wide, scoped = _policy_forms(page.text)
    for form, keys in ((wide, {"facepacks.ignore_at_my_club"}), (scoped, section_keys)):
        names = set(re.findall(r'\bname="([^"]+)"', form))
        assert names == {"career_id", "csrf_token", "next"} | keys | {f"original.{k}" for k in keys}


def test_redraw_on_all_tab_updates_row_and_counts(env: Env) -> None:
    env.drain(limit=30)
    destination = "/club?tab=all"
    response = env.client.post(
        "/club/action",
        data=career_form(
            str(env.career_id), uid=str(YOUTH_PLAYER), action="new-picture", next=destination
        ),
        headers={"Accept": "application/json"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["state"] == "queued"
    assert body["row_html"].strip() == _row(env.client.get(destination).text, YOUTH_PLAYER)
    assert body["tab_counts"]["all"] == {"applied": 5, "total": 8}
    assert body["summary_counts"]["queued"] == 1
    assert body["summary_counts"]["total"] == 8


def test_policy_persists_with_history_undo_and_no_clobber(env: Env) -> None:
    conn = env.conn()
    try:
        set_overrides(
            conn,
            {"cutoffs.everywhere.a_ca": 150, "cutoffs.my_club.youth": "c"},
            env.config,
        )
        reclassify(conn, env.career_id, load_settings(conn, env.config))
    finally:
        conn.close()

    cid = env.career_field("/club")

    # 1. JSON save on first_team tab: set manual only "-" and ignore_at_my_club = on
    r = env.client.post(
        "/club/policy",
        data={
            "career_id": cid,
            "cutoffs.my_club.first_team": "-",
            "facepacks.ignore_at_my_club": "on",
        },
        headers={"Accept": "application/json"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["changed"] is True
    assert body["reload"] is True
    assert body["tab_counts"]["first_team"] == {"applied": 0, "total": 3}

    conn = env.conn()
    try:
        saved = load_settings(conn, env.config)
        assert saved.cutoffs.my_club.first_team == "-"
        assert saved.facepacks.ignore_at_my_club is True
        # Unrelated settings and other tabs' policies were NOT clobbered.
        assert saved.cutoffs.everywhere["a_ca"] == 150
        assert saved.cutoffs.my_club.youth == "c"
    finally:
        conn.close()

    # Manual-only first team shows Manual only state on /club and selected in /settings/advanced.
    club_page = env.client.get("/club").text
    assert "Manual only" in club_page
    adv = env.client.get("/settings/advanced").text
    assert '<option value="-" selected>Manual only (-)</option>' in adv
    basic = env.client.get("/settings/basic").text
    assert "Manual only (-)" in basic

    # Undo via /settings reverts the /club/policy change.
    undo = env.client.post("/settings", data={"action": "undo"})
    assert undo.status_code == 303
    conn = env.conn()
    try:
        reverted = load_settings(conn, env.config)
        assert reverted.cutoffs.my_club.first_team == "a"
        assert reverted.facepacks.ignore_at_my_club is False
        assert env.one("SELECT group_name FROM players WHERE unique_id = ?", FT_APPLIED) == "a"
    finally:
        conn.close()

    # 2. Form-redirect saves for staff and alumni tabs
    r = env.client.post(
        "/club/policy",
        data={
            "career_id": cid,
            "staff.enabled": "on",
            "staff.include_human_manager": "on",
            "outfits.seasonal": "on",
            "next": "/club?tab=staff",
        },
    )
    assert r.status_code == 303
    assert r.headers["location"].startswith("/club?tab=staff&msg=")
    conn = env.conn()
    try:
        s = load_settings(conn, env.config)
        assert s.staff.enabled is True
        assert s.staff.include_human_manager is True
        assert s.outfits.seasonal is True
        assert env.one("SELECT group_name FROM players WHERE unique_id = ?", HUMAN_MGR) == "a"
    finally:
        conn.close()

    r = env.client.post(
        "/club/policy",
        data={
            "career_id": cid,
            "cutoffs.my_club.academy_alumni": "off",
            "next": "/club?tab=alumni",
        },
    )
    assert r.status_code == 303
    assert r.headers["location"].startswith("/club?tab=alumni&msg=")
    conn = env.conn()
    try:
        s = load_settings(conn, env.config)
        assert s.cutoffs.my_club.academy_alumni is False
        assert env.one("SELECT group_name FROM players WHERE unique_id = ?", ALUMNI_PLAYER) is None
    finally:
        conn.close()


def test_policy_publish_failure_commits_and_wakes_recovery(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kitshot.web.routes import club

    env.drain(limit=30)  # The new policy must withdraw an existing first-team portrait.
    publish = Mock(side_effect=OSError("pack unavailable"))
    monkeypatch.setattr(club, "publish_active", publish)
    wake = Mock()
    monkeypatch.setattr(env.worker, "wake", wake)
    syncer = Mock(spec=SyncService)
    syncer.status.return_value = SyncStatus()
    with client_for(env.config, env.db_path, env.worker, syncer=syncer) as client:
        data = {"career_id": env.career_field("/club"), "cutoffs.my_club.first_team": "-"}
        headers = {"Accept": "application/json"}
        failed = client.post("/club/policy", data=data, headers=headers)
        assert failed.status_code == 500
        payload = failed.json()
        assert payload["ok"] is False and payload["changed"] is True
        assert payload["error"].startswith("Publishing failed:")
        with closing(env.conn()) as conn:
            assert load_settings(conn, env.config).cutoffs.my_club.first_team == "-"
            assert publication.pending(conn)
        publish.assert_called_once()
        syncer.recover_if_pending.assert_called_once_with()
        wake.assert_called_once_with()

        # Reposting the committed setting causes no further publication or wake.
        repeat = client.post("/club/policy", data=data, headers=headers)
        assert repeat.status_code == 200
        assert repeat.json()["ok"] is True and repeat.json()["changed"] is False
        publish.assert_called_once()
        syncer.recover_if_pending.assert_called_once_with()
        wake.assert_called_once_with()


def test_csrf_rejection_and_career_mismatch(env: Env) -> None:
    cid = env.career_field("/club")

    # Missing or wrong CSRF token -> 403 on all three POST endpoints
    saved_token = env.client.headers.pop("X-CSRF-Token")
    try:
        for path, data in (
            (f"/club/player/{FT_APPLIED}/toggle", {"career_id": cid, "mode": "unapply"}),
            ("/club/action", {"career_id": cid, "action": "unapply", "uid": str(FT_APPLIED)}),
            ("/club/policy", {"career_id": cid, "cutoffs.my_club.first_team": "-"}),
        ):
            assert env.client.post(path, data=data).status_code == 403
            assert (
                env.client.post(
                    path, data=data, headers={"X-CSRF-Token": "wrong", "Origin": BASE}
                ).status_code
                == 403
            )
    finally:
        env.client.headers["X-CSRF-Token"] = saved_token

    # Switch active career so the previously captured career_id is stale.
    conn = env.conn()
    try:
        run_sync(
            conn,
            club_snapshot(career="two", file_name="two.fm"),
            env.settings,
            save_file="two.fm",
            save_mtime=1_800_000_000.0,
        )
        new_career = load_career(conn)
        assert new_career is not None and str(new_career.id) != cid
    finally:
        conn.close()

    # Stale career_id -> 409 JSON and 303 err redirect on toggle, bulk action, and policy,
    # touching neither career nor settings.
    for path, data in (
        (f"/club/player/{FT_APPLIED}/toggle", {"career_id": cid, "mode": "unapply"}),
        ("/club/action", {"career_id": cid, "action": "unapply", "uid": str(FT_APPLIED)}),
        ("/club/policy", {"career_id": cid, "cutoffs.my_club.first_team": "-"}),
    ):
        r_json = env.client.post(path, data=data, headers={"Accept": "application/json"})
        assert r_json.status_code == 409
        assert r_json.json()["ok"] is False

        r_form = env.client.post(path, data=data)
        assert r_form.status_code == 303
        assert "&err=" in r_form.headers["location"] or "?err=" in r_form.headers["location"]

    conn = env.conn()
    try:
        pins = [
            r[0] for r in conn.execute("SELECT pin FROM players WHERE unique_id = ?", (FT_APPLIED,))
        ]
        assert pins == [None, None]
        assert load_settings(conn, env.config).cutoffs.my_club.first_team == "a"
    finally:
        conn.close()


def test_en_and_ko_locales_render_club_and_settings_without_missing_keys(env: Env) -> None:
    # Switch first_team to "-" so Manual only text appears too.
    cid = env.career_field("/club")
    assert (
        env.client.post(
            "/club/policy",
            data={"career_id": cid, "cutoffs.my_club.first_team": "-"},
            headers={"Accept": "application/json"},
        ).status_code
        == 200
    )

    raw_key = re.compile(r"\b(?:club|settings|why|msg)\.[a-z0-9_]+\.[a-z0-9_]+")
    for headers, first_team_heading, expected_manual, expected_all, squad_heading in (
        ({}, "Section settings · First Team", "Manual only (-)", "All", "Squad settings"),
        (KOREAN_WINDOWS, "1군 설정", "선택한 선수만 (-)", "전체", "선수단별 설정"),
    ):
        for tab in ("all", "first_team", "youth", "loans", "staff", "alumni"):
            page = env.client.get(f"/club?tab={tab}", headers=headers)
            assert page.status_code == 200, tab
            assert not raw_key.search(page.text), f"raw key in /club?tab={tab}"
            assert f'data-club-tab="all">{expected_all} ' in page.text
            if tab == "all":
                assert f'id="club-section-settings">{squad_heading}</strong>' in page.text
            if tab == "first_team":
                assert f'id="club-section-settings">{first_team_heading}</strong>' in page.text
                assert expected_manual in page.text

        for url in ("/settings", "/settings/basic", "/settings/advanced"):
            spage = env.client.get(url, headers=headers)
            assert spage.status_code == 200, url
            assert expected_manual in spage.text
            assert not raw_key.search(spage.text), f"raw key in {url}"


def test_policy_guard_rechecks_career_after_form_validation(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A sync can win the SQLite lock after the HTTP handler validates its form.
    from kitshot.web.routes import club

    save = club.settings_history.save

    def switch_then_save(conn, changes, **kwargs):
        other = env.conn()
        try:
            run_sync(
                other,
                club_snapshot(career="two", file_name="two.fm"),
                env.settings,
                save_file="two.fm",
                save_mtime=1_800_000_000.0,
            )
        finally:
            other.close()
        return save(conn, changes, **kwargs)

    monkeypatch.setattr(club.settings_history, "save", switch_then_save)
    response = env.client.post(
        "/club/policy",
        data={"career_id": str(env.career_id), "cutoffs.my_club.first_team": "-"},
        headers={"Accept": "application/json"},
    )
    assert response.status_code == 409
    assert response.json()["ok"] is False
    assert env.one("SELECT COUNT(*) FROM settings_history") == 0
    assert (
        env.one("SELECT COUNT(*) FROM players WHERE unique_id = ? AND group_name = 'a'", FT_APPLIED)
        == 2
    )


def test_native_policy_form_from_old_tab_preserves_other_edits(env: Env) -> None:
    shared = "facepacks.ignore_at_my_club"
    original = f"original.{shared}"
    assert (
        env.client.post(
            "/club/policy", data={"career_id": str(env.career_id), shared: "on", original: "off"}
        ).status_code
        == 303
    )
    assert (
        env.client.post(
            "/club/policy",
            data={
                "career_id": str(env.career_id),
                shared: "off",
                original: "off",
                "cutoffs.my_club.youth": "-",
                "original.cutoffs.my_club.youth": "b",
            },
        ).status_code
        == 303
    )
    conn = env.conn()
    try:
        saved = load_settings(conn, env.config)
        assert saved.facepacks.ignore_at_my_club
        assert saved.cutoffs.my_club.youth == "-"
    finally:
        conn.close()


def test_row_responses_follow_filters_and_reflect_quick_actions(env: Env) -> None:
    env.drain(limit=30)
    cid = str(env.career_id)
    data = {"career_id": cid, "uid": str(FT_APPLIED), "next": "/club?status=applied"}
    headers = {"Accept": "application/json"}
    flagged = env.client.post("/club/action", data={**data, "action": "flag"}, headers=headers)
    assert flagged.status_code == 200
    assert flagged.json()["state"] == "flagged"
    assert f'name="uid" value="{FT_APPLIED}"' in flagged.json()["row_html"]
    assert flagged.json()["row_count"] == 1
    off = env.client.post(
        f"/club/player/{FT_APPLIED}/toggle", data={**data, "mode": "unapply"}, headers=headers
    )
    assert off.status_code == 200
    assert off.json()["row_html"] is None
    assert off.json()["row_count"] == 0
    assert off.json()["summary_counts"]["review"] == 0
    stale_flag = env.client.post("/club/action", data={**data, "action": "flag"}, headers=headers)
    assert stale_flag.status_code == 400


def test_manual_policy_withdraws_pack_and_history_restores_it(env: Env) -> None:
    install_club_kit(env)
    env.drain(limit=30)
    uid = FT_APPLIED
    pack = env.settings.paths.fm_user_dir / "graphics" / "kitshot" / env.career_key
    png = pack / f"{uid}.png"
    xml = pack / "config.xml"

    def assert_published(expected: bool) -> None:
        assert png.is_file() is expected
        mappings = xml.read_text(encoding="utf-8")
        for alias in (str(uid), f"r-{uid}"):
            assert (f"person/{alias}/portrait" in mappings) is expected

    assert_published(True)
    conn = env.conn()
    try:
        conn.execute(
            "UPDATE images SET render = ? WHERE unique_id = ? AND is_current = 1",
            (json.dumps({"kit_source": "fallback"}), uid),
        )
    finally:
        conn.close()
    initial_images = env.one("SELECT COUNT(*) FROM images WHERE unique_id = ?", uid)
    response = env.client.post(
        "/club/policy",
        data={
            "career_id": str(env.career_id),
            "cutoffs.my_club.first_team": "-",
        },
        headers={"Accept": "application/json"},
    )
    assert response.status_code == 200
    assert response.json()["tab_counts"]["first_team"] == {"applied": 0, "total": 3}
    assert_published(False)
    assert uid not in _row_uids(env.client.get("/club?status=old_kit").text)
    redraw = env.client.post(
        "/club/action",
        data=career_form(str(env.career_id), action="redraw-old-kit"),
        headers={"Accept": "application/json"},
    )
    assert redraw.json()["ok"]
    assert not env.one(
        "SELECT COUNT(*) FROM jobs WHERE unique_id = ? AND status IN ('queued', 'running')", uid
    )

    # Undo/redo use the same CPU-only publication recovery service as desktop Settings.
    def no_save_read():
        raise AssertionError("pack reconciliation should not load a save")

    syncer = SyncService(env.settings.paths.db_path, no_save_read, defaults_path=env.config)
    with client_for(env.config, env.db_path, syncer=syncer, token_path=None) as client:
        token = form_token(client)
        for action, expected in (("undo", True), ("redo", False)):
            assert (
                client.post("/settings", data={"action": action, "csrf_token": token}).status_code
                == 303
            )
            syncer.join(5)
            assert_published(expected)
    assert env.one("SELECT COUNT(*) FROM images WHERE unique_id = ?", uid) == initial_images


# --- My Club kit editor (FEAT-019) -------------------------------------------------------------

SASH_FORM = {
    "home.pattern": "sash",
    "home.shirt1": "purple",
    "home.shirt2": "yellow",
    "home.trim": "white",
    "home.shorts": "black",
    "gk.pattern": "plain",
    "gk.shirt1": "orange",
    "gk.gloves": "white",
}


def _save_kit(env: Env, fields: dict[str, str], action: str = "save"):
    return env.client.post(
        "/club/kit",
        data={"career_id": str(env.career_id), "next": "/club", "action": action, **fields},
        headers={"Accept": "application/json"},
    )


def _custom_kits(env: Env) -> Path:
    return env.settings.paths.data_dir / "custom-kits.json"


def test_kit_editor_submits_once_per_action() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is needed to exercise browser JavaScript")
    run_quiet(
        [
            node,
            Path(__file__).with_name("club_kit_editor.cjs"),
            ROOT / "src/kitshot/web/static/app-club.js",
        ],
        check=True,
        timeout=15,
    )


def test_club_page_renders_the_kit_editor_and_previews(env: Env) -> None:
    page = env.client.get("/club").text
    form = re.search(r"<form method=\"post\" action=\"/club/kit\".*?</form>", page, re.DOTALL)
    assert form is not None
    editor = form[0]
    for part in ("home", "gk"):
        assert f'data-kit-preview="{part}"' in editor
        assert '<svg class="kit-preview"' in editor
        assert f'name="{part}.pattern"' in editor
        for n in (1, 2, 3):
            assert f'name="{part}.shirt{n}"' in editor
        assert f'name="{part}.trim"' in editor
    assert 'name="home.shorts"' in editor and 'name="gk.gloves"' in editor
    assert 'name="home.gloves"' not in editor and 'name="gk.shorts"' not in editor
    counts = json.loads(unescape(re.search(r'data-kit-counts="([^"]*)"', editor)[1]))
    assert counts["sash"] == [2, 3] and counts["plain"] == [1, 1] and counts["hoops"] == [2, 2]
    assert (
        'value="mixed"' not in re.search(r'name="home.pattern".*?</select>', editor, re.DOTALL)[0]
    )
    assert 'value="reset"' not in editor  # nothing to reset yet
    assert 'data-kit-source="custom"' not in page


def test_saving_and_resetting_the_kit_flags_old_portraits_without_queueing(env: Env) -> None:
    install_club_kit(env)  # FM27's database gives My Club a plain white shirt
    env.drain(limit=30)
    drawn = env.one(
        "SELECT COUNT(*) FROM images WHERE career_id = ? AND is_current = 1", env.career_id
    )
    assert drawn > 0
    assert "data-old-kit-banner" not in env.client.get("/club").text
    jobs = env.one("SELECT COUNT(*) FROM jobs")

    reply = _save_kit(env, SASH_FORM)
    assert reply.status_code == 200, reply.text
    body = reply.json()
    assert body["ok"] and body["reload"]
    assert body["message"].startswith("Saved My Club's kit.")
    assert body["kit"]["source"] == "custom" and body["kit"]["home_pattern"] == "sash"
    assert env.one("SELECT COUNT(*) FROM jobs") == jobs  # nothing queued by itself
    stored = json.loads(_custom_kits(env).read_text(encoding="utf-8"))
    assert stored["clubs"][str(MY_CLUB)]["home"] == {
        "shirt": ["purple", "yellow"],
        "pattern": "sash",
        "trim": "white",
        "shorts": "black",
    }
    old = body["summary_counts"]["old_kit"]
    assert old > 0
    page = env.client.get("/club").text
    assert 'data-kit-source="custom"' in page and "My Club kit" in page
    assert 'value="reset"' in page
    assert "data-old-kit-banner" in page
    assert _save_kit(env, SASH_FORM).json()["message"] == "The kit is unchanged."

    # Redraw: the new pictures wear the custom kit in their prompts and leave Old kit.
    redraw = env.client.post(
        "/club/action",
        data={"career_id": str(env.career_id), "action": "redraw-old-kit"},
        headers={"Accept": "application/json"},
    )
    assert redraw.json()["ok"]
    env.drain(limit=60)
    assert env.client.get("/club?status=old_kit").text.count("data-club-row ") == 0
    assert "data-old-kit-banner" not in env.client.get("/club").text
    prompt = env.one("SELECT prompt FROM images WHERE unique_id = ? AND is_current = 1", FT_APPLIED)
    assert "purple" in prompt and "sash" in prompt
    assert (
        env.one(
            "SELECT json_extract(render, '$.kit_source') || ' ' || json_extract(render, '$.kit_signature')"
            " FROM images WHERE unique_id = ? AND is_current = 1",
            FT_APPLIED,
        )
        == "custom home|purple+yellow|sash|trim=white|shorts=black"
    )
    assert "(My Club kit)" in env.client.get(f"/players/{FT_APPLIED}").text

    # Editing the custom kit again flags them once more; still nothing is queued.
    jobs = env.one("SELECT COUNT(*) FROM jobs")
    edited = _save_kit(env, {**SASH_FORM, "home.trim": ""}).json()
    assert edited["ok"] and edited["summary_counts"]["old_kit"] == old
    assert env.one("SELECT COUNT(*) FROM jobs") == jobs

    # Reset: back to FM27's kit; pictures drawn in the custom kit are old again.
    reset = _save_kit(env, {}, action="reset").json()
    assert reset["ok"] and reset["message"] == "My Club's kit is automatic again."
    assert reset["kit"]["source"] == "game_db"
    assert reset["summary_counts"]["old_kit"] == old
    assert env.one("SELECT COUNT(*) FROM jobs") == jobs
    assert not _custom_kits(env).exists()
    assert _save_kit(env, {}, action="reset").json()["message"] == "The kit is unchanged."
    page = env.client.get("/club").text
    assert 'data-kit-source="game_db"' in page and 'value="reset"' not in page


def test_only_the_changed_kit_marks_its_pictures_old(env: Env) -> None:
    _save_kit(env, SASH_FORM)
    env.drain(limit=30)
    assert "data-old-kit-banner" not in env.client.get("/club").text
    assert (
        env.one(
            "SELECT COUNT(*) FROM images WHERE is_current = 1"
            " AND json_extract(render, '$.kit_source') = 'custom'"
        )
        > 0
    )
    # No goalkeeper in this squad: a goalkeeper-only change leaves every portrait current.
    reply = _save_kit(env, {**SASH_FORM, "gk.shirt1": "green"}).json()
    assert reply["ok"] and reply["summary_counts"]["old_kit"] == 0
    reply = _save_kit(env, {**SASH_FORM, "home.shorts": ""}).json()
    assert reply["summary_counts"]["old_kit"] > 0


@pytest.mark.parametrize(
    ("fields", "problem"),
    [
        ({"home.shirt2": ""}, "this pattern needs a different number of shirt colours."),
        ({"home.shirt2": "purple"}, "each shirt colour can be chosen only once."),
        ({"home.shirt1": "rainbow"}, "choose colours from the list."),
        ({"home.pattern": "zigzag"}, "choose a pattern from the list."),
        ({"gk.pattern": "hoops"}, "this pattern needs a different number of shirt colours."),
    ],
)
def test_bad_kits_are_refused_and_keep_the_saved_kit(
    env: Env, fields: dict[str, str], problem: str
) -> None:
    assert _save_kit(env, SASH_FORM).status_code == 200
    before = _custom_kits(env).read_bytes()
    jobs = env.one("SELECT COUNT(*) FROM jobs")
    reply = _save_kit(env, {**SASH_FORM, **fields})
    assert reply.status_code == 400
    kit = "GK" if any(k.startswith("gk.") for k in fields) else "Home"
    assert reply.json()["error"] == f"The {kit} kit was not saved: {problem}"
    assert _custom_kits(env).read_bytes() == before
    assert env.one("SELECT COUNT(*) FROM jobs") == jobs


def test_kit_actions_require_a_managed_club(env: Env) -> None:
    with closing(env.conn()) as conn:
        conn.execute("UPDATE careers SET managed_club_id = NULL WHERE id = ?", (env.career_id,))
    for action in ("save", "reset"):
        response = _save_kit(env, SASH_FORM, action)
        assert response.status_code == 400
        assert response.json() == {"ok": False, "error": "This career has no managed club."}
    assert not _custom_kits(env).exists()


def test_kit_form_without_javascript_redirects_with_a_message(env: Env) -> None:
    reply = env.client.post(
        "/club/kit",
        data={"career_id": str(env.career_id), "next": "/club", "action": "save", **SASH_FORM},
        follow_redirects=False,
    )
    assert reply.status_code == 303
    assert reply.headers["location"].startswith("/club?msg=")
    bad = env.client.post(
        "/club/kit",
        data={"career_id": str(env.career_id), "next": "/club", **SASH_FORM, "home.shirt2": ""},
        follow_redirects=False,
    )
    assert bad.status_code == 303 and bad.headers["location"].startswith("/club?err=")


def test_the_kit_editor_is_translated(env: Env) -> None:
    page = env.client.get("/club", headers=KOREAN_WINDOWS).text
    assert "유니폼 편집" in page and "유니폼 저장" in page
    reply = env.client.post(
        "/club/kit",
        data={"career_id": str(env.career_id), "next": "/club", **SASH_FORM, "home.shirt2": ""},
        headers={**KOREAN_WINDOWS, "Accept": "application/json"},
    )
    assert reply.status_code == 400
    assert reply.json()["error"].startswith("홈 유니폼을 저장하지 않았습니다")


def test_club_policy_leaves_the_all_club_photo_override_alone(env: Env) -> None:
    """BUG-020: My club keeps its own switch; the all-club one is noted and only set in
    Settings, so a club policy save never changes it."""
    from kitshot.persistence.settings import set_overrides

    shared = "facepacks.ignore_at_my_club"
    note = "Existing photos are ignored at every club"
    assert note not in env.client.get("/club").text
    conn = env.conn()
    try:
        set_overrides(conn, {"facepacks.ignore_everywhere": True}, env.config)
    finally:
        conn.close()
    page = env.client.get("/club").text
    assert note in page and f'name="{shared}"' in page
    response = env.client.post(
        "/club/policy",
        data={
            "career_id": str(env.career_id),
            shared: "on",
            f"original.{shared}": "off",
            "facepacks.ignore_everywhere": "off",
        },
    )
    assert response.status_code == 303
    conn = env.conn()
    try:
        saved = load_settings(conn, env.config)
        assert saved.facepacks.ignore_at_my_club is True
        assert saved.facepacks.ignore_everywhere is True
    finally:
        conn.close()


@pytest.mark.parametrize(
    ("headers", "age_label"), [({"Accept-Language": "en"}, "Age"), (KOREAN_WINDOWS, "나이")]
)
def test_template_modes_match_club_page_fragment_and_direct_row(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, headers, age_label
) -> None:
    from fastapi.testclient import TestClient
    from support.web import response_form_token

    from kitshot.web import presentation
    from kitshot.web.app import AppContext, create_app

    with closing(env.conn()) as conn:
        set_overrides(conn, {"display.hide_abilities": True}, env.config)
        conn.execute("UPDATE players SET name = ? WHERE unique_id = ?", ("<Captain>", FT_APPLIED))
    monkeypatch.setattr(presentation, "PROJECT_ROOT", tmp_path)
    monkeypatch.delenv("KITSHOT_TEMPLATE_RELOAD", raising=False)
    ctx = AppContext(env.db_path, env.config)
    results = []
    tokens = []
    namespaces = []
    for development in (False, True):
        if development:
            (tmp_path / ".git").mkdir()
        with TestClient(create_app(ctx), base_url=BASE, headers=headers) as client:
            page = client.get("/club")
            token = response_form_token(page)
            template_env = page.template.environment
            assert template_env.auto_reload is development
            row = template_env.get_template("_club_row.html").render(
                page.context,
                r=next(r for r in page.context["rows"] if r["unique_id"] == FT_APPLIED),
            )
            assert (
                "&lt;Captain&gt;" in page.text
                and "&lt;Captain&gt;" in row
                and "<Captain>" not in row
            )
            assert age_label in row and not re.search(r"<span>(?:CA|PA) \d+</span>", row)
            fragment = client.get("/status")
            assert fragment.status_code == 200 and fragment.text.strip()
            namespace = re.search(r'data-portrait-instance="([^"]+)"', page.text)[1]
            assert (
                client.get("/events?mode=club&once=1").json()["club"]["portrait_instance"]
                == namespace
            )
            results.append(
                tuple(
                    html.replace(token, "APP_TOKEN").replace(namespace, "APP_INSTANCE")
                    for html in (page.text, fragment.text, row)
                )
            )
            assert namespace not in namespaces
            namespaces.append(namespace)
            if tokens:
                assert token != tokens[0]
                assert (
                    client.post("/settings/save", data={"csrf_token": tokens[0]}).status_code == 403
                )
            assert client.post(
                "/settings/save", data={"csrf_token": token, "display.hide_abilities": "on"}
            ).json()["ok"]
            tokens.append(token)
    assert results[0] == results[1]


@dataclass
class NativeForm:
    action: str
    inputs: dict[str, str]


class RowControls(HTMLParser):
    """Collect the successful fields of the form that owns each submit button."""

    def __init__(self, html: str) -> None:
        super().__init__()
        self.owners: dict[str, NativeForm] = {}
        self.buttons: dict[str, tuple[dict, NativeForm | None]] = {}
        self.ids: set[str] = set()
        self.counts: Counter[str] = Counter()
        self.current: NativeForm | None = None
        self.feed(html)
        assert self.current is None

    def handle_starttag(self, tag, attrs):
        attr = dict(attrs)
        self.counts[tag] += 1
        if "id" in attr:
            assert attr["id"] not in self.ids
            self.ids.add(attr["id"])
        if tag == "form":
            assert self.current is None, "nested row form"
            assert attr["method"] == "post"
            self.current = NativeForm(attr["action"], {})
            if "id" in attr:
                self.owners[attr["id"]] = self.current
        elif tag == "input":
            if attr["type"] == "checkbox":
                assert attr["form"] == "club-bulk"
            else:
                assert self.current and attr["type"] == "hidden"
                assert attr["name"] not in self.current.inputs
                self.current.inputs[attr["name"]] = attr["value"]
        elif tag == "button" and "data-club-action" in attr:
            key = attr["data-club-action"]
            assert key not in self.buttons and attr["type"] == "submit"
            self.buttons[key] = (attr, self.current)

    def handle_endtag(self, tag):
        if tag == "form":
            assert self.current
            self.current = None

    def native_post(self, key):
        button, parent = self.buttons[key]
        assert "disabled" not in button and "hidden" not in button
        form = self.owners[button["form"]] if "form" in button else parent
        assert form and button["name"] not in form.inputs
        return form.action, form.inputs | {button["name"]: button["value"]}

    def available(self) -> set[str]:
        return {
            k for k, (a, _) in self.buttons.items() if "disabled" not in a and "hidden" not in a
        }


def test_submit_rendered_toggle_again_after_policy_and_filtered_replacements(env: Env) -> None:
    route = "/club?tab=all"
    uid = FT_APPLIED
    html = env.client.get(route).text
    token = env.client.headers.pop("X-CSRF-Token")
    headers = {"Accept": "application/json"}

    def submit_toggle(row, mode, *, ajax=True, expected_next=route):
        assert _row_uids(row) == [uid]
        assert f'value="{uid}" form="club-bulk"' in row
        controls = RowControls(row)
        path, fields = controls.native_post("toggle")
        assert path == f"/club/player/{uid}/toggle"
        assert fields == {
            "csrf_token": token,
            "career_id": str(env.career_id),
            "mode": mode,
            "next": expected_next,
        }
        attr = controls.buttons["toggle"][0]
        assert attr["role"] == "switch" and attr["aria-checked"] == (
            "true" if mode == "unapply" else "false"
        )
        return env.client.post(path, data=fields, headers=headers if ajax else {})

    first = submit_toggle(_row(html, uid), "unapply")
    assert first.status_code == 200
    unapplied = first.json()
    assert not unapplied["applied"]
    # The section policy can change before the next toggle reads its rendered mode.
    _, policy = _policy_forms(html)
    setting = "cutoffs.my_club.first_team"
    assert f'name="original.{setting}" value="a"' in policy
    saved = env.client.post(
        "/club/policy",
        data={
            "csrf_token": token,
            "career_id": env.career_id,
            "next": route,
            setting: "b",
            "original." + setting: "a",
        },
        headers=headers,
    )
    assert saved.status_code == 200 and saved.json()["ok"]
    second = submit_toggle(unapplied["row_html"], "apply")
    assert second.status_code == 200
    applied = second.json()
    assert applied["applied"] and applied["group"] == "b"
    fresh = env.client.get(route).text
    assert _row(fresh, uid) == applied["row_html"].strip()
    counts = _tab_counts(fresh)
    assert {k: (v["applied"], v["total"]) for k, v in applied["tab_counts"].items()} == counts

    filtered = "/club?tab=all&status=applied"
    removed = submit_toggle(
        _row(env.client.get(filtered).text, uid), "unapply", expected_next=filtered
    )
    assert removed.status_code == 200 and removed.json()["row_html"] is None
    assert uid not in _row_uids(env.client.get(filtered).text)
    native = submit_toggle(_row(env.client.get(route).text, uid), "apply", ajax=False)
    assert native.status_code == 303 and native.headers["location"].startswith("/club?")
    assert uid in _row_uids(env.client.get(filtered).text)


ROW_ACTIONS = ("toggle", "auto", "group-a", "group-b", "group-c", "new-picture", "new-face", "flag")


@pytest.fixture
def club_http(env: Env) -> Iterator[httpx.Client]:
    from kitshot.web.app import AppContext, create_app

    server = ServerThread(
        create_app(AppContext(env.db_path, env.config, env.worker)), "127.0.0.1", 0
    )
    server.start()
    try:
        port = server.server.servers[0].sockets[0].getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False) as client:
            yield client
    finally:
        server.stop()


def test_compact_native_buttons_target_one_member(env: Env, club_http: httpx.Client) -> None:
    """Exercise each real button with only the activated submitter, including external Reset."""
    uid = FT_APPLIED
    route = "/club?tab=all&origin=existing"
    toggle = f"/club/player/{uid}/toggle"
    token = response_form_token(club_http.get(route))
    env.drain(limit=30)

    def row():
        return RowControls(_row(club_http.get(f"{route}&actions={uid}").text, uid))

    def send(action):
        path, fields = row().native_post(action)
        assert fields["next"] == route and fields["csrf_token"] == token
        assert fields["career_id"] == str(env.career_id)
        if action in ("new-picture", "new-face", "flag"):
            assert path == "/club/action" and fields["uid"] == str(uid)
            assert fields["action"] == action and "mode" not in fields and "group" not in fields
        else:
            assert path == toggle and "uid" not in fields and "action" not in fields
            if action.startswith("group-"):
                assert (fields["mode"], fields["group"]) == ("apply", action[-1])
            else:
                assert "group" not in fields
        response = club_http.post(path, data=fields)
        assert response.status_code == 303 and response.headers["location"].startswith(
            route + "&msg="
        )
        assert env.one("SELECT pin FROM players WHERE unique_id=?", FT_UNAPPLIED) == "never"

    assert row().available() == set(ROW_ACTIONS) - {"auto"}
    for group in "abc":
        send("group-" + group)
        assert env.one("SELECT pin FROM players WHERE unique_id=?", uid) == group
    assert row().available() == set(ROW_ACTIONS)
    send("auto")
    assert env.one("SELECT pin FROM players WHERE unique_id=?", uid) is None
    send("toggle")
    assert row().available() == {"toggle", "auto", "group-a", "group-b", "group-c"}
    assert env.one("SELECT pin FROM players WHERE unique_id=?", uid) == "never"
    send("toggle")
    assert env.one("SELECT pin FROM players WHERE unique_id=?", uid) == "a"
    for action, kind in (("new-picture", "redraw"), ("new-face", "reroll")):
        send(action)
        assert env.one("SELECT kind FROM jobs WHERE unique_id=? AND status='queued'", uid) == kind
        env.drain(limit=30)
    send("flag")
    assert "flag" not in row().available()
    assert env.one("SELECT flagged_at FROM images WHERE unique_id=? AND is_current=1", uid)

    # Missing CSRF and the wrong career cannot change this player's pin.
    path, fields = row().native_post("group-c")
    assert (
        club_http.post(
            path, data={k: v for k, v in fields.items() if k != "csrf_token"}
        ).status_code
        == 403
    )
    stale = club_http.post(
        path, data=fields | {"career_id": "999"}, headers={"Accept": "application/json"}
    )
    assert stale.status_code == 409 and not stale.json()["ok"]
    assert env.one("SELECT pin FROM players WHERE unique_id=?", uid) == "a"


@pytest.mark.parametrize("size", [25, 60, 120, 240])
def test_applied_rows_mount_only_one_secondary_editor(env: Env, size: int, monkeypatch) -> None:
    monkeypatch.setenv("KITSHOT_TEMPLATE_RELOAD", "1")
    with client_for(env.config, env.db_path, env.worker) as client:
        page = client.get("/club?tab=all", headers={"Accept-Language": "en"})
        templates = page.template.environment
        assert templates.auto_reload
        original = next(r for r in page.context["rows"] if r["unique_id"] == FT_APPLIED)
        row = dict(
            original,
            applied=True,
            pin="a",
            image_id=1,
            custom_portrait=False,
            job_status=None,
            flagged=False,
            group_name="a",
            state="published",
            state_label="Published",
            secondary_actions=list(ROW_ACTIONS[1:]),
        )
        context = {**page.context, "csrf_token": "fixture-token", "here": "/club?tab=all"}
        template = templates.get_template("_club_row.html")
        ids, counts, total_bytes, expanded_bytes = set(), Counter(), 0, 0
        expanded_counts = Counter()
        for i in range(size):
            uid = 2000 + i
            member = {**row, "unique_id": uid, "name": f"Player {i}"}
            html = template.render(context, r=member)
            controls = RowControls(html)
            assert ids.isdisjoint(controls.ids)
            ids.update(controls.ids)
            counts.update(controls.counts)
            total_bytes += len(html.encode())
            assert controls.available() == {"toggle"}
            assert "data-club-editor" not in html
            assert "data-club-disclosure" in html
            expanded = template.render(context, r=member, expanded_uid=uid)
            expanded_bytes += len(expanded.encode())
            active = RowControls(expanded)
            expanded_counts.update(active.counts)
            assert active.available() == set(ROW_ACTIONS)
            for action in ROW_ACTIONS:
                path, data = active.native_post(action)
                assert data["csrf_token"] == "fixture-token" and data["next"] == "/club?tab=all"
                if action in ("new-picture", "new-face", "flag"):
                    assert path == "/club/action" and data["uid"] == str(uid)
                else:
                    assert path == f"/club/player/{uid}/toggle" and "uid" not in data
        assert counts["form"] == size < expanded_counts["form"] == 3 * size
        assert sum(counts.values()) < sum(expanded_counts.values())
        assert total_bytes < expanded_bytes


def test_lazy_actions_respect_membership_and_rendered_career(env: Env) -> None:
    base = "/club?tab=all&q=Alpha"
    headers = {"Accept": "application/json"}
    closed = env.client.get(base).text
    assert "data-club-editor" not in closed
    for uid in (FT_APPLIED, FT_PHOTO, 99999):
        result = env.client.get(f"{base}&actions={uid}", headers=headers).json()
        assert result["career_id"] == env.career_id and result["uid"] == uid
        native = env.client.get(f"{base}&actions={uid}").text
        if uid == FT_APPLIED:
            assert native.count("data-club-editor") == 1
            assert result["html"].strip() in native
            assert "data-club-action" in result["html"]
        else:
            assert result["html"] is None
            assert "data-club-editor" not in native
    assert env.client.get(f"{base}&actions=invalid", headers=headers).json()["html"] is None


def test_rendered_button_owners_on_each_roster_tab(env: Env) -> None:
    for tab in ("all", "first_team", "youth", "loans", "staff", "alumni"):
        route = "/club?tab=" + tab
        html = env.client.get(route).text
        uids = _row_uids(html)
        assert uids, tab
        for uid in uids:
            controls = RowControls(_row(env.client.get(f"{route}&actions={uid}").text, uid))
            for action in controls.available():
                target, fields = controls.native_post(action)
                assert fields["next"] == route
                if target == "/club/action":
                    assert fields["uid"] == str(uid)
                else:
                    assert target == f"/club/player/{uid}/toggle" and "uid" not in fields
