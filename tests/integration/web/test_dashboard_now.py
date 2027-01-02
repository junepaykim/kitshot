"""The dashboard says what the worker is doing and when the queue will be done (Phase 12c)."""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from html import unescape
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import pytest
from factories import ABROAD, NEWGEN, RIVAL, player, snapshot
from fastapi.testclient import TestClient
from PIL import Image
from support.web import (
    KOREAN_WINDOWS,
    StubWorker,
    client_for,
    fake_worker,
    post_player_action,
    synced,
)

from kitshot.core.job_records import Job
from kitshot.i18n import Translator
from kitshot.persistence import db, publication
from kitshot.persistence.settings import load_settings
from kitshot.pipeline.sync import run_sync
from kitshot.runtime.contracts import SyncControl, SyncStatus, WorkerStatus
from kitshot.runtime.worker_service import WorkerService
from kitshot.web.messages import clock, duration, worker_sentence
from kitshot.web.routes import dashboard

MINE = [1001, 1002, 1003]  # my club: group A
KIDS = [NEWGEN + 2 * i for i in range(1, 7)]  # rivals in my league, CA 90, PA 152: group B


def world() -> list:
    return [player(uid, name=f"Mine {i}", age=20 + i) for i, uid in enumerate(MINE)] + [
        player(uid, name=f"Kid {i}", ca=90, pa=152, club_id=RIVAL) for i, uid in enumerate(KIDS)
    ]


@dataclass
class Env:
    config: Path
    db_path: Path

    def times(self, group: str, seconds: float) -> None:
        """Every picture of a group took this long to draw."""
        conn = db.connect(self.db_path)
        conn.execute(
            "UPDATE images SET render = json_set(render, '$.seconds', ?) WHERE group_name = ?",
            (seconds, group),
        )
        conn.close()


@pytest.fixture
def env(config_file: Path) -> Env:
    # The synced-career fixtures represent a valid synthetic FM user folder.
    folder = load_settings(defaults_path=config_file).paths.fm_user_dir
    assert folder is not None
    folder.mkdir(exist_ok=True)
    return Env(config_file, synced(config_file, world()))


@pytest.fixture
def drawn_worker(env: Env) -> WorkerService:
    """The three at my club and three kids drawn; three kids still queued."""
    worker = fake_worker(env.config, env.db_path)
    for _ in range(6):
        assert worker.step() == 0.0
    env.times("a", 20.0)
    env.times("b", 7.0)
    return worker


@pytest.fixture
def drawn(env: Env, drawn_worker: WorkerService) -> Iterator[TestClient]:
    client = client_for(env.config, env.db_path, drawn_worker)
    yield client
    client.close()


def test_the_pictures_just_drawn_show_newest_first(drawn: TestClient) -> None:
    page = drawn.get("/").text
    assert "Latest pictures" in page
    wall = page[page.index("Latest pictures") :]
    names = re.findall(r'<a class="thumb-name" href="/players/\d+">([^<]+)</a>', wall)
    assert names[:3] == ["Kid 2", "Kid 1", "Kid 0"]  # my club was drawn first
    assert sorted(names[3:]) == ["Mine 0", "Mine 1", "Mine 2"]
    first = re.search(
        r'<img src="(/pictures/\d+\?size=192&amp;v=t1-[0-9a-f]{32}\.[0-9a-f]{32}-192)"', wall
    )
    assert first is not None
    url = unescape(first[1])
    thumb = drawn.get(url)
    assert thumb.status_code == 200 and thumb.headers["content-type"] == "image/webp"
    assert int(thumb.headers["content-length"]) == len(thumb.content)
    with Image.open(BytesIO(thumb.content)) as image:
        assert max(image.size) <= 192
        image.load()
    assert drawn.get(url, headers={"If-None-Match": thumb.headers["etag"]}).status_code == 304
    # The picture opens in the lightbox (Phase 17b); the name opens the player's page.
    card = re.search(
        r'<a class="thumb-pic" href="/pictures/(\d+)" data-lightbox="recent"'
        r' data-caption="Kid 2 · v1" data-player="/players/(\d+)" data-made="[^"]+">',
        wall,
    )
    assert card is not None and f'<a class="thumb-name" href="/players/{card[2]}">Kid 2' in wall
    assert "갤러리에서 모두 보기 →" in drawn.get("/", headers=KOREAN_WINDOWS).text


def test_the_queue_is_how_many_are_left_and_when_it_is_done(drawn: TestClient) -> None:
    status = drawn.get("/status").text
    assert '<strong class="big">3 pictures left</strong>' in status
    assert "about 21 s" in status  # 3 × 7 s
    # One bar of what is left per group, and the list of who folded away.
    assert '<span class="qseg qseg-b" style="flex-grow: 3"></span>' in status
    assert re.search(
        r'<span><span class="grp grp-b" data-tip="[^"]+">Standard</span> 3</span>', status
    )
    assert '<details id="queue-list">' in status and "Kid 3" in status
    assert 'href="/queue">View all' in status
    korean = drawn.get("/status", headers=KOREAN_WINDOWS).text
    assert "남은 그림 3장" in korean and "약 21초 예상" in korean


def test_groups_not_drawn_automatically_wait_for_generate_now(
    env: Env, drawn: TestClient, drawn_worker: WorkerService
) -> None:
    r = drawn.post("/settings/save", data={"schedule.auto_groups": "a"})
    assert r.json()["ok"]
    drawn_worker.step()
    status = drawn.get("/status").text
    assert (
        '<p class="now-text">3 pictures in Standard are not drawn automatically. '
        "Generate now draws them.</p>"
    ) in status
    assert re.search(r'action="/worker/generate-now">.*?<button class="primary"', status)
    assert 'action="/worker/pause"' in status
    assert 'action="/worker/resume"' not in status and 'action="/worker/skip"' not in status
    assert "about 21 s once started" in status and "data-done-in" not in status
    assert post_player_action(drawn, f"/players/{MINE[0]}/new-picture").status_code == 303
    status = drawn.get("/status").text
    assert "3 of them wait for Generate now" in status
    assert 'class="qseg qseg-b held"' in status
    assert "about 20 s for automatic jobs" in status  # only the group A redraw
    with closing(db.connect(env.db_path)) as conn:
        career_id = db.active_career_id(conn)
    assert drawn.post("/worker/generate-now", data={"career_id": str(career_id)}).status_code == 303
    status = drawn.get("/status").text
    assert "about 41 s" in status  # including all three group B jobs at 7 seconds each
    assert 'class="qseg qseg-b held"' not in status


def test_waiting_for_fm27_is_said_in_plain_words(env: Env) -> None:
    worker = fake_worker(env.config, env.db_path, fm_check=lambda: True)
    worker.step()
    client = client_for(env.config, env.db_path, worker)
    english = client.get("/status").text
    wait = "Waiting for FM27 to close, so the game keeps the graphics card. 9 pictures wait."
    assert wait in english
    assert english.index('id="now"') < english.index('id="setup"')
    korean = client.get("/status", headers=KOREAN_WINDOWS).text
    assert (
        "FM27이 실행 중이라 그래픽카드를 게임에 양보하고 있습니다. 그림 9장이 대기 중입니다."
        in korean
    )
    assert "the time shows after a few pictures" in english
    assert "data-done-in" not in english
    assert re.search(r'action="/worker/generate-now">.*?<button class="primary"', english)
    assert 'action="/worker/skip"' not in english
    client.close()


def drawing(
    uid: int, name: str, seconds_ago: float, kind: str = "redraw", group: str = "a"
) -> WorkerStatus:
    job = Job(
        id=99, unique_id=uid, kind=kind, group=group, target_club_id=None, target_band=None,
        name=name, at_my_club=True, goalkeeper=False, height_cm=180, strength=12, age=21,
    )  # fmt: skip
    since = (datetime.now(UTC) - timedelta(seconds=seconds_ago)).isoformat(timespec="seconds")
    return WorkerStatus(
        "running", f"{name}: {kind} {group.upper()}", job, False, False, False, True, 5, 0, None,
        (), reason="drawing", values={"name": name, "kind": kind, "group": group.upper()},
        since=since,
    )  # fmt: skip


def test_the_picture_being_drawn_with_how_far_it_is(env: Env, drawn: TestClient) -> None:
    worker = StubWorker(drawing(MINE[1], "Mine 1", 10))
    client = client_for(env.config, env.db_path, worker)
    status = client.get("/status").text
    assert (
        f'Generating <a href="/players/{MINE[1]}">Mine 1</a> · new picture ·'
        ' <span class="grp grp-a" data-tip="'
    ) in status
    # Their current picture beside it, labelled and shimmering while its replacement is drawn
    # (Phase 17e).
    assert re.search(
        r'<div class="now-pic">\s*(?:\{#.*?#\}\s*)?<a class="now-current shimmer"'
        r' href="/players/1002"><img data-live-current="(\d+)" decoding="async" src="/pictures/\1\?size=192&amp;v=t1-[0-9a-f]{32}\.[0-9a-f]{32}-192" alt="[^"]+">'
        r'<span class="badge now-label">Current</span></a>',
        status,
    )
    # No percentage, as no end is known: a shimmer, and 10 s of a usual 20 s, ticking on in the
    # page from when it started.
    assert "<progress" not in status
    assert '<span class="shimmer shimmer-bar" aria-hidden="true"></span>' in status
    timing = re.search(
        r'<span class="muted small now-clock" data-since="([^"]+)">'
        r"<span data-elapsed>(\d+) s</span> / avg 20 s</span>",
        status,
    )
    assert (
        timing is not None
        and timing[1] == worker.current_status.since
        and 10 <= int(timing[2]) <= 12
    )
    korean = client.get("/status", headers=KOREAN_WINDOWS).text
    assert re.search(r"<span data-elapsed>\d+초</span> / 평균 20초", korean)
    assert "생성 중" in korean and '<span class="badge now-label">현재 그림</span>' in korean
    client.close()


def test_repaired_cpu_failure_refreshes_dashboard_and_stays_in_report(env: Env) -> None:
    error = "Publishing failed: disk full"
    status = replace(drawing(MINE[1], "Mine 1", 10), cpu_last_error=error, cpu_active_error=error)
    worker = StubWorker(status)
    with client_for(env.config, env.db_path, worker) as client:
        before = client.get("/").text
        assert error in before
        worker.current_status = replace(status, cpu_active_error=None)
        after = client.get("/").text
        assert error not in after
        revision = r'data-topic="status" data-rev="([^"]+)"'
        assert re.search(revision, before)[1] != re.search(revision, after)[1]
        assert f"Last CPU error: {error}" in client.get("/log/report").text


def test_someone_drawn_for_the_first_time_shimmers_in_the_placeholder(
    env: Env, drawn: TestClient
) -> None:
    client = client_for(
        env.config, env.db_path, StubWorker(drawing(KIDS[4], "Kid 4", 3, "initial", "b"))
    )
    status = client.get("/status").text
    from kitshot.web.app import HERE, static_version

    mark = f"/static/kitshot.svg?v={static_version(HERE / 'static')}"
    assert f'<img class="now-pic-mark" src="{mark}"' in status
    assert '<div class="now-pic-none shimmer" aria-hidden="true">' in status
    assert "now-current" not in status and "busy" not in status
    assert f'Generating <a href="/players/{KIDS[4]}">Kid 4</a> · first picture ·' in status
    client.close()
    idle = drawn.get("/status").text  # no portrait frame when nothing is being drawn
    assert 'class="now-pic"' not in idle


def test_an_upgrade_names_its_group_once(env: Env, drawn: TestClient) -> None:
    """User, 2026-11-22: "upgrade to Detailed · [Detailed]" said it twice (Phase 17e)."""
    client = client_for(
        env.config, env.db_path, StubWorker(drawing(MINE[0], "Mine 0", 3, "upgrade"))
    )
    status = client.get("/status").text
    assert (
        f'Upgrading <a href="/players/{MINE[0]}">Mine 0</a> to <span class="grp grp-a"'
    ) in status
    assert "upgrade to" not in status.split('id="queue"')[0]
    korean = client.get("/status", headers=KOREAN_WINDOWS).text
    assert re.search(
        rf'<a href="/players/{MINE[0]}">Mine 0</a> <span class="grp grp-a"[^>]*>정밀</span>로 승격 중',
        korean,
    )
    client.close()
    # The same sentence where the worker's reason is worded without a link.
    upgrade = drawing(MINE[0], "Mine 0", 3, "upgrade")
    assert worker_sentence(upgrade, Translator("en")) == "Upgrading Mine 0 to Detailed"
    assert worker_sentence(upgrade, Translator("ko")) == "Mine 0 정밀로 승격 중"
    first = drawing(KIDS[4], "Kid 4", 3, "initial", "b")
    assert worker_sentence(first, Translator("en")) == "Generating Kid 4 · first picture · Standard"
    # A kind the catalog does not word keeps the general sentence.
    odd = drawing(KIDS[4], "Kid 4", 3, "sketch", "b")
    assert worker_sentence(odd, Translator("en")) == "Generating Kid 4 · kind.sketch · Standard"


def generate_now(page: str) -> str | None:
    """Generate now's button tip, or None when the page has no such button."""
    found = re.search(
        r'<form method="post" action="/worker/generate-now">.*?<button(?: class="primary")? title="([^"]*)">'
        r"(?:Generate now|생성 시작)</button>",
        page,
    )
    return found[1] if found else None


def test_generate_now_shows_only_when_it_would_do_something(env: Env, drawn: TestClient) -> None:
    """User, 2026-11-22: Generate now sat beside Pause while the queue was being drawn."""
    client = client_for(
        env.config, env.db_path, StubWorker(drawing(KIDS[3], "Kid 3", 3, "initial", "b"))
    )
    # Drawing, and every group is drawn automatically: it would change nothing.
    assert generate_now(client.get("/status").text) is None
    # Pictures held back in groups not drawn automatically: it draws them too.
    assert client.post("/settings/save", data={"schedule.auto_groups": "a"}).json()["ok"]
    status = client.get("/status").text
    assert generate_now(status) == "Also generate the 3 pictures in groups not drawn automatically"
    korean = client.get("/status", headers=KOREAN_WINDOWS).text
    assert generate_now(korean) == "자동으로 생성하지 않는 그룹의 그림 3장도 생성합니다"
    client.close()


def test_generate_now_while_waiting_for_fm27(env: Env) -> None:
    worker = fake_worker(env.config, env.db_path, fm_check=lambda: True)
    worker.step()
    client = client_for(env.config, env.db_path, worker)
    assert generate_now(client.get("/status").text) == "Generate now, even while FM27 is running"
    assert client.post("/settings/save", data={"schedule.auto_groups": "a"}).json()["ok"]
    worker.step()
    page = client.get("/status").text
    assert generate_now(page) == (
        "Generate the whole queue now, every group, even while FM27 is running"
    )
    # The single worker action identifies the queue shown when clicked.
    forms = re.findall(r'<form method="post" action="/worker/generate-now">(.*?)</form>', page)
    with closing(db.connect(env.db_path)) as conn:
        career_id = db.active_career_id(conn)
    assert len(forms) == 1
    assert all(f'name="career_id" value="{career_id}"' in form for form in forms)
    reply = client.post(
        "/worker/generate-now",
        data={"career_id": str(career_id)},
        headers={"Accept": "application/json"},
    )
    assert reply.json()["ok"] and worker.status().generate_now
    after = client.get("/status").text
    assert 'action="/worker/generate-now"' not in after and "wait for Generate now" not in after
    client.close()


def test_generate_now_rejects_a_stale_or_missing_career(env: Env) -> None:
    worker = fake_worker(env.config, env.db_path, fm_check=lambda: True)
    worker.step()
    with client_for(env.config, env.db_path, worker) as client:
        assert client.post("/settings/save", data={"schedule.auto_groups": "a"}).json()["ok"]
        page = client.get("/status").text
        field = re.search(r'data-career="(\d+)"', page)
        assert field is not None
        reply = client.post("/worker/generate-now", data={"career_id": field[1]})
        assert reply.status_code == 303 and worker.status().generate_now
        with closing(db.connect(env.db_path)) as conn:
            run_sync(
                conn,
                snapshot(world(), career="two"),
                load_settings(conn, env.config),
                save_file="two.fm",
                save_mtime=1_800_000_000.0,
            )
            new_career = db.active_career_id(conn)
            assert new_career is not None and str(new_career) != field[1]

        # The switch reaches the dashboard before the worker's next poll.
        page = client.get("/status").text
        assert (
            generate_now(page)
            == "Generate the whole queue now, every group, even while FM27 is running"
        )
        assert "6 of them wait for Generate now" in page
        forms = re.findall(r'<form method="post" action="/worker/generate-now">(.*?)</form>', page)
        assert len(forms) == 1
        assert all(f'name="career_id" value="{new_career}"' in form for form in forms)
        message = Translator("en")("manual.error.career_changed")
        for data in ({"career_id": field[1]}, {}):
            reply = client.post(
                "/worker/generate-now", data=data, headers={"Accept": "application/json"}
            )
            assert reply.status_code == 409
            assert reply.json() == {"ok": False, "error": message}
        redirect = client.post("/worker/generate-now", data={"career_id": field[1]})
        assert redirect.status_code == 303
        assert message in client.get(redirect.headers["location"]).text
        worker.step()
        assert worker.status().reason == "fm_running" and not worker.status().generate_now


def test_model_inspection_has_one_live_recovery_alert(env: Env) -> None:
    error = "synthetic cache inspection denied"

    def denied(_key: str) -> None:
        raise PermissionError(error)

    worker = StubWorker(
        WorkerStatus(
            "idle", "", None, False, False, False, True, 0, 0, None, (), reason="queue_empty"
        )
    )
    message = "Cannot inspect the model cache. Check the configured model folder and permissions, then retry."
    with client_for(env.config, env.db_path, worker, models=denied) as client:
        for status in (
            worker.current_status,
            replace(
                worker.current_status,
                state="error",
                reason="model_cache_error",
                values={"error": error},
            ),
        ):
            worker.current_status = status
            for route in ("/", "/status"):
                response = client.get(route)
                assert response.status_code == 200
                page = response.text
                assert page.count('<div class="problem" role="alert">') == 1
                assert page.count(error) == 1
                assert page.count(message) == 1
                assert 'href="/settings/advanced#storage"' in page
                assert 'class="flash bad"' not in page
                if route == "/":
                    assert page.index('id="status"') < page.index(message)
        page = client.get("/", params={"err": "Separate action error"}).text
        assert "Separate action error" in page and page.count(error) == 1


def test_paused_with_nothing_held_offers_resume_only(env: Env) -> None:
    worker = fake_worker(env.config, env.db_path)
    worker.pause()
    worker.step()
    client = client_for(env.config, env.db_path, worker)
    status = client.get("/status").text
    assert '<p class="now-text">Paused.</p>' in status
    assert status.index('id="now"') < status.index('id="setup"')
    assert 'action="/worker/resume"' in status and generate_now(status) is None
    assert re.search(r'action="/worker/resume">.*?<button class="primary"', status)
    assert 'action="/worker/pause"' not in status
    assert 'action="/worker/skip"' not in status and "data-done-in" not in status
    client.close()


def test_when_the_queue_will_be_done_is_left_to_the_page_clock(env: Env, drawn: TestClient) -> None:
    """The time of day is the PC's own: the page works it out (Phase 17e)."""
    client = client_for(
        env.config, env.db_path, StubWorker(drawing(KIDS[3], "Kid 3", 3, "initial", "b"))
    )
    status = client.get("/status").text
    assert '<span class="muted">about 21 s<span data-done-in="21"></span></span>' in status
    client.close()
    # Not drawing (the queue waits for FM27 to close): no time of day is promised.
    waiting = fake_worker(env.config, env.db_path, fm_check=lambda: True)
    waiting.step()
    client = client_for(env.config, env.db_path, waiting)
    status = client.get("/status").text
    assert "about 21 s" in status and "data-done-in" not in status
    client.close()


@pytest.mark.parametrize(
    ("seconds", "en", "ko"),
    [
        (0.4, "0 s", "0초"),
        (19.9, "19 s", "19초"),
        (65, "1 min 5 s", "1분 5초"),
        (3725, "1 h 2 min", "1시간 2분"),
    ],
)
def test_the_clock_counts_whole_seconds_gone(seconds: float, en: str, ko: str) -> None:
    assert clock(seconds, Translator("en")) == en
    assert clock(seconds, Translator("ko")) == ko


def synced_client(env: Env, status: SyncStatus) -> TestClient:
    syncer = Mock(spec=SyncControl)
    syncer.status.return_value = status
    return client_for(
        env.config, env.db_path, syncer=syncer, token_path=None, follow_redirects=True
    )


def facts(page: str) -> str:
    return page[page.index('id="facts"') :]


def chips(page: str) -> list[str]:
    return re.findall(r'<span class="badge">([^<]+)</span>', facts(page))


def test_the_last_sync_says_what_it_did_in_chips(env: Env) -> None:
    """User, 2026-11-22: the save and the in-game date were said three times, the last in an
    English sentence even in Korean (Phase 17e)."""
    numbers = {"queued": 1552, "new_at_my_club": 1, "new_staff": 8, "updated": 0, "cancelled": 0}
    status = SyncStatus(
        message="Synced career.fm (in-game 2026-03-01): 1552 queued, 0 updated, 0 cancelled.",
        numbers=numbers,
        warnings=["a club could not be read", "the managed club was not found"],
    )
    with synced_client(env, status) as client:
        page = client.get("/").text
        assert chips(page) == ["1,552 queued", "1 new at my club", "8 new staff"]
        assert "Synced career.fm" not in page
        # The table keeps the save and when; the in-game date is in the sidebar.
        assert "<th>Save</th><td>career.fm</td>" in facts(page) and "In-game" not in facts(page)
        # The warnings: a badge that opens their list.
        assert (
            '<details class="problem-detail sync-warnings" id="sync-warnings"><summary>'
            '<span class="badge badge-warn">2 warnings</span></summary>'
        ) in page
        korean = client.get("/", headers=KOREAN_WINDOWS).text
        assert chips(korean) == ["대기열 1,552장 추가", "내 구단 새 선수 1명", "새 스태프 8명"]
        assert '<span class="badge badge-warn">경고 2개</span>' in korean
        assert page.index('id="sync-warnings"') < page.index('id="facts"')
    nothing = SyncStatus(message="Synced career.fm", numbers=dict.fromkeys(numbers, 0))
    with synced_client(env, nothing) as client:
        assert chips(client.get("/").text) == ["Queue unchanged"]
        assert chips(client.get("/", headers=KOREAN_WINDOWS).text) == ["대기열 변화 없음"]
    recovered = SyncStatus(
        trigger="publish recovery", message="Recovered the active career's FM27 pack."
    )
    with synced_client(env, recovered) as client:
        korean = client.get("/", headers=KOREAN_WINDOWS).text
        assert "중단됐던 그래픽 팩 갱신을 마쳤습니다." in korean and "Recovered" not in korean


def test_club_changes_are_grouped_in_dashboard_and_log(env: Env) -> None:
    changes = {"signings": 1, "loan_arrivals": 2, "loan_returns": 3, "departures": 4}
    english = ["1 signing", "2 loan arrivals", "3 loan returns", "4 departures"]
    korean = ["영입 1명", "임대 합류 2명", "임대 복귀 3명", "방출 4명"]
    conn = db.connect(env.db_path)
    try:
        conn.execute(
            "UPDATE sync_runs SET counts = json_set(counts, '$.club_changes', json(?))",
            (json.dumps(changes),),
        )
    finally:
        conn.close()

    status = SyncStatus(numbers={"queued": 5, "new_at_my_club": 6, "signings": 9})
    with synced_client(env, status) as client:
        dashboard = client.get("/status", headers=KOREAN_WINDOWS).text
        assert "내 구단 변동" in dashboard
        assert chips(dashboard) == ["대기열 5장 추가", *korean]

    with synced_client(env, SyncStatus()) as restarted:
        assert chips(restarted.get("/").text) == english
        log = restarted.get("/log/part", headers=KOREAN_WINDOWS).text
        assert "내 구단 변동" in log
        assert re.findall(r'<span class="badge">([^<]+)</span>', log) == korean


def test_every_players_card_row_links_to_who_it_counts(drawn: TestClient) -> None:
    """User, 2026-11-22: rows in groups with a line between them, every one a link."""
    page = drawn.get("/status").text
    card = page[page.index("<h2>Overview</h2>") :]
    card = card[: card.index("</table>")]
    groups = re.findall(r"<tbody>(.*?)</tbody>", card, re.DOTALL)
    assert len(groups) == 3
    links = [re.findall(r'<td><a href="([^"]+)">([\d,]+)</a>', g) for g in groups]
    assert [[href for href, _ in group] for group in links] == [
        ["/players?group=a", "/players?group=b", "/players?group=c"],
        ["/players?group=tracked", "/players?group=pinned"],
        ["/players?picture=yes", "/review"],  # "No photo" only once FM27's photos are read
    ]
    assert "/players?role=agent&amp;group=grouped" not in card
    assert "/players?role=intermediary&amp;group=grouped" not in card
    for href, count in links[1]:
        filtered = drawn.get(unescape(href))
        assert filtered.status_code == 200
        assert filtered.context["total"] == int(count.replace(",", ""))
    rows = re.findall(r"<tr>.*?</tr>", card, re.DOTALL)
    assert all('<a href="' in row for row in rows)
    # Auto-update lists exactly those it counts.
    tracked = dict(links[1])["/players?group=tracked"]
    assert int(tracked) > 0
    assert f"{tracked} players" in drawn.get("/players?group=tracked").text
    korean = drawn.get("/players?group=tracked", headers=KOREAN_WINDOWS).text
    assert '<option value="tracked" selected>연동</option>' in korean


def test_the_log_has_a_page_of_its_own(drawn: TestClient) -> None:
    assert "Loading the image model" not in drawn.get("/status").text
    log = drawn.get("/log")
    assert log.status_code == 200 and "Loading the image model" in log.text
    assert 'data-refresh="/log/part"' in log.text
    part = drawn.get("/log/part").text
    assert "<html" not in part and "Loading the image model" in part
    assert '<a href="/log" class="on"' in log.text


def test_a_restart_and_a_missing_value_are_worded_or_fall_back() -> None:
    restarting = WorkerStatus(
        "restarting", "the graphics driver reported an error; Kid 0 went to review",
        None, False, False, False, False, 0, 0, None, (), reason="restarting",
        values={"cause": "gpu", "name": "Kid 0", "review": True, "error": "x", "seconds": 12},
    )  # fmt: skip
    assert worker_sentence(restarting, Translator("en")) == (
        "The graphics driver reported an error; Kid 0 went to review. Starting again in 12 s."
    )
    assert worker_sentence(restarting, Translator("ko")) == (
        "그래픽 드라이버에서 오류가 났습니다. Kid 0은(는) 검토로 보냈습니다. 12초 뒤 다시 시작합니다."
    )
    unknown = WorkerStatus(
        "restarting", "the English line", None, False, False, False, False, 0, 0, None, (),
        reason="restarting", values={"cause": "gpu"},
    )  # fmt: skip
    assert worker_sentence(unknown, Translator("ko")) == "the English line"


@pytest.mark.parametrize(
    ("seconds", "en", "ko"),
    [
        (0.2, "1 s", "1초"),
        (45, "45 s", "45초"),
        (61, "2 min", "2분"),
        (3600, "1 h", "1시간"),
        (3700, "1 h 2 min", "1시간 2분"),
    ],
)
def test_durations(seconds: float, en: str, ko: str) -> None:
    assert duration(seconds, Translator("en")) == en
    assert duration(seconds, Translator("ko")) == ko


def test_groups_and_terms_say_what_they_mean_on_hover(drawn: TestClient) -> None:
    """User, 2026-11-17: hovering 정밀, 표준, 간편, 연동 or 고정 says what it is."""
    korean = drawn.get("/status", headers=KOREAN_WINDOWS).text
    tips = dict(re.findall(r'data-tip="([^"]+)">([^<]+)<', korean))
    named = {name: tip for tip, name in tips.items()}
    assert named["정밀"].startswith("가장 공들여 그립니다.")
    assert named["표준"].startswith("표준 품질로 한 장씩 그립니다.")
    assert named["간편"].startswith("작은 크기로 가볍게 그립니다.")
    assert named["연동"].startswith("구단을 옮기거나 나이 표현이 바뀌면")
    assert named["고정"].startswith("규칙 대신 직접 정한 그룹")
    english = drawn.get("/status").text
    assert (
        'data-tip="Set by hand to a group, or to never draw, instead of following the rules.">Pinned<'
        in english
    )
    script = drawn.get(re.search(r'src="(/static/app-ui\.js[^"]*)"', drawn.get("/").text)[1]).text
    # ⓘ tips share the floating box, kept inside the window (user, 2026-11-22).
    assert 'closest("[data-tip], .info")' in script and 'tip.className = "hover-tip"' in script


# -- Skip current (Phase 17m, D8) --------------------------------------------------------------


class SkippingWorker(StubWorker):
    """A worker caught in the middle of a picture, noting the jobs it is asked to skip."""

    def __init__(self, status: WorkerStatus) -> None:
        super().__init__(status)
        self.skipped: list[int] = []

    def skip(self, job_id: int) -> bool:
        self.skipped.append(job_id)
        return True


def skip_button(page: str) -> tuple[str, str] | None:
    """Skip's job and tip, or None when the page has no such button."""
    found = re.search(
        r'<form method="post" action="/worker/skip"><input type="hidden" name="csrf_token"'
        r' value="[^"]+"><input type="hidden" name="job" value="(\d+)"><button title="([^"]*)">'
        r"(?:Skip|건너뛰기)</button>",
        page,
    )
    return (found[1], found[2]) if found else None


def test_skip_shows_while_drawing_with_another_picture_to_draw(env: Env, drawn: TestClient) -> None:
    worker = SkippingWorker(drawing(KIDS[3], "Kid 3", 3, "initial", "b"))
    client = client_for(env.config, env.db_path, worker)
    assert skip_button(client.get("/status").text) == (
        "99",
        "Stop generating Kid 3 now; it is generated again after the rest of the queue",
    )
    korean = client.get("/status", headers=KOREAN_WINDOWS).text
    assert skip_button(korean) == (
        "99",
        "Kid 3 생성을 지금 멈추고, 대기열의 나머지를 먼저 생성한 뒤 다시 생성합니다",
    )
    # The rest wait for Generate now: the skipped picture would come straight back.
    assert client.post("/settings/save", data={"schedule.auto_groups": "a"}).json()["ok"]
    assert skip_button(client.get("/status").text) is None
    worker.current_status = replace(worker.current_status, generate_now=True)
    assert skip_button(client.get("/status").text) is not None
    # Not drawing: nothing to skip.
    worker.current_status = replace(
        worker.current_status, state="idle", current=None, reason="held"
    )
    assert skip_button(client.get("/status").text) is None
    client.close()


def test_skip_asks_for_the_job_the_page_showed(env: Env, drawn: TestClient) -> None:
    worker = SkippingWorker(drawing(KIDS[3], "Kid 3", 3, "initial", "b"))
    client = client_for(env.config, env.db_path, worker)
    r = client.post("/worker/skip", data={"job": "99"})
    assert r.status_code == 303 and r.headers["location"].startswith("/?msg=Skipped%20Kid%203")
    assert worker.skipped == [99]
    # A later claim can display the very same job ID. An older tab cannot skip it.
    r = client.post("/worker/skip", data={"job": "99", "revision": "17"})
    assert "err=Not%20skipped" in r.headers["location"] and worker.skipped == [99]
    # Another picture is drawn by now, or none: the page's job is not skipped.
    for job in ("98", "", "x"):
        r = client.post("/worker/skip", data={"job": job})
        assert "err=Not%20skipped" in r.headers["location"], job
    assert worker.skipped == [99]
    page = client.get(r.headers["location"]).text
    assert "Not skipped: that picture is already finished." in page
    r = client.post("/worker/skip", data={"job": "99"}, headers={"X-CSRF-Token": "wrong"})
    assert r.status_code == 403 and worker.skipped == [99]
    client.close()


class PausingWorker(SkippingWorker):
    def pause(self) -> None:
        self.current_status = replace(self.current_status, paused=True)


@pytest.mark.parametrize("blocked, name", [("status", "#99"), ("skip", "Kid 3")])
def test_skip_request_deadline_covers_status_and_delivery(
    env: Env, monkeypatch: pytest.MonkeyPatch, blocked: str, name: str
) -> None:
    worker = SkippingWorker(drawing(KIDS[3], "Kid 3", 3))
    entered, release = threading.Event(), threading.Event()
    original = getattr(worker, blocked)

    def wait(*args):
        entered.set()
        assert release.wait(5)
        return original(*args)

    with client_for(env.config, env.db_path, worker) as client, ThreadPoolExecutor(1) as pool:
        monkeypatch.setattr(dashboard, "SKIP_TIMEOUT", 0.2)
        monkeypatch.setattr(worker, blocked, wait)
        response = pool.submit(
            client.post, "/worker/skip", data={"job": "99"}, headers={"Accept": "application/json"}
        )
        try:
            assert entered.wait(2)
            assert response.result(timeout=1).json() == {
                "ok": False,
                "error": f"The worker hasn't confirmed whether {name} was skipped. "
                "Check the queue for the result.",
            }
        finally:
            release.set()
    if blocked == "status":
        assert worker.skipped == []


def test_unconfirmed_skip_reports_the_unknown_outcome_in_both_languages(env: Env) -> None:
    worker = Mock(spec=SkippingWorker)
    worker.status.return_value = drawing(KIDS[3], "Kid 3", 3, "initial", "b")
    worker.skip.return_value = None
    with client_for(env.config, env.db_path, worker) as client:
        for language, message in (
            (
                {},
                "The worker hasn't confirmed whether Kid 3 was skipped. Check the queue for the result.",
            ),
            (
                KOREAN_WINDOWS,
                "Kid 3의 그림을 건너뛰었는지 아직 확인되지 않았습니다. 대기열에서 결과를 확인하세요.",
            ),
        ):
            response = client.post(
                "/worker/skip",
                data={"job": "99"},
                headers={"Accept": "application/json", **language},
            )
            assert response.json() == {"ok": False, "error": message}


def test_the_worker_buttons_answer_the_script_and_the_page_stays(
    env: Env, drawn: TestClient
) -> None:
    """The page posts them by script (app.js): a redirect would load the whole page again,
    which left the window white for a moment on the first Skip (user, 2026-11-29)."""
    worker = PausingWorker(drawing(KIDS[3], "Kid 3", 3, "initial", "b"))
    client = client_for(env.config, env.db_path, worker)
    script = {"Accept": "application/json"}
    r = client.post("/worker/skip", data={"job": "99"}, headers=script)
    assert r.status_code == 200 and worker.skipped == [99]
    assert r.json() == {
        "ok": True,
        "message": "Skipped Kid 3: it is generated again after the rest of the queue.",
    }
    r = client.post("/worker/skip", data={"job": "98"}, headers=script)
    assert r.json() == {"ok": False, "error": "Not skipped: that picture is already finished."}
    assert worker.skipped == [99]
    r = client.post("/worker/pause", data={"next": "/gallery"}, headers=script)
    assert r.json() == {"ok": True, "message": None} and worker.current_status.paused
    page = client.get(re.search(r'src="(/static/app-core\.js[^"]*)"', client.get("/").text)[1]).text
    assert 'form[method="post"][action^="/worker/"]' in page
    client.close()


def test_a_skipped_job_is_tagged_in_the_queue_list(env: Env, drawn: TestClient) -> None:
    conn = db.connect(env.db_path)
    conn.execute("UPDATE jobs SET skipped = 1 WHERE unique_id = ?", (KIDS[3],))
    conn.close()
    status = unescape(drawn.get("/status").text)
    rows = re.findall(r"<tr class=\"\">.*?</tr>", status, re.DOTALL)
    assert "Kid 3" in rows[-1] and '<span class="tag">skipped</span>' in rows[-1]
    assert all("skipped" not in row for row in rows[:-1])
    assert '<span class="tag">건너뜀</span>' in drawn.get("/status", headers=KOREAN_WINDOWS).text


def test_dashboard_moves_completed_draw_from_queue_to_recent_on_both_routes(env: Env, monkeypatch):
    """A cached roster must not freeze the actual queue-to-gallery handoff."""
    from kitshot.persistence import photo_index

    worker = fake_worker(env.config, env.db_path)
    aggregate = photo_index.player_counts
    fills = []

    def counted(conn, career_id, **kwargs):
        if kwargs.get("include_groups"):
            fills.append(career_id)
        return aggregate(conn, career_id, **kwargs)

    monkeypatch.setattr(photo_index, "player_counts", counted)
    with client_for(env.config, env.db_path, worker, token_path=None) as client:

        def displayed(path):
            response = client.get(path)
            assert response.status_code == 200
            queue = re.search(r'<details id="queue-list">(.+?)</details>', response.text, re.DOTALL)
            assert queue is not None
            waiting = re.findall(r'<td><a href="/players/(\d+)">', queue[1])
            recent = re.findall(
                r'data-lightbox="recent"[^>]*data-player="/players/(\d+)"', response.text
            )
            return waiting, recent

        waiting, recent = displayed("/")
        assert len(waiting) == 9 and not recent
        for leading, following in (("/status", "/"), ("/", "/status")):
            assert worker.step() == 0.0
            remaining, published = displayed(leading)
            assert displayed(following) == (remaining, published)
            (completed,) = set(waiting) - set(remaining)
            assert remaining == [uid for uid in waiting if uid != completed]
            assert published == [completed, *recent]
            waiting, recent = remaining, published
        assert len(fills) == 1


def test_drawing_shows_zimage_execution(env: Env, drawn: TestClient) -> None:
    status = drawing(MINE[1], "Mine 1", 10)
    execution = {
        "mode": "reduced",
        "tier": 16,
        "device": 0,
        "eligible": True,
        "reason": "zimage_memory_pressure",
    }
    assert status.current
    current = replace(status.current, admitted_model="zimage_turbo")
    worker = StubWorker(
        replace(status, current=current, values={**status.values, "zimage": execution})
    )
    client = client_for(env.config, env.db_path, worker)
    page = client.get("/status").text
    assert "Z-Image-Turbo · GPU 0 · VRAM tier 16 GB · Reduced" in page
    assert "Mine 1" in page


def test_first_pictures_without_eligible_people_leads_with_settings(config_file: Path) -> None:
    folder = load_settings(defaults_path=config_file).paths.fm_user_dir
    assert folder is not None
    folder.mkdir(exist_ok=True)
    path = synced(config_file, [player(NEWGEN + 2, ca=20, pa=30, club_id=ABROAD)])
    worker = fake_worker(config_file, path)
    assert worker.step() > 0 and worker.status().reason == "queue_empty"
    with client_for(config_file, path, worker) as client:
        for route in ("/", "/status"):
            response = client.get(route)
            assert response.status_code == 200
            assert response.context["career"] is not None
            assert response.context["counts"]["pictures"] == 0
            page = response.text
            reason = (
                "Nobody in this save gets a picture yet. Check the group thresholds in Settings."
            )
            settings = '<a class="button" href="/settings/basic#who">Open Settings</a>'
            assert page.index('id="setup"') < page.index(reason) < page.index(settings)
            assert page.index(settings) < page.index('id="now"') < page.index('id="stages"')
            assert page.index(settings) < page.index('id="facts"')


def test_first_pictures_empty_queue_still_prioritizes_outstanding_review(env: Env) -> None:
    with closing(db.connect(env.db_path)) as conn:
        conn.execute("UPDATE jobs SET status='cancelled' WHERE status='queued'")
        conn.execute(
            "UPDATE jobs SET status='failed', error='synthetic failure' WHERE unique_id=?",
            (MINE[0],),
        )
    worker = fake_worker(env.config, env.db_path)
    assert worker.step() > 0 and worker.status().reason == "queue_empty"
    with client_for(env.config, env.db_path, worker) as client:
        for route in ("/", "/status"):
            response = client.get(route)
            assert response.status_code == 200
            assert response.context["counts"]["pictures"] == 0
            assert response.context["guide_leading"]
            assert response.context["next_action"] == "review"
            assert 'class="button primary" href="/review"' in response.text


def test_dashboard_pack_intent_and_primary_recovery(env: Env, drawn: TestClient) -> None:
    """Writing a checked picture and finishing the pack are separate committed facts."""
    worker = StubWorker(
        WorkerStatus(
            "idle", "", None, False, False, False, True, 6, 0, None, (), reason="queue_empty"
        )
    )
    syncer = Mock(spec=SyncControl)
    syncer.status.return_value = SyncStatus()
    with (
        client_for(env.config, env.db_path, worker, syncer=syncer) as client,
        closing(db.connect(env.db_path)) as conn,
    ):
        career = db.active_career_id(conn)
        publication.finish(conn)
        conn.execute("UPDATE jobs SET status='cancelled' WHERE status='queued'")
        idle = client.get("/status")
        assert idle.context["next_action"] is None
        assert (
            '<p class="now-text">No jobs waiting. New jobs are queued when FM27 saves.</p>'
            in idle.text
        )
        assert 'action="/worker/pause"' in idle.text
        for action in ("resume", "generate-now", "skip"):
            assert f'action="/worker/{action}"' not in idle.text
        assert "data-done-in" not in idle.text
        conn.execute("UPDATE images SET published_path=NULL WHERE unique_id=?", (MINE[0],))
        conn.execute("UPDATE images SET flagged_at='2026-01-01' WHERE unique_id=?", (MINE[0],))
        for route in ("/", "/status"):
            response = client.get(route)
            assert response.context["next_action"] == "review"
            assert "6 current · 5 written to pack" in response.text
            assert "1 picture outside the pack" in response.text
            assert "Pack update pending." not in response.text
            assert 'class="button primary" href="/review"' in response.text
        publication.mark_pending(conn)
        for route in ("/", "/status"):
            assert "Pack update pending." in client.get(route).text
        publication.finish(conn)
        publication.mark_worker_due(conn, career)
        assert "Pack update pending." in client.get("/status").text
        syncer.status.return_value = SyncStatus(error="synthetic sync failure")
        page = client.get("/status").text
        assert page.index('id="stages"') < page.index('id="now"')
        assert re.search(r'action="/sync">.*?<button class="primary"', page)
        assert "synthetic sync failure" in page
        assert 'class="button primary" href="/review"' not in page
        worker.current_status = replace(
            worker.current_status, state="gpu-fault", gpu_fault=True, reason="gpu_fault"
        )
        page = client.get("/status").text
        assert "Close Kitshot and start it again to go on." in page
        assert 'action="/worker/resume"' not in page and 'action="/worker/pause"' not in page
        assert generate_now(page) is None
