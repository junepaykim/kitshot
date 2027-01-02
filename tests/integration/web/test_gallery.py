"""The picture wall (Phase 12h): everyone's current picture, newest first, with filters, and
new pictures arriving without a reload."""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from html import unescape
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from factories import ABROAD, NEWGEN, RIVAL, player, snapshot
from support.paths import ROOT, TESTS
from support.web import KOREAN_WINDOWS, WorkerWebEnv, client_for, fake_worker, synced

from kitshot.persistence import db
from kitshot.persistence.settings import load_settings
from kitshot.pipeline import manual
from kitshot.pipeline.sync import run_sync
from kitshot.platform.procs import run_quiet
from kitshot.web import live
from kitshot.web.app import AppContext
from kitshot.web.filters import GalleryFilter
from kitshot.web.queries import gallery as gallery_reads

WORLD = [
    player(1001, name="Mine Alpha", ca=150, pa=160),
    player(1002, name="Mine Beta", ca=120, pa=140),
    player(NEWGEN + 2, name="Rival Kid", ca=135, pa=160, club_id=RIVAL),
    player(NEWGEN + 4, name="Abroad Star", ca=170, pa=185, club_id=ABROAD),
]


@dataclass
class Env(WorkerWebEnv):
    config: Path

    def draw(self, n: int) -> None:
        for _ in range(n):
            self.worker.step()

    def jobs(self, uid: int) -> list[tuple[Any, ...]]:
        """The player's requested jobs still waiting, in every career."""
        with closing(self.conn()) as conn:
            return [
                tuple(r)
                for r in conn.execute(
                    "SELECT career_id, kind FROM jobs WHERE unique_id = ? AND manual = 1"
                    " AND status = 'queued' ORDER BY id",
                    (uid,),
                )
            ]


@pytest.fixture
def env(config_file: Path) -> Iterator[Env]:
    db_path = synced(config_file, WORLD)
    worker = fake_worker(config_file, db_path)
    client = client_for(config_file, db_path, worker)
    yield Env(client, db_path, worker, config_file)
    client.close()


def cards(page: str) -> list[str]:
    """The names on the wall, in order."""
    return re.findall(r'<a class="thumb-name" href="/players/\d+">([^<]+)</a>', unescape(page))


def ids(page: str) -> list[int]:
    return [int(i) for i in re.findall(r'class="thumb-card" data-id="(\d+):', page)]


def test_before_any_picture_the_wall_says_so(env: Env) -> None:
    page = env.client.get("/gallery").text
    assert "No pictures yet." in page and 'href="/">See the progress on the Dashboard' in page
    assert 'href="/gallery" class="on"' in page  # in the sidebar, after the dashboard
    header = page.split('<header class="page-head">', 1)[1].split("</header>", 1)[0]
    assert '<button type="button" id="gallery-select"' in header
    form = page.split('<form class="filters filters-sticky"', 1)[1].split("</form>", 1)[0]
    assert 'method="get" action="/gallery" data-autosubmit' in form
    options = form.split('<div class="filter-options">', 1)[1].split("</div>", 1)[0]
    assert re.findall(r'<select name="([^"]+)"', options) == ["where", "group", "role"]
    assert 'id="gallery-select"' not in form
    korean = env.client.get("/gallery", headers=KOREAN_WINDOWS).text
    assert "아직 그림이 없습니다." in korean and "갤러리" in korean


def test_every_current_picture_newest_first(env: Env) -> None:
    env.draw(4)
    page = env.client.get("/gallery").text
    assert sorted(cards(page)) == ["Abroad Star", "Mine Alpha", "Mine Beta", "Rival Kid"]
    assert ids(page) == sorted(ids(page), reverse=True)
    assert "4 pictures" in page
    for markup in (page, env.client.get("/gallery/part").text, env.client.get("/status").text):
        thumbnails = re.findall(r'<a class="thumb-pic"[^>]*>(<img[^>]*>)', markup)
        assert thumbnails and all(
            'loading="lazy"' in image and "data-live-current" not in image for image in thumbnails
        )
    assert re.search(
        r'srcset="/pictures/(\d+)\?size=192&amp;v=t1-([0-9a-f]{32}\.[0-9a-f]{32})-192 1x, '
        r'/pictures/\1\?size=384&amp;v=t1-\2-384 2x"',
        page,
    )
    assert "그림 4장" in env.client.get("/gallery", headers=KOREAN_WINDOWS).text
    # The dashboard's link goes here.
    assert 'href="/gallery">View all in Gallery →</a>' in env.client.get("/status").text

    # A picture FM27 no longer shows is not on the wall.
    with env.conn() as conn:
        conn.execute("UPDATE images SET is_current = 0 WHERE unique_id = 1002")
    assert "Mine Beta" not in cards(env.client.get("/gallery").text)


def test_filters_and_sorts(env: Env) -> None:
    env.draw(4)
    get = lambda query: cards(env.client.get(f"/gallery?{query}").text)
    assert sorted(get("where=mine")) == ["Mine Alpha", "Mine Beta"]
    assert sorted(get("where=league")) == ["Mine Alpha", "Mine Beta", "Rival Kid"]
    assert get("where=other") == ["Abroad Star"]
    assert get("q=kid") == ["Rival Kid"]
    assert get(f"q={NEWGEN + 4}") == ["Abroad Star"]
    assert get("sort=name") == ["Abroad Star", "Mine Alpha", "Mine Beta", "Rival Kid"]
    assert get("sort=ca") == ["Abroad Star", "Mine Alpha", "Rival Kid", "Mine Beta"]
    groups = {g: get(f"group={g}") for g in ("a", "b", "c")}
    assert sorted(name for names in groups.values() for name in names) == sorted(get(""))
    assert "Mine Alpha" in groups["a"]
    assert get("role=staff") == []
    page = env.client.get("/gallery?role=staff").text
    assert "No pictures match." in page and 'href="/gallery">Clear' in page
    # Anything malformed falls back to its default.
    f = GalleryFilter.from_query({"where": "moon", "group": "z", "sort": "x", "page": "-3"})
    assert f == GalleryFilter()
    # No sort by CA while CA and PA are hidden (user, 2026-11-29).
    assert '<option value="ca"' in env.client.get("/gallery").text
    assert env.client.post("/settings/save", data={"display.hide_abilities": "on"}).json()["ok"]
    assert '<option value="ca"' not in env.client.get("/gallery").text
    assert get("sort=ca") == get("")  # newest first, the default
    assert GalleryFilter.from_query({"sort": "ca"}, hide_abilities=True).sort == "new"


def test_the_search_is_the_players_pages(env: Env) -> None:
    env.draw(4)

    def get(q: str) -> list[str]:
        response = env.client.get("/gallery", params={"q": q})
        assert response.status_code == 200
        return cards(response.text)

    assert get("_") == [] and get("%") == []  # plain characters, not LIKE's wildcards
    assert get("9" * 25) == []  # beyond SQLite's integers: no ID, so a name search
    assert get("²") == []  # a digit, but no number
    assert get(f"00{NEWGEN + 4}") == ["Abroad Star"]


def test_mixed_sixty_card_wall_and_fragment_defer_every_fetchable_thumbnail(config_file):
    from html.parser import HTMLParser

    class Pictures(HTMLParser):
        def __init__(self):
            super().__init__()
            self.images = []

        def handle_starttag(self, tag, attrs):
            if tag == "img":
                self.images.append(dict(attrs))

    people = [player(10_000 + i, name=f"Fixture {i:02}") for i in range(61)]
    path = synced(config_file, people)
    with closing(db.connect(path)) as conn, db.transaction(conn):
        for i, person in enumerate(people):
            if i % 2:
                conn.execute(
                    "INSERT INTO custom_portraits(career_id,unique_id,digest,png) VALUES(1,?,?,X'00')",
                    (person.unique_id, f"fixture-{i}"),
                )
            else:
                conn.execute(
                    "INSERT INTO images(career_id,unique_id,version,reason,group_name,model,prompt,"
                    "negative_prompt,seed,is_current,created_at,master_path) "
                    "VALUES(1,?,1,'initial','a','fake','','',1,1,'today','masters/v001.png')",
                    (person.unique_id,),
                )
    with client_for(config_file, path) as client:
        full = client.get("/gallery?sort=name").text
        part = client.get("/gallery/part?sort=name").text.strip()
        assert part in full
        assert cards(part) == [f"Fixture {i:02}" for i in range(60)]
        assert cards(client.get("/gallery?sort=name&page=2").text) == ["Fixture 60"]
        assert 'rel="next"' in part and 'id="jump-bottom"' in part
        anchors = re.findall(r'<a class="thumb-pic" ([^>]+)>(.*?)</a>', part, re.DOTALL)
        assert len(anchors) == 60
        for i, (link, body) in enumerate(anchors):
            uid = people[i].unique_id
            parsed = Pictures()
            parsed.feed(body)
            deferred, fallback = parsed.images
            assert "<noscript><img" in body and body.endswith("</noscript>")
            assert deferred["data-gallery-src"] == fallback["src"]
            assert deferred["alt"] == fallback["alt"] == f"Fixture {i:02}"
            assert "hidden" in deferred and "src" not in deferred and "srcset" not in deferred
            assert deferred["loading"] == fallback["loading"] == "lazy"
            assert f'data-player="/players/{uid}"' in link and 'data-lightbox="wall"' in link
            assert f'data-caption="Fixture {i:02}' in link
            if i % 2:
                assert "data-gallery-srcset" not in deferred and "srcset" not in fallback
                photo = f"/custom-portraits/{uid}/image?career_id=1"
                assert f'href="{photo}"' in link and fallback["src"] == photo + "&size=192"
                assert f"/players/{uid}/new-picture" not in part
            else:
                photo = re.search(r'href="(/pictures/\d+)"', link)[1]
                assert fallback["src"] == photo + "?size=192&v=v001.png"
                assert (
                    deferred["data-gallery-srcset"]
                    == fallback["srcset"]
                    == (photo + "?size=192&v=v001.png 1x, " + photo + "?size=384&v=v001.png 2x")
                )
                assert f"/players/{uid}/new-picture" in part


def test_pages_of_pictures(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    env.draw(4)
    monkeypatch.setattr(gallery_reads, "GALLERY_PER_PAGE", 3)
    first = env.client.get("/gallery?sort=name").text
    assert cards(first) == ["Abroad Star", "Mine Alpha", "Mine Beta"]
    assert 'href="/gallery?sort=name&amp;page=2" rel="next"' in first
    assert cards(env.client.get("/gallery?sort=name&page=2").text) == ["Rival Kid"]
    # The pager beside the count and under the wall (Phase 17b): its page box belongs to a GET
    # form carrying the filters. A page past the last shows the last; the live part agrees.
    boxes = r'<input type="number" name="page" form="(jump-\w+)" min="1" max="(\d+)" value="(\d+)"'
    assert re.findall(boxes, first) == [("jump-top", "2", "1"), ("jump-bottom", "2", "1")]
    assert re.search(r'4 pictures</span><form id="jump-top" method="get" action="/gallery"', first)
    hidden = re.findall(r'<form id="jump-top"[^>]*>(.*?)</form>', first)[0]
    assert hidden == '<input type="hidden" name="sort" value="name">'
    for url in ("/gallery?sort=name&page=50", "/gallery/part?sort=name&page=50"):
        page = env.client.get(url).text
        assert cards(page) == ["Rival Kid"], url
        assert re.findall(boxes, page)[0] == ("jump-top", "2", "2"), url
    assert cards(env.client.get("/gallery?sort=name&page=0").text) == cards(first)
    gallery = env.client.get("/gallery?sort=name&page=50").text
    assert 'data-refresh="/gallery/part?sort=name&amp;page=2"' in gallery


def test_a_new_picture_reaches_an_open_wall(env: Env) -> None:
    env.draw(2)
    page = env.client.get("/gallery?where=mine").text
    assert 'data-refresh="/gallery/part?where=mine" data-topic="pictures"' in page
    rev = re.search(r'data-rev="([^"]+)"', page)[1]
    settings = load_settings(defaults_path=env.config)
    ctx = AppContext(env.db_path, env.config, env.worker)
    conn = db.connect(settings.paths.db_path)
    try:
        assert live.snapshot(ctx, conn)["pictures"]["rev"] == rev
        env.draw(1)
        assert live.snapshot(ctx, conn)["pictures"]["rev"] != rev
    finally:
        conn.close()
    part = env.client.get("/gallery/part?where=mine").text
    assert part.lstrip().startswith('<div class="list-head" id="wall-count">')
    assert '<section id="wall-grid" data-pictures>' in part and "<html" not in part
    # The page's script merges the wall like the dashboard's latest pictures.
    live_js = env.client.get(re.search(r'src="(/static/app-live\.js[^"]*)"', page)[1]).text
    forms_js = env.client.get(re.search(r'src="(/static/app-forms\.js[^"]*)"', page)[1]).text
    assert 'old.hasAttribute("data-pictures")' in live_js
    assert '["status", "log", "pictures", "manager", "queue"]' in live_js
    assert "form[data-autosubmit]" in forms_js


# The page's script asks for JSON; its form token goes in a header (the client holds it).
BY_SCRIPT = {"Accept": "application/json"}


def card_form(page: str, uid: int) -> str:
    """The quick actions over a player's card."""
    found = re.search(
        rf'<form class="thumb-acts" method="post" action="/players/{uid}/new-picture"'
        r".*?</form>",
        page,
        re.DOTALL,
    )
    assert found is not None
    return found[0]


def test_new_picture_and_new_face_from_a_card(env: Env) -> None:
    """Phase 17f: each card on the wall and in the dashboard's latest pictures has Redraw (was
    New picture, renamed in 17g) and New face over its picture. The script posts them (the token in a header, the career the
    card was drawn for) and gets JSON back, so the card says what happened and the page stays;
    without the script the form posts as usual and comes back to the same wall."""
    env.draw(4)
    for url, back in (
        ("/gallery?where=mine&sort=name", "/gallery?where=mine&sort=name"),
        ("/", "/"),
    ):
        page = unescape(env.client.get(url).text)
        form = card_form(page, 1001)
        assert 'name="csrf_token"' in form and 'name="career_id"' in form, url
        assert f'name="next" value="{back}"' in form, url
        assert 'role="group" aria-label="Mine Alpha"' in form, url
        assert '<button title="A new picture of the same character">Redraw</button>' in form
        assert (
            '<button formaction="/players/1001/new-face"'
            ' title="A new character, then a picture of it">New face</button>'
        ) in form, url
        assert '</form><span class="thumb-note" role="status"></span></div>' in page, url
    korean = env.client.get("/gallery", headers=KOREAN_WINDOWS).text
    assert ">다시 그리기</button>" in korean and ">새 얼굴</button>" in korean
    career = re.search(r'name="career_id" value="(\d+)"', form)[1]

    r = env.client.post("/players/1001/new-picture", data={"career_id": career}, headers=BY_SCRIPT)
    assert r.status_code == 200 and r.json() == {"ok": True, "message": "Redraw queued."}
    r = env.client.post(
        "/players/1002/new-face", data={"career_id": career}, headers=BY_SCRIPT | KOREAN_WINDOWS
    )
    assert r.json() == {
        "ok": True,
        "message": "새 얼굴을 대기열에 넣었습니다. 새 캐릭터로 바로 다음에 생성합니다.",
    }
    assert env.jobs(1001) == [(int(career), "redraw")]
    assert env.jobs(1002) == [(int(career), "reroll")]

    # Without the script: back to the wall it came from, with the message.
    r = env.client.post(
        f"/players/{NEWGEN + 2}/new-picture",
        data={"career_id": career, "next": "/gallery?where=league"},
    )
    assert r.status_code == 303
    assert r.headers["location"] == "/gallery?where=league&msg=Redraw%20queued."
    assert env.jobs(NEWGEN + 2) == [(int(career), "redraw")]


def test_send_to_review_from_a_card(env: Env) -> None:
    """Phase 17m (D7): the card's third action sends its picture to Review. The note says so
    (not "Queued"), nothing is queued, the picture stays, and Review lists the player."""
    env.draw(4)
    for url in ("/gallery", "/"):
        form = card_form(unescape(env.client.get(url).text), 1001)
        assert (
            '<button formaction="/players/1001/flag" title="Pin this picture in Review for later">'
            "Send to Review</button></form>"
        ) in form, url
    assert ">검토로 보내기</button>" in env.client.get("/gallery", headers=KOREAN_WINDOWS).text
    career = re.search(r'name="career_id" value="(\d+)"', env.client.get("/gallery").text)[1]
    r = env.client.post("/players/1001/flag", data={"career_id": career}, headers=BY_SCRIPT)
    assert r.json() == {
        "ok": True,
        "message": "Picture pinned to Review.",
        "note": "Sent to Review",
    }
    r = env.client.post(
        "/players/1001/flag", data={"career_id": career}, headers=BY_SCRIPT | KOREAN_WINDOWS
    )
    assert r.json()["ok"] and r.json()["note"] == "검토로 보냄"  # again: still there
    assert env.jobs(1001) == []
    page = env.client.get("/gallery").text  # the card shows the answer's own note
    assert '<span class="count badge badge-count">1</span>' in page  # the sidebar's count
    review = unescape(env.client.get("/review").text)
    assert '<a href="/players/1001">Mine Alpha</a> <span class="badge tone-accent' in review
    script = env.client.get(re.search(r'src="(/static/app-core\.js[^"]*)"', page)[1]).text
    assert 'say(data.note || text("js.queued"), "ok", data.message)' in script


def test_a_quick_action_says_why_it_was_not_done(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    env.draw(4)
    career = re.search(r'name="career_id" value="(\d+)"', env.client.get("/gallery").text)[1]
    with closing(env.conn()) as conn:
        conn.execute("UPDATE players SET pin = 'never' WHERE unique_id = 1002")
    r = env.client.post("/players/1002/new-picture", data={"career_id": career}, headers=BY_SCRIPT)
    assert r.status_code == 200
    assert r.json() == {"ok": False, "error": "Mine Beta: set to never draw; clear the pin first"}
    r = env.client.post(
        "/players/1002/new-face", data={"career_id": career}, headers=BY_SCRIPT | KOREAN_WINDOWS
    )
    assert r.json()["ok"] is False and "그리지 않음" in r.json()["error"]
    assert env.jobs(1002) == []

    # An unexpected error is logged and worded as a page's problem, with its own text.
    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("the disk went away")

    monkeypatch.setattr(manual, "new_picture", broken)
    r = env.client.post("/players/1001/new-picture", data={"career_id": career}, headers=BY_SCRIPT)
    assert r.status_code == 500 and r.json()["ok"] is False
    assert "RuntimeError: the disk went away" in r.json()["error"]
    assert env.jobs(1001) == []


def test_a_quick_action_needs_the_token_and_the_cards_career(env: Env) -> None:
    env.draw(4)
    career = re.search(r'name="career_id" value="(\d+)"', env.client.get("/gallery").text)[1]
    token = env.client.headers.pop("X-CSRF-Token")
    try:
        for headers in ({}, {"X-CSRF-Token": "wrong"}):
            r = env.client.post(
                "/players/1001/new-picture",
                data={"career_id": career},
                headers=BY_SCRIPT | headers,
            )
            assert r.status_code == 403  # the script then asks for a reload
        # The header alone is enough: the script sends the card's form as it is.
        r = env.client.post(
            "/players/1001/new-picture",
            data={"career_id": career},
            headers=BY_SCRIPT | {"X-CSRF-Token": token},
        )
        assert r.json()["ok"] is True
    finally:
        env.client.headers["X-CSRF-Token"] = token
    assert env.jobs(1001) == [(int(career), "redraw")]

    # A card drawn for another career (a newer save was read meanwhile) changes neither.
    with closing(env.conn()) as conn:
        run_sync(
            conn,
            snapshot(WORLD, career="two", file_name="two.fm"),
            load_settings(conn, env.config),
            save_file="two.fm",
            save_mtime=1_800_000_000.0,
        )
    for data in ({"career_id": career}, {}):
        r = env.client.post("/players/1002/new-picture", data=data, headers=BY_SCRIPT)
        assert r.json() == {
            "ok": False,
            "error": "This form no longer matches the active career. Reload the page and try again.",
        }
    assert env.jobs(1002) == []


def test_a_card_names_the_role_and_keeps_the_time_for_its_tooltip(env: Env) -> None:
    """Phase 17f: a role badge where the date was; when the picture was made is the picture's
    tooltip and the lightbox's caption, in this PC's time (the script)."""
    env.draw(4)
    with closing(env.conn()) as conn:
        conn.execute(
            "UPDATE players SET is_staff = 1, staff_job = 'director of football'"
            " WHERE unique_id = 1002"
        )
        conn.execute(
            "UPDATE players SET media_role = 'journalist', local_media = 1, club_id = NULL"
            " WHERE unique_id = ?",
            (NEWGEN + 2,),
        )
        conn.execute(
            "UPDATE players SET media_role = 'press officer', club_id = NULL WHERE unique_id = ?",
            (NEWGEN + 4,),
        )
        made = conn.execute(
            "SELECT created_at FROM images WHERE unique_id = 1001 AND is_current = 1"
        ).fetchone()[0]
    badge = r'<span class="badge thumb-role" title="(?P<role>[^"]+)">(?P=role)</span>'
    card = (
        r'<a class="thumb-name" href="/players/\d+">([^<]+)</a>\s*'
        r'<span class="thumb-club muted small">([^<]+)</span>\s*'
        r'<span class="thumb-meta"><span class="grp[^>]*>[^<]+</span> ' + badge + "</span>"
    )
    page = unescape(env.client.get("/gallery?sort=name").text)
    assert [(name, club, role) for name, club, role in re.findall(card, page)] == [
        ("Abroad Star", "elsewhere", "Press officer"),
        ("Mine Alpha", "Club 100", "Player"),
        ("Mine Beta", "Club 100", "Director of football"),
        ("Rival Kid", "my club's country", "Journalist"),
    ]
    korean = unescape(env.client.get("/gallery?sort=name", headers=KOREAN_WINDOWS).text)
    assert [role for _, _, role in re.findall(card, korean)] == [
        "홍보 담당자",
        "선수",
        "Director of football",
        "기자",
    ]
    assert "<time" not in page[page.index('id="wall-grid"') :]
    assert f'data-made="{made}" title="Made {made[:16].replace("T", " ")}"' in page
    assert f'data-made="{made}" title="{made[:16].replace("T", " ")} 생성"' in korean
    texts = re.search(r'<script type="application/json" id="texts">(.*?)</script>', page)[1]
    assert '"gallery.made": "Made {time}"' in texts and '"js.queued": "Queued"' in texts
    core_js = env.client.get(re.search(r'src="(/static/app-core\.js[^"]*)"', page)[1]).text
    lightbox_js = env.client.get(re.search(r'src="(/static/app-lightbox\.js[^"]*)"', page)[1]).text
    assert "[data-made][title]" in core_js
    for piece in ("link.dataset.made", '"lb-when"'):
        assert piece in lightbox_js, piece


def test_clear_is_a_button_while_a_filter_is_on(env: Env) -> None:
    env.draw(1)
    clear = '<a class="button filter-clear" href="/gallery{}">Clear</a>'
    page = env.client.get("/gallery?where=mine&sort=name").text
    assert clear.format("?sort=name") in page  # the sort is not a filter: it stays
    assert clear.format("") in env.client.get("/gallery?group=a").text
    assert "filter-clear" not in env.client.get("/gallery?sort=name").text
    assert ">초기화</a>" in env.client.get("/gallery?role=staff", headers=KOREAN_WINDOWS).text


def test_quick_actions_come_with_the_wall_and_keep_through_live_updates(env: Env) -> None:
    """A live update sends the cards with their actions; the script keeps a card shown (and its
    note) until its picture changes, and keeps the keyboard's focus on its buttons."""
    env.draw(2)
    page = env.client.get("/gallery?where=mine").text
    part = env.client.get("/gallery/part?where=mine").text
    forms = re.findall(r'<form class="thumb-acts".*?</form>', part, re.DOTALL)
    assert len(forms) == 2 and forms == re.findall(
        r'<form class="thumb-acts".*?</form>', page, re.DOTALL
    )
    assert all('name="csrf_token"' in f and 'name="career_id"' in f for f in forms)
    core_js = env.client.get(re.search(r'src="(/static/app-core\.js[^"]*)"', page)[1]).text
    live_js = env.client.get(re.search(r'src="(/static/app-live\.js[^"]*)"', page)[1]).text
    for piece in (
        'form.matches("form[data-quick]")',
        '"X-CSRF-Token": form.querySelector(\'input[name="csrf_token"]\').value',
        '"Accept": "application/json"',
        '"js.quick_reload"',
    ):
        assert piece in core_js, piece
    assert "focused.focus({ preventScroll: true })" in live_js
    style = env.client.get(re.search(r'href="(/static/style.css[^"]*)"', page)[1]).text
    assert ".thumb-frame:hover .thumb-acts, .thumb-acts:focus-within { opacity: 1; }" in style


def test_gallery_selection_and_review_writes_reach_live_status(env: Env) -> None:
    env.draw(4)
    ctx = AppContext(env.db_path, env.config, env.worker)
    with closing(env.conn()) as conn:
        initial = live.snapshot(ctx, conn)
        wall = env.client.get("/gallery").text
        assert "4 pictures" in wall and "Mine Alpha" in cards(wall)
        career = db.active_career_id(conn)
        result = env.client.post(
            "/players/1001/flag", data={"career_id": career}, headers=BY_SCRIPT
        )
        assert result.json()["ok"]
        flagged = live.snapshot(ctx, conn)
        assert flagged["status"]["review"] == 1
        assert flagged["status"]["rev"] != initial["status"]["rev"]
        assert "Mine Alpha" in env.client.get("/review").text
        assert live.snapshot(ctx, conn)["status"]["review"] == 0
        conn.execute("UPDATE images SET storage_state='purged' WHERE unique_id=1001")
        after = live.snapshot(ctx, conn)
        wall = env.client.get("/gallery").text
        assert after["pictures"] != flagged["pictures"]
        assert f'data-rev="{after["pictures"]["rev"]}"' in wall
        assert "3 pictures" in wall and "Mine Alpha" not in cards(wall)


def thumbnail(page, image_id):
    found = re.search(
        rf"/pictures/{image_id}\?size=192&amp;v=([tu]1-[a-f0-9]{{32}}\.[a-f0-9]{{32}}-192)", page
    )
    assert found
    return unescape(found[0])


def test_shipped_gallery_viewport():
    run_quiet(
        ["node", str(TESTS / "integration/web/gallery_viewport.cjs")],
        cwd=ROOT,
        check=True,
        timeout=30,
    )


def test_metadata_sync_preserves_studio_rendition_and_custom_identity(env):
    env.draw(1)
    ctx = AppContext(env.db_path, env.config, env.worker)
    with closing(env.conn()) as conn:
        image_id, uid = conn.execute(
            "SELECT id,unique_id FROM images WHERE is_current=1"
        ).fetchone()
        custom_uid = 1002 if uid != 1002 else 1001
        conn.execute(
            "INSERT INTO custom_portraits(career_id,unique_id,digest,png)"
            " VALUES(1,?,'same-custom',X'00')",
            (custom_uid,),
        )
        prior = env.client.get("/gallery/part").text
        revision = live.snapshot(ctx, conn)["pictures"]["rev"]
        conn.execute(
            "UPDATE players SET name='Updated Coach',club_id=NULL,is_staff=1,staff_job='coach'"
            " WHERE unique_id=?",
            (uid,),
        )
        conn.execute(
            "UPDATE players SET name='Updated Scout',club_id=NULL,is_staff=1,staff_job='scout'"
            " WHERE unique_id=?",
            (custom_uid,),
        )
        conn.execute(
            "INSERT INTO sync_runs(career_id,started_at,finished_at,save_file)"
            " VALUES(1,'2026-12-30T12:00:00','2026-12-30T12:00:00','synthetic.fm')"
        )
        assert live.snapshot(ctx, conn)["pictures"]["rev"] != revision
    current = env.client.get("/gallery/part").text
    assert thumbnail(prior, image_id) == thumbnail(current, image_id)
    assert f'data-id="custom-{custom_uid}-same-custom"' in prior
    assert f'data-id="custom-{custom_uid}-same-custom"' in current
    assert 'data-caption="Updated Coach · v1"' in current
    assert 'aria-label="Select Updated Coach"' in current
    assert 'alt="Updated Coach"' in current
    assert 'aria-label="Updated Scout"' in current
    assert 'alt="Updated Scout"' in current
    assert '<span class="thumb-club muted small">free agent</span>' in current
    assert 'title="Coach">Coach</span>' in current
    assert 'title="Scout">Scout</span>' in current
    assert current.count('class="gallery-tick"') == 1
    assert current.count('data-quick role="group"') == 1


def test_shared_thumbnail_identity_and_bounded_page_work(env, monkeypatch):
    from collections import Counter

    from kitshot.web import thumbnail_identity
    from kitshot.web.dependencies import AppDependencies
    from kitshot.web.routes import assets

    env.draw(4)
    counts = Counter()
    real_connect = AppDependencies.connect
    real_stamp = thumbnail_identity._stamp
    real_directory = thumbnail_identity._directory
    directory_probes = Counter()

    def connect(self):
        conn = real_connect(self)
        conn.set_trace_callback(
            lambda s: (
                counts.update(["batch"])
                if "LEFT JOIN image_masks m ON m.image_id=i.id" in s
                else None
            )
        )
        return conn

    def stamp(path):
        counts["stat"] += 1
        return real_stamp(path)

    def directory(path):
        directory_probes[path] += 1
        return real_directory(path)

    monkeypatch.setattr(thumbnail_identity, "_directory", directory)
    monkeypatch.setattr(AppDependencies, "connect", connect)
    monkeypatch.setattr(thumbnail_identity, "_stamp", stamp)
    pages = [env.client.get(p).text for p in ("/", "/status", "/gallery", "/gallery/part")]
    assert counts == {"batch": 4, "stat": 16}
    assert directory_probes and all(probes == 4 for probes in directory_probes.values())
    for image_id in ids(pages[0]):
        (url,) = {thumbnail(p, image_id) for p in pages}
        fresh = env.client.get(url)
        assert env.client.get(url, headers={"Host": "outside.invalid"}).status_code == 403
        assert fresh.content == env.client.get(f"/pictures/{image_id}?size=192").content
        assert fresh.headers["cache-control"] == "private, max-age=60"
        assert env.client.get(url.replace("size=192", "size=384")).status_code == 404
        assert env.client.get(url.replace("size=192", "size=191")).status_code == 400
        assert env.client.get(url.replace("v=t1-", "v=t1-madeup-")).status_code == 404
        with monkeypatch.context() as patch:
            patch.setattr(assets, "render_thumb", lambda *a, **k: pytest.fail("decoded on 304"))
            patch.setattr(
                AppDependencies, "settings_now", lambda *args: pytest.fail("loaded full settings")
            )
            assert (
                env.client.get(url, headers={"If-None-Match": fresh.headers["etag"]}).status_code
                == 304
            )


def test_current_selection_storage_and_app_namespace(env, tmp_path):
    from support.config import write_config

    env.draw(1)
    wall = env.client.get("/gallery/part").text
    (image_id,) = ids(wall)
    old = thumbnail(wall, image_id)
    for restarted_cfg, database in [(env.config, env.db_path), (None, None)]:
        if restarted_cfg is None:
            folder = tmp_path / "second"
            folder.mkdir()
            restarted_cfg = write_config(folder)
            database = synced(restarted_cfg, WORLD)
            fake_worker(restarted_cfg, database).step()
        with client_for(restarted_cfg, database) as other:
            assert thumbnail(other.get("/gallery/part").text, image_id) != old
            response = other.get(old)
            if database == env.db_path:
                assert response.status_code == 200
                assert response.headers["cache-control"] == "private, no-cache"
                assert response.content == env.client.get(old).content
            else:
                assert (
                    response.status_code == 404 and response.headers["cache-control"] == "no-store"
                )
    # Same data directory and identical record keys in a distinct database.
    clone = tmp_path / "clone.sqlite"
    with closing(env.conn()) as c, closing(db.connect(clone)) as copy:
        c.backup(copy)
    with client_for(env.config, clone) as other:
        for url in (old, old.replace("v=t1-", "v=u1-")):
            rejected = other.get(url)
            assert rejected.status_code == 404 and rejected.headers["cache-control"] == "no-store"
    with closing(env.conn()) as c:
        cid, uid = c.execute(
            "SELECT career_id,unique_id FROM images WHERE id=?", (image_id,)
        ).fetchone()
        c.execute(
            "INSERT INTO custom_portraits(career_id,unique_id,digest,png) VALUES(?,?,'test', X'00')",
            (cid, uid),
        )
        for url in (old, old.replace("v=t1-", "v=u1-")):
            assert env.client.get(url).status_code == 404
        c.execute("DELETE FROM custom_portraits")
        assert env.client.get(old).status_code == 200
        original = c.execute("SELECT master_path FROM images WHERE id=?", (image_id,)).fetchone()[0]
        c.execute(
            "UPDATE images SET master_path='masters/../../outside.png' WHERE id=?", (image_id,)
        )
        assert env.client.get(old).status_code == 404
        c.execute("UPDATE images SET master_path=? WHERE id=?", (original, image_id))
        c.execute("UPDATE images SET storage_state='archived' WHERE id=?", (image_id,))
        assert env.client.get(old).status_code == 404
        c.execute("UPDATE images SET storage_state='purged' WHERE id=?", (image_id,))
        assert env.client.get(old).status_code == 404
        c.execute("UPDATE images SET storage_state='full' WHERE id=?", (image_id,))
        run_sync(
            c,
            snapshot(WORLD, career="other"),
            load_settings(c, env.config),
            save_file="other.fm",
            save_mtime=100,
        )
        assert db.active_career_id(c) != cid and env.client.get(old).status_code == 404


def test_rendition_change_during_encoding_never_admits_wrong_pixels(env, monkeypatch):
    from PIL import Image

    from kitshot.web.routes import assets

    env.draw(1)
    page = env.client.get("/gallery/part").text
    (image_id,) = ids(page)
    old = thumbnail(page, image_id)
    render = assets.render_thumb

    def replace_then_render(path, *args, **kwargs):
        new = path.with_name("replacement.png")
        Image.new("RGB", (56, 72), "red").save(new)
        new.replace(path)
        return render(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(assets, "render_thumb", replace_then_render)
        rejected = env.client.get(old)
        assert rejected.status_code == 404 and rejected.headers["cache-control"] == "no-store"
    fresh = thumbnail(env.client.get("/status").text, image_id)
    assert fresh != old and env.client.get(fresh).status_code == 200
    with closing(env.conn()) as c:
        rel = c.execute("SELECT master_path FROM images WHERE id=?", (image_id,)).fetchone()[0]
        (load_settings(c, env.config).paths.data_dir / rel).unlink()
    assert env.client.get(fresh).status_code == 404


def test_mask_card_inputs_and_ambiguous_versions(env, monkeypatch):
    from PIL import Image

    from kitshot.core.kit_values import ClubKits, Kit, KitTable
    from kitshot.persistence import masks
    from kitshot.persistence.settings import set_overrides
    from kitshot.web import thumbnail_identity

    env.draw(1)
    page = lambda: env.client.get("/gallery/part").text
    (image_id,) = ids(page())
    url = lambda: thumbnail(page(), image_id)

    def replaced(old):
        # An already-open lazy card or its previously unused 2x URL arrives first.
        held = env.client.get(old)
        assert held.status_code == 200 and held.headers["cache-control"] == "private, no-cache"
        new = url()
        assert new != old and thumbnail(env.client.get("/status").text, image_id) == new
        response = env.client.get(new)
        assert response.status_code == 200 and held.content == response.content
        assert (
            env.client.get(old, headers={"If-None-Match": held.headers["etag"]}).status_code == 304
        )
        large = lambda u: u.replace("size=192", "size=384").replace("-192", "-384")
        held_large = env.client.get(large(old))
        assert held_large.headers["cache-control"] == "private, no-cache"
        assert held_large.content == env.client.get(large(new)).content
        return new, response.content

    with closing(env.conn()) as c:
        rel, uid, aspect = c.execute(
            "SELECT master_path,unique_id,aspect FROM images WHERE id=?", (image_id,)
        ).fetchone()
        folder = load_settings(c, env.config).paths.data_dir
        source = folder / rel
        with Image.open(source) as im:
            mask = Image.new("L", im.size, 255)
        mask.putpixel((0, 0), 0)
        path = folder / "masks/test.png"
        path.parent.mkdir(exist_ok=True, parents=True)
        mask.save(path)
        stamp = source.stat()
        previous = url()
        set_overrides(c, {"picture.background": "cutout"}, env.config)
        cut, plain_body = replaced(previous)
        c.execute(
            "INSERT INTO image_masks(image_id,master_path,model,status,source_sha256,mask_path,source_size,source_mtime_ns) VALUES(?,?,?,'done',?,?,?,?)",
            (
                image_id,
                rel,
                masks.MODEL,
                masks.digest(source),
                "masks/test.png",
                stamp.st_size,
                stamp.st_mtime_ns,
            ),
        )
        cut, masked = replaced(cut)
        assert masked != plain_body
        path.unlink()
        cut, after = replaced(cut)
        assert after == plain_body
        mask.save(path)
        cut, _ = replaced(cut)
        c.execute("UPDATE image_masks SET source_mtime_ns=0 WHERE image_id=?", (image_id,))
        uncertain, body = replaced(cut)
        assert (
            "v=u1-" in uncertain
            and env.client.get(uncertain).headers["cache-control"] == "private, no-cache"
            and body == masked
        )
        c.execute(
            "UPDATE image_masks SET source_mtime_ns=? WHERE image_id=?",
            (stamp.st_mtime_ns, image_id),
        )
        cut = url()
        club = c.execute("SELECT club_id FROM players WHERE unique_id=?", (uid,)).fetchone()[0]
        home = lambda color: ClubKits(Kit((color,)), Kit(("green",), goalkeeper=True))
        table = KitTable(clubs={club: home("red")}, fallback=home("grey"))
        monkeypatch.setattr(thumbnail_identity, "card_kits", lambda *_: table)
        # Club colours affect an existing legacy bordered card only.
        c.execute(
            "UPDATE images SET render=json_set(render,'$.card_style','legacy_bordered') WHERE id=?",
            (image_id,),
        )
        set_overrides(c, {"picture.background": "gunzo"}, env.config)
        card, body = replaced(cut)
        c.execute("UPDATE players SET name='Renamed Player' WHERE unique_id=?", (uid,))
        card, renamed = replaced(card)
        assert renamed != body
        table = KitTable(clubs={club: home("blue")}, fallback=home("grey"))
        card, new_kit = replaced(card)
        assert new_kit != renamed
        c.execute(
            "UPDATE images SET aspect=? WHERE id=?", ("1:1" if aspect != "1:1" else "3:4", image_id)
        )
        _, new_shape = replaced(card)
        assert new_shape != new_kit


def test_restart_reuses_only_the_unchanged_encoded_rendition(env, monkeypatch):
    from PIL import Image

    from kitshot.web.routes import assets

    env.draw(1)
    wall = env.client.get("/gallery/part").text
    (image_id,) = ids(wall)
    old = thumbnail(wall, image_id)
    original = env.client.get(old)
    assert original.status_code == 200
    with client_for(env.config, env.db_path) as restarted:

        def instance(client, path, mode):
            page = client.get(path).text
            event = client.get("/events", params={"mode": mode, "once": 1, "view": 1}).json()
            instance_id = event[mode]["portrait_instance"]
            assert f'data-portrait-instance="{instance_id}"' in page
            return instance_id

        for path, mode in (("/gallery", "pictures"), ("/", "status")):
            assert instance(env.client, path, mode) != instance(restarted, path, mode)
        fresh = thumbnail(restarted.get("/gallery/part").text, image_id)
        assert old != fresh
        with monkeypatch.context() as patch:
            patch.setattr(
                assets,
                "render_thumb",
                lambda *a, **k: pytest.fail("restart decoded the unchanged image"),
            )
            held = restarted.get(old)
            assert held.status_code == 200 and held.headers["cache-control"] == "private, no-cache"
            assert held.content == original.content
            hit = restarted.get(fresh)
            assert hit.status_code == 200 and hit.content == original.content
            assert hit.headers["etag"] != original.headers["etag"]
    with closing(env.conn()) as conn:
        path = (
            load_settings(conn, env.config).paths.data_dir
            / conn.execute("SELECT master_path FROM images WHERE id=?", (image_id,)).fetchone()[0]
        )
        replacement = path.with_name("replacement.png")
        Image.new("RGB", (56, 72), "red").save(replacement)
        replacement.replace(path)
    with client_for(env.config, env.db_path) as after_edit:
        changed = thumbnail(after_edit.get("/gallery/part").text, image_id)
        held = after_edit.get(fresh, headers={"If-None-Match": original.headers["etag"]})
        assert held.status_code == 200 and held.headers["cache-control"] == "private, no-cache"
        served = after_edit.get(changed)
        assert served.status_code == 200
        assert held.content == served.content == assets.render_thumb(path, 192) != original.content


def test_live_picture_and_dashboard_follow_public_rendition_edits(env):
    from dataclasses import replace

    from PIL import Image

    from kitshot.persistence import masks

    env.draw(4)
    with closing(env.conn()) as c:
        cid = db.active_career_id(c)
        image_id, master = c.execute(
            "SELECT id, master_path FROM images WHERE unique_id=1001 AND is_current=1"
        ).fetchone()
        settings = load_settings(c, env.config)
        folder = settings.paths.data_dir

        def state():
            values = {}
            for mode, path in (("pictures", "/gallery/part"), ("status", "/status")):
                event = env.client.get(
                    "/events", params={"view": 1, "once": 1, "mode": mode}
                ).json()
                part = env.client.get(path).text
                url = thumbnail(part, image_id)
                revision = url.split(".")[-1].removesuffix("-192")
                assert f'data-id="{image_id}:{revision}"' in part
                response = env.client.get(url)
                assert response.status_code == 200
                values[mode] = (event[mode]["rev"], url, response.content)
            assert values["pictures"][1:] == values["status"][1:]
            return values

        def changed(before, *, pixels=True):
            after = state()
            for mode, (previous_rev, held, previous_bytes) in before.items():
                rev, url, body = after[mode]
                assert rev != previous_rev and held != url
                if pixels:
                    assert body != previous_bytes
                fallback = env.client.get(held)
                assert fallback.status_code == 200 and fallback.content == body
                assert fallback.headers["cache-control"] == "private, no-cache"
            return after

        # Preserve the legacy case in this club-colour and matte invalidation regression.
        c.execute(
            "UPDATE images SET render=json_set(render,'$.card_style','legacy_bordered') WHERE id=?",
            (image_id,),
        )
        normal = state()
        assert (
            env.client.post("/settings/save", data={"picture.background": "gunzo"}).status_code
            == 200
        )
        card = changed(normal)
        for action, previous in (("undo", card), ("redo", normal)):
            assert env.client.post("/settings", data={"action": action}).status_code == 303
            # Undo/redo return to the exact previously selected rendition.
            actual = changed(previous)
            assert actual["pictures"][1:] == (normal if action == "undo" else card)["pictures"][1:]
        kit_form = {
            "career_id": cid,
            "action": "save",
            "home.pattern": "sash",
            "home.shirt1": "purple",
            "home.shirt2": "yellow",
            "home.trim": "white",
            "home.shorts": "black",
            "gk.pattern": "plain",
            "gk.shirt1": "orange",
        }
        kit = lambda: env.client.post(
            "/club/kit", data=kit_form, headers={"Accept": "application/json"}
        )
        before_kit = state()
        assert kit().json()["reload"]
        after_kit = changed(before_kit)
        assert not kit().json()["reload"] and state() == after_kit
        run_sync(
            c,
            snapshot([replace(WORLD[0], name="New Name"), *WORLD[1:]]),
            load_settings(c, env.config),
            save_file="career.fm",
        )
        renamed = changed(after_kit)
        # Complete a real claimed mask as the worker does; no manual event bump.
        masks.enqueue_new(c, image_id, master)
        task = masks.claim(c, cid, image_id)
        assert task is not None
        path = folder / "masks/finished.png"
        path.parent.mkdir(exist_ok=True, parents=True)
        with Image.open(folder / master) as im:
            Image.new("L", im.size, 0).save(path)
        assert masks.finish(
            c,
            cid,
            task,
            masks.digest(folder / master),
            (folder / master).stat(),
            "masks/finished.png",
            publish_cutout=False,
        )
        changed(renamed)


def test_classic_and_legacy_preview_follow_selected_crop(env, monkeypatch):
    import json

    from PIL import Image, ImageDraw

    from kitshot.core.card import NEUTRAL, CardSpec, CardStyle
    from kitshot.persistence import masks
    from kitshot.persistence.settings import set_overrides
    from kitshot.render.framing import analyze
    from kitshot.web import thumbnail_identity
    from kitshot.web.routes import assets

    env.draw(1)
    monkeypatch.setattr(thumbnail_identity, "card_kits", lambda *_: None)
    monkeypatch.setattr(assets, "card_kits", lambda *_: None)
    with closing(env.conn()) as c:
        row = c.execute(
            "SELECT i.*,p.name FROM images i JOIN players p USING(career_id,unique_id)"
            " WHERE i.is_current=1"
        ).fetchone()
        image_id = row["id"]
        source = load_settings(c, env.config).paths.data_dir / row["master_path"]
        picture = Image.new("RGB", (120, 160), "navy")
        draw = ImageDraw.Draw(picture)
        draw.rectangle((60, 0, 119, 159), fill="white")
        draw.rectangle((0, 60, 119, 90), fill="orange")
        picture.save(source)
        legacy = CardSpec(row["name"], *NEUTRAL)
        old_key = legacy.published_background(False)
        c.execute(
            "UPDATE images SET published_background=?,render='{}' WHERE id=?", (old_key, image_id)
        )
        set_overrides(c, {"picture.background": "gunzo"}, env.config)

        def preview(spec, path=source):
            gallery = env.client.get("/gallery/part").text
            url = thumbnail(gallery, image_id)
            response = env.client.get(url)
            assert response.status_code == 200
            assert response.content == assets.render_thumb(path, 192, card=(spec, row["aspect"]))
            plain = env.client.get(f"/pictures/{image_id}?size=192")
            assert plain.content == response.content
            full = env.client.get(f"/pictures/{image_id}")
            assert full.content == assets.render_thumb(path, None, card=(spec, row["aspect"]))
            return url, plain.headers["etag"], response.content

        old = preview(legacy)
        crop = (0, 10, 90, 100)
        provenance = {"card_style": "classic", "prompt_mode": "match", "crop_box": crop}
        c.execute(
            "UPDATE images SET published_background='studio',render=? WHERE id=?",
            (json.dumps(provenance), image_id),
        )
        classic = CardSpec(row["name"], *NEUTRAL, style=CardStyle.CLASSIC, crop_box=crop)
        current = preview(classic)
        assert all(a != b for a, b in zip(old, current, strict=True))
        # Changing only the recorded framing of the same file invalidates both cache keys.
        changed_crop = (30, 30, 120, 120)
        provenance["crop_box"] = changed_crop
        c.execute("UPDATE images SET render=? WHERE id=?", (json.dumps(provenance), image_id))
        changed = preview(
            CardSpec(row["name"], *NEUTRAL, style=CardStyle.CLASSIC, crop_box=changed_crop)
        )
        assert all(a != b for a, b in zip(current, changed, strict=True))
        # A late matte supplies framing when no draw crop was stored.
        provenance["crop_box"] = None
        c.execute("UPDATE images SET render=? WHERE id=?", (json.dumps(provenance), image_id))
        fallback = CardSpec(row["name"], *NEUTRAL, style=CardStyle.CLASSIC)
        no_mask = preview(fallback)
        folder = load_settings(c, env.config).paths.data_dir
        mask_path = folder / "masks/classic.png"
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        matte = Image.new("L", picture.size, 0)
        draw = ImageDraw.Draw(matte)
        draw.rectangle((40, 28, 79, 77), fill=255)
        draw.rectangle((15, 78, 104, 159), fill=255)
        matte.save(mask_path)
        stamp = source.stat()
        c.execute(
            "INSERT INTO image_masks(image_id,master_path,model,status,source_sha256,mask_path,source_size,source_mtime_ns)"
            " VALUES(?,?,?,'done',?,?,?,?)",
            (
                image_id,
                row["master_path"],
                masks.MODEL,
                masks.digest(source),
                "masks/classic.png",
                stamp.st_size,
                stamp.st_mtime_ns,
            ),
        )
        framing = analyze(matte, picture.size)
        assert not framing.failures() and framing.crop_box is not None
        masked = CardSpec(row["name"], *NEUTRAL, style=CardStyle.CLASSIC, crop_box=framing.crop_box)
        late = preview(masked)
        assert all(a != b for a, b in zip(no_mask, late, strict=True))
        # Repeated URL generation and conditional delivery reuse the resolved framing.
        with monkeypatch.context() as patch:
            patch.setattr(
                thumbnail_identity, "card_spec", lambda *a, **k: pytest.fail("recomputed framing")
            )
            assert preview(masked) == late
        mask_path.write_bytes(b"invalid matte")
        assert preview(fallback) == no_mask
        provenance["crop_box"] = changed_crop
        c.execute("UPDATE images SET render=? WHERE id=?", (json.dumps(provenance), image_id))
        # A picked candidate has its own crop even though render retains the automatic crop.
        alternate = (30, 35, 120, 125)
        path = source.with_name(f"v{row['version']:03d}-pick-a0c1.png")
        picture.save(path)
        rel = path.relative_to(load_settings(c, env.config).paths.data_dir).as_posix()
        chosen = {"attempt": 0, "index": 1, "seed": 42}
        check = {
            "passed": True,
            "chosen": chosen,
            "candidates": [{**chosen, "passed": True, "crop_box": alternate}],
        }
        c.execute(
            "UPDATE images SET master_path=?,seed=42,check_result=? WHERE id=?",
            (rel, json.dumps(check), image_id),
        )
        picked = CardSpec(row["name"], *NEUTRAL, style=CardStyle.CLASSIC, crop_box=alternate)
        selected = preview(picked, path)
        assert all(a != b for a, b in zip(current, selected, strict=True))
        assert env.client.get(current[0]).content == selected[2]


@pytest.mark.parametrize(
    "model,prompt_mode",
    [("zimage_turbo", "match"), ("realvis", "studio"), ("animagine", "studio")],
)
def test_gunzo_worker_provenance_reaches_pack_and_preview(
    config_file, monkeypatch, model, prompt_mode
):
    import json
    from io import BytesIO

    from fakes import FakeRenderer, FakeTagger, FakeZImageRenderer
    from PIL import Image, ImageDraw

    from kitshot.core.card import CARD_TEXT_KEY, NEUTRAL, CardSpec, CardStyle
    from kitshot.core.job_records import JobFilter
    from kitshot.datasource.kits import load_kits
    from kitshot.persistence.jobs import load_career
    from kitshot.persistence.settings import set_overrides
    from kitshot.pipeline import worker
    from kitshot.pipeline.masking import MaskProcessor
    from kitshot.web.routes import assets

    path = synced(config_file, [WORLD[0]])
    match = prompt_mode == "match"
    renderer = FakeZImageRenderer() if match else FakeRenderer(model)
    # The same passing match silhouette as the worker framing gate, with no model assets.
    matte = Image.new("L", (512, 512))
    draw = ImageDraw.Draw(matte)
    draw.rectangle((160, 120, 331, 290), fill=255)
    draw.rectangle((40, 300, 470, 511), fill=255)
    monkeypatch.setattr(worker, "create_coarse_masker", lambda: lambda _: matte.copy())
    mask_processor = MaskProcessor(
        available=lambda _: match, factory=lambda _: lambda im: matte.resize(im.size)
    )
    with closing(db.connect(path)) as conn:
        settings = set_overrides(
            conn, {"picture.background": "gunzo", "style.model": model}, config_file
        )
        settings.paths.fm_user_dir.mkdir(exist_ok=True)
        career = load_career(conn)
        assert career is not None
        w = worker.Worker(
            conn,
            settings,
            load_kits(),
            career,
            renderer_factory=lambda key: renderer,
            tagger_factory=FakeTagger,
            fm_check=lambda: False,
            mask_processor=mask_processor,
        )
        summary = w.run(JobFilter(), limit=1, publish=False, unload=True)
        assert len(summary.done) == 1 and not summary.failed
        row = conn.execute("SELECT * FROM images WHERE is_current=1").fetchone()
        assert row["unique_id"] == WORLD[0].unique_id and row["group_name"] == "a"
        assert row["model"] == renderer.model and renderer.renders > 0
        assert json.loads(row["check_result"])["passed"]
        record = json.loads(row["render"])
        assert record["card_style"] == "classic"
        assert record["prompt_mode"] == prompt_mode
        assert ("candid match-action" in row["prompt"]) is match
        source = settings.paths.data_dir / row["master_path"]
        crop = record["crop_box"]
        if match:
            assert crop is not None
            x0, y0, x1, y1 = crop
            with Image.open(source) as master:
                assert 0 <= x0 < x1 <= master.width and 0 <= y0 < y1 <= master.height
            assert x1 - x0 == y1 - y0
        else:
            assert crop is None
        spec = CardSpec(
            WORLD[0].name, *NEUTRAL, style=CardStyle.CLASSIC, crop_box=tuple(crop) if crop else None
        )
        w.publish()
        published = conn.execute("SELECT * FROM images WHERE id=?", (row["id"],)).fetchone()
        key = spec.published_background(False)
        assert published["published_background"] == key
        pack_path = Path(published["published_path"])
        assert pack_path.is_relative_to(settings.paths.fm_user_dir / "graphics" / "kitshot")
        with Image.open(pack_path) as pack:
            assert pack.info[CARD_TEXT_KEY] == key
            pack_pixels = pack.copy()

    with client_for(config_file, path, token_path=None) as client:
        response = client.get(f"/pictures/{row['id']}")
    assert response.status_code == 200
    assert response.content == assets.render_thumb(source, None, card=(spec, row["aspect"]))
    with Image.open(BytesIO(response.content)) as preview:
        assert preview.size == pack_pixels.size and preview.mode == pack_pixels.mode
        assert preview.tobytes() == pack_pixels.tobytes()


def test_gallery_bulk_queue_and_skips(env, monkeypatch):
    from kitshot.persistence import portrait_locks

    env.draw(4)
    with closing(env.conn()) as conn:
        image_id = conn.execute(
            "SELECT id FROM images WHERE unique_id=1002 AND is_current=1"
        ).fetchone()[0]
        portrait_locks.set_lock(conn, 1, 1002, image_id)
        conn.execute(
            "INSERT INTO custom_portraits(career_id,unique_id,digest,png) VALUES(1,?,?,X'00')",
            (NEWGEN + 2, "synthetic"),
        )
    for action, kind in (("new-picture", "redraw"), ("new-face", "reroll")):

        def committed_before_wake(expected_kind=kind):
            assert env.jobs(1001) == [(1, expected_kind)]

        with patch.object(env.worker, "wake", side_effect=committed_before_wake) as wake:
            response = env.client.post(
                f"/gallery/{action}",
                data={
                    "career_id": 1,
                    "uid": ["1001", "1002", str(NEWGEN + 2), *map(str, range(2000, 2061))],
                },
                headers=BY_SCRIPT,
            )
            wake.assert_called_once()
        assert response.status_code == 200
        result = response.json()
        assert result["ok"] and (result["done"], result["skipped"]) == (1, 63)
        assert "portrait is kept" in result["message"]
        assert "remove the custom portrait first" in result["message"]
        assert env.jobs(1001) == [(1, kind)]
        assert env.jobs(1002) == []
        assert env.jobs(NEWGEN + 2) == []
    assert (
        env.client.post(
            "/gallery/new-face", data={"career_id": 2, "uid": "1001"}, headers=BY_SCRIPT
        ).status_code
        == 409
    )
    assert (
        env.client.post(
            "/gallery/new-picture",
            data={"career_id": 1, "uid": "1001"},
            headers={**BY_SCRIPT, "Origin": "http://localhost:9999"},
        ).status_code
        == 403
    )

    response = env.client.post(
        "/gallery/new-picture",
        data={"career_id": 1, "uid": "1001", "next": "/gallery?where=mine"},
    )
    assert response.status_code == 303
    assert response.headers["location"].startswith("/gallery?where=mine&msg=")

    # Cross-page JS submissions use one field even when the selection exceeds
    # Starlette's 1000-field limit. Only the current, eligible AI picture queues.
    large = ["1001", "1002", str(NEWGEN + 2), *map(str, range(2000, 2998))]
    assert len(set(large)) == 1001
    response = env.client.post(
        "/gallery/new-face",
        data={"career_id": 1, "uids": ",".join(large)},
        headers=BY_SCRIPT,
    )
    assert response.status_code == 200
    assert (response.json()["done"], response.json()["skipped"]) == (1, 1000)
    assert env.jobs(1001) == [(1, "reroll")]
    assert env.jobs(1002) == []
    assert env.jobs(NEWGEN + 2) == []

    with patch.object(env.worker, "wake") as wake:
        for fields in (
            {"uid": "1001", "uids": "1001,1002"},
            {"uids": ["1001", "1002"]},
            {"uids": "1001,"},
            {"uids": "1001, 1002"},
            {"uids": "1001,１００２"},
            {"uids": "1001,4294967296"},
            {"uids": "1," * 100_000 + "1"},
        ):
            response = env.client.post(
                "/gallery/new-picture", data={"career_id": 1, **fields}, headers=BY_SCRIPT
            )
            assert response.status_code == 400
            assert response.json()["ok"] is False
        wake.assert_not_called()
    assert env.jobs(1001) == [(1, "reroll")]

    # The image can be retired by another operation between the initial read
    # and the existing bulk action's write transaction. Reroll must refuse it.
    from kitshot.web.routes import gallery

    original_bulk = gallery.run_bulk

    def retired_before_queue(conn, career_id, uids, *args):
        conn.execute(
            "UPDATE images SET is_current=0 WHERE career_id=? AND unique_id=?",
            (career_id, NEWGEN + 4),
        )
        return original_bulk(conn, career_id, uids, *args)

    monkeypatch.setattr(gallery, "run_bulk", retired_before_queue)
    response = env.client.post(
        "/gallery/new-face",
        data={"career_id": 1, "uid": str(NEWGEN + 4)},
        headers=BY_SCRIPT,
    )
    assert response.status_code == 409
    assert env.jobs(NEWGEN + 4) == []


def test_gallery_undo_is_app_local_single_use_and_skips_changed(env, monkeypatch):
    env.draw(4)
    client = env.client

    def remove(*uids):
        result = client.post(
            "/gallery/remove", data={"career_id": 1, "uid": uids}, headers=BY_SCRIPT
        )
        assert result.status_code == 200
        return result.json()["undo_token"]

    def undo(undo_token, career=1, target=client):
        return target.post(
            "/gallery/undo", data={"career_id": career, "undo_token": undo_token}, headers=BY_SCRIPT
        )

    from kitshot.pipeline import publish

    with closing(env.conn()) as conn:
        career_key = conn.execute("SELECT key FROM careers WHERE id=1").fetchone()[0]
        pack = publish.pack_dir(load_settings(conn, env.config).paths.fm_user_dir, career_key)

    def state():
        with closing(env.conn()) as conn:
            return (
                [
                    tuple(row)
                    for row in conn.execute("SELECT unique_id,pin FROM players ORDER BY unique_id")
                ],
                [
                    tuple(row)
                    for row in conn.execute("SELECT id,is_current FROM images ORDER BY id")
                ],
                (pack / "config.xml").read_bytes(),
                sorted(path.name for path in pack.iterdir()),
            )

    issued = remove("1001", "1002")
    removed = state()
    assert undo("x" * 43).status_code == 409
    assert undo(issued, career=2).status_code == 409
    for headers in (
        {"Host": "example.invalid"},
        {"Origin": "http://localhost:9999"},
        {"X-CSRF-Token": "invalid"},
    ):
        assert (
            client.post(
                "/gallery/undo",
                data={"career_id": 1, "undo_token": issued},
                headers={**BY_SCRIPT, **headers},
            ).status_code
            == 403
        )
    with client_for(env.config, env.db_path) as other:
        assert undo(issued, target=other).status_code == 409
    assert state() == removed
    assert env.one("SELECT COUNT(*) FROM images WHERE is_current=1") == 2

    # The folder can become unavailable before the token is consumed.
    with closing(env.conn()) as conn:
        fm_folder = load_settings(conn, env.config).paths.fm_user_dir
    original_is_dir = Path.is_dir
    with monkeypatch.context() as scoped:
        scoped.setattr(Path, "is_dir", lambda path: path != fm_folder and original_is_dir(path))
        refusal = undo(issued)
        assert refusal.status_code == 409
        assert refusal.json()["retryable"] is True
    assert state() == removed
    with closing(env.conn()) as conn:
        conn.execute("UPDATE players SET pin=NULL WHERE unique_id=1002")
    result = undo(issued).json()
    assert result["ok"] and (result["restored"], result["skipped"]) == (1, 1)
    restored = state()
    replay = undo(issued)
    assert replay.status_code == 409
    assert not replay.json().get("retryable")
    assert state() == restored
    assert env.one("SELECT COUNT(*) FROM images WHERE is_current=1") == 3
    with monkeypatch.context() as scoped:
        scoped.setattr(manual, "_UNDO_TTL", 0)
        expired = remove("1001")
    removed = state()
    assert undo(expired).status_code == 409
    assert state() == removed
    assert env.one("SELECT COUNT(*) FROM images WHERE is_current=1") == 2

    # Publication can fail after the restore transaction has committed.

    issued = remove(str(NEWGEN + 4))
    with monkeypatch.context() as scoped:

        def fail_publish(*args, **kwargs):
            raise OSError("synthetic publication failure")

        scoped.setattr(manual, "publish_pack_locked", fail_publish)
        with patch.object(env.worker, "wake") as wake:
            response = undo(issued)
            assert response.status_code == 500
            assert not response.json().get("retryable")
            wake.assert_called_once()
    assert env.one("SELECT is_current FROM images WHERE unique_id=?", NEWGEN + 4) == 1
    assert env.one("SELECT COUNT(*) FROM worker_pack_due") == 1
    assert undo(issued).status_code == 409

    # A fresh issued token cannot be replayed against a newly active career.
    issued = remove(str(NEWGEN + 2))
    with closing(env.conn()) as conn:
        run_sync(
            conn,
            snapshot(WORLD, career="other"),
            load_settings(conn, env.config),
            save_file="other.fm",
            save_mtime=100,
        )
        other_career = db.active_career_id(conn)
    assert other_career != 1
    before = state()
    assert undo(issued, career=other_career).status_code == 409
    assert undo(issued).status_code == 409
    assert state() == before
