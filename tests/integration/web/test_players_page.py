"""The Players page's layout (Phase 17g): the main filters with the rest folded under "More
filters", Clear, the bulk bar's two groups of actions, the unique ID under each name, the
outline for no picture yet and the numbers' columns. Who is listed and why (Phase 17h): the
picture targets by default, and the reasons as chips in the page's language."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from contextlib import closing
from html import unescape
from io import BytesIO
from pathlib import Path

import pytest
from factories import ABROAD, NEWGEN, RIVAL, player, snapshot
from PIL import Image
from support.web import (
    KOREAN_WINDOWS,
    WorkerWebEnv,
    client_for,
    fake_worker,
    players_world,
    post_player_action,
    synced,
)

from kitshot.core.classify import Why
from kitshot.core.cutoffs import Met
from kitshot.core.records import PlayerRecord
from kitshot.i18n import Translator
from kitshot.persistence.settings import load_settings
from kitshot.pipeline.sync import run_sync
from kitshot.web.filters import PlayerPageFilter
from kitshot.web.messages import why_chip, why_chips, why_lines, why_sentence

MINE = 1001
STAR = 1002
KID = NEWGEN + 2
WORLD = [
    player(MINE, name="Mine Player", age=29),
    player(STAR, name="Famous Striker", ca=185, pa=190, club_id=ABROAD),
    player(KID, name="Rival Kid", ca=90, pa=152, club_id=RIVAL),
]
MAIN = ("q", "club", "group", "picture", "photo", "sort")
FOLDED = ("shown", "league", "ca_min", "ca_max", "pa_min", "pa_max", "origin", "role", "scope")


def roster_env(config_file: Path, world: list[PlayerRecord]) -> Iterator[WorkerWebEnv]:
    db_path = synced(config_file, world)
    worker = fake_worker(config_file, db_path)
    client = client_for(config_file, db_path, worker)
    try:
        yield WorkerWebEnv(client, db_path, worker)
    finally:
        client.close()


@pytest.fixture
def env(config_file: Path) -> Iterator[WorkerWebEnv]:
    yield from roster_env(config_file, WORLD)


@pytest.fixture
def filter_env(config_file: Path) -> Iterator[WorkerWebEnv]:
    yield from roster_env(config_file, players_world())


@pytest.fixture
def trial_players(filter_env: WorkerWebEnv, config_file: Path) -> list[tuple[str, str]]:
    people = [player(2000 - i, name=f"Trial player {i:03d}", club_id=ABROAD) for i in range(101)]
    with closing(filter_env.conn()) as conn:
        run_sync(
            conn, snapshot(people), load_settings(defaults_path=config_file), save_file="career.fm"
        )
    return [(str(p.unique_id), p.name) for p in people]


def filter_form(page: str) -> str:
    start = page.index('<form class="filters players-filters"')
    return page[start : page.index("</form>", start)]


def bulk_bar(page: str) -> str:
    start = page.index('<div class="bulk sticky bulk-players" data-bulk>')
    return page[start : page.index('<div class="table-wrap"', start)]


def names(html: str) -> list[str]:
    """The fields' names in the order they come."""
    return re.findall(r'<(?:input|select) [^>]*name="(\w+)"', html)


def test_players_list_filters(filter_env: WorkerWebEnv) -> None:
    def names(query: str) -> set[str]:
        text = filter_env.client.get(f"/players?shown=everyone&{query}").text
        return set(re.findall(r'<a href="/players/\d+">([^<]+)</a>', text))

    # By default only the picture targets (Phase 17h): in a group or queued here.
    listed = filter_env.client.get("/players").text
    assert set(re.findall(r'<a href="/players/\d+">([^<]+)</a>', listed)) == {
        "Mine Player",
        "Rival Kid",
    }
    assert names("") == {"Mine Player", "Famous Striker", "Rival Kid", "Abroad Kid"}
    assert names("scope=all") >= {"Womens Player"}
    assert names("q=striker") == {"Famous Striker"}
    assert names(f"q={STAR}") == {"Famous Striker"}
    assert names("origin=newgen") == {"Rival Kid", "Abroad Kid"}
    assert names("origin=existing") == {"Mine Player", "Famous Striker"}
    assert names("league=mine") == {"Mine Player", "Rival Kid"}
    assert names("league=other") == {"Famous Striker", "Abroad Kid"}
    assert names(f"club_id={ABROAD}") == {"Famous Striker", "Abroad Kid"}
    assert names(f"club=Club {RIVAL}") == {"Rival Kid"}
    assert names("ca_min=100&ca_max=150") == {"Abroad Kid"}
    assert names("pa_min=150&pa_max=160") == {"Rival Kid"}
    assert names("group=a") == {"Mine Player"}
    assert names("group=none") == {"Famous Striker", "Abroad Kid"}
    assert names("picture=queued") == {"Mine Player", "Rival Kid"}
    assert names("picture=yes") == set()
    assert names("sort=name&page=99") == names("")  # past the last page: the last (Phase 17b)
    assert filter_env.client.get("/players?ca_min=abc&league=bogus").status_code == 200


def test_players_pager_preserves_filter_and_sort(
    filter_env: WorkerWebEnv, trial_players: list[tuple[str, str]]
) -> None:
    first_url = "/players?q=Trial+player&shown=everyone&sort=name"
    second_url = f"{first_url}&page=2"
    rows = r'<a href="/players/(\d+)">([^<]+)</a>'
    first = unescape(filter_env.client.get(first_url).text)
    assert "101 players" in first
    assert page_boxes(first) == [("jump-top", "2", "1"), ("jump-bottom", "2", "1")]
    assert re.findall(rows, first) == trial_players[:100]
    assert f'href="{second_url}" rel="next"' in first and 'rel="prev"' not in first
    second = unescape(filter_env.client.get(second_url).text)
    assert page_boxes(second) == [("jump-top", "2", "2"), ("jump-bottom", "2", "2")]
    assert re.findall(rows, second) == trial_players[100:]
    assert f'href="{first_url}" rel="prev"' in second and 'rel="next"' not in second


def page_boxes(page: str) -> list[tuple[str, str, str]]:
    """Each pager's page box on a page: its form, the last page and the page shown."""
    return re.findall(
        r'<input type="number" name="page" form="([^"]+)" min="1" max="(\d+)" value="(\d+)"', page
    )


def test_players_pager_jumps_to_a_typed_page(
    filter_env: WorkerWebEnv, trial_players: list[tuple[str, str]]
) -> None:
    """Phase 17b: ‹ [ 1 ] / 2 › beside the count and under the list. The page box belongs to a
    GET form carrying the filters, outside the bulk form (forms cannot nest); a page past the
    last shows the last one, and one below the first the first."""
    rows = r'<a href="/players/(\d+)">([^<]+)</a>'
    page = unescape(
        filter_env.client.get("/players?q=Trial+player&sort=name&group=any&shown=everyone").text
    )
    forms = dict(
        re.findall(
            r'<form id="(jump-\w+)" method="get" action="/players" novalidate data-pager hidden>'
            r"(.*?)</form>",
            page,
        )
    )
    assert set(forms) == {"jump-top", "jump-bottom"}
    hidden = r'<input type="hidden" name="([^"]+)" value="([^"]*)">'
    for fields in forms.values():  # the filters as set, defaults left out, no page
        assert re.findall(hidden, fields) == [
            ("q", "Trial player"),
            ("shown", "everyone"),
            ("sort", "name"),
        ]
    bulk = page.index('id="bulk"')
    assert page.index('<form id="jump-top"') < bulk < page.index('form="jump-top"')
    assert page.index("</form>", bulk) < page.index('<form id="jump-bottom"')
    assert re.search(r'101 players</span>\s*<nav class="pager"', page)

    def jump(number: str) -> tuple[list[tuple[str, str]], list[tuple[str, str, str]]]:
        typed = dict(re.findall(hidden, forms["jump-top"]), page=number)
        text = unescape(filter_env.client.get("/players", params=typed).text)
        return re.findall(rows, text), page_boxes(text)

    assert jump("2") == (trial_players[100:], [("jump-top", "2", "2"), ("jump-bottom", "2", "2")])
    assert jump("9999") == jump("2")  # past the last page: the last
    assert jump("100001")[0] == trial_players[100:]
    assert jump("0")[0] == trial_players[:100] and jump("-4")[0] == trial_players[:100]
    assert jump("x")[0] == trial_players[:100]
    # One page: no pager.
    single = filter_env.client.get("/players?q=Trial+player+000&shown=everyone").text
    assert "1 players" in single and page_boxes(single) == [] and "data-pager" not in single
    korean = filter_env.client.get(
        "/players?q=Trial+player&shown=everyone", headers=KOREAN_WINDOWS
    ).text
    assert 'aria-label="다음 쪽"' in korean and 'aria-label="쪽 번호"' in korean


def test_the_main_filters_come_first_and_the_rest_fold_away(env: WorkerWebEnv) -> None:
    form = filter_form(env.client.get("/players").text)
    main, fold = form.split('<details class="filters-more">', 1)
    assert names(main) == list(MAIN)
    search_group = main.split('<div class="filter-search">', 1)[1].split("</div>", 1)[0]
    options_group = main.split('<div class="filter-options">', 1)[1].split("</div>", 1)[0]
    assert names(search_group) == ["q", "club"]
    assert names(options_group) == ["group", "picture", "photo"]
    assert names(fold) == list(FOLDED)
    # Folded while none of them is set; the button carries no count.
    assert '<summary class="button">More filters</summary>' in fold
    assert fold.index("</details>") < fold.index('<button class="primary">Filter</button>')
    # A main filter set leaves it folded.
    assert '<details class="filters-more">' in env.client.get("/players?group=a&q=x").text


@pytest.mark.parametrize(
    ("query", "count"),
    [
        ("league=mine", 1),
        ("ca_min=100", 1),
        ("ca_min=100&ca_max=150", 1),  # a range counts once
        ("pa_max=150&role=staff", 2),
        ("league=continental&ca_max=120&pa_min=140&origin=newgen&role=media&scope=all", 6),
        ("league=mine&group=a&sort=name&page=2", 1),  # main filters, sort and page do not count
        ("shown=everyone", 1),
        ("shown=targets&scope=all", 1),  # the picture targets are the default
    ],
)
def test_more_filters_opens_while_one_is_set_and_counts_them(
    env: WorkerWebEnv, query: str, count: int
) -> None:
    form = filter_form(env.client.get(f"/players?{query}").text)
    assert '<details class="filters-more" open>' in form
    assert (
        f'<summary class="button">More filters <span class="badge badge-count">{count}</span>'
        "</summary>" in form
    )
    assert PlayerPageFilter.from_query(dict(p.split("=") for p in query.split("&"))).folded == count


def test_folded_filters_keep_their_values(env: WorkerWebEnv) -> None:
    form = filter_form(env.client.get("/players?ca_min=100&scope=all&league=mine").text)
    fold = form.split('<details class="filters-more" open>', 1)[1]
    assert re.search(r'name="ca_min" min="0" max="200" value="100"', fold)
    assert re.search(r'<option value="all" selected>All players</option>', fold)
    assert re.search(r'<option value="mine" selected>My league</option>', fold)


def test_clear_is_a_button_while_a_filter_is_on_and_keeps_the_sort(env: WorkerWebEnv) -> None:
    for query in ("", "?sort=name", "?page=2"):
        assert "filter-clear" not in env.client.get(f"/players{query}").text, query
    cleared = {
        "group=a": "/players",
        "q=striker&sort=pa": "/players?sort=pa",
        "ca_min=100&league=mine&sort=name": "/players?sort=name",
        f"club_id={ABROAD}": "/players",
    }
    for query, href in cleared.items():
        form = filter_form(env.client.get(f"/players?{query}").text)
        clear = f'<a class="button filter-clear" href="{href}">Clear</a>'
        assert form.index('<button class="primary">Filter</button>') < form.index(clear), query
    assert PlayerPageFilter(q="x", league="mine", ca_min=3, sort="age", page=4).cleared() == (
        "sort=age"
    )
    korean = env.client.get("/players?group=a", headers=KOREAN_WINDOWS).text
    assert '<a class="button filter-clear" href="/players">초기화</a>' in korean
    assert "상세 필터" in korean


def test_the_bulk_bar_has_two_groups_shown_once_a_player_is_ticked(env: WorkerWebEnv) -> None:
    bar = unescape(bulk_bar(env.client.get("/players").text))
    # The count alone until a tick: the actions and Clear selection are hidden (app.js).
    assert '<span class="ticked" data-ticked>0 ticked</span>' in bar
    assert (
        '<button type="button" class="link" data-clear-ticks hidden>Clear selection</button>' in bar
    )
    acts = bar[bar.index('<div class="bulk-acts" data-when-ticked hidden>') :]
    draw, pin = acts.split('<span class="sep" aria-hidden="true"></span>', 1)
    assert re.search(r"<label>Draw in\s*<select name=\"group\">", draw)
    assert re.search(r'<option value="b" selected>Standard</option>', draw)
    assert re.findall(
        r'<button[^>]*name="action" value="([\w-]+)"[^>]*>([^<]+)</button>', draw
    ) == [
        ("generate", "Draw"),
        ("new-picture", "Redraw"),
    ]
    assert 'title="Pins them to this group. Anyone without a picture, or with one from a' in draw
    assert "title=\"A new picture of the same character, in each one's own group." in draw
    assert re.search(r"<label>Pin as\s*<select name=\"pin\">", pin)
    assert re.findall(r"<option value=\"(\w*)\">([^<]+)</option>", pin) == [
        ("never", "Never draw"),
        ("", "No pin"),
    ]
    assert re.findall(r'<button[^>]*name="action" value="([\w-]+)"[^>]*>([^<]+)</button>', pin) == [
        ("pin", "Pin"),
    ]
    # Without the script the actions show.
    assert (
        "<noscript><style>.bulk-acts[data-when-ticked][hidden] { display: flex !important; }" in bar
    )
    assert '<div class="table-wrap" data-fit>' in env.client.get("/players").text
    korean = unescape(bulk_bar(env.client.get("/players", headers=KOREAN_WINDOWS).text))
    for words in (
        ">선택 해제<",
        "<label>그룹",
        ">그리기<",
        ">다시 그리기<",
        "<label>고정",
        ">적용<",
    ):
        assert words in korean, words


def test_draw_and_redraw_say_what_they_did(env: WorkerWebEnv) -> None:
    env.worker.step()  # Mine Player (my club, group A) gets a picture
    r = post_player_action(
        env.client,
        "/players/action",
        data={"action": "new-picture", "uid": [str(MINE), str(STAR)], "next": "/players"},
    )
    text = unescape(env.client.get(r.headers["location"]).text)
    assert "Redraw: 1 queued, 1 skipped (no picture to draw again; use Draw)." in text
    r = post_player_action(
        env.client,
        "/players/action",
        data={"action": "generate", "group": "c", "uid": [str(STAR)], "next": "/players"},
    )
    assert "Draw in the Light group: 1 queued." in unescape(
        env.client.get(r.headers["location"]).text
    )
    r = post_player_action(
        env.client,
        "/players/action",
        data={"action": "new-picture", "uid": [str(KID)], "next": "/players"},
        headers=KOREAN_WINDOWS,
    )
    korean = unescape(env.client.get(r.headers["location"], headers=KOREAN_WINDOWS).text)
    assert "다시 그리기: " in korean and "‘그리기’를 쓰세요" in korean


def rows(page: str) -> dict[str, str]:
    """Each player's row by name."""
    found = re.findall(r'<tr>\s*<td><input type="checkbox" name="uid".*?</tr>', page, re.DOTALL)
    return {re.search(r'<a href="/players/\d+">([^<]+)</a>', r)[1]: r for r in found}


def test_each_name_has_its_unique_id_to_copy(env: WorkerWebEnv) -> None:
    page = env.client.get("/players?shown=everyone").text
    for uid, row in ((MINE, rows(page)["Mine Player"]), (STAR, rows(page)["Famous Striker"])):
        assert re.search(
            rf'<td class="col-name"><a href="/players/{uid}">[^<]+</a>.*?'
            rf'<button type="button" class="uid-copy" data-copy="{uid}" title="Copy unique ID">'
            rf"{uid}</button></td>",
            row,
            re.DOTALL,
        )
    assert texts(page)["js.copied"] == "Copied"
    korean = env.client.get("/players", headers=KOREAN_WINDOWS).text
    assert 'title="고유 ID 복사"' in korean and texts(korean)["js.copied"] == "복사됨"


def texts(page: str) -> dict[str, str]:
    """The catalog texts handed to the page's script."""
    found = re.search(r'<script type="application/json" id="texts">(.*?)</script>', page, re.DOTALL)
    assert found is not None
    return json.loads(found[1])


def test_no_picture_yet_shows_an_outline(env: WorkerWebEnv) -> None:
    page = env.client.get("/players").text
    outline = (
        '<span class="face none" role="img" title="No picture yet" aria-label="No picture yet">'
        '<svg viewBox="0 0 40 40" aria-hidden="true" focusable="false">'
    )
    assert all(outline in row for row in rows(page).values())
    env.worker.step()
    row = rows(env.client.get("/players").text)["Mine Player"]
    assert outline not in row and '<img class="face"' in row
    assert 'aria-label="아직 그림 없음"' in env.client.get("/players", headers=KOREAN_WINDOWS).text


def test_custom_photo_is_shown_on_both_pages_and_keeps_the_ai_picture_in_history(
    env: WorkerWebEnv,
) -> None:
    env.worker.step()
    assert post_player_action(env.client, f"/players/{MINE}/flag").status_code == 303
    base = f"/custom-portraits/{MINE}"
    photo = BytesIO()
    Image.new("RGB", (72, 90), "green").save(photo, format="JPEG")
    response = env.client.post(base, params={"career_id": 1}, content=photo.getvalue())
    assert response.status_code == 200
    roster = env.client.get("/players").text
    assert 'id="portrait-lookup"' in roster and 'id="portrait-editor"' in roster
    row = rows(roster)["Mine Player"]
    assert f'data-portrait-target="{MINE}"' in row and 'data-locked="true"' in row
    assert f'src="{base}/image?career_id=1&amp;size=96"' in row and ">Custom</span>" in row
    assert "Mine Player" not in rows(env.client.get("/players?picture=review").text)
    assert "Mine Player" not in env.client.get("/review").text
    gallery = env.client.get("/gallery?q=Mine").text
    assert f'data-id="custom-{MINE}-' in gallery and "data-quick" not in gallery
    detail = env.client.get(f"/players/{MINE}").text
    assert f'src="{base}/image?career_id=1"' in detail and "data-remove-portrait" in detail
    assert ">Last AI portrait</span>" in detail
    assert f'action="/players/{MINE}/new-picture"' not in detail
    assert env.client.post(base + "/remove", params={"career_id": 1}).status_code == 200
    restored = env.client.get(f"/players/{MINE}").text
    assert "data-remove-portrait" not in restored.split('id="portrait-editor"')[0]
    assert f'action="/players/{MINE}/new-picture"' in restored
    assert "Mine Player" in rows(env.client.get("/players?picture=review").text)


def hide_abilities(env: WorkerWebEnv, hide: bool = True) -> None:
    """Settings' Hide CA/PA (display.hide_abilities), on by default; the tests' world shows them."""
    reply = env.client.post(
        "/settings/save", data={"display.hide_abilities": "on" if hide else "off"}
    )
    assert reply.json()["ok"]


def test_ca_and_pa_show_while_settings_do_not_hide_them(env: WorkerWebEnv) -> None:
    page = env.client.get("/players?shown=everyone").text
    assert "data-show-player-abilities" not in page and "data-player-ability" not in page
    head = page[page.index("<thead>") : page.index("</thead>")]
    assert re.findall(r'<th class="num">([^<]+)</th>', head) == ["Age", "CA", "PA"]
    row = rows(page)["Famous Striker"]
    assert re.findall(r'<td class="num">([^<]+)</td>', row)[1:] == ["185", "190"]
    assert names(filter_form(page)).count("ca_min") == 1
    assert '<option value="ca" selected>Sort by CA</option>' in page
    # Best first by default.
    assert list(rows(page)) == ["Famous Striker", "Rival Kid", "Mine Player"]


def test_hidden_ca_and_pa_leave_no_column_filter_or_sort(env: WorkerWebEnv) -> None:
    """Hide CA/PA (user, 2026-11-29): nothing on the page gives them away, and the query string
    cannot ask for a range or an order by them."""
    hide_abilities(env)
    page = env.client.get("/players?shown=everyone").text
    head = page[page.index("<thead>") : page.index("</thead>")]
    assert re.findall(r'<th class="num">([^<]+)</th>', head) == ["Age"]
    assert ">CA<" not in page and ">PA<" not in page and "185" not in page
    assert names(filter_form(page)) == [*MAIN, "shown", "league", "origin", "role", "scope"]
    sorts = re.findall(r'<option value="(\w+)"[^>]*>Sort by', page)
    assert sorts == ["name", "age", "club"]
    assert '<option value="name" selected>Sort by name</option>' in page
    assert list(rows(page)) == ["Famous Striker", "Mine Player", "Rival Kid"]  # by name
    asked = env.client.get("/players?shown=everyone&sort=ca&ca_min=150").text
    assert list(rows(asked)) == ["Famous Striker", "Mine Player", "Rival Kid"]
    # The range is ignored, so no filter is on.
    assert "filter-clear" not in env.client.get("/players?ca_min=150&pa_max=1").text
    f = PlayerPageFilter.from_query({"sort": "pa", "pa_min": "1"}, hide_abilities=True)
    assert (f.sort, f.pa_min, f.folded) == ("name", None, 0)
    korean = env.client.get("/players", headers=KOREAN_WINDOWS).text
    assert "CA 최소" not in korean
    hide_abilities(env, False)
    assert ">CA<" in env.client.get("/players?shown=everyone").text


def test_the_player_page_says_draw_and_redraw_too(env: WorkerWebEnv) -> None:
    """Draw and Redraw on a player's page as on the list's bar (Phase 17g, at the user's
    request); the Gallery's cards say Redraw too (test_gallery.py)."""
    page = unescape(env.client.get(f"/players/{STAR}").text)  # no picture yet
    assert re.search(
        rf'<form method="post" action="/players/{STAR}/generate" class="inline">.*?'
        r'<label>Draw in <select name="group">.*?<button class="primary">Draw</button>',
        page,
        re.DOTALL,
    )
    assert f'action="/players/{STAR}/new-picture"' not in page
    env.worker.step()  # Mine Player gets a picture
    page = unescape(env.client.get(f"/players/{MINE}").text)
    assert f'action="/players/{MINE}/generate"' not in page
    assert re.search(
        rf'<form method="post" action="/players/{MINE}/new-picture">.*?'
        r'<button class="primary" title="A new picture of the same character[^"]*">Redraw</button></form>',
        page,
        re.DOTALL,
    )
    korean = unescape(env.client.get(f"/players/{MINE}", headers=KOREAN_WINDOWS).text)
    assert ">다시 그리기</button></form>" in korean
    korean = unescape(env.client.get(f"/players/{STAR}", headers=KOREAN_WINDOWS).text)
    assert "<label>그룹 <select" in korean and '<button class="primary">그리기</button>' in korean
    # The messages name the buttons.
    r = post_player_action(env.client, f"/players/{MINE}/new-picture")
    assert "Redraw queued." in unescape(env.client.get(r.headers["location"]).text)
    r = post_player_action(env.client, f"/players/{STAR}/new-face")
    text = unescape(env.client.get(r.headers["location"]).text)
    assert "Famous Striker: in no group; use Draw and choose one" in text
    r = post_player_action(env.client, f"/players/{STAR}/new-face", headers=KOREAN_WINDOWS)
    korean = unescape(env.client.get(r.headers["location"], headers=KOREAN_WINDOWS).text)
    assert "그룹이 없습니다. ‘그리기’로 그룹을 골라 주세요" in korean


# --- who is listed and why (Phase 17h) -------------------------------------------------------


def listed(page: str) -> set[str]:
    return set(rows(page))


def test_the_list_shows_the_picture_targets_and_everyone_is_one_choice_away(
    env: WorkerWebEnv,
) -> None:
    """D6: by default the people this app draws; a pre-existing star abroad with no group
    (Famous Striker) only under "Everyone in the save", which a search offers with its count."""
    page = env.client.get("/players").text
    assert listed(page) == {"Mine Player", "Rival Kid"} and "2 players" in page
    shown = re.search(r'<select name="shown"[^>]*>(.*?)</select>', filter_form(page))
    assert shown is not None
    assert re.findall(r'<option value="(\w+)" ?(selected)?>([^<]+)</option>', shown[1]) == [
        ("targets", "selected", "Picture targets"),
        ("everyone", "", "Everyone in the save"),
    ]
    assert (
        'title="Picture targets: in a group, with a picture, queued, in review or pinned"' in page
    )
    assert "Showing picture targets only." not in page  # no search: nothing hidden to offer
    everyone = env.client.get("/players?shown=everyone").text
    assert listed(everyone) == {"Mine Player", "Famous Striker", "Rival Kid"}
    assert "3 players" in everyone and "Showing picture targets only." not in everyone

    # A search that finds someone who is not a target offers everyone, with the count.
    searched = env.client.get("/players?q=famous").text
    assert listed(searched) == set() and "No players match." in searched
    offer = (
        '<p class="muted small">Showing picture targets only. <a href="/players?q=famous'
        '&amp;shown=everyone">Show everyone in the save (1)</a></p>'
    )
    assert offer in searched
    assert "Show everyone" not in env.client.get("/players?q=mine").text  # nothing more there
    club = env.client.get(f"/players?club_id={ABROAD}").text
    assert "Show everyone in the save (1)" in club
    korean = env.client.get("/players?q=famous", headers=KOREAN_WINDOWS).text
    assert "그림 대상만 보고 있습니다." in korean and "세이브 전체 보기(1명)" in korean
    korean = env.client.get("/players", headers=KOREAN_WINDOWS).text
    assert '<option value="targets" selected>그림 대상</option>' in korean
    assert '<option value="everyone" >세이브 전체</option>' in korean


def why_cell(row: str) -> str:
    found = re.search(r'<td class="why">(.*?)</td>', row, re.DOTALL)
    assert found is not None
    return found[1].strip()


def test_why_chips_name_the_cut_each_player_met(env: WorkerWebEnv) -> None:
    page = rows(env.client.get("/players?shown=everyone").text)
    assert why_cell(page["Mine Player"]) == (
        '<span class="why-chip" title="In my club&#39;s first team">First team</span>'
    )
    assert why_cell(page["Rival Kid"]) == (
        '<span class="why-chip" title="Newgen, in my league: PA 152 (151+)">'
        "My league · PA 151+</span>"
    )
    assert why_cell(page["Famous Striker"]) == ""  # no rule picks them
    # Why they are kept up to date goes with the auto-update tag.
    assert (
        '<span class="tag" title="Drawn again when they change club or look older, so the picture'
        ' stays up to date.">auto-update</span>' in page["Mine Player"]
    )
    korean = rows(env.client.get("/players", headers=KOREAN_WINDOWS).text)
    assert (
        why_cell(korean["Mine Player"]) == '<span class="why-chip" title="내 구단 1군">1군</span>'
    )
    assert why_cell(korean["Rival Kid"]) == (
        '<span class="why-chip" title="생성 선수, 내 리그: PA 152 (151+)">내 리그 · PA 151+</span>'
    )
    detail = env.client.get(f"/players/{KID}", headers=KOREAN_WINDOWS).text
    assert "생성 선수, 내 리그: PA 152 (151+)" in detail
    assert "<dt>CA / PA</dt><dd>90 / 152</dd>" in detail


def test_hidden_ca_and_pa_leave_the_cut_out_of_the_reasons(
    env: WorkerWebEnv, tmp_path: Path
) -> None:
    """ "My league", not "My league · PA 151+"; the player page has no CA / PA either."""
    hide_abilities(env)
    page = rows(env.client.get("/players").text)
    assert why_cell(page["Rival Kid"]) == (
        '<span class="why-chip" title="Newgen, in my league">My league</span>'
    )
    korean = rows(env.client.get("/players", headers=KOREAN_WINDOWS).text)
    assert why_cell(korean["Rival Kid"]) == (
        '<span class="why-chip" title="생성 선수, 내 리그">내 리그</span>'
    )
    detail = env.client.get(f"/players/{KID}").text
    assert "Newgen, in my league<" in detail
    assert "CA / PA" not in detail
    # The setup banner prints FM27's folder under tmp_path, which can hold .../pytest-151/...
    page_text = detail.replace(str(tmp_path), "")
    assert "152" not in page_text and "151" not in page_text


def test_hidden_reasons_name_where_and_what_but_no_cut() -> None:
    en, ko = Translator("en"), Translator("ko")
    everywhere = Why("cut", met=Met("CA", 170, 165), who="newgen")
    youth = Why("part_cut", met=Met("PA", 150, 140, share=0.05), part="youth")
    assert why_chip(everywhere, en) == "CA 165+"
    assert (why_chip(everywhere, en, True), why_sentence(everywhere, en, True)) == (
        "Everywhere",
        "Newgen, everywhere",
    )
    assert (why_chip(everywhere, ko, True), why_sentence(everywhere, ko, True)) == (
        "전체 기준",
        "생성 선수, 전체 기준",
    )
    assert why_chip(youth, en) == "Youth team · PA 140+"
    assert (why_chip(youth, en, True), why_sentence(youth, en, True)) == (
        "Youth team",
        "In my club's youth or reserve team",
    )
    # Both cuts in my league: one chip once the numbers are gone.
    league = [Why("cut", met=Met(a, 120, 110), who="newgen", where="league") for a in ("CA", "PA")]
    assert len(why_chips({"why": league}, en)) == 2
    assert why_chips({"why": league}, en, hide=True) == [("My league", "Newgen, in my league")]
    assert why_lines({"why": league}, en, hide=True) == ["Newgen, in my league"]


def test_row_queue_json_and_native_form(env: WorkerWebEnv, monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    wake = Mock()
    monkeypatch.setattr(env.worker, "wake", wake)
    url = "/players?shown=everyone"
    page = env.client.get(url).text
    roster = rows(page)
    assert f'form="queue-player-{MINE}"' in roster["Mine Player"]
    assert "Prioritize</button>" in roster["Mine Player"]
    assert "+ Queue</button>" in roster["Famous Striker"]
    assert f'action="/players/{STAR}/queue-add"' in page
    assert f'action="/players/{MINE}/queue-prioritize"' in page
    # The independent forms follow the bulk form; the row submitters explicitly own them.
    assert page.index(f'id="queue-player-{STAR}"') > page.index("</table>")
    headers = {"Accept": "application/json"}
    fields = {"career_id": "1", "next": url}
    added = env.client.post(
        f"/players/{STAR}/queue-add", data={**fields, "group": "a"}, headers=headers
    ).json()
    assert added["ok"] and added["row"]["state"] == ["st q", "queued: first picture"]
    assert wake.call_count == 1
    with closing(env.conn()) as conn:
        assert tuple(
            conn.execute(
                "SELECT j.group_name,j.manual,j.tier,p.pin FROM jobs j JOIN players p "
                "USING(career_id,unique_id) WHERE j.unique_id=? AND j.status='queued'",
                (STAR,),
            ).fetchone()
        ) == ("b", 1, 0, "b")
    saved_header = env.client.headers.pop("X-CSRF-Token")
    try:
        promoted = env.client.post(
            f"/players/{MINE}/queue-prioritize", data={**fields, "csrf_token": saved_header}
        )
    finally:
        env.client.headers["X-CSRF-Token"] = saved_header
    assert promoted.status_code == 303 and promoted.headers["location"].startswith(url + "&")
    assert wake.call_count == 2
    with closing(env.conn()) as conn:
        assert tuple(
            conn.execute(
                "SELECT j.group_name,j.manual,j.tier,p.pin FROM jobs j JOIN players p "
                "USING(career_id,unique_id) WHERE j.unique_id=? AND j.status='queued'",
                (MINE,),
            ).fetchone()
        ) == ("a", 1, 0, None)
    roster = rows(env.client.get(url).text)
    assert "data-player-queue-button" not in roster["Mine Player"]
    assert "data-player-queue-button" not in roster["Famous Striker"]
    # A stale duplicate request must not change rank, and a stale career cannot enqueue.
    rank = env.one("SELECT rank FROM jobs WHERE unique_id=? AND status='queued'", MINE)
    assert not env.client.post(
        f"/players/{MINE}/queue-prioritize", data=fields, headers=headers
    ).json()["ok"]
    assert env.one("SELECT rank FROM jobs WHERE unique_id=? AND status='queued'", MINE) == rank
    assert not env.client.post(
        f"/players/{KID}/queue-prioritize", data={"career_id": "999"}, headers=headers
    ).json()["ok"]
    assert env.one("SELECT manual FROM jobs WHERE unique_id=? AND status='queued'", KID) == 0
    assert (
        env.client.post(
            f"/players/{KID}/queue-prioritize", data=fields, headers={"X-CSRF-Token": ""}
        ).status_code
        == 403
    )


def test_row_queue_refuses_changed_eligibility_and_uses_existing_group(
    env: WorkerWebEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kitshot.pipeline import manual

    url = "/players?shown=everyone&scope=all"
    fields = {"career_id": "1"}
    headers = {"Accept": "application/json"}
    with closing(env.conn()) as conn:
        conn.execute("UPDATE players SET group_name='c' WHERE unique_id=?", (STAR,))
        conn.execute("UPDATE jobs SET status='running' WHERE unique_id=?", (MINE,))
        conn.execute("UPDATE players SET age=NULL WHERE unique_id=?", (KID,))
    roster = rows(env.client.get(url).text)
    assert "data-player-queue-button" not in roster["Mine Player"]
    assert "data-player-queue-button" not in roster["Rival Kid"]
    assert "+ Queue</button>" in roster["Famous Striker"]
    assert not env.client.post(
        f"/players/{MINE}/queue-prioritize", data=fields, headers=headers
    ).json()["ok"]
    assert not env.client.post(
        f"/players/{KID}/queue-prioritize", data=fields, headers=headers
    ).json()["ok"]
    with closing(env.conn()) as conn:
        conn.execute("UPDATE players SET in_scope=0 WHERE unique_id=?", (STAR,))
    assert not env.client.post(f"/players/{STAR}/queue-add", data=fields, headers=headers).json()[
        "ok"
    ]
    assert env.one("SELECT pin FROM players WHERE unique_id=?", STAR) is None
    with closing(env.conn()) as conn:
        conn.execute("UPDATE players SET in_scope=1 WHERE unique_id=?", (STAR,))

    original_generate = manual.generate

    def changed_before_lock(conn, career_id, uids, settings, group, **kwargs):
        # Simulate a sync between the optimistic offer and the pipeline's write lock.
        conn.execute("UPDATE players SET age=NULL WHERE unique_id=?", (STAR,))
        return original_generate(conn, career_id, uids, settings, group, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(manual, "generate", changed_before_lock)
        assert not env.client.post(
            f"/players/{STAR}/queue-add", data=fields, headers=headers
        ).json()["ok"]
    assert env.one("SELECT pin FROM players WHERE unique_id=?", STAR) is None
    assert env.one("SELECT status FROM jobs WHERE unique_id=?", STAR) is None
    with closing(env.conn()) as conn:
        conn.execute("UPDATE players SET age=20 WHERE unique_id=?", (STAR,))
    assert env.client.post(f"/players/{STAR}/queue-add", data=fields, headers=headers).json()["ok"]
    assert env.one("SELECT group_name FROM jobs WHERE unique_id=? AND status='queued'", STAR) == "c"


def test_row_queue_offer_with_picture_and_lock_facts(conn, config_file):
    """The batched eligibility query supplies role defaults, current pictures and locks."""
    from support.portrait_fixtures import insert_portrait

    from kitshot.persistence import player_queue
    from kitshot.web.routes.players import _queue_offer

    settings = load_settings(conn, config_file)
    run_sync(conn, snapshot(WORLD), settings, save_file="synthetic.fm")
    conn.execute("UPDATE jobs SET status='cancelled' WHERE unique_id=?", (MINE,))
    conn.execute("UPDATE players SET group_name=NULL WHERE unique_id=?", (MINE,))
    people = player_queue.queue_people(conn, 1, [MINE, STAR])
    assert _queue_offer(people[MINE], settings, 1) == ("queue-add", "a")
    assert _queue_offer(people[STAR], settings, 1) == ("queue-add", "b")
    image = insert_portrait(
        conn,
        settings.paths.data_dir,
        {
            "career_id": 1,
            "unique_id": MINE,
            "version": 1,
            "master_path": "synthetic.png",
            "is_current": 1,
        },
        Image.new("RGB", (8, 8)),
    )
    assert _queue_offer(player_queue.queue_people(conn, 1, [MINE])[MINE], settings, 1) is None
    conn.execute("UPDATE images SET group_name='c' WHERE id=?", (image,))
    assert _queue_offer(player_queue.queue_people(conn, 1, [MINE])[MINE], settings, 1) == (
        "queue-add",
        "a",
    )
    conn.execute(
        "INSERT INTO portrait_locks(career_id,unique_id,image_id,locked_at) VALUES(1,?,?,'today')",
        (MINE, image),
    )
    conn.execute(
        "INSERT INTO custom_portraits(career_id,unique_id,digest,png) VALUES(1,?,'synthetic',X'00')",
        (STAR,),
    )
    people = player_queue.queue_people(conn, 1, [MINE, STAR])
    assert _queue_offer(people[MINE], settings, 1) is None
    assert _queue_offer(people[STAR], settings, 1) is None
