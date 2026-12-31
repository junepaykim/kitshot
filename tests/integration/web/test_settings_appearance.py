"""The Appearance tab (Phase 17l): age looks as one table of the players' groups side by side and
one of staff and media, each column Auto (an even spread) or Custom, an empty cell for a look not
used, All -1 / All +1 as one change; then players at my club, height and build, personality."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from html import unescape
from pathlib import Path

import pytest
from factories import MANUAL_MODE, MY_CLUB, media_person, player, snapshot, staff_member
from fastapi.testclient import TestClient
from starlette.datastructures import FormData
from support.web import KOREAN_WINDOWS, autosave, client_for, fake_worker

from kitshot.core.age import TABLES
from kitshot.i18n import Translator
from kitshot.persistence import db
from kitshot.persistence.settings import load_settings, set_overrides
from kitshot.pipeline.sync import run_sync
from kitshot.runtime.worker_service import WorkerService
from kitshot.web.dependencies import AppDependencies
from kitshot.web.forms import (
    change_lines,
    describe_key,
    input_text,
    label_parts,
    parse_settings_changes,
    setting_field,
    value_text,
)

MINE = 1030  # at my club, 19: my club's W03 (19-21)
PALETTE = "style.palette_mode"
REALISM = "style.face_realism"
WEIGHT = "personality.weight"


@pytest.fixture
def client(config_file: Path) -> Iterator[TestClient]:
    db_path = load_settings(defaults_path=config_file).paths.db_path
    conn = db.connect(db_path)
    settings = set_overrides(conn, MANUAL_MODE, config_file)
    people = snapshot(
        [player(MINE, age=19)],
        staff=[staff_member(3000 + n, age=age) for n, age in enumerate((25, 30, 45))],
        media=[
            media_person(4000, age=29),
            media_person(4001, age=40),
            media_person(4002, age=55),
            media_person(4003, age=61, nation=99),  # from abroad: no picture, not counted
        ],
    )
    run_sync(conn, people, settings, save_file="career.fm")
    # MINE already has a picture at my club's W03: a new look re-draws them.
    conn.execute(
        "INSERT INTO images (career_id, unique_id, version, reason, group_name, club_id, age_band,"
        " model, prompt, negative_prompt, seed, is_current, created_at)"
        " VALUES (1, ?, 1, 'initial', 'a', ?, 'W03', 'm', 'p', 'n', 1, 1, 'now')",
        (MINE, MY_CLUB),
    )
    conn.execute("UPDATE jobs SET status = 'done' WHERE unique_id = ?", (MINE,))
    conn.close()
    c = client_for(config_file, db_path, fake_worker(config_file, db_path))
    yield c
    c.close()


def appearance(client: TestClient, **headers: str) -> str:
    page = unescape(client.get("/settings/advanced", headers=headers).text)
    found = re.search(
        r'<section class="tab-panel" id="tab-appearance".*?</section>', page, re.DOTALL
    )
    assert found is not None
    return found[0]


def shown(page: str, key: str) -> str:
    found = re.search(rf'data-effective="{re.escape(key)}">([^<]*)</span>', page)
    assert found is not None, key
    return found[1]


def columns(table_html: str) -> list[str]:
    head = re.search(r"<thead>.*?</thead>", table_html, re.DOTALL)[0]
    return [re.sub(r"<[^>]+>", "", th) for th in re.findall(r'<th scope="col">(.*?)</th>', head)]


def test_appearance_holds_age_looks_then_how_players_look(client: TestClient) -> None:
    tab = appearance(client)
    assert '<h2 class="tab-title">Appearance</h2>' in tab
    order = ['id="section-age"', 'id="section-my_club"', 'id="section-body"']
    order.append('id="section-personality"')
    places = [tab.index(marker) for marker in order]
    assert places == sorted(places)
    # Two tables, no longer six stacked cards.
    players = re.search(
        r'<table class="age-table cols-4" id="age-players">.*?</table>', tab, re.DOTALL
    )
    others = re.search(
        r'<table class="age-table cols-2" id="age-others">.*?</table>', tab, re.DOTALL
    )
    assert players and others
    assert columns(players[0]) == [
        "Look", "Detailed · my club", "Detailed · elsewhere", "Standard", "Light",
    ]  # fmt: skip
    assert columns(others[0]) == [
        "Look",
        "My club's staff",
        "Media and agents",
    ]
    for table in TABLES:
        assert f'id="section-age-{table}"' not in tab
    # Every row of both tables: the look's number, name and prompt words (staff's too).
    for html in (players[0], others[0]):
        assert re.findall(r'<span class="look-no">(\d+)</span>', html) == [
            str(n) for n in range(1, 13)
        ]
        assert '<span class="look-name">Veteran look</span>' in html
        assert '<span class="look-name">Senior look</span>' in html
        assert ">older, graceful</span>" in html
    korean = appearance(client, **KOREAN_WINDOWS)
    assert '<h2 class="tab-title">외형</h2>' in korean and "<legend>나이 표현" in korean


def test_players_tables_are_custom_and_the_media_table_is_spread(client: TestClient) -> None:
    tab = appearance(client)
    for table in ("a_my_club", "a_other_club", "b", "c"):
        assert re.search(rf'name="age.{table}.mode" value="manual"[^>]* checked', tab)
        assert f'name="age.{table}.W05"' in tab and f'name="age.{table}.start"' not in tab
        assert f'data-shift="{table}" data-step="-1"' in tab  # All −1 / All +1, with the script
    for table in ("staff", "media"):
        assert re.search(rf'name="age.{table}.mode" value="auto"[^>]* checked', tab)
        assert f'name="age.{table}.start"' in tab and f'name="age.{table}.W05"' not in tab
        assert f'data-shift="{table}"' not in tab
    # Its own labels, not the cutoffs' "Auto (top %)".
    assert "<span>Auto</span>" in tab and "<span>Custom</span>" in tab and "top %" not in tab
    # The journalists' ages greyed: W04 to W12 over 30-60; how many with a picture have each.
    looks = ("W03", "W04", "W05", "W10", "W11", "W12")
    media = {look: shown(tab, f"ages.media.{look}") for look in looks}
    assert media == {
        "W03": "Not used", "W04": "30 and under", "W05": "31–35", "W10": "52–55",
        "W11": "56–59", "W12": "60 and over",
    }  # fmt: skip
    counts = {look: shown(tab, f"ages.media.{look}.n") for look in ("W04", "W07", "W10", "W12")}
    assert counts == {"W04": "1 now", "W07": "1 now", "W10": "1 now", "W12": "0 now"}  # 61: abroad
    korean = appearance(client, **KOREAN_WINDOWS)
    assert shown(korean, "ages.media.W04.n") == "현재 1명"
    assert shown(korean, "ages.media.W04") == "30세 이하"
    assert "ages.b.W05.n" not in tab  # the players' tables are not counted
    # An empty cell is a look not used.
    assert re.search(
        r'name="age.b.W03" data-key data-default="" value="" placeholder="Not used"', tab
    )


def test_a_players_table_switched_to_auto_and_back(client: TestClient) -> None:
    data = autosave(client, **{"age.a_my_club.mode": "auto"})
    assert data["ok"] and data["reload"]
    # The player of 19 moves from W03 to W02 (17-19): re-drawn, and the message says so.
    assert "1 queued (1 for a new age look)" in data["message"]
    assert data["effective"]["ages.a_my_club.W02"] == "17–19"
    assert data["effective"]["ages.a_my_club.W01"] == "16 and under"
    tab = appearance(client)
    assert 'name="age.a_my_club.start"' in tab and 'name="age.a_my_club.W03"' not in tab
    assert shown(tab, "ages.a_my_club.W10") == "34 and over"
    assert 'data-shift="a_my_club"' not in tab
    # A spread input changes the greyed ages in place.
    data = autosave(client, **{"age.a_my_club.end": "40"})
    assert data["ok"] and not data["reload"]
    assert data["effective"]["ages.a_my_club.W10"] == "40 and over"
    # History names the table and its mode in its own words.
    page = unescape(client.get("/settings/advanced").text)
    assert "Age looks: Detailed at my club · Ages: Custom → <strong>Auto</strong>" in page

    back = autosave(client, **{"age.a_my_club.mode": "manual"})
    assert back["ok"] and back["reload"]
    # The spread copied: W02 stays at 17, W03 starts at 20 (16-40 since the edit above).
    assert "age.a_my_club.W02" not in back["fields"]
    assert back["fields"]["age.a_my_club.W03"]["text"] == "20"
    assert back["fields"]["age.a_my_club.W01"]["text"] == "0"


def test_all_minus_one_is_one_change_with_its_own_name(client: TestClient) -> None:
    before = load_settings_values(client)
    data = autosave(client, **{"shift.age.b": "-1"})
    assert data["ok"] and data["changed"]
    assert data["message"].startswith("Saved: Standard: every age -1.")
    assert data["fields"]["age.b.W02"] == {"value": 14, "text": "14", "changed": True}
    assert data["fields"]["age.b.W09"]["text"] == "28"
    assert "age.b.W03" not in data["fields"]  # not used: left as it is
    assert "Standard: every age -1" in unescape(data["history_html"])
    assert data["history_count"] == 1
    undone = client.post("/settings", data={"action": "undo"})
    assert undone.status_code == 303
    assert load_settings_values(client) == before
    # A spread table has nothing to shift; a shift that is not a whole number is refused.
    assert not autosave(client, **{"shift.age.media": "1"})["changed"]
    bad = autosave(client, **{"shift.age.b": "soon"})
    assert not bad["ok"] and "shift.age.b" in bad["errors"]
    korean = client.post("/settings/save", data={"shift.age.c": "1"}, headers=KOREAN_WINDOWS).json()
    assert korean["message"].startswith("저장함: 간편: 모든 나이 +1.")


def load_settings_values(client: TestClient) -> dict[str, object]:
    page = client.get("/settings/advanced").text
    return dict(
        re.findall(
            r'name="(age\.[a-z_]+\.W\d\d)" data-key data-default="[^"]*" value="([^"]*)"', page
        )
    )


@pytest.mark.parametrize("lang", ["en", "ko"])
def test_every_tables_mode_and_spread_have_labels(lang: str) -> None:
    t = Translator(lang)
    for table in TABLES:
        for leaf in ("mode", "from", "to", "start", "end"):
            key = f"age.{table}.{leaf}"
            label, values = label_parts(key, t)
            assert label and t.has(label), key
            assert describe_key(key, t).endswith(t(label, **values))
        assert value_text("auto", t, f"age.{table}.mode") == t("settings.choice.age_mode.auto")
    assert value_text("manual", Translator("en"), "age.b.mode") == "Custom"
    assert value_text("auto", Translator("en"), "cutoffs.mode") == "Auto (top %)"


@pytest.mark.parametrize("level", ["basic", "advanced"])
@pytest.mark.parametrize("lang", ["en", "ko"])
def test_palette_segments_keep_per_mode_help_and_align_the_default(
    client: TestClient, level: str, lang: str
) -> None:
    headers = KOREAN_WINDOWS if lang == "ko" else {}
    page = unescape(client.get(f"/settings/{level}", headers=headers).text)
    panel = page.split('class="portrait-style"', 1)[1].split('id="portrait-gender"', 1)[0]
    if lang == "en":
        label = "FM appearance"
        labels = ("Faithful", "Stylized", "Free")
        tips = (
            (
                "Accurately reflects the player's FM appearance. Hair colors will naturally skew "
                "toward black and brown."
            ),
            (
                "Builds on the player's FM appearance with stylized color and feature variations "
                "for natural diversity."
            ),
            "Ignores FM appearance traits for maximum visual variety.",
        )
        summaries = (
            "Keeps hair color close to FM.",
            "Varies hair shades and accents based on FM.",
            "Chooses hair freely, with the widest eye palette.",
        )
        note = "All modes use the FM skin tone when available."
        help_text = (
            "New faces use the selected mode. Existing faces keep their assigned appearance."
        )
    else:
        label = "FM 외형 반영"
        labels = ("원본 충실", "스타일 보정", "미반영")
        tips = (
            "선수의 외형을 정확히 반영합니다. 검은 머리색, 갈색 머리색 등으로 편중됩니다.",
            "선수 외형을 기반으로 변주를 주어 자연스럽게 분산합니다.",
            "선수 외형을 반영하지 않아 가장 다양하게 나옵니다.",
        )
        summaries = (
            "FM 머리색에 가깝게 표현합니다.",
            "FM 머리색을 바탕으로 변주를 줍니다.",
            "머리색은 자유롭게, 눈 색은 가장 다양하게 표현합니다.",
        )
        note = "FM 피부색 정보가 있으면 모든 모드에서 반영합니다."
        help_text = (
            "새 얼굴에는 선택한 모드가 적용됩니다. 기존 얼굴은 이미 정해진 외형을 유지합니다."
        )
    row = re.search(
        rf'<div class="field ([^"]*)" data-field>\s*<span class="name">{label} .*?</div>',
        panel,
        re.DOTALL,
    )
    assert row is not None
    assert "wide" not in row[1].split()
    assert (
        f'<span class="seg-field" role="radiogroup" aria-label="{label}" '
        'aria-describedby="palette-note">' in row[0]
    )
    if level == "advanced":
        assert re.search(r'</span>\s*</span>\s*<span class="field-note">', row[0])
        default = Translator(lang)("settings.default", value=labels[0])
        assert f'<span class="muted small" data-default-note hidden>{default}</span>' in row[0]
        assert 'class="reset-one" data-use-default' in row[0]
    assert help_text in row[0]
    assert f'id="palette-note">{note}</p>' in panel
    options = re.findall(
        r'<label><input type="radio" name="style\.palette_mode" value="(\w+)" ([^>]*)>'
        r'<span title="([^"]+)">([^<]+)</span></label>',
        row[0],
    )
    assert [value for value, *_ in options] == ["faithful", "stylized", "free"]
    for (value, attrs, tip, text), expected_label, expected_tip, summary in zip(
        options, labels, tips, summaries, strict=True
    ):
        assert "data-key" in attrs and 'data-default="faithful"' in attrs
        assert ("checked" in attrs) == (value == "faithful")
        assert text == expected_label and tip == expected_tip
        assert f'<p class="portrait-help palette-{value}-help muted small">{summary}</p>' in panel
    assert "palette-options" not in panel


@pytest.mark.parametrize("level", ["basic", "advanced"])
@pytest.mark.parametrize("lang", ["en", "ko"])
def test_realism_segments_and_help(client: TestClient, level: str, lang: str) -> None:
    headers = KOREAN_WINDOWS if lang == "ko" else {}
    page = unescape(client.get(f"/settings/{level}", headers=headers).text)
    t = Translator(lang)
    panel = page.split('class="portrait-style"', 1)[1].split('id="portrait-gender"', 1)[0]
    label = t("settings.label.face_realism")
    assert f'role="radiogroup" aria-label="{label}"' in panel
    options = re.findall(
        r'<label><input type="radio" name="style\.face_realism" value="(\w+)" ([^>]*)>'
        r"<span>([^<]+)</span></label>",
        panel,
    )
    assert [value for value, *_ in options] == ["realistic", "standard"]
    for mode, attrs, text in options:
        assert text == t(f"settings.choice.face_realism.{mode}")
        assert 'data-default="realistic"' in attrs and "data-key" in attrs
        assert ("checked" in attrs) == (mode == "realistic")
        summary = t(f"settings.realism_help.{mode}")
        assert f'<p class="portrait-help realism-{mode}-help muted small">{summary}</p>' in panel


@pytest.mark.parametrize("combined", [False, True])
def test_realism_history_reuses_selection_and_does_not_wake_worker(
    client: TestClient, config_file: Path, monkeypatch: pytest.MonkeyPatch, combined: bool
) -> None:
    page = client.get("/settings/basic").text
    revision = re.search(r'data-selection-rev="([^"]+)"', page)[1]
    changes = {REALISM: "standard"}
    if combined:
        changes[PALETTE] = "free"
    queries = []
    connect = AppDependencies.connect

    def traced(deps):
        conn = connect(deps)
        conn.set_trace_callback(queries.append)
        return conn

    with monkeypatch.context() as guard:
        guard.setattr(AppDependencies, "connect", traced)
        guard.setattr(WorkerService, "wake", lambda self: pytest.fail("woke the queue"))
        saved = autosave(client, **changes)
        assert saved["ok"] and saved["changed"] and not saved["reload"]
        assert saved["parts"] == saved["effective"] == {}
        assert saved["fields"][REALISM] == {
            "value": "standard",
            "text": "standard",
            "changed": True,
        }
        assert (
            "Facial realism: Realistic diversity → <strong>Polished</strong>"
            in saved["history_html"]
        )
        for action, expected in (("undo", "realistic"), ("redo", "standard")):
            assert client.post("/settings", data={"action": action}).status_code == 303
            with closing(
                db.connect(load_settings(defaults_path=config_file).paths.db_path)
            ) as conn:
                assert load_settings(conn, config_file).style.face_realism == expected
    assert not any(
        re.search(r"\b(players|jobs|traits|images)\b", q, re.IGNORECASE) for q in queries
    )
    assert f'data-selection-rev="{revision}"' in client.get("/settings/basic").text
    assert client.post("/settings", data={"action": "defaults"}).status_code == 303
    assert re.search(
        r'name="style\.face_realism" value="realistic"[^>]* checked',
        client.get("/settings/basic").text,
    )


def test_palette_autosave_and_history_leave_the_roster_alone(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = client.get("/settings/basic").text
    revision = re.search(r'data-selection-rev="([^"]+)"', page)[1]
    queries: list[str] = []
    connect = AppDependencies.connect

    def traced(deps: AppDependencies) -> sqlite3.Connection:
        conn = connect(deps)
        conn.set_trace_callback(queries.append)
        return conn

    with monkeypatch.context() as guard:
        guard.setattr(AppDependencies, "connect", traced)
        guard.setattr(WorkerService, "wake", lambda self: pytest.fail("woke the queue"))
        saved = autosave(client, **{PALETTE: "stylized"})
        assert saved["ok"] and saved["changed"] and not saved["reload"]
        assert saved["fields"][PALETTE] == {
            "value": "stylized",
            "text": "stylized",
            "changed": True,
        }
        assert saved["effective"] == {} and saved["parts"] == {}
        assert "FM appearance Faithful → Stylized" in saved["message"]
        assert "FM appearance: Faithful → <strong>Stylized</strong>" in saved["history_html"]
        assert client.post("/settings", data={"action": "undo"}).status_code == 303
        assert client.post("/settings", data={"action": "redo"}).status_code == 303
    assert not any(
        re.search(r"\b(players|jobs|traits|images)\b", q, re.IGNORECASE) for q in queries
    )
    page = client.get("/settings/advanced", headers=KOREAN_WINDOWS).text
    assert f'data-selection-rev="{revision}"' in page
    assert re.findall(r'name="style\.palette_mode" value="(\w+)"[^>]* checked', page) == [
        "stylized"
    ]
    assert "FM 외형 반영: 원본 충실 → <strong>스타일 보정</strong>" in page
    mixed = autosave(client, **{PALETTE: "free", "cutoffs.scope": "my_club"})
    assert mixed["ok"] and mixed["effective"] and "tier-summary" in mixed["parts"]
    assert f'data-selection-rev="{revision}"' not in mixed["parts"]["tier-summary"]


@pytest.mark.parametrize(
    ("lang", "labels"),
    [
        ("en", ("Off", "Subtle", "Normal", "Strong")),
        ("ko", ("반영 안 함", "약하게", "보통", "강하게")),
    ],
)
def test_personality_weight_field_labels_and_history(lang: str, labels: tuple[str, ...]) -> None:
    t = Translator(lang)
    fd = setting_field(WEIGHT, 3, 2, t)
    assert (fd.kind, fd.control, fd.text, fd.default_text) == ("int", "segmented", "3", labels[2])
    assert fd.choices == tuple(zip(("0", "1", "2", "4"), labels, strict=True))
    assert setting_field(PALETTE, "free", "faithful", t).control == "segmented"
    for value, label in zip((0, 1, 2, 4), labels, strict=True):
        [line] = change_lines({WEIGHT: 3}, {WEIGHT: value}, {WEIGHT: 2}, t)
        assert (line.before, line.after) == ("3", label)


def personality_options(page: str, label: str) -> list[tuple[str, str, str]]:
    group = re.search(
        rf'<span class="seg-field" role="radiogroup" aria-label="{label}">(.*?)</label>\s*</span>',
        page,
        re.DOTALL,
    )
    assert group is not None
    return re.findall(
        r'<input type="radio" name="personality\.weight" value="(\d+)" ([^>]*)>'
        r"<span>([^<]+)</span>",
        group[0],
    )


@pytest.mark.parametrize("path", ["/settings/advanced", "/settings/advanced/panels/appearance"])
@pytest.mark.parametrize(
    ("headers", "label", "labels", "tip_levels"),
    [
        (
            {},
            "Personality in the expression",
            ("Off", "Subtle", "Normal", "Strong"),
            (
                "Off leaves the expression weights unchanged. With a single matching trait, "
                "Subtle gives a fitting expression 2× its base weight, Normal 3× and Strong 5×."
            ),
        ),
        (
            KOREAN_WINDOWS,
            "표정에 성격 반영",
            ("반영 안 함", "약하게", "보통", "강하게"),
            (
                "‘반영 안 함’은 표정에 성격을 반영하지 않습니다. 성격 특성이 하나만 해당할 때, "
                "어울리는 표정의 가중치는 기본 가중치의 2배(약하게), 3배(보통), 5배(강하게)가 됩니다."
            ),
        ),
    ],
    ids=["en", "ko"],
)
def test_personality_segments_in_full_and_lazy_appearance(
    client: TestClient,
    path: str,
    headers: dict[str, str],
    label: str,
    labels: tuple[str, ...],
    tip_levels: str,
) -> None:
    page = client.get(path, headers=headers)
    assert page.status_code == 200
    html = unescape(page.text)
    options = personality_options(html, label)
    tips = re.findall(r'<span class="tip" aria-hidden="true">([^<]*)</span>', html)
    assert any(tip.endswith(tip_levels) for tip in tips)
    assert [(value, text) for value, _, text in options] == list(
        zip(("0", "1", "2", "4"), labels, strict=True)
    )
    assert all('data-key data-default="2"' in attrs for _, attrs, _ in options)
    assert [value for value, attrs, _ in options if "checked" in attrs] == ["2"]


@pytest.mark.parametrize(
    ("headers", "label", "custom", "strong"),
    [
        ({}, "Personality in the expression", "3 (custom)", "Strong"),
        (KOREAN_WINDOWS, "표정에 성격 반영", "3 (직접 정한 값)", "강하게"),
    ],
    ids=["en", "ko"],
)
def test_personality_custom_segment_round_trips_through_history(
    client: TestClient,
    config_file: Path,
    headers: dict[str, str],
    label: str,
    custom: str,
    strong: str,
) -> None:
    db_path = load_settings(defaults_path=config_file).paths.db_path
    with closing(db.connect(db_path)) as conn:
        set_overrides(conn, {WEIGHT: 3}, config_file)

    def selected() -> tuple[str, str]:
        response = client.get("/settings/advanced/panels/appearance", headers=headers)
        assert response.status_code == 200
        [(value, text)] = [
            (value, text)
            for value, attrs, text in personality_options(unescape(response.text), label)
            if "checked" in attrs
        ]
        with closing(db.connect(db_path)) as conn:
            assert load_settings(conn, config_file).personality.weight == int(value)
        return value, text

    assert selected() == ("3", custom)
    saved = autosave(client, headers=headers, **{WEIGHT: "4"})
    assert saved["ok"] and saved["fields"][WEIGHT] == {"value": 4, "text": "4", "changed": True}
    assert f"{label}: 3 → <strong>{strong}</strong>" in unescape(saved["history_html"])
    assert selected() == ("4", strong)

    for action, expected in [("undo", ("3", custom)), ("redo", ("4", strong))]:
        response = client.post("/settings", data={"action": action}, headers=headers)
        assert response.status_code == 303 and "err=" not in response.headers["location"]
        assert selected() == expected


@pytest.mark.parametrize(("value", "accepted"), [(-1, False), (0, True), (10, True), (11, False)])
def test_personality_weight_still_accepts_integers_from_zero_to_ten(
    client: TestClient, value: int, accepted: bool
) -> None:
    saved = autosave(client, **{WEIGHT: str(value)})
    assert saved["ok"] is accepted
    if accepted:
        assert saved["fields"][WEIGHT]["value"] == value
    else:
        assert saved["errors"] == {WEIGHT: "must be from 0 to 10"}


@pytest.mark.parametrize("lang", ["en", "ko"])
def test_parse_settings_changes_rejects_choices_from_another_field(lang: str) -> None:
    t = Translator(lang)
    form = FormData({PALETTE: "varied", "style.framing": "stylized"})
    defaults = {PALETTE: "faithful", "style.framing": "face"}

    values, errors = parse_settings_changes(form, defaults, t)

    assert values == {}
    assert errors == {
        PALETTE: t("settings.error.choice", choices="faithful, stylized, free"),
        "style.framing": t("settings.error.choice", choices="face, varied"),
    }


@pytest.mark.parametrize(
    ("path", "action"), [("basic", "apply-some"), ("advanced", "apply-some"), ("advanced", "apply")]
)
def test_invalid_palette_points_to_the_field(
    client: TestClient, config_file: Path, path: str, action: str
) -> None:
    bad = {PALETTE: "invented"}
    error = "must be one of faithful, stylized, free"
    rejected = autosave(client, **bad)
    assert rejected["ok"] is False and rejected["errors"] == {PALETTE: error}
    form = {}
    db_path = load_settings(defaults_path=config_file).paths.db_path
    with closing(db.connect(db_path)) as conn:
        if action == "apply":
            form = {k: input_text(v, k) for k, v in load_settings(conn, config_file).values.items()}
        response = client.post(
            "/settings", data={**form, **bad, "action": action, "next": f"/settings/{path}"}
        )
        assert response.status_code == 200
        assert ("basic-settings" in response.text) == (path == "basic")
        row = response.text.split('aria-label="FM appearance"', 1)[1].split("</div>", 1)[0]
        assert f"data-error> · {error}</span>" in row
        assert load_settings(conn, config_file).style.palette_mode == "faithful"
        assert conn.execute("SELECT COUNT(*) FROM settings_history").fetchone()[0] == 0
