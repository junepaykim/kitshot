"""Settings in two levels (Phase 12g): Basic shows who gets a picture, the quality preset and
when to draw; Advanced has every setting; one history and one Undo serve both."""

from __future__ import annotations

import re
from collections.abc import Iterator
from html import unescape
from pathlib import Path
from urllib.parse import unquote, urlencode

import pytest
from factories import ABROAD, NEWGEN, RIVAL, player
from fastapi.testclient import TestClient
from support.config import write_config
from support.web import BASE, KOREAN_WINDOWS, client_for, fake_worker, synced

from kitshot.core import presets
from kitshot.i18n import Translator
from kitshot.persistence import db
from kitshot.persistence.settings import load_defaults, load_settings
from kitshot.pipeline import settings_history
from kitshot.setup import hardware, models
from kitshot.setup.hardware import Hardware
from kitshot.web.app import AppContext, create_app

GIB = 2**30
GUNZO_HELP_KO = (
    "클래식 건조폼은 테두리 없이 둥근 모서리와 금색 이름을 넣은 카드입니다. "
    "Z-Image는 선수와 골키퍼의 경기 사진, 스태프·기자·에이전트의 흰색 스튜디오 사진을 생성합니다. "
    "경기 사진에는 BiRefNet이 필요합니다. 기존 테두리형 카드는 그대로 유지됩니다."
)


@pytest.fixture
def client(config_file: Path) -> Iterator[TestClient]:
    # A rival newgen just below group B's "any club" PA line: "More" brings them in.
    world = [player(1001, name="Mine"), player(NEWGEN + 2, ca=90, pa=150, club_id=RIVAL)]
    db_path = synced(config_file, world)
    c = client_for(config_file, db_path, fake_worker(config_file, db_path))
    yield c
    c.close()


def values(config_file: Path) -> dict:
    settings = load_settings(defaults_path=config_file)
    conn = db.connect(settings.paths.db_path)
    try:
        return dict(load_settings(conn, config_file).values)
    finally:
        conn.close()


def checked(page: str, kind: str) -> list[str]:
    return re.findall(rf'name="preset\.{kind}" value="(\w+)" data-preset checked', page)


def test_basic_holds_who_quality_and_when_and_advanced_holds_everything(
    client: TestClient,
) -> None:
    page = unescape(client.get("/settings").text)
    for title in ("Who gets a picture", "Picture quality", "Drawing on its own", "FM27's folder"):
        assert title in page, title
    assert checked(page, "reach") == ["default"] and checked(page, "quality") == ["high"]
    for key in (
        "staff.enabled", "staff.include_human_manager", "media.journalists",
        "media.press_officers", "media.agents", "no_photo.enabled",
        "schedule.generate_while_fm_running", "schedule.auto_groups",
        "notifications.new_pictures",
    ):  # fmt: skip
        assert f'name="{key}" data-key' in page, key
    assert "can be picked automatically using the same ability cutoffs as newgens" in page
    assert 'name="cutoffs.everywhere.a_ca"' not in page and "About this run" not in page
    assert 'href="/settings/basic" class="on" aria-current="page">Basic' in page
    advanced = client.get("/settings/advanced").text
    assert 'name="cutoffs.everywhere.a_ca"' in advanced and "Recent changes" in advanced
    assert 'href="/settings/advanced" class="on" aria-current="page">Advanced' in advanced
    korean = unescape(client.get("/settings/basic", headers=KOREAN_WINDOWS).text)
    assert "기존 선수도 생성 선수와 같은 능력치 기준으로 자동 선별합니다" in korean
    for text in ("그림 대상", "다른 구단 선수", "적게", "보통", "많이", "그림 품질", "메모리 절약"):
        assert text in korean, text


@pytest.mark.parametrize(
    ("headers", "label"),
    [
        ({}, "Manage squad portraits in My Club →"),
        (KOREAN_WINDOWS, "내 구단에서 선수별 적용 관리 →"),
    ],
)
def test_my_club_link_follows_basic_tier_selectors(
    client: TestClient, headers: dict[str, str], label: str
) -> None:
    page = client.get("/settings", headers=headers).text
    who = page.split('id="who">', 1)[1].split("</section>", 1)[0]
    after_tiers = who.split('class="basic-club-tiers">', 1)[1].split("</div>", 1)[1]
    assert re.match(rf'\s*<p[^>]*><a href="/club">{re.escape(label)}</a>', after_tiers)


def test_scope_updates_counts_and_preserves_custom_cutoffs(config_file: Path) -> None:
    # The home player is tracked; group totals should count each person just once.
    world = [
        player(1001),
        player(NEWGEN + 1, club_id=RIVAL, ca=190),
        player(NEWGEN + 2, club_id=ABROAD, ca=190),
    ]
    db_path = synced(config_file, world)
    with client_for(config_file, db_path, fake_worker(config_file, db_path)) as client:
        custom = {
            "cutoffs.share.b_ca": "7.5",
            "cutoffs.manual.b_ca": "123",
            "cutoffs.everywhere.a_ca": "166",
        }
        assert client.post("/settings/save", data=custom).json()["ok"]
        before = values(config_file)
        numbers = {k: v for k, v in before.items() if k in presets.REACH_KEYS}

        def summary(page: str) -> str:
            return re.search(r'data-part="tier-summary".*?</div>', page, re.DOTALL)[0].split(
                "<template", 1
            )[0]

        initial = client.get("/settings/basic").text
        assert re.search(r"Total\s*<strong>3</strong>", summary(initial))
        for scope, n in (("my_club", 1), ("my_league", 2)):
            template = re.search(
                rf'<template data-scope-preview="{scope}">(.*?)</template>', initial, re.DOTALL
            )[1]
            assert re.search(
                rf'Total\s*<span class="muted">3</span> → <strong>{n}</strong>', template
            )
        assert re.findall(r'name="cutoffs.scope" value="(\w+)"', initial) == [
            "my_club",
            "my_league",
            "all",
        ]
        for scope, old, new in (("my_league", 3, 2), ("my_club", 2, 1), ("all", 1, 3)):
            saved = client.post("/settings/save", data={"cutoffs.scope": scope}).json()
            assert saved["ok"] and not saved["reload"]
            assert set(saved["fields"]) == {"cutoffs.scope"}
            assert re.search(
                rf'Total\s*<span class="muted">{old}</span> → <strong>{new}</strong>',
                saved["parts"]["tier-summary"],
            )
            for path in ("/settings/basic", "/settings/advanced"):
                page = client.get(path).text
                assert re.search(rf"Total\s*<strong>{new}</strong>", summary(page))
                assert re.search(rf'name="cutoffs.scope" value="{scope}"[^>]* checked', page)
                if path.endswith("/basic"):
                    radios = re.findall(r'<input [^>]*name="preset.reach"[^>]*>', page)
                    assert len(radios) == 3
                    assert all(("disabled" in radio) == (scope == "my_club") for radio in radios)
                else:
                    for key, disabled in (
                        ("manual.b_ca", scope == "my_club"),
                        ("share.continental_b_ca", scope != "all"),
                        ("everywhere.a_ca", scope != "all"),
                        ("everywhere.max_age", scope != "all"),
                        ("league_max_age", scope == "my_club"),
                    ):
                        control = re.search(rf'<input [^>]*name="cutoffs\.{key}"[^>]*>', page)[0]
                        assert ("disabled" in control) == disabled
            now = values(config_file)
            assert {k: now[k] for k in numbers} == numbers


def test_a_preset_is_one_named_change_that_one_undo_reverts(
    client: TestClient, config_file: Path
) -> None:
    defaults = load_defaults(config_file)
    data = client.post("/settings/save", data={"preset.reach": "more"}).json()
    assert data["ok"] and data["changed"] and data["presets"]["reach"] == "more"
    assert data["message"].startswith("Saved: Players at other clubs: More. ")
    assert "Standard 0 → 1" in data["message"]  # the rival newgen now qualifies
    now = values(config_file)
    more = presets.values_of("reach", "more", defaults)
    assert all(now[k] == more[k] for k in presets.REACH_KEYS)
    assert now["cutoffs.everywhere.a_ca"] == defaults["cutoffs.everywhere.a_ca"] - 10
    assert now["cutoffs.share.b_ca"] == defaults["cutoffs.share.b_ca"] * 1.5
    advanced = unescape(client.get("/settings/advanced").text)
    assert "· Players at other clubs: More" in advanced  # the history names the preset
    assert checked(client.get("/settings/basic").text, "reach") == ["more"]

    r = client.post("/settings", data={"action": "undo", "next": "/settings"})
    assert r.status_code == 303 and r.headers["location"].startswith("/settings?msg=")
    assert "Undone: Players at other clubs: More." in unquote(r.headers["location"])
    assert all(values(config_file)[k] == defaults[k] for k in presets.REACH_KEYS)
    # Undo from Advanced goes back to Advanced, and its history can undo too.
    r = client.post("/settings", data={"action": "redo"})
    assert r.headers["location"].startswith("/settings/advanced?msg=")


def test_seasonal_outfits_share_labels_and_history(client: TestClient, config_file: Path) -> None:
    key = "outfits.seasonal"
    for path in ("/settings/basic", "/club?tab=staff"):
        for headers, label, help_text in [
            (
                {},
                "Seasonal outfits for familiar staff and journalists",
                "Staff and journalists you meet often at your club appear in two or three outfits a season.",
            ),
            (
                KOREAN_WINDOWS,
                "자주 보는 스태프·기자 착장 변화 적용",
                "게임에서 자주 만나는 내 구단 스태프와 기자가 한 시즌에 두세 가지 착장으로 등장합니다.",
            ),
        ]:
            page = client.get(path, headers=headers).text
            assert label in page and f'aria-label="{help_text}"' in page
            assert re.search(rf'<input type="checkbox" name="{key}"[^>]*>', page)
    assert values(config_file)[key] is False
    assert client.post("/settings/save", data={key: "on"}).json()["ok"]
    assert values(config_file)[key] is True
    for action, expected in [("undo", False), ("redo", True)]:
        assert client.post("/settings", data={"action": action}).status_code == 303
        assert values(config_file)[key] is expected


def test_a_threshold_set_by_hand_shows_no_preset(client: TestClient) -> None:
    assert client.post("/settings/save", data={"cutoffs.everywhere.b_pa": "149"}).json()["ok"]
    page = client.get("/settings").text
    assert checked(page, "reach") == []
    assert re.search(r'data-custom="reach"\s*>Set by hand in <a href="/settings/advanced">', page)
    assert re.search(r'data-custom="quality" hidden>', page)


def test_low_6gb_preset_and_manual_offloading_switch(client: TestClient, config_file: Path) -> None:
    page = client.get("/settings/basic", headers=KOREAN_WINDOWS).text
    assert "저사양" in page and "6 GB 이상 8 GB 미만" in page
    data = client.post("/settings/save", data={"preset.quality": "low_6gb"}).json()
    assert data["ok"] and data["presets"]["quality"] == "low_6gb"
    now = values(config_file)
    assert now["render.unet_cpu_offload"] is True and now["render.vae_tiling"] is True
    assert checked(client.get("/settings/basic").text, "quality") == ["low_6gb"]
    data = client.post("/settings/save", data={"render.unet_cpu_offload": "off"}).json()
    assert data["ok"] and data["presets"]["quality"] == "low"
    assert checked(client.get("/settings/basic").text, "quality") == ["low"]


def test_basic_switches_and_quality_save_like_advanced_fields(
    client: TestClient, config_file: Path
) -> None:
    key = "staff.include_human_manager"
    control = f'name="{key}" data-key'
    assert control + " checked" in client.get("/settings/basic").text  # on by default
    assert client.post("/settings/save", data={key: ""}).json()["ok"]
    assert values(config_file)[key] is False
    assert control + " checked" not in client.get("/settings/basic").text
    data = client.post("/settings/save", data={"staff.enabled": ""}).json()
    assert data["ok"] and data["fields"]["staff.enabled"]["changed"]
    data = client.post("/settings/save", data={"notifications.new_pictures": ""}).json()
    assert data["ok"] and values(config_file)["notifications.new_pictures"] is False
    assert load_settings(defaults_path=config_file).notifications.new_pictures is True
    data = client.post("/settings/save", data={"preset.quality": "low"}).json()
    assert data["ok"] and data["presets"]["quality"] == "low"
    assert {k: values(config_file)[k] for k in presets.QUALITY["low"]} == hardware.LOW.changes
    bad = client.post("/settings/save", data={"preset.quality": "ultra"}).json()
    assert not bad["ok"] and "preset.quality" in bad["errors"]
    conn = db.connect(load_settings(defaults_path=config_file).paths.db_path)
    try:
        labels = [e.label for e in settings_history.entries(conn)]
    finally:
        conn.close()
    assert labels == ["preset.quality.low", "edit", "edit", "edit"]


def test_portrait_controls_share_settings_and_history(tmp_path: Path) -> None:
    config_file = write_config(tmp_path, style=True)
    db_path = synced(config_file, [player(1001, name="Mine")])
    client = client_for(config_file, db_path, fake_worker(config_file, db_path))
    base = {
        "style.model": "realvis",
        "style.staff_model": "same",
        "style.journalist_model": "same",
        "style.player_gender": "in_game",
        "style.staff_gender": "in_game",
        "picture.background": "studio",
        "style.framing": "face",
    }

    def check(wanted: dict[str, str]) -> None:
        for path in ("/settings/basic", "/settings/advanced"):
            page = client.get(path).text
            assert 'name="style.gender"' not in page
            for key, value in wanted.items():
                if path.endswith("basic") and key.endswith(("_model", "_gender")):
                    assert page.count(f'<select name="{key}"') == 1
                    box = page.split(f'<select name="{key}"', 1)[1].split("</select>", 1)[0]
                    assert re.findall(r'<option value="(\w+)" selected', box) == [value]
                    continue
                assert re.findall(rf'name="{re.escape(key)}" value="(\w+)"[^>]* checked', page) == [
                    value
                ]
            assert ('name="picture.aspect"' in page) == path.endswith("advanced")

    check(base)
    changes = {
        "style.model": "animagine",
        "style.staff_model": "animagine",
        "style.journalist_model": "zimage_turbo",
        "style.player_gender": "female",
        "style.staff_gender": "male",
        "style.framing": "varied",
        "picture.background": "cutout",
    }
    assert client.post("/settings/save", data=changes).json()["ok"]
    check(changes)
    assert client.post("/settings", data={"action": "undo"}).status_code == 303
    check(base)
    assert client.post("/settings", data={"action": "redo"}).status_code == 303
    check(changes)
    assert client.post("/settings/save", data={"style.model": "zimage_turbo"}).json()["ok"]
    assert values(config_file)["style.model"] == "zimage_turbo"
    for key in base:
        bad = client.post("/settings/save", data={key: "unknown"}).json()
        assert not bad["ok"] and key in bad["errors"]
    assert client.post("/settings", data={"action": "defaults"}).status_code == 303
    check(base)
    korean = unescape(client.get("/settings/basic", headers=KOREAN_WINDOWS).text)
    for label in (
        "화풍",
        "실사 (Z-Image-Turbo)",
        "실사·저사양 (RealVisXL)",
        "애니 (Animagine XL)",
        "스튜디오 배경 (기본)",
        "컷아웃 (투명)",
        "건조폼",
        GUNZO_HELP_KO,
        "초상화 구도",
        "얼굴 중심 (명함샷)",
        "다양한 구도",
        "생성 성별",
        "선수 성별",
        "스태프·기자 성별",
        "FM 기본 컷아웃 페이스팩과 어울리게 배경을 제거합니다.",
        "💡 기존 FM 컷아웃 페이스팩과 통일하려면 얼굴 중심 (명함샷) 구도를 추천합니다.",
        "화풍·구도·성별 변경은 새로 그리는 초상화부터 적용됩니다.",
        "인게임 성별",
        "남성 고정",
        "여성 고정",
    ):
        assert label in korean


def test_the_picture_style_shows_z_image_turbo_hardware_and_redraw_help_for_any_role(
    client: TestClient,
) -> None:
    cases = (
        ("realvis", "same", "same", False),
        ("zimage_turbo", "same", "same", True),
        ("realvis", "zimage_turbo", "same", True),
        ("zimage_turbo", "animagine", "realvis", True),
        ("realvis", "zimage_turbo", "zimage_turbo", True),
        ("realvis", "same", "zimage_turbo", True),
        ("realvis", "animagine", "realvis", False),
    )
    notes = (
        (
            {},
            (
                "Z-Image-Turbo is slower than RealVisXL and does not support reference-face redraws. "
                "A compatible NVIDIA GPU with 12 GB or more is recommended. "
                "Cards with 8–11 GB require manual selection. "
                "Memory pressure may require reduced-memory mode or delay generation."
            ),
        ),
        (
            KOREAN_WINDOWS,
            (
                "Z-Image-Turbo는 RealVisXL보다 생성 시간이 길고 기존 얼굴을 참조하는 다시 그리기를 지원하지 않습니다. "
                "호환되는 NVIDIA 그래픽카드와 12 GB 이상의 그래픽 메모리를 권장하며, 8~11 GB에서는 직접 선택해야 합니다. "
                "여유 메모리에 따라 저메모리 모드로 전환하거나 생성을 기다릴 수 있습니다."
            ),
        ),
    )
    for primary, staff, journalist, visible in cases:
        saved = client.post(
            "/settings/save",
            data={
                "style.model": primary,
                "style.staff_model": staff,
                "style.journalist_model": journalist,
            },
        ).json()
        assert saved["ok"]
        for path in ("/settings/basic", "/settings/advanced"):
            for headers, note in notes:
                page = unescape(client.get(path, headers=headers).text)
                assert page.count(note) == 1, path
                hidden = "" if visible else " hidden"
                assert f"data-role-model-vram{hidden}>{note}" in page
    advanced = unescape(client.get("/settings/advanced").text)
    assert "Regular journalists at my club get" in advanced
    assert "drawn as women" not in advanced


@pytest.mark.parametrize("gib", [10, 11])
@pytest.mark.parametrize(
    ("headers", "title", "recommended", "reason", "note"),
    [
        (
            {},
            "Portrait model",
            "Recommended for this card: Photo · Low-spec (RealVisXL).",
            "Z-Image-Turbo on an 8–11 GB card requires manual selection.",
            (
                "A compatible NVIDIA GPU with 12 GB or more is recommended. "
                "Cards with 8–11 GB require manual selection."
            ),
        ),
        (
            KOREAN_WINDOWS,
            "초상화 모델",
            "이 그래픽카드의 추천 모델: 실사·저사양 (RealVisXL).",
            "8~11 GB 그래픽카드에서 Z-Image-Turbo를 사용하려면 직접 선택해야 합니다.",
            (
                "호환되는 NVIDIA 그래픽카드와 12 GB 이상의 그래픽 메모리를 권장하며, "
                "8~11 GB에서는 직접 선택해야 합니다."
            ),
        ),
    ],
    ids=["en", "ko"],
)
def test_hardware_model_note_agrees_with_manual_selection_reason(
    tmp_path: Path,
    gib: int,
    headers: dict[str, str],
    title: str,
    recommended: str,
    reason: str,
    note: str,
) -> None:
    config = write_config(tmp_path, style=True)
    db_path = load_settings(defaults_path=config).paths.db_path
    card = Hardware(
        "Synthetic Ampere", gib * GIB, capability="8.6", native_bf16=True, free_bytes=9 * GIB
    )
    assert hardware.recommend_zimage(card).eligible
    with client_for(config, db_path, hardware=lambda: card, token_path=None) as client:
        response = client.get("/hardware", headers=headers)
    assert response.status_code == 200
    model_section = (
        unescape(response.text).split(f"<h2>{title}</h2>", 1)[1].split("</section>", 1)[0]
    )
    assert recommended in model_section
    assert reason in model_section
    assert note in model_section


def test_without_the_script_basic_saves_what_it_shows(
    client: TestClient, config_file: Path
) -> None:
    # As a browser posts it: hidden "off" first, the ticked box after it.
    form = [
        ("action", "apply-some"), ("next", "/settings"),
        ("staff.enabled", "off"), ("staff.enabled", "on"),
        ("media.journalists", "off"),
        ("preset.reach", "fewer"),
    ]  # fmt: skip
    r = client.post(
        "/settings",
        content=urlencode(form),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    assert r.status_code == 303 and r.headers["location"].startswith("/settings?msg=")
    now = values(config_file)
    assert now["staff.enabled"] is True and now["media.journalists"] is False
    assert now["cutoffs.everywhere.a_ca"] == 175 and now["render.vae_tiling"] is False  # 165+10


def test_the_quality_this_card_suits_is_marked(config_file: Path) -> None:
    db_path = synced(config_file, [player(1001, name="Mine")])
    ctx = AppContext(db_path, config_file, None, hardware=lambda: Hardware("Fake 8 GB", 8 * GIB))
    with TestClient(create_app(ctx), base_url=BASE) as client:
        for _ in range(50):
            page = client.get("/settings").text
            if "Recommended" in page:
                break
    match = re.search(r'value="(\w+)" data-preset[^>]*>\s*<span class="choice-name">[^<]+'
                      r'<span class="tag ok" data-tip="Fake 8 GB">Recommended', page)  # fmt: skip
    assert match is not None and match[1] == "low"


def test_the_settings_link_opens_the_level_shown_last_even_after_a_restart(
    client: TestClient, config_file: Path
) -> None:
    advanced_on = 'href="/settings/advanced" class="on" aria-current="page">Advanced'
    assert "Who gets a picture" in client.get("/settings").text  # Basic at first
    client.get("/settings/advanced")
    assert advanced_on in client.get("/settings").text
    client.get("/gallery")  # another page in between
    page = client.get("/settings").text
    assert advanced_on in page and 'name="cutoffs.everywhere.a_ca"' in page
    # A new run of the app on the same data folder.
    db_path = load_settings(defaults_path=config_file).paths.db_path
    again = client_for(config_file, db_path)
    try:
        assert advanced_on in again.get("/settings").text
        again.get("/settings/basic")
        assert "Who gets a picture" in again.get("/settings").text
    finally:
        again.close()
    assert (load_settings(defaults_path=config_file).paths.data_dir / "settings-level").exists()


FOLDED = (
    "staff.include_human_manager",
    "outfits.seasonal",
    "facepacks.ignore_at_my_club",
    "facepacks.ignore_everywhere",
    "media.agents",
)
PRIMARY = ("staff.enabled", "media.journalists", "media.press_officers", "no_photo.enabled")


def test_basic_folds_the_secondary_targets_and_counts_those_on(
    client: TestClient, config_file: Path
) -> None:
    """FEAT-018: four targets stay in sight; the others fold away (BUG-020 adds one), with how
    many are on beside the summary, and still save and undo as before."""

    def parts(page: str) -> tuple[str, str]:
        who = page.split('id="who">', 1)[1].split("</section>", 1)[0]
        before, fold = who.split('<details class="basic-more" data-fold>', 1)
        return before, fold.split("</details>", 1)[0]

    before, fold = parts(client.get("/settings").text)
    for key in PRIMARY:
        assert f'name="{key}" data-key' in before and key not in fold, key
    for key in FOLDED:
        assert f'name="{key}" data-key' in fold and key not in before, key
    assert re.search(r"<summary><span>More target options</span>.*data-fold-count", fold)
    assert 'data-format="{enabled} on" >2 on</span>' in fold  # my manager and agents, on by default
    assert client.post("/settings/save", data=dict.fromkeys(FOLDED[1:3], "on")).json()["ok"]
    _, fold = parts(client.get("/settings/basic").text)
    assert 'data-format="{enabled} on" >4 on</span>' in fold
    _, korean = parts(client.get("/settings/basic", headers=KOREAN_WINDOWS).text)
    assert "세부 대상 옵션" in korean and ">4개 켜짐</span>" in korean
    assert client.post("/settings/save", data=dict.fromkeys(FOLDED, "")).json()["ok"]
    _, fold = parts(client.get("/settings/basic").text)
    assert 'data-format="{enabled} on" hidden>0 on</span>' in fold
    assert client.post("/settings", data={"action": "defaults"}).status_code == 303
    assert [values(config_file)[key] for key in FOLDED] == [True, False, False, False, True]


def test_basic_style_drops_defaults_and_shortens_labels_but_advanced_keeps_them(
    client: TestClient,
) -> None:
    def style(path: str, headers: dict[str, str] | None = None) -> str:
        page = unescape(client.get(path, headers=headers or {}).text)
        return page.split('class="portrait-style"', 1)[1].split("</fieldset>", 1)[0]

    basic, advanced = style("/settings"), style("/settings/advanced")
    basic = basic.split("</section>", 1)[0]
    # The dot keeps the default as its tooltip; no default row or ↺ beside the field.
    assert ">Default:" not in basic and "field-note" not in basic
    assert "data-use-default" not in basic
    assert basic.count("data-error") == 9 and basic.count("data-dot") == 9
    for controls in (basic, advanced):
        assert 'role="radiogroup" aria-label="Facial realism"' in controls
    assert "Default: Studio background (default)" in advanced and "data-use-default" in advanced
    # Short buttons on Basic, the whole label as their title; Advanced unchanged.
    for full, short in (
        ("Studio background (default)", "Studio"),
        ("Cutout (transparent)", "Cutout"),
        ("Face-centered headshot", "Headshot"),
    ):
        assert f'<span title="{full}">{short}</span>' in basic, short
        assert f"<span>{full}</span>" in advanced, full
    korean = style("/settings/basic", KOREAN_WINDOWS).split("</section>", 1)[0]
    for full, short in (("스튜디오 배경 (기본)", "스튜디오"), ("얼굴 중심 (명함샷)", "얼굴 중심")):
        assert f'<span title="{full}">{short}</span>' in korean, short
    # Generated gender: two drop-downs side by side on Basic, button rows on Advanced.
    assert 'class="gender-pair"' in basic and 'id="portrait-gender"' in basic
    for key in ("style.player_gender", "style.staff_gender"):
        assert f'<select name="{key}" data-key' in basic and f'name="{key}" value=' not in basic
        assert f'<input type="radio" name="{key}"' in advanced


def test_basic_style_help_follows_the_choice_and_the_tip_moves_to_the_title(
    client: TestClient,
) -> None:
    page = unescape(client.get("/settings").text)
    card = page.split('id="style">', 1)[1].split("</section>", 1)[0]
    title = card.split("</h2>", 1)[0]
    assert 'class="tip" aria-hidden="true">Style, framing and gender changes apply' in title
    assert '<p class="portrait-help muted small">Style, framing' not in card
    assert "data-role-model-vram hidden>Z-Image-Turbo is slower than RealVisXL" in card
    assert 'class="portrait-help cutout-help muted small">Remove the background' in card
    assert (
        "Classic Gunzo uses frameless rounded cards with gold names. "
        "Z-Image draws match photos of players and goalkeepers and white studio portraits "
        "of staff, journalists and agents. Match photos require BiRefNet. "
        "Existing bordered cards keep their style."
    ) in card
    assert "Match photos require BiRefNet" in card
    assert "Existing bordered cards keep their style" in card
    korean = client.get("/settings/basic", headers=KOREAN_WINDOWS).text
    assert GUNZO_HELP_KO in korean
    advanced = unescape(client.get("/settings/advanced").text)
    assert "data-role-model-vram hidden>Z-Image-Turbo is slower than RealVisXL" in advanced
    assert '<p class="portrait-help muted small">Style, framing and gender changes' in advanced
    css = (Path(create_app.__code__.co_filename).parent / "static" / "style.css").read_text(
        encoding="utf-8"
    )
    for rule in (
        '.portrait-style:not(:has([name="picture.background"][value="cutout"]:checked)) .cutout-help',
        '.portrait-style:not(:has([name="picture.background"][value="gunzo"]:checked)) .gunzo-help',
        '.portrait-style:not(:has([name="style.face_realism"][value="realistic"]:checked)) .realism-realistic-help',
        '.portrait-style:not(:has([name="style.face_realism"][value="standard"]:checked)) .realism-standard-help',
        ".cards.basic-settings { grid-template-columns: repeat(2, minmax(0, 1fr)); }",
    ):
        assert rule in css, rule


def test_settings_validation_marks_input_and_select_borders_without_dimming_them() -> None:
    css = (Path(create_app.__code__.co_filename).parent / "static" / "style.css").read_text(
        encoding="utf-8"
    )
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)
    error_rule = re.search(
        r"^\.field\.error input,\s*\.field\.error select\s*\{([^}]+)\}", css, re.MULTILINE
    )
    assert error_rule is not None
    assert "border-color: var(--bad);" in error_rule[1]
    assert "opacity" not in error_rule[1]
    assert re.search(r"^\.field\.off,\s*\.cell-field\.off\s*\{\s*opacity: \.5;", css, re.MULTILINE)


def test_the_all_club_photo_override_saves_from_basic_and_advanced_in_both_languages(
    client: TestClient, config_file: Path
) -> None:
    """BUG-020: one switch on both pages, labelled and explained in English and Korean."""
    key = "facepacks.ignore_everywhere"
    box = re.compile(rf'<input type="checkbox" name="{re.escape(key)}"[^>]*\bchecked\b')
    pages = ("/settings/basic", "/settings/advanced")
    words = (
        ({}, "Ignore existing photos at every club", "Use fake players and staff"),
        (KOREAN_WINDOWS, "모든 구단의 기존 사진 무시하기", "가상 선수 및 스태프 사용"),
    )
    for path in pages:
        for headers, label, tip in words:
            page = unescape(client.get(path, headers=headers).text)
            assert f'name="{key}"' in page and label in page and tip in page, (path, label)
            assert not box.search(page)
    assert client.post("/settings/save", data={key: "on"}).json()["ok"]
    saved = values(config_file)
    assert saved[key] is True and saved["facepacks.ignore_at_my_club"] is False
    for path in pages:
        assert box.search(client.get(path).text), path
    assert client.post("/settings/save", data={key: "off"}).json()["ok"]
    assert values(config_file)[key] is False


def test_model_role_fold_counts_pins_and_reveals_validation_errors(client: TestClient) -> None:
    def fold(page: str) -> tuple[str, str]:
        found = re.search(
            r'(<details class="basic-more role-model-fold"[^>]*>)(.*?)</details>', page, re.DOTALL
        )
        assert found is not None
        return found[1], found[2]

    tag, body = fold(client.get("/settings/basic").text)
    assert " open" not in tag
    assert "Staff and journalist models" in body
    assert re.search(r"<span[^>]*data-role-model-count[^>]* hidden></span>", body)
    assert 'tabindex="0" role="button"' in body and "personal assistants and press officers" in body
    assert body.count('<option value="same" selected>Same as players (Anime)</option>') == 2

    saved = client.post(
        "/settings/save",
        data={"style.staff_model": "animagine", "style.journalist_model": "realvis"},
    ).json()
    assert saved["ok"]
    tag, body = fold(client.get("/settings/basic").text)
    assert " open" not in tag and ">2 custom choices</span>" in body
    _, ko = fold(client.get("/settings/basic", headers=KOREAN_WINDOWS).text)
    assert ">직접 선택 2개</span>" in ko and "비서, 홍보 담당자" in ko
    assert ko.count(">선수 모델과 동일 (애니)</option>") == 2

    rejected = client.post(
        "/settings",
        data={"action": "apply-some", "next": "/settings/basic", "style.staff_model": "unknown"},
    )
    assert rejected.status_code == 200
    tag, body = fold(rejected.text)
    assert " open" in tag and "must be one of same" in body
    assert '<option value="animagine" selected>' in body
    rejected_ko = client.post(
        "/settings",
        data={
            "action": "apply-some",
            "next": "/settings/basic",
            "style.staff_model": "unknown",
            "style.journalist_model": "animagine",
        },
        headers=KOREAN_WINDOWS,
    )
    assert rejected_ko.status_code == 200
    assert '<html lang="ko"' in rejected_ko.text
    tag, body = fold(rejected_ko.text)
    assert " open" in tag
    error = Translator("ko")(
        "settings.error.choice", choices="same, zimage_turbo, realvis, animagine"
    )
    assert error in unescape(body)
    assert body.count('<option value="animagine" selected>') == 2


def test_model_targets_show_hints_without_disabling_overrides(client: TestClient) -> None:
    targets = ("staff.enabled", "media.press_officers", "media.journalists")
    saved = client.post("/settings/save", data=dict.fromkeys(targets, "")).json()
    assert saved["ok"]

    page = client.get("/settings/basic").text
    for key in targets:
        assert f'data-role-model-target="{key}">' in page
    assert "data-role-model-target-note>" in page
    for name in ("style.staff_model", "style.journalist_model"):
        select = re.search(rf'<select name="{re.escape(name)}"[^>]*>', page)
        assert select is not None and " disabled" not in select[0]
    korean = client.get("/settings/basic", headers=KOREAN_WINDOWS).text
    assert "기자 자동 생성이 꺼져 있습니다." in korean
    assert "홍보 담당자 자동 생성이 꺼져 있습니다." in korean

    saved = client.post("/settings/save", data=dict.fromkeys(targets, "on")).json()
    assert saved["ok"]
    page = client.get("/settings/advanced").text
    for key in targets:
        assert f'data-role-model-target="{key}" hidden>' in page
    assert "data-role-model-target-note hidden>" in page


@pytest.mark.parametrize("path", ["/settings/advanced", "/settings/advanced/panels/quality"])
@pytest.mark.parametrize(
    ("headers", "field_labels", "short_labels", "titles"),
    [
        (
            {},
            ("Staff model", "Journalist model"),
            ("Same", "Photo", "Low-spec photo", "Anime"),
            (
                "Same as players (Photo)",
                "Photo (Z-Image-Turbo)",
                "Photo · Low-spec (RealVisXL)",
                "Anime (Animagine XL)",
            ),
        ),
        (
            KOREAN_WINDOWS,
            ("스태프 모델", "기자 모델"),
            ("선수 동일", "실사", "실사·저사양", "애니"),
            (
                "선수 모델과 동일 (실사)",
                "실사 (Z-Image-Turbo)",
                "실사·저사양 (RealVisXL)",
                "애니 (Animagine XL)",
            ),
        ),
    ],
    ids=["en", "ko"],
)
def test_advanced_role_models_use_segments_even_when_targets_are_off(
    client: TestClient,
    path: str,
    headers: dict[str, str],
    field_labels: tuple[str, ...],
    short_labels: tuple[str, ...],
    titles: tuple[str, ...],
) -> None:
    targets = ("staff.enabled", "media.press_officers", "media.journalists")
    changed = dict.fromkeys(targets, "") | {"style.model": "zimage_turbo"}
    assert client.post("/settings/save", data=changed).json()["ok"]
    response = client.get(path, headers=headers)
    assert response.status_code == 200
    page = unescape(response.text)
    assert "role-model-fold" not in page
    for key in targets:
        assert f'data-role-model-target="{key}">' in page
    assert "data-role-model-target-note>" in page
    if headers == KOREAN_WINDOWS:
        assert "기자 자동 생성이 꺼져 있습니다." in page
        assert "홍보 담당자 자동 생성이 꺼져 있습니다." in page

    for key, label in zip(
        ("style.staff_model", "style.journalist_model"), field_labels, strict=True
    ):
        group = re.search(
            rf'<span class="seg-field" role="radiogroup" aria-label="{label}">(.*?)</label>\s*</span>',
            page,
            re.DOTALL,
        )
        assert group is not None
        assert f'<select name="{key}"' not in page
        options = re.findall(
            rf'<input type="radio" name="{re.escape(key)}" value="([^"]+)"([^>]*)>'
            r'<span( data-role-inherit-title)? title="([^"]+)">([^<]+)</span>',
            group[0],
        )
        assert [value for value, *_ in options] == ["same", "zimage_turbo", "realvis", "animagine"]
        for (value, attrs, marker, title, short), expected_title, expected_short in zip(
            options, titles, short_labels, strict=True
        ):
            assert "disabled" not in attrs
            assert (bool(marker), "checked" in attrs) == (value == "same", value == "same")
            assert (title, short) == (expected_title, expected_short)


def test_role_model_availability_without_storage_lists_and_clears_missing_models(
    config_file: Path,
    tmp_path: Path,
) -> None:
    db_path = synced(config_file, [player(1001)])
    absent = {
        "animagine": models.ModelFile(models.ANIMAGINE, "test-weights", 2_000_000_000),
        "zimage_turbo": models.ModelFile(models.ZIMAGE_TURBO, "test-weights", 3_000_000_000),
    }

    def readiness(key: str) -> models.ModelsStatus:
        missing = (absent[key],) if key in absent else ()
        return models.ModelsStatus(key, tmp_path / "model-cache", missing, missing, None)

    def notice(page: str) -> str:
        found = re.findall(r'<div data-part="role-model-status"[^>]*>(.*?)</div>', page, re.DOTALL)
        assert len(found) == 1
        return found[0].strip()

    with client_for(config_file, db_path, models=readiness) as c:
        saved = c.post(
            "/settings/save",
            data={
                "style.model": "realvis",
                "style.staff_model": "animagine",
                "staff.enabled": "",
                "media.press_officers": "",
            },
        ).json()
        assert saved["ok"] and "storage" not in saved["parts"]
        part = saved["parts"]["role-model-status"]
        assert f"Animagine XL 4.0 ({models.gigabytes(2_000_000_000)} total)" in part
        assert "Z-Image-Turbo" not in part
        for path in ("/settings/basic", "/settings/advanced"):
            page = c.get(path).text
            assert notice(page) == part.strip()
            assert 'href="/#setup">Download on the Dashboard</a>' in part
            if path.endswith("basic"):
                assert page.index('data-part="role-model-status"') > page.index(
                    "</details>", page.index('class="basic-more role-model-fold"')
                )

        saved = c.post(
            "/settings/save",
            data={"style.journalist_model": "zimage_turbo"},
            headers=KOREAN_WINDOWS,
        ).json()
        assert saved["ok"]
        part = saved["parts"]["role-model-status"]
        assert "Animagine XL 4.0, Z-Image-Turbo에 필요한" in part
        assert f"합계 {models.gigabytes(5_000_000_000)}" in part
        assert 'href="/#setup">대시보드에서 내려받기</a>' in part

        absent.clear()
        saved = c.post("/settings/save", data={"style.journalist_model": "same"}).json()
        assert saved["parts"]["role-model-status"] == ""
        for path in ("/settings/basic", "/settings/advanced"):
            assert notice(c.get(path).text) == ""


def test_model_only_saves_merge_independent_tabs_and_reconcile_the_coupled_controls(
    config_file: Path,
) -> None:
    db_path = synced(config_file, [player(1001, name="Mine")])
    with (
        client_for(config_file, db_path) as first,
        client_for(config_file, db_path) as second,
    ):
        assert "Same as players (Anime)" in second.get("/settings/basic").text
        saved = first.post(
            "/settings/save", data={"style.model": "realvis", "media.press_officers": ""}
        ).json()
        assert saved["ok"]
        later = second.post(
            "/settings/save",
            data={"style.staff_model": "realvis", "style.journalist_model": "zimage_turbo"},
        ).json()
        assert later["ok"] and not later["reload"]
        assert later["fields"]["style.model"]["value"] == "realvis"
        assert later["fields"]["style.staff_model"]["value"] == "realvis"
        assert later["fields"]["style.journalist_model"]["value"] == "zimage_turbo"
        assert later["fields"]["media.press_officers"]["value"] is False

    stored = values(config_file)
    assert (
        stored["style.model"],
        stored["style.staff_model"],
        stored["style.journalist_model"],
    ) == ("realvis", "realvis", "zimage_turbo")
    assert stored["media.press_officers"] is False


def test_zimage_quality_preset_and_manual_override(client: TestClient, config_file: Path) -> None:
    data = client.post(
        "/settings/save",
        data={
            "style.model": "zimage_turbo",
            "style.staff_model": "same",
            "style.journalist_model": "same",
            "preset.quality": "high",
        },
    ).json()
    assert data["ok"] and data["presets"]["quality"] == "high"
    assert data["fields"]["groups.a.detail_size"]["value"] == "smaller"
    assert checked(client.get("/settings/basic").text, "quality") == ["high"]

    data = client.post("/settings/save", data={"groups.a.detail_size": "x1.5"}).json()
    assert data["ok"] and data["presets"]["quality"] is None
    assert values(config_file)["groups.a.detail_size"] == "x1.5"
    data = client.post("/settings/save", data={"preset.quality": "high"}).json()
    assert data["ok"] and data["presets"]["quality"] == "high"
    assert values(config_file)["groups.a.detail_size"] == "smaller"
    assert "· Picture quality: Best" in unescape(client.get("/settings/advanced").text)
    client.post("/settings", data={"action": "undo"})
    assert values(config_file)["groups.a.detail_size"] == "x1.5"
    client.post("/settings", data={"action": "redo"})
    assert values(config_file)["groups.a.detail_size"] == "smaller"

    data = client.post(
        "/settings/save", data={"style.staff_model": "realvis", "preset.quality": "high"}
    ).json()
    assert data["ok"] and data["presets"]["quality"] == "high"
    assert values(config_file)["groups.a.detail_size"] == "x1.5"


def test_zimage_auto_configure_and_form_quality(config_file: Path) -> None:
    db_path = synced(config_file, [player(1001, name="Mine")])
    with client_for(
        config_file, db_path, hardware=lambda: Hardware("Fake 16 GB", 16 * GIB)
    ) as client:
        response = client.post(
            "/settings/save",
            data={"style.model": "zimage_turbo", "groups.a.detail_size": "x1.5"},
        )
        assert response.status_code == 200, response.text
        assert response.json()["ok"]
        page = client.get("/hardware").text
        assert "Smaller (low VRAM)" in page
        r = client.post("/settings/auto-configure", data={"next": "/settings"})
        assert r.status_code == 303 and r.headers["location"].startswith("/settings?msg=")
        assert values(config_file)["groups.a.detail_size"] == "smaller"

        r = client.post(
            "/settings",
            data={
                "action": "apply-some",
                "next": "/settings",
                "preset.quality": "high",
                "style.staff_model": "animagine",
            },
        )
        assert r.status_code == 303 and r.headers["location"].startswith("/settings?msg=")
        assert values(config_file)["groups.a.detail_size"] == "x1.5"
