"""The Advanced page's frame and Quality tab (Phase 17j): one grid for every row, compact
controls that keep custom values, Recent changes in a drawer, a quieter bar, the Quality tab's
order with the picture's shape in Picture style, the default with ↺, and the card's memory."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from html import unescape
from pathlib import Path
from urllib.parse import unquote

import pytest
from factories import player
from fastapi.testclient import TestClient
from support.web import (
    BASE,
    KOREAN_WINDOWS,
    autosave,
    client_for,
    settings_client,
    synced,
)

from kitshot.core.presets import QUALITY
from kitshot.core.settings_values import CANDIDATE_RANGE, PICTURE_HEIGHTS
from kitshot.i18n import Translator
from kitshot.persistence import db
from kitshot.persistence.settings import load_settings, read_overrides
from kitshot.persistence.settings_store import write_overrides
from kitshot.pipeline import settings_history
from kitshot.setup.hardware import Hardware
from kitshot.web.app import AppContext, create_app

GIB = 2**30


@pytest.fixture
def client(config_file: Path) -> Iterator[TestClient]:
    c = settings_client(config_file)
    yield c
    c.close()


def stored(config_file: Path) -> dict:
    settings = load_settings(defaults_path=config_file)
    conn = db.connect(settings.paths.db_path)
    try:
        return dict(load_settings(conn, config_file).values)
    finally:
        conn.close()


def panel(page: str, tab: str) -> str:
    return re.search(rf'<section class="tab-panel" id="tab-{tab}".*?</section>', page, re.DOTALL)[0]


def fields_of(page: str) -> list[str]:
    """Each settings row (a `.field`), as its HTML."""
    return re.findall(r'<(label|div) class="field [^"]*" data-field>(.*?)</\1>', page, re.DOTALL)


def test_every_row_is_label_control_and_default_on_one_grid(client: TestClient) -> None:
    page = client.get("/settings/advanced").text
    rows = fields_of(page)
    # Every card's settings; the age looks are cells of their tables since Phase 17l.
    assert len(rows) > 30
    for _, row in rows:
        name = row.index('<span class="name">')
        control = row.index('<span class="control">')
        note = row.index('<span class="field-note">')
        assert name < control < note, row[:200]
    # Checkboxes sit in the control column too.
    assert re.search(
        r'<span class="control">\s*<input type="hidden" name="render.vae_tiling" value="off">',
        page,
    )


def test_the_quality_tab_reads_style_quality_rendering_reference(client: TestClient) -> None:
    quality = panel(client.get("/settings/advanced").text, "quality")
    order = [
        'id="graphics-card"',
        'id="section-style"',
        'id="section-groups"',
        'id="section-render"',
        'id="section-reference"',
    ]
    places = [quality.index(marker) for marker in order]
    assert places == sorted(places)
    # The picture's shape is one more row of Picture style, not a card of its own.
    style = re.search(r'id="section-style".*?</fieldset>', quality, re.DOTALL)[0]
    assert 'name="style.model"' in style and 'name="picture.aspect"' in style
    assert 'id="section-picture"' not in quality
    assert style.count('role="radiogroup" aria-label="Picture shape"') == 1
    framing = style.index('name="style.framing"')
    face = style.index("face-hint")
    varied = style.index("varied-hint")
    aspect = style.index('name="picture.aspect"')
    assert framing < face < varied < aspect
    # How people look moved to the Appearance tab (Phase 17l, D10).
    for gone in ("section-my_club", "section-body", "section-personality"):
        assert f'id="{gone}"' not in quality
    anchors = unescape(
        re.search(r'data-anchors="([^"]+)"', client.get("/settings/advanced").text)[1]
    )
    assert '"picture": "quality"' in anchors  # an old #section-picture link opens Quality


@pytest.mark.parametrize("lang", ["en", "ko"])
def test_render_switches_have_focusable_help(client: TestClient, lang: str) -> None:
    page = client.get("/settings/advanced", headers=KOREAN_WINDOWS if lang == "ko" else {}).text
    rows = fields_of(panel(unescape(page), "quality"))
    tr = Translator(lang)
    for option, default in [
        ("vae_tiling", False),
        ("unet_cpu_offload", False),
        ("tagger_keep_on_gpu", True),
        ("sdxl_late_cfg_skip", True),
    ]:
        row = next(row for _, row in rows if f'name="render.{option}"' in row)
        label = tr(f"settings.label.{option}")
        tip = tr(f"settings.field_tip.{option}")
        assert f'<span class="name">{label} <span class="info" tabindex="0"' in row
        assert f'aria-label="{tip}"' in row
        assert f'<span class="tip" aria-hidden="true">{tip}</span>' in row
        checkbox = re.search(r'<input type="checkbox"[^>]+>', row)[0]
        assert ("checked" in checkbox) == default
        if option == "tagger_keep_on_gpu":
            assert "0.6 GiB" in tip


def test_render_switches_autosave_and_undo(client: TestClient, config_file: Path) -> None:
    keys = ("render.sdxl_late_cfg_skip", "render.tagger_keep_on_gpu")
    assert autosave(client, **dict.fromkeys(keys, "off"))["ok"]
    assert all(stored(config_file)[key] is False for key in keys)
    page = panel(client.get("/settings/advanced").text, "quality")
    for key in keys:
        checkbox = re.search(rf'<input type="checkbox" name="{re.escape(key)}"[^>]*>', page)[0]
        assert "checked" not in checkbox
    assert client.post("/settings", data={"action": "undo"}).status_code == 303
    assert all(stored(config_file)[key] is True for key in keys)


def test_history_message_uses_changed_toml_default(client: TestClient, config_file: Path) -> None:
    key = "groups.a.candidates"
    assert autosave(client, **{key: "2"})["ok"]
    assert autosave(client, **{key: "3"})["ok"]  # Reset to the default at save time.

    text = config_file.read_text(encoding="utf-8")
    assert text.count("candidates = 3") == 1
    config_file.write_text(text.replace("candidates = 3", "candidates = 4"), encoding="utf-8")
    for action, before, after in [("undo", 4, 2), ("undo", 2, 4), ("redo", 4, 2), ("redo", 2, 4)]:
        response = client.post("/settings", data={"action": action})
        assert response.status_code == 303
        assert f"Candidates per picture {before} → {after}" in unquote(response.headers["location"])
        assert stored(config_file)[key] == after
    history = client.get("/settings/advanced").text
    assert "3 → <strong>2</strong>" in history
    assert "2 → <strong>3</strong>" in history


def test_undo_repairs_conflict_with_changed_default(client: TestClient, config_file: Path) -> None:
    key = "body.short_below_cm"
    assert autosave(client, **{key: "188"})["ok"]
    text = config_file.read_text(encoding="utf-8")
    assert "tall_from_cm = 191" in text
    config_file.write_text(
        text.replace("tall_from_cm = 191", "tall_from_cm = 185"), encoding="utf-8"
    )

    response = client.post("/settings", data={"action": "undo"})

    assert response.status_code == 303
    assert "188 → 174" in unquote(response.headers["location"])
    assert stored(config_file)[key] == 174


@pytest.mark.parametrize("action,after", [("undo", 3), ("redo", 2)])
def test_history_message_includes_edit_committed_before_write_lock(
    client: TestClient, config_file: Path, monkeypatch: pytest.MonkeyPatch, action: str, after: int
) -> None:
    key = "groups.a.candidates"
    assert autosave(client, **{key: "2"})["ok"]
    if action == "redo":
        assert client.post("/settings", data={"action": "undo"}).status_code == 303

    db_path = load_settings(defaults_path=config_file).paths.db_path

    @contextmanager
    def transaction_after_edit(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
        with closing(db.connect(db_path)) as other:
            write_overrides(other, {key: 4}, updated_at="now")
        with db.transaction(conn) as locked:
            yield locked

    monkeypatch.setattr(settings_history, "transaction", transaction_after_edit)
    response = client.post("/settings", data={"action": action})
    assert response.status_code == 303
    assert f"Candidates per picture 4 → {after}" in unquote(response.headers["location"])
    assert stored(config_file)[key] == after


def test_upgraded_low_preset_shows_inherited_residency_in_history(
    client: TestClient, config_file: Path
) -> None:
    key = "render.tagger_keep_on_gpu"
    defaults = load_settings(defaults_path=config_file)
    old_low = {k: v for k, v in QUALITY["low"].items() if k != key and v != defaults.values[k]}
    with closing(db.connect(defaults.paths.db_path)) as conn:
        write_overrides(conn, old_low, updated_at="then")
        assert key not in read_overrides(conn)
        assert load_settings(conn, config_file).render.tagger_keep_on_gpu is False

        saved = autosave(client, **{key: "on"})
        assert saved["ok"] and "Keep the quality tagger on the GPU off → on" in saved["message"]
        line = "Keep the quality tagger on the GPU: off → <strong>on</strong>"
        assert line in saved["history_html"]
        assert read_overrides(conn)[key] is True
        changed_preset = autosave(client, **{"preset.quality": "high"})
        assert changed_preset["presets"]["quality"] == "high"
        assert line in changed_preset["history_html"]
        assert client.post("/settings", data={"action": "undo"}).status_code == 303
        assert read_overrides(conn)[key] is True
        assert client.post("/settings", data={"action": "undo"}).status_code == 303
        assert key not in read_overrides(conn)
        assert load_settings(conn, config_file).render.tagger_keep_on_gpu is False
        assert line in client.get("/settings/advanced").text
        assert client.post("/settings", data={"action": "redo"}).status_code == 303
        assert read_overrides(conn)[key] is True


@pytest.mark.parametrize("autosaving", [False, True], ids=["apply-some", "autosave"])
def test_mixed_quality_preset_save_restores_tagger_inheritance(
    client: TestClient, config_file: Path, autosaving: bool
) -> None:
    tagger = "render.tagger_keep_on_gpu"
    notifications = "notifications.new_pictures"
    assert autosave(client, **{"preset.quality": "low"})["ok"]
    db_path = load_settings(defaults_path=config_file).paths.db_path
    with closing(db.connect(db_path)) as conn:
        write_overrides(conn, {tagger: False}, updated_at="then")
        fields = {"preset.quality": "low", notifications: "off"}
        if autosaving:
            assert autosave(client, **fields)["ok"]
        else:
            response = client.post("/settings", data={"action": "apply-some", **fields})
            assert response.status_code == 303

        entry = settings_history.entries(conn)[0]
        assert entry.label == "edit"
        assert entry.before == {tagger: False, notifications: None}
        assert entry.after == {tagger: None, notifications: False}
        assert tagger not in read_overrides(conn)
        assert load_settings(conn, config_file).render.tagger_keep_on_gpu is False

        assert client.post("/settings", data={"action": "undo"}).status_code == 303
        assert read_overrides(conn)[tagger] is False
        assert notifications not in read_overrides(conn)
        assert client.post("/settings", data={"action": "redo"}).status_code == 303
        assert tagger not in read_overrides(conn)
        assert read_overrides(conn)[notifications] is False


def test_the_quality_table_has_a_height_list_a_stepper_and_short_names(
    client: TestClient,
) -> None:
    quality = unescape(panel(client.get("/settings/advanced").text, "quality"))
    heights = re.search(
        r'<select name="groups.b.published_long_edge".*?</select>', quality, re.DOTALL
    )
    assert re.findall(r'<option value="(\d+)"', heights[0]) == [str(h) for h in PICTURE_HEIGHTS]
    assert '<option value="768" selected>768</option>' in heights[0]
    low, high = CANDIDATE_RANGE
    assert re.search(
        rf'<span class="stepper">\s*<button type="button" data-step-of="groups.a.candidates" '
        rf'data-step="-1"[^>]* hidden>−</button>\s*<input type="number" name="groups.a.candidates" '
        rf'data-key data-default="3" value="3" step="1" min="{low}" max="{high}"',
        quality,
    )
    assert 'data-step-of="groups.a.candidates" data-step="1"' in quality
    detail = re.search(r'<select name="groups.a.detail_size".*?</select>', quality, re.DOTALL)[0]
    assert re.findall(r">([^<]+)</option>", detail) == ["x1.5 (best)", "Smaller (low VRAM)", "Off"]
    korean = unescape(client.get("/settings/advanced", headers=KOREAN_WINDOWS).text)
    assert ">1.5배(최고 품질)</option>" in korean and ">작게(VRAM 절약)</option>" in korean

    data = autosave(client, **{"groups.b.candidates": "2", "groups.c.published_long_edge": "1024"})
    assert data["ok"] and data["fields"]["groups.b.candidates"]["text"] == "2"
    assert "Candidates per picture 1 → 2" in data["message"]
    assert "Picture height (px) 512 → 1024" in data["message"]
    too_many = autosave(client, **{"groups.b.candidates": str(high + 1)})
    assert not too_many["ok"] and "groups.b.candidates" in too_many["errors"]


def test_a_stored_value_outside_the_list_stays_selectable(client: TestClient) -> None:
    data = autosave(client, **{"groups.a.published_long_edge": "900"})
    assert data["ok"] and data["fields"]["groups.a.published_long_edge"]["text"] == "900"
    page = client.get("/settings/advanced").text
    heights = re.search(r'<select name="groups.a.published_long_edge".*?</select>', page, re.DOTALL)
    assert '<option value="900" selected>900 (custom)</option>' in heights[0]
    assert '<option value="1024" >1024</option>' in heights[0]
    korean = client.get("/settings/advanced", headers=KOREAN_WINDOWS).text
    assert '<option value="900" selected>900 (직접 정한 값)</option>' in korean
    # Picking a listed height again leaves the custom one behind.
    assert autosave(client, **{"groups.a.published_long_edge": "1024"})["ok"]
    assert "(custom)" not in client.get("/settings/advanced").text


def test_the_default_is_quiet_and_a_reset_button_puts_it_back(client: TestClient) -> None:
    page = client.get("/settings/advanced").text
    shape = re.search(
        r'<div class="field[^"]*" data-field>\s*<span class="name">Picture shape.*?</div>',
        page,
        re.DOTALL,
    )[0]
    assert '<span class="muted small" data-default-note hidden>Default: 1:1 square</span>' in shape
    assert re.search(
        r'<button type="button" class="reset-one" data-use-default title="Use default" '
        r'aria-label="Use default" hidden>↺</button>',
        shape,
    )
    assert "use default</button>" not in page.lower()
    autosave(client, **{"picture.aspect": "3:4"})
    page = client.get("/settings/advanced").text
    shape = re.search(
        r'<div class="field[^"]*" data-field>\s*<span class="name">Picture shape.*?</div>',
        page,
        re.DOTALL,
    )[0]
    assert 'class="field changed' in shape
    assert '<span class="muted small" data-default-note>Default: 1:1 square</span>' in shape
    assert 'aria-label="Use default" >↺</button>' in shape
    korean = client.get("/settings/advanced", headers=KOREAN_WINDOWS).text
    assert "기본값: 1:1 정사각형" in korean


def test_the_legend_shows_only_while_a_setting_differs(
    client: TestClient, config_file: Path
) -> None:
    db_path = load_settings(defaults_path=config_file).paths.db_path
    plain = client_for(config_file, db_path)  # the fixture's save sets Manual cutoffs
    plain.post("/settings", data={"action": "defaults"})
    page = plain.get("/settings/advanced").text
    assert re.search(r'<span class="changed-legend" data-changed-legend hidden>', page)
    autosave(plain, **{"render.vae_tiling": "on"})
    page = plain.get("/settings/advanced").text
    assert re.search(
        r'<span class="changed-legend" data-changed-legend >Changed from the default:', page
    )
    plain.close()


def test_recent_changes_open_from_the_bar_and_stay_below_without_script(
    client: TestClient, config_file: Path
) -> None:
    page = client.get("/settings/advanced").text
    count = len(re.findall(r'<input type="hidden" name="through"', page))
    count += len(re.findall(r'<li class="undone">', page))
    bar = re.search(r'<div class="settings-bar">.*?<div class="tab-panels">', page, re.DOTALL)[0]
    # The tabs, Undo, Redo, History and Reset in the bar's one row; the status under them.
    row = re.search(
        r'<div class="settings-bar-row">.*?<div class="settings-bar-note">', bar, re.DOTALL
    )[0]
    for marker in (
        "data-tab-pills",
        "data-undo",
        "data-redo",
        "data-history-open",
        'value="defaults"',
    ):
        assert marker in row, marker
    assert "data-save-status" not in row
    assert re.search(
        rf'<a class="button" href="#history" data-history-open aria-controls="history-drawer" '
        rf'aria-expanded="false">History \({count}\)</a>',
        bar,
    )
    # The drawer is after every tab; the list in it is what each save sends again.
    drawer = page.index('<aside class="card history-drawer" id="history-drawer"')
    assert drawer > page.index('id="tab-system"')
    assert '<h2 id="history-title">Recent changes</h2>' in page
    assert re.search(r'data-history-close aria-label="Close" title="Close" hidden>×</button>', page)
    data = autosave(client, **{"render.vae_tiling": "on"})
    assert data["history_count"] == count + 1
    assert "Recent changes" not in data["history_html"]  # the drawer keeps its title
    assert "render.vae_tiling" not in data["history_html"] and "VAE tiling" in data["history_html"]
    page = client.get("/settings/advanced").text
    assert f"History ({count + 1})</a>" in page
    korean = client.get("/settings/advanced", headers=KOREAN_WINDOWS).text
    assert f"변경 기록 ({count + 1})</a>" in korean
    # Undo back to an entry still works from the list.
    assert stored(config_file)["render.vae_tiling"] is True
    entry = re.search(r'name="through" value="(\d+)"', page)[1]
    undone = client.post("/settings", data={"action": "undo", "through": entry})
    assert undone.status_code == 303
    assert stored(config_file)["render.vae_tiling"] is False


def test_the_graphics_card_shows_its_memory(config_file: Path) -> None:
    db_path = synced(config_file, [player(1001, name="Mine")])
    card = Hardware("NVIDIA GeForce RTX 4080", int(15.99 * GIB))
    ctx = AppContext(db_path, config_file, None, hardware=lambda: card)
    with TestClient(create_app(ctx), base_url=BASE) as client:
        client.get("/hardware")  # asks the card and waits for the answer
        page = unescape(client.get("/settings/advanced").text)
    shown = "NVIDIA GeForce RTX 4080 · 16 GB"
    graphics = re.search(r'id="graphics-card".*?</div>\s*</div>', page, re.DOTALL)[0]
    assert shown in graphics
    assert f"Graphics card</th><td>{shown}</td>" in page  # About this run
    assert card.memory_gb == 16 and Hardware("Small", int(7.6 * GIB)).memory_gb == 8
    assert Hardware(reason="none").memory_gb is None


def test_both_notes_say_the_same_applies_sentence(client: TestClient) -> None:
    looks = unescape(panel(client.get("/settings/advanced").text, "appearance"))
    my_club = re.search(r'id="section-my_club".*?</fieldset>', looks, re.DOTALL)[0]
    assert '<p class="muted small">Applies to pictures drawn from now on.</p>' in my_club
    body = re.search(r'id="section-body".*?</fieldset>', looks, re.DOTALL)[0]
    assert "Applies to new characters." in body  # another thing: who is sampled anew
    korean = unescape(client.get("/settings/advanced", headers=KOREAN_WINDOWS).text)
    assert "<legend>내 구단 선수 외모</legend>" in korean
    assert korean.count("앞으로 그리는 그림부터 적용됩니다.") >= 1
