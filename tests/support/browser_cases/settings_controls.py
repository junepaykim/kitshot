"""Real-browser settings switches, history and Dashboard disclosure regressions."""

from functools import partial
from urllib.parse import urlencode

from support.browser_cases.gallery_metadata import database, sync_revision
from support.browser_cases.settings_entry import ADVANCED, LAZY, assert_tab

KEYS = ("no_photo.enabled", "facepacks.ignore_at_my_club", "facepacks.ignore_everywhere")
PANEL = ADVANCED + "/panels/targets"


def enter_targets(session, anchor):
    if session.page.url.startswith(session.url + LAZY):
        with session.wait_response("/settings/basic"):
            session.goto("/settings/basic")
    with session.wait_response(PANEL):
        session.goto(LAZY + "#" + anchor)
    assert_tab(session.page, "targets")


def check_switch(page, key, *, changed, default):
    from playwright.sync_api import expect

    card = page.locator("#section-existing_photos")
    row = card.locator(f'.field-bool:has(input[name="{key}"])')
    switch = row.get_by_role("checkbox")
    expect(switch).to_have_attribute("name", key)
    expect(switch).to_be_checked(checked=changed)
    expect(row.locator("[data-default-note]")).to_have_text(default)
    for marker in ("[data-default-note]", "[data-use-default]", "[data-dot]"):
        if changed:
            expect(row.locator(marker)).to_be_visible()
        else:
            expect(row.locator(marker)).to_be_hidden()
    expect(row.locator("[data-error]")).to_be_hidden()
    return row, switch


def history(session, action):
    page = session.page
    with (
        session.wait_response("/settings", method="POST", status=303),
        session.wait_response(ADVANCED),
        session.wait_response(PANEL),
    ):
        page.locator(f"[data-{action}]").click()
    assert_tab(page, "targets")


def check_layout(page):
    from playwright.sync_api import expect

    card = page.locator("#section-existing_photos")
    for key in KEYS:
        row = card.locator(f'.field-bool:has(input[name="{key}"])')
        switch = row.get_by_role("checkbox")
        label = row.locator(".name")
        expect(switch).to_have_css("appearance", "none")
        box = switch.bounding_box()
        name = label.bounding_box()
        assert box["width"] >= 32 and box["height"] >= 18
        assert name["x"] + name["width"] <= box["x"] + 1
        assert abs((name["y"] + name["height"] / 2) - (box["y"] + box["height"] / 2)) < 2
        assert row.evaluate("(el) => el.scrollWidth <= el.clientWidth + 1")


def settings_controls(session, *, lang, title, default, labels, invalid):
    from playwright.sync_api import expect

    page = session.page
    page.set_viewport_size({"width": 1280, "height": 800})
    enter_targets(session, "tab-targets")
    expect(page.locator("html")).to_have_attribute("lang", lang)
    card = page.locator("#section-existing_photos")
    expect(card.locator("legend")).to_have_text(title)
    expect(card.get_by_role("checkbox")).to_have_count(3)
    for key, label in zip(KEYS, labels, strict=True):
        row, switch = check_switch(page, key, changed=False, default=default)
        expect(switch).to_have_accessible_name(label)
        expect(row.locator(f'input[type="hidden"][name="{key}"]')).to_have_value("off")
    expect(card.locator(".field-bool").first.locator(".info")).to_have_count(1)
    check_layout(page)

    # Render each legacy deep link as a fresh lazy page.
    enter_targets(session, "section-no_photo")
    enter_targets(session, "section-facepacks")
    page.set_viewport_size({"width": 640, "height": 480})
    page.emulate_media(color_scheme="dark", reduced_motion="reduce")
    check_layout(page)
    switch = card.get_by_role("checkbox").first
    expect(switch).to_have_css("transition-duration", "0s")
    dark = switch.evaluate("(el) => getComputedStyle(el).backgroundColor")
    page.evaluate("document.documentElement.dataset.theme = 'light'")
    light = switch.evaluate("(el) => getComputedStyle(el).backgroundColor")
    assert dark != light
    page.evaluate("document.documentElement.dataset.theme = 'dark'")
    expect(switch).to_have_css("background-color", dark)

    # Corrupt just the value of a real autosave, preserving the app's origin and
    # CSRF headers. The server rejects it and the unchanged row shows the error.
    url = session.url + "/settings/save"

    def invalid_value(route):
        headers = route.request.all_headers()
        headers["content-type"] = "application/x-www-form-urlencoded"
        headers.pop("content-length", None)
        route.continue_(headers=headers, post_data=urlencode({KEYS[0]: "invalid"}))

    page.route(url, invalid_value)
    with session.wait_response("/settings/save", method="POST") as response:
        switch.press("Space")
    assert not response.value.json()["ok"]
    row = card.locator(".field-bool").first
    expect(row.locator("[data-error]")).to_contain_text(invalid)
    expect(row.locator("[data-error]")).to_be_visible()
    expect(row.locator("[data-default-note]")).to_be_hidden()
    expect(row.locator("[data-use-default]")).to_be_hidden()
    page.unroute(url, invalid_value)
    with session.wait_response("/settings/save", method="POST") as saved:
        switch.press("Enter")
    assert saved.value.json()["ok"]
    check_switch(page, KEYS[0], changed=True, default=default)
    with session.wait_response("/settings/save", method="POST") as saved:
        row.locator("[data-use-default]").click()
    assert saved.value.json()["ok"]
    expect(page.locator("[data-save-status]")).to_have_class("save-status ok")

    # Each key must round-trip its own save, per-field reset, Undo and Redo.
    for key in KEYS:
        row, switch = check_switch(page, key, changed=False, default=default)
        with session.wait_response("/settings/save", method="POST") as saved:
            switch.press("Space")
        result = saved.value.json()
        assert result["ok"] and result["fields"][key]["value"] is True
        expect(page.locator("[data-save-status]")).to_have_class("save-status ok")
        expect(switch).to_be_focused()
        expect(switch).to_have_css("outline-style", "solid")
        check_switch(page, key, changed=True, default=default)
        with session.wait_response("/settings/save", method="POST") as saved:
            row.locator("[data-use-default]").click()
        assert saved.value.json()["fields"][key]["value"] is False
        expect(page.locator("[data-save-status]")).to_have_class("save-status ok")
        check_switch(page, key, changed=False, default=default)
        history(session, "undo")
        check_switch(page, key, changed=True, default=default)
        history(session, "redo")
        check_switch(page, key, changed=False, default=default)


def dashboard_controls(session):
    from playwright.sync_api import expect

    with database() as conn:
        conn.execute("UPDATE careers SET last_save_mtime=100 WHERE id=1")
        conn.execute(
            "INSERT INTO careers(id,key,display_name,fingerprint,created_at,updated_at,"
            "last_save_mtime) VALUES(2,'older','Synthetic Previous','[]','today','today',0)"
        )
    page = session.page
    page.set_viewport_size({"width": 1280, "height": 800})
    with session.wait_response("/events"):
        session.goto("/")
    now, queue = page.locator("#now"), page.locator("#queue")
    expect(now).to_be_visible()
    expect(queue).to_be_visible()
    expect(page.locator("#status")).to_have_css("align-items", "stretch")
    first, second = now.bounding_box(), queue.bounding_box()
    assert abs(first["y"] - second["y"]) < 1
    assert abs(first["height"] - second["height"]) < 1
    assert first["x"] + first["width"] <= second["x"]

    details = page.locator("#other-careers")
    expect(details.locator("summary")).to_have_text("Other careers (1)")
    expect(details.locator("li")).to_have_text("Synthetic Previous")
    expect(details.locator("li")).to_be_hidden()
    active = page.locator(".careers-active")
    expect(active).to_be_visible()
    expect(active).not_to_contain_text("Synthetic Previous")
    details.locator("summary").press("Enter")
    expect(details.locator("li")).to_be_visible()
    with session.wait_response("/status"), database() as conn:
        conn.execute("UPDATE careers SET display_name='Synthetic Renamed' WHERE id=2")
        sync_revision(conn)
    expect(details.locator("li")).to_have_text("Synthetic Renamed")
    expect(details).to_have_attribute("open", "")
    expect(details.locator("li")).to_be_visible()

    page.set_viewport_size({"width": 640, "height": 480})
    first, second = now.bounding_box(), queue.bounding_box()
    assert abs(first["x"] - second["x"]) < 1
    assert first["y"] + first["height"] <= second["y"]
    assert abs(first["width"] - second["width"]) < 1


CASES = {
    "settings-controls-en": partial(
        settings_controls,
        lang="en",
        title="Existing photos and facepacks",
        default="Default: off",
        labels=(
            "Pick existing players without a photo by the same cuts as newgens",
            "Ignore existing photos at my club (FM27 and facepacks)",
            "Ignore existing photos at every club (FM27 and facepacks)",
        ),
        invalid="needs on or off",
    ),
    "settings-controls-ko": partial(
        settings_controls,
        lang="ko",
        title="기존 사진·페이스팩",
        default="기본값: 끔",
        labels=(
            "사진 없는 기존 선수를 생성 선수와 같은 기준으로 고르기",
            "내 구단의 기존 사진 무시하기 (FM27 기본 사진·페이스팩)",
            "모든 구단의 기존 사진 무시하기 (FM27 기본 사진·페이스팩)",
        ),
        invalid="켬 또는 끔이어야 합니다",
    ),
    "dashboard-controls": dashboard_controls,
}
