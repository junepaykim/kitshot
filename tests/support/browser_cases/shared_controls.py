"""Responsive roster controls through the real application and deferred scripts."""

import os
import re
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from support.browser_cases.agent_controls import seed_roles
from support.browser_cases.gallery_metadata import database
from support.browser_cases.settings_controls import KEYS, check_switch, enter_targets, history
from support.browser_cases.settings_entry import ADVANCED, LAZY, assert_tab


def visit(session, path):
    with session.wait_response("/events"):
        session.goto(path)


@contextmanager
def navigate(session, path):
    with (
        session.wait_response(path),
        session.wait_response("/events"),
        session.page.expect_navigation(wait_until="load"),
    ):
        yield


@contextmanager
def pending_post(session, path, trigger):
    """Inspect the busy UI before forwarding the request to the real app."""
    page = session.page
    url = session.url + path
    held = []
    page.route(url, lambda route: held.append(route))
    with page.expect_request(url):
        trigger()
    yield
    assert len(held) == 1
    with session.wait_response(path, method="POST"):
        held.pop().fallback()
    page.unroute(url)


def horizontal_bounds(page, selector):
    """Allow intentional inner scrolling but require every visible action to fit."""
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
    assert page.locator(selector).evaluate_all(
        """elements => elements.filter(el => el.getClientRects().length).every(el => {
            const box = el.getBoundingClientRect();
            return box.left >= -1 && box.right <= document.documentElement.clientWidth + 1 &&
                (!el.matches('button,summary,a,.chip') || el.scrollWidth <= el.clientWidth + 1);
        })"""
    ), selector


def same_row(first, second):
    a, b = first.bounding_box(), second.bounding_box()
    assert a and b
    assert abs(a["y"] + a["height"] / 2 - b["y"] - b["height"] / 2) < 3, (a, b)


def screenshot(page, name):
    # Optional artifact directory supplied by the person comparing revisions.
    if directory := os.environ.get("KITSHOT_SHARED_CONTROLS_SCREENSHOTS"):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=path / f"{name}.png", animations="disabled")


def query(page):
    return parse_qs(urlsplit(page.url).query, keep_blank_values=True)


def roster_controls(session, *, lang):
    from playwright.sync_api import expect

    seed_roles()
    long_name = "Synthetic " + "LongClubName" * 16
    with database() as conn:
        club = conn.execute("SELECT club_id FROM players WHERE unique_id=1001").fetchone()[0]
        conn.execute("UPDATE clubs SET name=? WHERE club_id=?", (long_name, club))
        conn.executemany(
            """INSERT INTO players(career_id,unique_id,name,ca,club_id,is_newgen,in_scope,
               at_my_club,in_my_league,in_continental,academy,group_name)
               VALUES(1,?,?,100,?,1,1,1,1,0,0,'b')""",
            [(uid, f"Synthetic Roster {uid}", club) for uid in range(3000, 3101)],
        )

    page = session.page
    form = page.locator('form[action="/players"][method=get]')
    submit = form.locator("button.primary")
    sort = form.locator('select[name="sort"]')
    disclosure = form.locator("summary")
    search = form.locator('input[name="q"]')
    visit(session, "/players")
    expect(page.locator("html")).to_have_attribute("lang", lang)
    expect(page.locator("html")).to_have_attribute("data-theme", "auto")
    for theme in ("light", "dark"):
        page.emulate_media(color_scheme=theme, reduced_motion="reduce")
        expect(page.locator("html")).to_have_css("color-scheme", theme)
        for width, height in ((1280, 800), (1264, 800), (640, 480)):
            page.set_viewport_size({"width": width, "height": height})
            if width == 640:
                wrap = page.locator(".table-wrap[data-fit]")
                expect(wrap).to_have_css("overflow-x", "auto")
                assert wrap.evaluate("el => el.scrollWidth > el.clientWidth")
            screenshot(page, f"players-{lang}-{theme}-{width}")
            horizontal_bounds(page, ".players-filters :is(input,select,summary,button,a)")
            same_row(sort, submit)
            same_row(disclosure, submit)
            if width >= 1264:
                for category in ("group", "picture", "photo"):
                    same_row(form.locator(f'select[name="{category}"]'), submit)
                same_row(search, submit)
                club_search = form.locator('input[name="club"]')
                same_row(club_search, submit)
                for field in (search, club_search):
                    assert field.bounding_box()["width"] >= 120

    # Explicit theme overrides the OS choice through the actual setting and reload.
    for theme, os_theme in (("light", "dark"), ("dark", "light")):
        page.emulate_media(color_scheme=os_theme)
        with session.wait_response(ADVANCED + "/panels/system"):
            session.goto(LAZY + "#tab-system")
        assert_tab(page, "system")
        theme_control = page.locator('select[name="display.theme"]')
        with (
            session.wait_response("/settings/save", method="POST") as saved,
            session.wait_response(ADVANCED),
            session.wait_response(ADVANCED + "/panels/system"),
        ):
            theme_control.select_option(theme)
        assert saved.value.ok  # The navigation above confirms reload and releases the old body.
        assert_tab(page, "system")
        expect(theme_control).to_have_value(theme)
        visit(session, f"/players?club_id={club}&sort=age")
        expect(page.locator("html")).to_have_attribute("data-theme", theme)
        expect(page.locator("html")).to_have_css("color-scheme", theme)
        for width, height in ((1280, 800), (1264, 800), (640, 480)):
            page.set_viewport_size({"width": width, "height": height})
            chip = form.locator(".filter-search .chip")
            expect(chip).to_contain_text(long_name)
            assert chip.evaluate(
                "el => el.clientHeight >= 2 * parseFloat(getComputedStyle(el).lineHeight)"
            )
            expect(chip).to_have_css("border-radius", "8px")
            if width == 640:
                expect(page.locator(".table-wrap[data-fit]")).to_have_css("overflow-x", "auto")
            horizontal_bounds(page, ".players-filters :is(.chip,input,select,summary,button,a)")
            same_row(sort, submit)
            same_row(disclosure, submit)
            same_row(form.locator(".filter-clear"), submit)
            if width >= 1264:
                for category in ("group", "picture", "photo"):
                    same_row(form.locator(f'select[name="{category}"]'), submit)
                same_row(search, chip)
                assert search.bounding_box()["width"] >= 120
                assert (
                    chip.bounding_box()["y"] + chip.bounding_box()["height"]
                    <= submit.bounding_box()["y"]
                )
            screenshot(page, f"players-club-{lang}-{theme}-{width}")

    # The two pager fields are associated with GET forms outside the POST bulk form.
    page.set_viewport_size({"width": 1264, "height": 800})
    pager = page.locator('.pager input[form="jump-top"]')
    expect(pager).to_have_attribute("max", "2")
    bottom = page.locator('.pager input[form="jump-bottom"]')
    expect(bottom).to_have_attribute("max", "2")
    assert bottom.evaluate("el => [el.form.method, new URL(el.form.action).pathname]") == [
        "get",
        "/players",
    ]
    assert page.locator("#bulk").evaluate(
        "el => [el.method, new URL(el.getAttribute('action'), location.href).pathname]"
    ) == [
        "post",
        "/players/action",
    ]
    assert pager.evaluate("el => [el.form.method, new URL(el.form.action).pathname]") == [
        "get",
        "/players",
    ]
    with navigate(session, "/players"):
        pager.fill("2")
        pager.press("Enter")
    assert query(page) == {"club_id": [str(club)], "sort": ["age"], "page": ["2"]}
    expect(pager).to_have_value("2")
    expect(bottom).to_have_value("2")
    clear = form.locator(".filter-clear")
    expect(clear).to_have_attribute("href", "/players?sort=age")
    with navigate(session, "/players"):
        clear.click()
    assert query(page) == {"sort": ["age"]}

    # Opening, editing, and closing advanced filters is local until Filter is pressed.
    initial = page.url
    documents = []
    page.on(
        "request", lambda req: documents.append(req.url) if req.is_navigation_request() else None
    )
    search.focus()
    search.press("Tab")
    expect(form.locator('input[name="club"]')).to_be_focused()
    disclosure.focus()
    disclosure.press("Enter")
    expect(form.locator('select[name="role"]')).to_be_visible()
    form.locator('select[name="role"]').select_option("agents")
    search.fill("Synthetic")
    disclosure.press("Enter")
    expect(form.locator('select[name="role"]')).to_be_hidden()
    assert page.url == initial and not documents
    expect(search).to_have_value("Synthetic")
    with navigate(session, "/players"):
        submit.click()
    expect(form.locator('select[name="role"]')).to_have_value("agents")
    assert len(documents) == 1
    expect(disclosure.locator(".badge")).to_have_text("1")
    horizontal_bounds(page, ".players-filters :is(input,select,summary,button,a)")
    for category in ("group", "picture", "photo"):
        same_row(form.locator(f'select[name="{category}"]'), submit)
    same_row(sort, submit)
    same_row(disclosure, submit)
    same_row(clear, submit)
    assert search.bounding_box()["width"] >= 120
    assert query(page)["q"] == ["Synthetic"]
    assert "ca_min" not in query(page) and "pa_max" not in query(page)
    expect(page.locator(".col-name a")).to_have_count(2)

    visit(session, "/players?role=agent")
    expect(form.locator('select[name="role"]')).to_have_value("agent")
    expect(page.locator(".col-name a")).to_have_count(1)
    expect(page.locator('.col-name a[href="/players/2001"]')).to_be_visible()
    bar = page.locator("[data-bulk]")
    draw = bar.locator('button[value="generate"]')
    expect(draw).to_be_disabled()
    expect(draw).to_be_hidden()
    tick = page.locator('#bulk input[name="uid"]').first
    tick.check()
    expect(bar).to_have_class("bulk sticky bulk-players ticking")
    expect(draw).to_be_enabled()
    expect(draw).to_be_visible()
    page.set_viewport_size({"width": 640, "height": 480})
    expect(page.locator(".table-wrap[data-fit]")).to_have_css("overflow-x", "auto")
    horizontal_bounds(page, "[data-bulk] :is(button,select)")
    bar.locator("[data-clear-ticks]").click()
    expect(tick).not_to_be_checked()
    expect(tick).to_be_focused()
    expect(draw).to_be_disabled()


def gallery_controls(session, *, lang):
    from playwright.sync_api import expect

    seed_roles()
    page = session.page
    form = page.locator('form[action="/gallery"][method=get]')
    search = form.locator('input[name="q"]')
    role = form.locator('select[name="role"]')
    select = page.locator("#gallery-select")
    redraw = page.locator("[data-gallery-redraw]")
    visit(session, "/gallery")
    expect(page.locator("html")).to_have_attribute("lang", lang)
    expect(select).to_be_enabled()
    expect(select).to_have_attribute("type", "button")
    assert redraw.evaluate("el => [el.form.method, new URL(el.formAction).pathname]") == [
        "post",
        "/gallery/new-picture",
    ]
    for theme in ("light", "dark"):
        page.emulate_media(color_scheme=theme, reduced_motion="reduce")
        for width, height in ((1280, 800), (640, 480)):
            page.set_viewport_size({"width": width, "height": height})
            screenshot(page, f"gallery-{lang}-{theme}-{width}")
            horizontal_bounds(page, ".filters :is(input,select,a), #gallery-select")

    # Search changes alone don't navigate; selecting a filter submits once,
    # carrying the search and omitting every default.
    documents = []
    page.on(
        "request", lambda req: documents.append(req.url) if req.is_navigation_request() else None
    )
    search.fill("Synthetic")
    search.press("Tab")
    assert query(page) == {} and not documents
    expect(search).to_have_value("Synthetic")
    with navigate(session, "/gallery"):
        role.select_option("agents")
    assert query(page) == {"q": ["Synthetic"], "role": ["agents"]}
    assert len(documents) == 1
    expect(page.locator(".thumb-name")).to_have_count(2)
    with navigate(session, "/gallery"):
        form.locator(".filter-clear").click()
    assert query(page) == {}
    visit(session, "/gallery?role=intermediary")
    expect(role).to_have_value("intermediary")
    expect(page.locator(".thumb-name")).to_have_count(1)

    select.focus()
    select.press("Enter")
    expect(select).to_have_attribute("aria-pressed", "true")
    expect(redraw).to_be_disabled()
    page.locator("[data-gallery-all]").click()
    expect(redraw).to_be_enabled()
    expect(page.locator(".gallery-tick")).to_be_checked()
    horizontal_bounds(page, ".gallery-bulk-controls button")
    page.locator("[data-gallery-clear]").click()
    expect(redraw).to_be_disabled()
    page.locator("[data-gallery-cancel]").click()
    expect(select).to_be_focused()
    expect(select).to_have_attribute("aria-pressed", "false")
    assert query(page) == {"role": ["intermediary"]}


def control_states(session):
    from playwright.sync_api import expect

    seed_roles()
    page = session.page
    page.set_viewport_size({"width": 1280, "height": 800})
    visit(session, "/")
    sync = page.locator('form[action="/sync"] button')
    expect(sync).to_be_disabled()
    expect(sync).to_have_css("opacity", "0.5")
    # The worker action remains enabled even when sync is unavailable.
    worker = page.locator('main form[action="/worker/pause"] button')
    if not worker.count():
        worker = page.locator('main form[action="/worker/resume"] button')
    expect(worker).to_be_enabled()
    expect(worker).to_have_css("opacity", "1")
    screenshot(page, "dashboard-controls")

    # Send a recent synthetic picture to Review and wait for the live count to update.
    path = "/players/2001/flag"
    quick = page.locator('#recent form[data-quick][action="/players/2001/new-picture"]')
    flag = quick.locator(f'button[formaction="{path}"]')
    flag.focus()
    expect(quick).to_have_css("opacity", "1")
    expect(flag).to_be_enabled()
    expect(flag).to_have_css("opacity", "1")
    expect(flag).to_have_css("cursor", "pointer")
    with session.wait_response("/status"), pending_post(session, path, flag.click):
        expect(quick).to_have_attribute("aria-busy", "true")
        expect(flag).to_have_css("opacity", "0.7")
        expect(flag).to_have_css("cursor", "progress")
        screenshot(page, "dashboard-pending")
    expect(page.locator('#facts a[href="/review"]')).to_have_text("1")
    expect(quick).not_to_have_attribute("aria-busy", "true")
    expect(flag).to_be_enabled()
    expect(flag).to_have_css("opacity", "1")
    expect(flag).to_have_css("cursor", "pointer")

    enter_targets(session, "tab-targets")
    row, switch = check_switch(page, KEYS[0], changed=False, default="Default: off")
    undo = page.locator("[data-undo]")
    expect(undo).to_be_disabled()
    tip = row.locator(".info")
    tip.scroll_into_view_if_needed()
    tip.hover()
    tooltip = page.locator("#hover-tip")
    expect(tooltip).to_be_visible()
    horizontal_bounds(page, "#hover-tip")
    tip_box = tooltip.bounding_box()
    assert tip_box["y"] >= 0 and tip_box["y"] + tip_box["height"] <= 800
    page.keyboard.press("Escape")
    expect(tooltip).to_be_hidden()
    switch.focus()
    switch.press("Shift+Tab")
    page.keyboard.press("Tab")
    expect(switch).to_be_focused()
    expect(switch).to_have_css("outline-style", "solid")
    with pending_post(session, "/settings/save", lambda: switch.press("Space")):
        expect(switch).to_be_checked()
        expect(page.locator("[data-save-status]")).to_contain_text("Saving")
        screenshot(page, "settings-pending")
    expect(page.locator("[data-save-status]")).to_have_class("save-status ok")
    check_switch(page, KEYS[0], changed=True, default="Default: off")
    expect(undo).to_be_enabled()
    screenshot(page, "settings-controls")
    history(session, "undo")
    check_switch(page, KEYS[0], changed=False, default="Default: off")

    # A pending real My Club action keeps its own busy treatment.
    with database() as conn:
        conn.execute("UPDATE jobs SET status='running' WHERE unique_id=1001 AND status='queued'")
    visit(session, "/club")
    club_row = page.locator('[data-club-row][data-uid="1001"]')
    disabled = club_row.get_by_role("switch")
    expect(disabled).to_be_disabled()
    expect(disabled).to_have_css("opacity", "0.6")
    with database() as conn:
        conn.execute("UPDATE jobs SET status='queued' WHERE unique_id=1001 AND status='running'")
    visit(session, "/club")
    toggle = club_row.locator('[data-club-action="toggle"]')
    expect(toggle).to_be_enabled()
    expect(toggle).to_have_css("opacity", "1")
    with pending_post(session, "/club/player/1001/toggle", toggle.click):
        expect(club_row).to_have_attribute("aria-busy", "true")
        expect(club_row).to_have_css("opacity", "0.65")
        screenshot(page, "club-pending")
    expect(club_row).not_to_have_attribute("aria-busy", "true")
    expect(club_row).to_have_class(re.compile(r"\bis-unapplied\b"))
    expect(club_row).to_have_css("opacity", "0.78")
    screenshot(page, "club-controls")

    # My manager uses a label around a native checkbox instead of a button.
    with database() as conn:
        conn.execute(
            "INSERT INTO players(career_id,unique_id,name,ca,club_id,is_newgen,in_scope,"
            "at_my_club,in_my_league,in_continental,academy,is_staff,staff_job)"
            " SELECT career_id,4001,'Synthetic Manager',0,club_id,0,0,1,1,0,0,1,'manager (you)'"
            " FROM players WHERE unique_id=1001"
        )
    label = page.locator(".manager-heading label.toggle-switch")
    checkbox = label.get_by_role("switch")
    heading = page.locator(".manager-heading h2 a")
    for checked in (True, False):
        with database() as conn:
            conn.execute(
                "INSERT INTO settings(key,value,updated_at) VALUES(?,?, '2026-12-30T12:00:00')"
                " ON CONFLICT(key) DO UPDATE SET value=excluded.value,updated_at=excluded.updated_at",
                ("staff.include_human_manager", "true" if checked else "false"),
            )
        visit(session, "/manager?uid=4001")
        expect(checkbox).to_be_enabled()
        expect(checkbox).to_be_checked(checked=checked)
        for theme in ("light", "dark"):
            page.emulate_media(color_scheme=theme, reduced_motion="reduce")
            expect(page.locator("html")).to_have_css("color-scheme", theme)
            heading.hover()
            accent = heading.evaluate("el => getComputedStyle(el).color")
            resting = label.evaluate("el => getComputedStyle(el).borderTopColor")
            assert resting != accent
            label.hover()
            expect(label).to_have_css("border-top-color", accent)
            heading.hover()
            expect(label).to_have_css("border-top-color", resting)


CASES = {
    "shared-roster-controls-en": partial(roster_controls, lang="en"),
    "shared-roster-controls-ko": partial(roster_controls, lang="ko"),
    "shared-gallery-controls-en": partial(gallery_controls, lang="en"),
    "shared-gallery-controls-ko": partial(gallery_controls, lang="ko"),
    "shared-control-states": control_states,
}
