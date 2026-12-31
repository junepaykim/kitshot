"""Advanced Settings entry, legacy anchors, history and pending edits in Chromium."""

from pathlib import Path
from tempfile import gettempdir
from urllib.parse import parse_qs, urlsplit

ADVANCED = "/settings/advanced"
LAZY = ADVANCED + "?panels=1"
PANELS = ("cutoffs", "quality", "targets", "appearance", "system")


def assert_tab(page, name):
    from playwright.sync_api import expect

    expect(page.locator('[data-tab][aria-current="page"]')).to_have_count(1)
    expect(page.locator(f'[data-tab="{name}"]')).to_have_attribute("aria-current", "page")
    expect(page.locator("[data-tab-panel]:visible")).to_have_count(1)
    expect(page.locator(f"#tab-{name}")).to_be_visible()
    expect(page.locator("[data-tab-pills]")).not_to_have_attribute("aria-busy", "true")


def select(session, name, *, load=False):
    page = session.page
    if load:
        with session.wait_response(f"{ADVANCED}/panels/{name}"):
            page.locator(f'[data-tab="{name}"]').click()
    else:
        page.locator(f'[data-tab="{name}"]').click()
    assert_tab(page, name)


def hash_to(page, fragment, name):
    page.evaluate("(hash) => { location.hash = hash; }", fragment)
    assert_tab(page, name)


def check_folder_handler(session):
    from playwright.sync_api import expect

    page = session.page
    folder = page.locator('#tab-system form[data-folder-apply] input[name="folder"]')
    missing = Path(gettempdir()) / "missing-fm-folder"
    assert not missing.exists()
    folder.fill(str(missing))
    # Blur submits only through the scripted handler. An invalid synthetic path
    # exercises the normal middleware and redirect without changing any folder.
    with session.wait_response("/setup/folder", method="POST", status=303):
        page.locator("#folders h2").click()
    page.wait_for_url(
        lambda url: (
            urlsplit(url).path == ADVANCED
            and urlsplit(url).fragment == "tab-system"
            and "err" in parse_qs(urlsplit(url).query)
        ),
        wait_until="load",
    )
    assert_tab(page, "system")
    expect(page.locator(".flash.bad")).to_be_visible()
    expect(folder).to_have_value(str(missing))


def full_entry(session):
    from playwright.sync_api import expect

    page = session.page
    session.goto(ADVANCED)
    assert_tab(page, "cutoffs")
    assert urlsplit(page.url).fragment == ""
    expect(page.locator("[data-tab-panel]")).to_have_count(5)
    select(session, "targets")
    page.go_back()
    assert_tab(page, "cutoffs")
    page.go_forward()
    assert_tab(page, "targets")

    # This form is mounted before bootstrap; its blur handler is registered afterward.
    select(session, "system")
    check_folder_handler(session)


def lazy_entry_and_save(session):
    from playwright.sync_api import expect

    page = session.page
    session.goto(LAZY)
    assert_tab(page, "cutoffs")
    expect(page.locator("[data-tab-panel]")).to_have_count(1)
    assert urlsplit(page.url).fragment == ""

    session.goto("/settings/basic")
    advanced = page.locator('nav.tabs a[href="/settings/advanced?panels=1"]')
    advanced.click()
    page.wait_for_url("**/settings/advanced?panels=1", wait_until="load")
    assert_tab(page, "cutoffs")
    initial_length = page.evaluate("history.length")
    select(session, "targets", load=True)
    assert page.evaluate("history.length") == initial_length + 1
    page.go_back()
    assert_tab(page, "cutoffs")
    assert urlsplit(page.url).fragment == ""
    page.go_forward()
    assert_tab(page, "targets")
    page.go_back()
    assert_tab(page, "cutoffs")

    # Hold the actual local POST before it reaches the server. Targets is already
    # mounted, so tab switches exercise the cached panels during the save.
    save_url = session.url + "/settings/save"
    held = []
    page.route(save_url, lambda route: held.append(route))
    field = page.locator('#tab-cutoffs [name="cutoffs.league_max_age"]')
    expect(field).to_have_value("")
    field.fill("21")
    with page.expect_request(save_url):
        field.press("Enter")
    page.go_forward()
    assert_tab(page, "targets")
    page.go_back()
    assert_tab(page, "cutoffs")
    expect(field).to_have_value("21")
    assert len(held) == 1
    assert page.evaluate("history.length") == initial_length + 1
    expect(page.locator("#history ol.history > li")).to_have_count(0)
    with session.wait_response("/settings/save", method="POST") as saved:
        held[0].fallback()
    assert saved.value.json()["changed"]
    expect(page.locator("#history ol.history > li")).to_have_count(1)
    expect(field).to_have_value("21")
    page.unroute(save_url)
    select(session, "targets")
    page.go_back()
    assert_tab(page, "cutoffs")
    expect(field).to_have_value("21")
    assert session.responses.count(("/settings/save", 200)) == 1

    # Undo from the shared bar must still submit and preserve the selected tab.
    select(session, "targets")
    with session.wait_response("/settings", method="POST", status=303):
        page.locator("[data-undo]").click()
    page.wait_for_url(
        lambda url: (
            urlsplit(url).path == ADVANCED
            and urlsplit(url).fragment == "tab-targets"
            and parse_qs(urlsplit(url).query).get("panels") == ["1"]
            and "msg" in parse_qs(urlsplit(url).query)
        ),
        wait_until="load",
    )
    assert_tab(page, "targets")
    select(session, "cutoffs")
    expect(field).to_have_value("")
    expect(page.locator("#history ol.history > li.undone")).to_have_count(1)
    select(session, "system", load=True)
    check_folder_handler(session)


def legacy_entry(session):
    from playwright.sync_api import expect

    page = session.page
    with session.wait_response(f"{ADVANCED}/panels/targets"):
        session.goto(LAZY + "#tab-targets")
    assert_tab(page, "targets")
    hash_to(page, "#section-media", "targets")
    expect(page.locator("#section-media")).to_be_visible()
    with session.wait_response(f"{ADVANCED}/panels/appearance"):
        hash_to(page, "#tab-ages", "appearance")
    page.go_back()
    assert_tab(page, "targets")
    page.go_forward()
    assert_tab(page, "appearance")
    hash_to(page, "#history", "appearance")
    expect(page.locator("[data-history-drawer]")).to_be_visible()
    page.locator("[data-history-close]").click()
    hash_to(page, "#unknown", "cutoffs")
    hash_to(page, "#tab-targets", "targets")
    hash_to(page, "#%E0%A4%A", "cutoffs")


def without_scripts(session):
    from playwright.sync_api import expect

    page = session.page
    # Disable scripting in the case-owned Chromium page before loading the HTML,
    # including its noscript Save controls.
    cdp = session.context.new_cdp_session(page)
    cdp.send("Emulation.setScriptExecutionDisabled", {"value": True})
    try:
        session.goto(ADVANCED)
        expect(page.locator("[data-tab-panel]:visible")).to_have_count(5)
        for name in PANELS:
            panel = page.locator(f"#tab-{name}")
            expect(panel).to_be_visible()
            count = 2 if name == "system" else 1
            expect(panel.locator("form[data-autosave]")).to_have_count(count)
            expect(
                panel.locator('button[name="action"][value="apply-some"]:visible')
            ).to_have_count(count)
        expect(page.locator('[data-tab][aria-current="page"]')).to_have_count(0)
    finally:
        cdp.detach()


CASES = {
    "settings-entry-full": full_entry,
    "settings-entry-lazy": lazy_entry_and_save,
    "settings-entry-legacy": legacy_entry,
    "settings-entry-noscript": without_scripts,
}
