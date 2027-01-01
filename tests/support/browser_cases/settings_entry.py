"""Advanced Settings entry, legacy anchors, history and pending edits in Chromium."""

import re
from contextlib import ExitStack
from pathlib import Path
from tempfile import gettempdir
from urllib.parse import parse_qs, urlsplit

from support.browser_cases.gallery_metadata import database, sync_revision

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
    basic_live_sync(session)


def basic_live_sync(session):
    from playwright.sync_api import expect

    page = session.page
    with session.wait_response("/events"):
        session.goto("/settings/basic")
    numbers = page.locator("[data-tier-numbers]")
    initial = numbers.inner_html()
    revision = numbers.get_attribute("data-selection-rev")
    scope = page.locator('[name="cutoffs.scope"][value="my_club"]')
    preview = page.locator('template[data-scope-preview="my_club"]').inner_html()
    assert preview != initial

    save_url = session.url + "/settings/save"
    held = []
    page.route(save_url, lambda route: held.append(route))
    # Observe actual arrivals from EventSource and wait for a new selection revision.
    page.evaluate("""() => {
        document.addEventListener('selection:revision', event => {
            document.body.dataset.testSelection = event.detail;
        });
    }""")
    with page.expect_request(save_url):
        scope.check()
    page.wait_for_function(
        "(html) => document.querySelector('[data-tier-numbers]').innerHTML === html",
        arg=preview,
    )
    with database() as conn:
        sync_revision(conn)
    page.wait_for_function(
        "(old) => document.body.dataset.testSelection && document.body.dataset.testSelection !== old",
        arg=revision,
    )
    page.wait_for_function(
        "(html) => document.querySelector('[data-tier-numbers]').innerHTML === html",
        arg=initial,
    )
    assert len(held) == 1
    assert posted_fields(held[0].request) == {"cutoffs.scope": "my_club"}
    assert held[0].request.headers["x-settings-view"] == "basic"
    # Read the actual server reply before the resulting navigation drops its body.
    reply = held[0].fetch()
    result = reply.json()
    with (
        session.wait_response("/settings/save", method="POST"),
        session.wait_response("/settings/basic"),
    ):
        held[0].fulfill(response=reply)
    assert result["ok"] and result["reload"] and "selection_before" not in result
    expect(scope).to_be_checked()
    expect(numbers).to_have_attribute("data-selection-rev", result["selection_rev"])
    page.unroute(save_url)
    # Basic's save is visible in Advanced's shared history.
    with session.wait_response(ADVANCED):
        page.locator('nav.tabs a[href="/settings/advanced?panels=1"]').click()
    page.wait_for_url("**/settings/advanced?panels=1", wait_until="load")
    assert_tab(page, "cutoffs")
    expect(page.locator("#history ol.history > li")).to_have_count(1)
    expect(page.locator('#tab-cutoffs [name="cutoffs.scope"][value="my_club"]')).to_be_checked()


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
    # Queue a second edit while the first request is held. A real Quality response
    # from the old history arrives while the save is pending and must be discarded.
    field.fill("22")
    field.press("Enter")
    select(session, "targets")
    target = page.locator('#tab-targets input[type="checkbox"][name="no_photo.enabled"]')
    expect(target).not_to_be_checked()
    target.check()
    quality_path = ADVANCED + "/panels/quality"
    with session.wait_response(quality_path) as stale:
        page.locator('[data-tab="quality"]').click()
    expect(page.locator("[data-tab-pills]")).not_to_have_attribute("aria-busy", "true")
    expect(page.locator("#tab-quality")).to_have_count(0)
    assert len(held) == 1
    assert stale.value.headers["x-settings-history"] == "0-0"
    assert posted_fields(held[0].request) == {"cutoffs.league_max_age": "21"}
    assert held[0].request.headers["x-settings-view"] == "advanced"
    assert set(held[0].request.headers["x-settings-panels"].split(",")) == {"cutoffs", "targets"}
    # Return to the mounted panel before committing. Live revision delivery can
    # interleave with POST responses; the absent Quality tab is read only when
    # selected after both saves settle.
    select(session, "cutoffs")
    with (
        session.wait_response("/settings/save", method="POST") as saved,
        page.expect_request(save_url),
    ):
        held[0].fallback()
    assert saved.value.json()["fields"]["cutoffs.league_max_age"]["value"] == 21
    expect(page.locator("#history ol.history > li")).to_have_count(1)
    expect(field).to_have_value("22")
    assert len(held) == 2
    assert posted_fields(held[1].request) == {
        "cutoffs.league_max_age": "22",
        "no_photo.enabled": "on",
    }
    with session.wait_response("/settings/save", method="POST") as saved:
        held[1].fallback()
    result = saved.value.json()
    assert result["fields"]["cutoffs.league_max_age"]["value"] == 22
    assert result["fields"]["no_photo.enabled"]["value"] is True
    expect(page.locator("#history ol.history > li")).to_have_count(2)
    page.wait_for_function("!settingsEdits.posting()")
    page.unroute(save_url)
    with session.wait_response(quality_path) as fresh:
        page.locator('[data-tab="quality"]').click()
    assert fresh.value.headers["x-settings-history"] == result["history_rev"]
    assert fresh.value.headers["x-settings-revision"] == result["selection_rev"]
    assert_tab(page, "quality")
    assert session.responses.count(("/settings/save", 200)) == 2

    select(session, "targets")
    expect(target).to_be_checked()
    history_action(session, page.locator("[data-undo]"), tab="targets")
    expect(target).not_to_be_checked()
    select(session, "cutoffs")
    expect(field).to_have_value("21")
    expect(page.locator("#history ol.history > li.undone")).to_have_count(1)
    history_action(session, page.locator("[data-redo]"))
    expect(field).to_have_value("22")
    history_action(session, page.locator('button[name="action"][value="defaults"]'))
    expect(field).to_have_value("")
    expect(page.locator("#history ol.history > li")).to_have_count(3)
    history_action(session, page.locator("[data-undo]"))
    expect(field).to_have_value("22")

    page.locator("[data-history-open]").click()
    oldest = page.locator("#history ol.history > li:not(.undone)").last
    history_action(session, oldest.locator('button[value="undo"]'))
    expect(field).to_have_value("")
    expect(page.locator("#history ol.history > li.undone")).to_have_count(3)
    page.locator("[data-history-close]").click()

    select(session, "targets", load=True)
    select(session, "cutoffs")
    held.clear()
    page.route(save_url, lambda route: held.append(route))
    field.fill("invalid")
    with page.expect_request(save_url):
        field.press("Tab")
    select(session, "targets")
    with session.wait_response("/settings/save", method="POST") as rejected:
        held[0].fallback()
    assert not rejected.value.json()["ok"]
    assert_tab(page, "cutoffs")
    expect(field).to_be_focused()
    expect(field).to_have_value("invalid")
    expect(page.locator("#history ol.history > li.undone")).to_have_count(3)
    page.wait_for_function("!settingsEdits.posting()")
    page.unroute(save_url)
    field.fill("21")
    with session.wait_response("/settings/save", method="POST") as corrected:
        field.press("Enter")
    assert corrected.value.json()["ok"]
    expect(page.locator("[data-save-status]")).to_have_class("save-status ok")
    expect(page.locator("#history ol.history > li")).to_have_count(1)
    page.wait_for_function("!settingsEdits.posting()")
    select(session, "system", load=True)
    check_folder_handler(session)


def posted_fields(request):
    return dict(re.findall(r'name="([^"]+)"\r\n\r\n([^\r\n]*)', request.post_data))


def history_action(session, button, *, tab="cutoffs"):
    page = session.page
    with ExitStack() as stack:
        stack.enter_context(session.wait_response("/settings", method="POST", status=303))
        stack.enter_context(session.wait_response(ADVANCED))
        stack.enter_context(page.expect_navigation(wait_until="load"))
        if tab != "cutoffs":
            stack.enter_context(session.wait_response(ADVANCED + "/panels/" + tab))
        button.click()
    page.wait_for_url(
        lambda url: (
            urlsplit(url).path == ADVANCED
            and parse_qs(urlsplit(url).query).get("panels") == ["1"]
            and "msg" in parse_qs(urlsplit(url).query)
            and urlsplit(url).fragment == "tab-" + tab
        ),
        wait_until="load",
    )
    assert_tab(page, tab)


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
        field = page.locator('#tab-cutoffs [name="cutoffs.league_max_age"]')
        save = page.locator('#tab-cutoffs button[name="action"][value="apply-some"]')
        field.fill("invalid")
        with session.wait_response("/settings", method="POST"):
            save.click()
        error = page.locator('[data-field]:has([name="cutoffs.league_max_age"]) [data-error]')
        expect(error).to_be_visible()
        expect(error).not_to_have_text("")
        expect(field).to_have_value("")
        expect(page.locator("[data-tab-panel]:visible")).to_have_count(5)
        field.fill("21")
        with (
            session.wait_response("/settings", method="POST", status=303),
            session.wait_response(ADVANCED),
        ):
            save.click()
        expect(field).to_have_value("21")
        expect(page.locator("#history ol.history > li")).to_have_count(1)

    finally:
        cdp.detach()


CASES = {
    "settings-entry-full": full_entry,
    "settings-entry-lazy": lazy_entry_and_save,
    "settings-entry-legacy": legacy_entry,
    "settings-entry-noscript": without_scripts,
}
