"""Script ownership and optional feature lifecycle in the served application."""

from contextlib import closing
from email.parser import BytesParser
from email.policy import default
from pathlib import Path
from tempfile import gettempdir
from urllib.parse import parse_qs, urlsplit

from support.browser_cases.gallery_metadata import database, png, sync_revision
from support.browser_cases.settings_entry import LAZY, assert_tab, select
from support.browser_cases.shared_controls import navigate, visit

COMMON = ("app-core.js", "app-live.js", "app-ui.js", "app-report.js")
FORMS = ("app-lightbox.js", "app-forms.js")
EDITOR = ("app-settings.js", "app-settings-panels.js")
ADVANCED = (*FORMS, "app-plugin.js", *EDITOR, "app-settings-history.js")

SCRIPT_PROBE = """() => {
    window.executedScripts = [];
    document.addEventListener('load', event => {
        if (event.target.matches?.('script[src]')) {
            window.executedScripts.push(new URL(event.target.src).pathname.split('/').pop());
        }
    }, true);
    const NativeSource = window.EventSource;
    window.activeStreams = new Set();
    window.EventSource = class extends NativeSource {
        constructor(...args) {
            super(...args);
            window.activeStreams.add(this);
        }
        close() {
            window.activeStreams.delete(this);
            super.close();
        }
    };
    const start = window.setTimeout.bind(window);
    const clear = window.clearTimeout.bind(window);
    window.cutoutTimers = new Set();
    window.setTimeout = (callback, delay, ...args) => {
        if (callback.name !== 'refresh' || ![3000, 30000].includes(delay)) {
            return start(callback, delay, ...args);
        }
        const timer = start(() => {
            window.cutoutTimers.delete(timer);
            callback(...args);
        }, delay);
        window.cutoutTimers.add(timer);
        return timer;
    };
    window.clearTimeout = timer => {
        window.cutoutTimers.delete(timer);
        clear(timer);
    };
}"""


def inventory(page, scripts):
    expected = [*COMMON, *scripts]
    actual = page.locator("script[src]").evaluate_all(
        """scripts => scripts.map(s => {
            const url = new URL(s.src);
            return [url.pathname.split('/').pop(), url.searchParams.get('v'), s.defer];
        })"""
    )
    version = page.locator('link[href^="/static/style.css"]').evaluate(
        "el => new URL(el.href).searchParams.get('v')"
    )
    assert version
    assert actual == [[name, version, True] for name in expected], actual
    assert page.evaluate("window.executedScripts") == expected
    assert page.evaluate("typeof text === 'function' && typeof kitshotView === 'object'")
    assert page.evaluate("window.activeStreams.size") == 1


def pages_and_filters(session):
    from playwright.sync_api import expect

    page = session.page
    page.add_init_script(f"({SCRIPT_PROBE})()")
    for path, scripts in (
        ("/", (*FORMS, "app-models.js")),
        ("/players", (*FORMS, "custom-portraits.js")),
        ("/queue", ("app-queue.js", *FORMS)),
        ("/players/1001", (*FORMS, "custom-portraits.js")),
        ("/review", FORMS),
        ("/log", FORMS),
        ("/hardware", (*FORMS, "app-models.js")),
        ("/manager", (*FORMS, "app-plugin.js", "app-manager.js")),
        ("/settings/basic", (*FORMS, *EDITOR)),
        ("/settings/advanced", ADVANCED),
        ("/club", (*FORMS, "app-club.js", "custom-portraits.js")),
        ("/gallery", ("app-gallery.js", *FORMS)),
    ):
        visit(session, path)
        inventory(page, scripts)

    # Both filters use the shared native GET enhancement, including after Back.
    for path, field in (("/gallery", "where"), ("/club", "origin")):
        if urlsplit(page.url).path != path:
            visit(session, path)
        select = page.locator(f'form[data-autosubmit] select[name="{field}"]')
        value = select.locator("option").nth(1).get_attribute("value")
        before = session.responses.count((path, 200))
        with navigate(session, path):
            select.select_option(value)
        assert parse_qs(urlsplit(page.url).query) == {field: [value]}
        assert session.responses.count((path, 200)) == before + 1
        with session.wait_response("/events"):
            page.go_back(wait_until="load")
        expect(select).to_be_enabled()
        # History traversal can restore the submitted value. Pick another filter.
        assert not urlsplit(page.url).query
        value = select.locator("option").nth(2).get_attribute("value")
        expect(select).not_to_have_value(value)
        before = session.responses.count((path, 200))
        with navigate(session, path):
            select.select_option(value)
        assert parse_qs(urlsplit(page.url).query) == {field: [value]}
        assert session.responses.count((path, 200)) == before + 1

    # Even a page without the editor enhances the sidebar Settings entry.
    expect(page.locator('.side a[href="/settings?panels=1"]')).to_have_count(1)
    with session.wait_response("/events"):
        page.locator('.side a[href="/settings?panels=1"]').click()
        page.wait_for_url("**/settings?panels=1", wait_until="load")
    assert urlsplit(page.url).path == "/settings"
    assert page.locator("script[src*='app-settings.js']").count() == 1


def optional_failure(session):
    from playwright.sync_api import expect

    page = session.page
    page.add_init_script(f"({SCRIPT_PROBE})()")
    # Fail the cutout reader at its first mount on a real document. Its network
    # and timer callbacks never start, but ordinary edits and lazy panels must.
    page.add_init_script(
        """(() => {
            const query = Document.prototype.querySelector;
            let failed = false;
            Document.prototype.querySelector = function(selector) {
                const result = query.call(this, selector);
                if (selector === '[data-cutout-status]' && result && !failed) {
                    failed = true;
                    throw new Error('Synthetic cutout initializer fault');
                }
                return result;
            };
        })()"""
    )
    visit(session, LAZY)
    inventory(page, ADVANCED)
    assert_tab(page, "cutoffs")
    with (
        page.expect_console_message(
            predicate=lambda msg: msg.type == "error" and "Cutout status" in msg.text
        ),
        session.wait_response("/settings/advanced/panels/quality"),
    ):
        page.locator('[data-tab="quality"]').click()
    assert_tab(page, "quality")
    page.go_back()
    assert_tab(page, "cutoffs")
    page.go_forward()
    assert_tab(page, "quality")
    page.go_back()
    assert_tab(page, "cutoffs")
    field = page.locator('#tab-cutoffs [name="cutoffs.league_max_age"]')
    before = session.responses.count(("/settings/save", 200))
    with session.wait_response("/settings/save", method="POST") as reply:
        field.fill("21")
        field.press("Enter")
    assert reply.value.json()["changed"]
    expect(page.locator("#history ol.history > li")).to_have_count(1)
    assert session.responses.count(("/settings/save", 200)) == before + 1

    # Simulate host visibility twice, which must close the old stream and
    # restart exactly one stream per foreground transition.
    for _ in range(2):
        page.evaluate(
            "window.dispatchEvent(new CustomEvent('kitshot:native-visibility', {detail:false}))"
        )
        assert page.evaluate("window.activeStreams.size") == 0
        with session.wait_response("/events"):
            page.evaluate(
                "window.dispatchEvent(new CustomEvent('kitshot:native-visibility', {detail:true}))"
            )
        assert page.evaluate("window.activeStreams.size") == 1

    # The history drawer and the serialized Undo form survive the failure.
    page.locator("[data-history-open]").click()
    expect(page.locator("[data-history-drawer]")).to_be_visible()
    with (
        session.wait_response("/settings", method="POST", status=303),
        session.wait_response("/events"),
        page.expect_navigation(wait_until="load"),
    ):
        page.locator("[data-undo]").click()
    assert_tab(page, "cutoffs")
    expect(field).to_have_value("")

    # Mount Quality after the fault, then exercise the actual cutout reader.
    # The one-shot fault is now spent. A style edit starts one read and one timer.
    select(session, "quality", load=True)
    # This navigation created a new document, so the fault is injected once more.
    select(session, "cutoffs")
    select(session, "quality")
    with (
        session.wait_response("/settings/cutout/status"),
        session.wait_response("/settings/save", method="POST"),
    ):
        page.locator('#tab-quality input[name="picture.background"][value="cutout"]').check()
    expect(page.locator("[data-save-status]")).to_have_class("save-status ok")
    page.wait_for_function("window.cutoutTimers.size === 1")
    select(session, "cutoffs")
    assert page.evaluate("window.cutoutTimers.size") == 0

    # A new synthetic sync revision marks the cached Quality panel stale.
    # Mount its real replacement and verify the owner does not accumulate timers.
    with session.wait_response("/settings/advanced/panels/cutoffs"), database() as conn:
        sync_revision(conn)
    assert_tab(page, "cutoffs")
    select(session, "quality", load=True)
    page.wait_for_function("window.cutoutTimers.size === 1")
    for _ in range(2):
        page.evaluate(
            "window.dispatchEvent(new CustomEvent('kitshot:native-visibility', {detail:false}))"
        )
        assert page.evaluate("window.cutoutTimers.size") == 0
        with session.wait_response("/settings/cutout/status"), session.wait_response("/events"):
            page.evaluate(
                "window.dispatchEvent(new CustomEvent('kitshot:native-visibility', {detail:true}))"
            )
        page.wait_for_function("window.cutoutTimers.size === 1")
        assert page.evaluate("window.activeStreams.size") == 1


def configure_context(ctx, root):
    """Optional server-side setup for page-scripts-services only.

    Call from the prepared Kitshot interpreter before create_app. The separately
    installed Playwright interpreter never calls this function.
    """
    from kitshot.persistence import db
    from kitshot.persistence.settings import load_settings
    from kitshot.pipeline.custom_portraits import set_portrait
    from kitshot.setup.hardware import Hardware
    from kitshot.setup.models import ModelDownload, ModelsStatus, files_for
    from kitshot.setup.portrait_plugin import PluginStatus

    def record(action):
        with (root / "actions.txt").open("a", encoding="utf-8") as out:
            out.write(action + "\n")

    class Plugin:
        def status(self, manual_root, configured_root):
            record("plugin-check")
            assert configured_root == root / "fm-install"
            assert manual_root is None
            return PluginStatus(configured_root, "configured", "27.2.0.2531741", None, "absent")

    class NoDownload(ModelDownload):
        def start_approved(self, plan):
            record("unexpected-download")
            raise AssertionError("Downloads are outside this browser case")

    def open_folder(path):
        assert path == root / "data" / "logs"
        record("open-log")

    def models(key):
        files = files_for(key)
        return ModelsStatus(key, root / "models", files, files, 100 * 2**30)

    ctx.open_folder = open_folder
    ctx.portrait_plugin = Plugin()
    ctx.models = models
    ctx.download = NoDownload(["unused"])
    ctx.hardware = lambda: Hardware(
        "Synthetic Ampere",
        16 * 2**30,
        capability="8.6",
        native_bf16=True,
        free_bytes=14 * 2**30,
    )
    (root / "data" / "logs").mkdir(exist_ok=True)
    with closing(db.connect(ctx.db_path)) as conn:
        conn.execute(
            "INSERT INTO players(career_id,unique_id,name,ca,club_id,is_newgen,in_scope,"
            "at_my_club,in_my_league,in_continental,academy,is_staff,staff_job)"
            " SELECT career_id,4001,'Synthetic Manager',0,club_id,0,0,1,1,0,0,1,'manager (you)'"
            " FROM players WHERE unique_id=1001"
        )
        set_portrait(conn, load_settings(conn, ctx.defaults_path), 1, 4001, png((35, 80, 110)))


def service_actions(session):
    from playwright.sync_api import expect

    page = session.page
    root = Path(gettempdir())
    ledger = root / "actions.txt"

    def actions():
        return ledger.read_text(encoding="utf-8").splitlines() if ledger.exists() else []

    page.add_init_script(f"({SCRIPT_PROBE})()")
    model_actions = []

    def permitted_model_action(route):
        request = route.request
        assert request.method == "POST"
        content_type = request.headers["content-type"]
        if content_type.startswith("multipart/form-data"):
            message = BytesParser(policy=default).parsebytes(
                ("Content-Type: " + content_type + "\r\n\r\n").encode() + request.post_data_buffer
            )
            action = next(
                part.get_content()
                for part in message.iter_parts()
                if part.get_param("name", header="content-disposition") == "action"
            )
        else:
            action = parse_qs(request.post_data)["action"][0]
        assert action in ("choose", "preview", "review")
        model_actions.append(action)
        route.fallback()

    page.route(session.url + "/setup/models", permitted_model_action)
    visit(session, "/log")
    inventory(page, FORMS)
    with session.wait_response("/folders/open", method="POST") as opened:
        page.locator("form[data-open-folder] button").click()
    assert opened.value.json()["ok"]
    assert actions() == ["open-log"]
    assert urlsplit(page.url).path == "/log"

    status = "/settings/portrait-plugin/status"
    # System reads only while its panel is mounted and visible. Retry after
    # the one-shot transport fault, then traverse cached panels.
    visit(session, LAZY)
    session.fault_http(status)
    with session.wait_response(status, status=503):
        select(session, "system", load=True)
    message = page.locator("[data-plugin-message]")
    expect(message).to_have_text(message.get_attribute("data-failed"))
    with session.wait_response(status):
        page.locator("[data-plugin-retry]").click()
    expect(message).to_have_text("")
    assert actions() == ["open-log", "plugin-check"]
    select(session, "cutoffs")
    with session.wait_response(status):
        page.go_back()
    assert_tab(page, "system")
    expect(message).to_have_text("")
    assert actions() == ["open-log", "plugin-check", "plugin-check"]

    # Manager's status has its own mounted reader, shared policy autosave and
    # real live card replacement. A renamed synthetic manager forces a new card.
    with session.wait_response(status):
        visit(session, "/manager?uid=4001")
    inventory(page, (*FORMS, "app-plugin.js", "app-manager.js", "custom-portraits.js"))
    expect(message).to_have_text("")
    assert actions().count("plugin-check") == 3
    with database() as conn:
        conn.execute("UPDATE players SET name='Renamed Synthetic Manager' WHERE unique_id=4001")
    with session.wait_response(status):
        page.evaluate("document.dispatchEvent(new Event('live:refresh'))")
    expect(page.locator(".manager-heading h2")).to_have_text("Renamed Synthetic Manager")
    expect(message).to_have_text("")
    assert actions().count("plugin-check") == 4
    page.evaluate(
        "window.dispatchEvent(new CustomEvent('kitshot:native-visibility', {detail:false}))"
    )
    assert page.evaluate("window.activeStreams.size") == 0
    with session.wait_response(status), session.wait_response("/events"):
        page.evaluate(
            "window.dispatchEvent(new CustomEvent('kitshot:native-visibility', {detail:true}))"
        )
    expect(message).to_have_text("")
    assert actions().count("plugin-check") == 5
    assert page.evaluate("window.activeStreams.size") == 1

    # New setup selection is a native POST with the chosen submitter/form data.
    # Change only the model choice; never confirm a download.
    visit(session, "/")
    inventory(page, (*FORMS, "app-models.js"))
    choice = page.locator("[data-model-choice]")
    expect(choice).to_be_visible()
    count = session.responses.count(("/setup/models", 303))
    with (
        session.wait_response("/setup/models", method="POST", status=303),
        session.wait_response("/events"),
        page.expect_navigation(wait_until="load"),
    ):
        choice.select_option("realvis")
    expect(choice).to_have_value("realvis")
    assert session.responses.count(("/setup/models", 303)) == count + 1
    with database() as conn:
        conn.execute("UPDATE model_onboarding SET origin='upgrade', decision='pending' WHERE id=1")
    # The card is known after the preceding hardware probe. Preview is JSON
    # and never changes settings. The normal native review is available too.
    visit(session, "/")
    preview = page.locator("form[data-model-upgrade-preview] button")
    expect(preview).to_be_visible()
    with session.wait_response("/setup/models", method="POST") as reply:
        preview.click()
    proposal = reply.value.json()
    assert proposal["model_choice"] == "zimage_turbo"
    expect(page.locator("[data-upgrade-details]")).to_be_visible()
    expect(page.locator("[data-upgrade-close]")).to_be_visible()
    assert session.responses.count(("/setup/models", 200)) == 1
    page.locator("[data-upgrade-close]").click()
    expect(page.locator("[data-upgrade-details]")).to_be_hidden()
    visit(session, "/hardware")
    with (
        session.wait_response("/setup/models", method="POST"),
        session.wait_response("/events"),
        page.expect_navigation(wait_until="load"),
    ):
        page.locator('form[data-model-decision] button[value="review"]').click()
    inventory(page, (*FORMS, "app-models.js"))
    expect(page.locator("form[data-model-decision] input[name=confirm]")).to_have_value("download")
    assert model_actions == ["choose", "preview", "review"]
    assert "unexpected-download" not in actions()
    with database() as conn:
        assert (
            conn.execute(
                "SELECT json_extract(value, '$') FROM settings WHERE key='style.model'"
            ).fetchone()[0]
            == "realvis"
        )


CASES = {
    "page-scripts-inventory": pages_and_filters,
    "page-scripts-optional-failure": optional_failure,
    "page-scripts-services": service_actions,
}
