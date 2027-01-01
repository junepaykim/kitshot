"""Initial real-browser checks for the Basic and Advanced settings pages."""

from functools import partial

SCRIPTS = [
    "app-core.js",
    "app-live.js",
    "app-ui.js",
    "app-report.js",
    "app-lightbox.js",
    "app-forms.js",
]


def assert_scripts(session, *extras):
    expected = [*SCRIPTS, *extras]
    page = session.page
    scripts = page.locator("script[src]").evaluate_all(
        """scripts => scripts.map(s => [new URL(s.src).pathname.split('/').pop(), s.defer])"""
    )
    assert scripts == [[name, True] for name in expected], scripts
    loaded = page.evaluate(
        """() => performance.getEntriesByType('resource')
        .filter(r => r.initiatorType === 'script').map(r => new URL(r.name).pathname)"""
    )
    assert all(f"/static/{name}" in loaded for name in expected), loaded
    assert all((f"/static/{name}", 200) in session.responses for name in expected)
    assert page.evaluate("typeof text === 'function' && typeof kitshotView === 'object'")


def smoke(session, *, lang, dashboard, basic, quality):
    from playwright.sync_api import expect

    page = session.page
    with session.wait_response("/events"):
        session.goto("/")
    expect(page.locator("html")).to_have_attribute("lang", lang)
    expect(page.locator('.side nav a[href="/"]')).to_have_class("on")
    expect(page.locator('.side nav a[href="/"] .label')).to_have_text(dashboard)
    assert_scripts(session, "app-models.js")
    with session.wait_response("/events"):
        page.locator('.side nav a[href^="/settings"]').click()
        page.wait_for_url("**/settings?panels=1", wait_until="load")
    expect(page.locator('nav.tabs a[aria-current="page"]')).to_have_text(basic)
    expect(page.locator("form[data-autosave]")).to_be_visible()
    assert_scripts(session, "app-settings.js", "app-settings-panels.js")

    with session.wait_response("/settings/advanced/panels/quality"):
        session.goto("/settings/advanced?panels=1#tab-quality")
    expect(page.locator("html")).to_have_attribute("lang", lang)
    expect(page.locator('[data-tab="quality"]')).to_have_attribute("aria-current", "page")
    expect(page.locator('[data-tab="quality"]')).to_have_text(quality)
    expect(page.locator("#tab-quality")).to_be_visible()
    expect(page.locator("#tab-quality h2.tab-title")).to_have_text(quality)
    expect(page.locator('#tab-quality [name="style.model"]')).not_to_have_count(0)
    expect(page.locator("#tab-cutoffs")).to_be_hidden()
    assert_scripts(
        session,
        "app-plugin.js",
        "app-settings.js",
        "app-settings-panels.js",
        "app-settings-history.js",
    )


CASES = {
    "settings-smoke-en": partial(
        smoke, lang="en", dashboard="Dashboard", basic="Basic", quality="Quality"
    ),
    "settings-smoke-ko": partial(
        smoke, lang="ko", dashboard="대시보드", basic="기본", quality="품질"
    ),
}
