"""One-click Players requests preserve the page and the bulk selection."""

from functools import partial

from support.browser_cases.gallery_metadata import database
from support.browser_cases.shared_controls import visit


def players_queue(session, *, lang, theme):
    from playwright.sync_api import expect

    page = session.page
    page.emulate_media(color_scheme=theme)
    page.set_viewport_size({"width": 1280 if lang == "en" else 760, "height": 760})
    visit(session, "/players?shown=everyone")
    expect(page.locator("html")).to_have_attribute("lang", lang)
    mine = page.locator('tr:has(input[name="uid"][value="1001"])')
    star = page.locator('tr:has(input[name="uid"][value="1002"])')
    mine.locator('input[name="uid"]').check()
    add = star.locator("[data-player-queue-button]")
    expect(add).to_have_text("+ Queue" if lang == "en" else "+ 대기열")
    add.focus()
    with session.wait_response("/players/1002/queue-add", method="POST"):
        add.press("Enter")
    expect(star.locator(".col-state .st.q")).to_be_visible()
    expect(add).to_have_count(0)
    expect(star.locator(".col-group .grp-b")).to_be_visible()
    expect(mine.locator('input[name="uid"]')).to_be_checked()
    assert page.url.endswith("/players?shown=everyone")
    promote = mine.locator("[data-player-queue-button]")
    expect(promote).to_have_text("Prioritize" if lang == "en" else "우선 생성")
    with session.wait_response("/players/1001/queue-prioritize", method="POST"):
        promote.click()
    expect(promote).to_have_count(0)
    expect(mine.locator('input[name="uid"]')).to_be_checked()
    with database() as conn:
        assert conn.execute(
            "SELECT manual,tier FROM jobs WHERE unique_id=1001 AND status='queued'"
        ).fetchone() == (1, 0)
        assert conn.execute("SELECT pin FROM players WHERE unique_id=1001").fetchone() == (None,)
        assert conn.execute("SELECT pin FROM players WHERE unique_id=1002").fetchone() == ("b",)


CASES = {
    "players-queue-en": partial(players_queue, lang="en", theme="light"),
    "players-queue-ko": partial(players_queue, lang="ko", theme="dark"),
}
