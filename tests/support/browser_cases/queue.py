"""Queue navigation, quick additions, selection and live updates in Chromium."""

from functools import partial

from support.browser_cases.gallery_metadata import database
from support.browser_cases.shared_controls import visit


def queue_flow(session, *, lang, theme):
    from playwright.sync_api import expect

    page = session.page
    page.add_init_script("""(() => {
        window.queueEvents = 0;
        window.EventSource = class extends window.EventSource {
            constructor(...args) {
                super(...args);
                this.addEventListener("queue", () => window.queueEvents++);
            }
        };
    })()""")
    page.set_viewport_size({"width": 1280 if lang == "en" else 760, "height": 760})
    page.emulate_media(color_scheme=theme)
    visit(session, "/queue")
    expect(page.locator("html")).to_have_attribute("lang", lang)
    expect(page.locator('.side nav a[href="/queue"]')).to_have_class("on")
    expect(page.locator('.side nav a[href="/queue"] .count')).to_have_count(0)
    expect(page.locator("#queue-view")).to_have_attribute("data-topic", "queue")
    search = page.locator('#queue-search input[name="quick"]')
    group = page.locator("#queue-search select")
    expect(group).to_have_value("b")
    group.select_option("c")
    search.fill("1002")
    result = page.locator('[data-quick-uid="1002"]')
    add = result.locator('button[value="generate"]')
    expect(add).to_be_visible()
    add.focus()
    with session.wait_response("/queue/action", method="POST"):
        add.press("Enter")
    expect(result).to_contain_text("Queued" if lang == "en" else "대기 중")
    assert page.url.endswith("/queue")
    expect(page.locator('[data-queue-uid="1002"]')).to_be_visible()

    # Add an already automatically queued person without setting a generate pin.
    search.fill("1001")
    promote = page.locator('[data-quick-uid="1001"] button[value="prioritize"]')
    with session.wait_response("/queue/action", method="POST"):
        promote.click()
    expect(page.locator('[data-quick-uid="1001"]')).to_be_visible()
    page.locator('.queue-tabs a[href="/queue?scope=manual"]').click()
    expect(group).to_have_value("c")
    ticks = page.locator('input[type="checkbox"][form="queue-bulk"]')
    expect(ticks).to_have_count(2)

    # Edits made before ticking any rows survive an actual live table replacement.
    row = page.locator('[data-queue-uid="1002"]')
    row_group = row.locator('select[name="group"]')
    bulk_group = page.locator('#queue-bulk select[name="group"]')
    other_revision = page.locator('[data-queue-uid="1001"] input[name="revision"]')
    revision = int(other_revision.input_value())
    expect(row_group).to_have_value("c")
    row_group.select_option("a")
    bulk_group.select_option("a")
    with database() as conn:
        conn.execute("UPDATE jobs SET revision=revision+1 WHERE unique_id=1001 AND status='queued'")
    expect(other_revision).to_have_value(str(revision + 1))
    expect(row_group).to_have_value("a")
    expect(bulk_group).to_have_value("a")

    # The same person with a changed job revision must use the server's choice.
    row_revision = row.locator('input[name="revision"]')
    revision = int(row_revision.input_value())
    with database() as conn:
        conn.execute("UPDATE jobs SET revision=revision+1 WHERE unique_id=1002 AND status='queued'")
    expect(row_revision).to_have_value(str(revision + 1))
    expect(row_group).to_have_value("c")
    expect(bulk_group).to_have_value("a")

    row_group.select_option("b")
    with session.wait_response("/queue/action", method="POST"):
        row.locator('button[value="group"]').click()
    expect(row_group.locator("option[selected]")).to_have_attribute("value", "b")
    expect(row_group).to_have_value("b")
    expect(bulk_group).to_have_value("a")

    # A successful explicit bulk change consumes the pending bulk choice.
    page.locator("[data-queue-all]").check()
    with session.wait_response("/queue/action", method="POST"):
        page.locator('#queue-bulk button[value="group"]').click()
    expect(row_group.locator("option[selected]")).to_have_attribute("value", "a")
    expect(row_group).to_have_value("a")
    expect(bulk_group).to_have_value("b")

    page.locator("[data-queue-all]").check()
    expect(page.locator("[data-queue-selected]")).to_have_text(
        "2 ticked" if lang == "en" else "2명 선택"
    )
    # A live revision arrives with a different queue. Selected rows remain in place.
    page.wait_for_function("window.queueEvents > 0")
    before = page.evaluate("window.queueEvents")
    with database() as conn:
        conn.execute("UPDATE jobs SET skipped=1 WHERE unique_id=1002 AND status='queued'")
    page.wait_for_function("(n) => window.queueEvents > n", arg=before)
    expect(page.locator('[data-queue-uid="1002"] input[type=checkbox]')).to_be_checked()
    with session.wait_response("/queue/action", method="POST"):
        page.locator('#queue-bulk button[value="cancel"]').click()
    expect(page.locator("[data-queue-uid]")).to_have_count(0)
    page.locator('.queue-tabs a[href="/queue?scope=auto"]').click()
    expect(page.locator('[data-queue-uid="1001"]')).to_be_visible()
    page.locator('#queue-table input[name="q"]').fill("1001")
    page.locator('#queue-table input[name="q"]').press("Enter")
    page.wait_for_url("**/queue?*q=1001*", wait_until="load")
    expect(page.locator("[data-queue-uid]")).to_have_count(1)
    expect(page.locator('[data-queue-uid="1001"]')).to_be_visible()


CASES = {
    "queue-flow-en": partial(queue_flow, lang="en", theme="light"),
    "queue-flow-ko": partial(queue_flow, lang="ko", theme="dark"),
}
