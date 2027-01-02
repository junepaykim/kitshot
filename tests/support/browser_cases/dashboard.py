"""Dashboard work, pack and review transitions through the served synthetic app."""

from functools import partial

from support.browser_cases.club_live import seed_queue
from support.browser_cases.gallery_metadata import database
from support.browser_cases.shared_controls import horizontal_bounds, visit


def advance(session):
    with (
        session.wait_response("/status"),
        session.wait_response("/__browser__/step", method="POST"),
    ):
        assert session.step_worker() == 0.0


def dashboard_work(session, *, lang):
    from playwright.sync_api import expect

    seed_queue(members=4, total=4)
    with database() as conn:
        conn.execute(
            "INSERT INTO photo_scan(id,state,game_known,game,facepack,facepack_files,"
            "warnings,scanned_at,changed_at) VALUES(1,'{}',1,0,0,0,'[]','today','today')"
            " ON CONFLICT(id) DO UPDATE SET state='{}',game_known=1"
        )
        conn.execute(
            "UPDATE players SET name=? WHERE unique_id=1001", ("Synthetic " + "Long Name " * 8,)
        )
        conn.execute("UPDATE careers SET last_save_mtime=100 WHERE id=1")
        conn.execute(
            "INSERT INTO careers(id,key,display_name,fingerprint,created_at,updated_at,last_save_mtime)"
            " VALUES(2,'older','Synthetic Previous','[]','today','today',0)"
        )

    page = session.page
    page.set_viewport_size({"width": 1280, "height": 800})
    page.emulate_media(reduced_motion="reduce")
    visit(session, "/")
    expect(page.locator("html")).to_have_attribute("lang", lang)
    now, queue, stages = (page.locator(f"#{key}") for key in ("now", "queue", "stages"))
    recent, facts = page.locator("#recent"), page.locator("#facts")
    expect(queue.locator('h2 a[href="/queue"]')).to_be_visible()
    expect(page.locator(".side [data-side-text]")).to_have_attribute("href", "/queue")
    summary = queue.locator("summary")
    expect(page.locator("#setup")).to_be_visible()
    expect(page.locator("#setup-summary")).to_have_count(0)
    expect(queue.locator("[data-done-in]")).to_have_count(0)
    expect(recent).to_have_count(0)
    summary.press("Enter")
    expect(summary).to_be_focused()
    expect(queue.locator("details")).to_have_attribute("open", "")
    for action, follow in (("pause", "resume"), ("resume", "pause")):
        control = now.locator(f'form[action="/worker/{action}"] button')
        control.focus()
        with (
            session.wait_response("/status"),
            session.wait_response(f"/worker/{action}", method="POST"),
        ):
            control.press("Enter")
        expect(now.locator(f'form[action="/worker/{follow}"] button')).to_be_focused()
        expect(queue.locator("details")).to_have_attribute("open", "")
    summary.focus()
    advance(session)
    expect(recent.locator(".thumb-card")).to_have_count(1)
    expect(summary).to_be_focused()
    expect(queue.locator("details")).to_have_attribute("open", "")
    setup = page.locator("#setup-summary")
    expect(setup).to_be_visible()
    expect(setup).not_to_have_attribute("open", "")
    expect(stages).to_contain_text("1 written to pack" if lang == "en" else "팩에 기록 1장")
    setup.locator("summary").press("Enter")
    expect(setup).to_have_attribute("open", "")
    expect(setup.locator("summary")).to_be_focused()

    first = recent.locator(".thumb-card").first
    key = first.get_attribute("data-id")
    image = recent.locator(f'[data-id="{key}"] img')
    image.scroll_into_view_if_needed()
    expect(image).to_have_js_property("complete", True)
    assert image.evaluate("img => img.naturalWidth > 0")
    image.evaluate("img => window.dashboardFirst = img")
    advance(session)
    expect(recent.locator(".thumb-card")).to_have_count(2)
    expect(setup).to_have_attribute("open", "")
    expect(setup.locator("summary")).to_be_focused()
    assert image.evaluate("img => img === window.dashboardFirst")

    flag = recent.locator(f'[data-id="{key}"] button[formaction$="/flag"]')
    flag.focus()
    advance(session)
    expect(recent.locator(".thumb-card")).to_have_count(3)
    expect(flag).to_be_focused()
    assert image.evaluate("img => img === window.dashboardFirst")
    for theme in ("light", "dark"):
        page.emulate_media(color_scheme=theme, reduced_motion="reduce")
        expect(page.locator("html")).to_have_css("color-scheme", theme)
        for width in (1280, 640):
            page.set_viewport_size({"width": width, "height": 800})
            boxes = [item.bounding_box() for item in (now, queue, stages, recent, facts, setup)]
            assert all(boxes)
            n, q, s, r, f, g = boxes
            assert max(n["y"] + n["height"], q["y"] + q["height"]) <= s["y"] + 1
            assert s["y"] + s["height"] <= r["y"] + 1
            assert r["y"] + r["height"] <= f["y"] + 1
            assert f["y"] + f["height"] <= g["y"] + 1
            if width == 1280:
                assert abs(n["y"] - q["y"]) < 1
            else:
                assert n["y"] + n["height"] <= q["y"] + 1
            horizontal_bounds(page, "#now button, #stages button, #stages a")
            expect(facts).to_contain_text("Off in Settings" if lang == "en" else "설정에서 꺼짐")

    path = flag.get_attribute("formaction")
    with session.wait_response("/status"), session.wait_response(path, method="POST"):
        flag.press("Enter")
    expect(stages).to_contain_text("1 person awaiting review" if lang == "en" else "검토 대기 1명")
    expect(page.locator('.side a[href="/review"] .count')).to_have_text("1")
    expect(stages).to_contain_text("3 written to pack" if lang == "en" else "팩에 기록 3장")
    with session.wait_response("/review"), session.wait_response("/events"):
        stages.locator('a[href="/review"]').click()
    visit(session, "/")
    expect(page.locator('.side a[href="/review"] .count')).to_have_count(0)
    expect(stages).to_contain_text("1 person awaiting review" if lang == "en" else "검토 대기 1명")
    expect(facts.locator('a[href="/review"]')).to_have_text("1")

    # Exercise durable publication intent independently of the unseen Review badge.
    with session.wait_response("/status"), database() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS pending_publication (id INTEGER PRIMARY KEY)")
        conn.execute("INSERT OR IGNORE INTO pending_publication VALUES(1)")
    expect(stages).to_contain_text(
        "Pack update pending." if lang == "en" else "그래픽 팩 갱신 대기"
    )
    with session.wait_response("/status"), database() as conn:
        conn.execute("DELETE FROM pending_publication")
    expect(stages).not_to_contain_text(
        "Pack update pending." if lang == "en" else "그래픽 팩 갱신 대기"
    )

    with (
        page.expect_navigation(wait_until="load"),
        session.wait_response("/events"),
        database() as conn,
    ):
        conn.execute("UPDATE careers SET last_save_mtime=9999999999 WHERE id=2")
    expect(page.locator("body")).to_have_attribute("data-view-career", "2")
    expect(recent).to_have_count(0)
    expect(stages).to_contain_text("0 written to pack" if lang == "en" else "팩에 기록 0장")


def native_actions(session):
    from playwright.sync_api import expect

    with database() as conn:
        conn.execute(
            "INSERT INTO settings(key,value,updated_at) VALUES('schedule.auto_groups','[]','today')"
            " ON CONFLICT(key) DO UPDATE SET value='[]',updated_at='today'"
        )
    page = session.page
    # Serve the same HTML and disable execution in Chromium before navigation.
    cdp = session.context.new_cdp_session(page)
    cdp.send("Emulation.setScriptExecutionDisabled", {"value": True})
    try:
        session.goto("/")
        generate = page.locator('#now form[action="/worker/generate-now"] button')
        expect(generate).to_be_enabled()
        with (
            page.expect_navigation(wait_until="load"),
            session.wait_response("/worker/generate-now", method="POST", status=303),
        ):
            generate.click()
        expect(generate).to_have_count(0)
        for action, next_action in (("pause", "resume"), ("resume", "pause")):
            button = page.locator(f'#now form[action="/worker/{action}"] button')
            expect(button).to_be_enabled()
            with (
                page.expect_navigation(wait_until="load"),
                session.wait_response(f"/worker/{action}", method="POST", status=303),
            ):
                button.click()
            expect(
                page.locator(f'#now form[action="/worker/{next_action}"] button')
            ).to_be_enabled()
    finally:
        cdp.detach()


CASES = {
    "dashboard-work-en": partial(dashboard_work, lang="en"),
    "dashboard-work-ko": partial(dashboard_work, lang="ko"),
    "dashboard-native-actions": native_actions,
}
