"""Real browser coverage of My Club's compact roster and lazy actions."""

import re
from collections import Counter
from email import policy
from email.parser import BytesParser
from urllib.parse import parse_qs, parse_qsl, urlsplit

from support.browser_cases.club_live import observe, row, seed_queue, wait_fragment
from support.browser_cases.gallery_metadata import database


def disclosure(page, uid):
    return row(page, uid).locator("[data-club-disclosure]")


def detail_request(request):
    url = urlsplit(request.url)
    return (
        url.path == "/club"
        and request.method == "GET"
        and request.headers.get("accept") == "application/json"
        and "actions" in parse_qs(url.query)
    )


def open_actions(page, uid, *, keyboard=False):
    from playwright.sync_api import expect

    link = disclosure(page, uid)
    with page.expect_response(lambda response: detail_request(response.request)):
        if keyboard:
            link.focus()
            link.press("Enter")
        else:
            link.click()
    expect(link).to_have_attribute("aria-expanded", "true")
    editor = row(page, uid).locator("[data-club-editor]")
    expect(editor.locator(".club-row-actions")).to_be_visible()
    expect(page.locator("[data-club-editor]")).to_have_count(1)
    return editor


def current_portraits():
    with database() as conn:
        return dict(
            conn.execute("SELECT unique_id,id FROM images WHERE career_id=1 AND is_current=1")
        )


def wait_portraits(page, portraits):
    """Wait for the committed image IDs and actual thumbnails before another mutation."""
    from playwright.sync_api import expect

    for uid, image_id in portraits.items():
        image = row(page, uid).locator("img.club-pic")
        expect(image).to_have_attribute("src", re.compile(rf"^/pictures/{image_id}\?"))
        image.scroll_into_view_if_needed()
        assert image.evaluate("async img => { await img.decode(); return img.naturalWidth > 0; }")


def step_portraits(session, count):
    portraits = current_portraits()
    wait_portraits(session.page, portraits)
    completed = set()
    for _ in range(count):
        with session.wait_response("/__browser__/step", method="POST"):
            session.step_worker()
        current = current_portraits()
        changed = {uid for uid, image_id in current.items() if portraits.get(uid) != image_id}
        assert len(changed) == 1, f"Expected one completed portrait, got {changed}"
        wait_portraits(session.page, current)
        completed.update(changed)
        portraits = current
    return completed


def club_compact_ko(session):
    from playwright.sync_api import expect

    seed_queue(members=60, total=60)
    page = session.page
    page.set_viewport_size({"width": 1280, "height": 800})
    details = []
    page.on("request", lambda request: details.append(request) if detail_request(request) else None)
    with session.wait_response("/events"):
        session.goto("/club?sort=name")
    step_portraits(session, 4)
    page.evaluate("window.scrollTo(0, 0)")
    expect(page.locator("html")).to_have_attribute("lang", "ko")
    expect(page.locator("[data-club-row]")).to_have_count(60)
    expect(page.locator("img.club-pic")).to_have_count(4)
    expect(page.locator("[data-club-row] form")).to_have_count(60)
    expect(page.locator("[data-club-editor]")).to_have_count(0)
    assert not details
    complete = page.locator("[data-club-row]").evaluate_all(
        """rows => rows.filter(row => {
            const r = row.getBoundingClientRect();
            return r.top >= 0 && r.bottom <= innerHeight;
        }).length"""
    )
    assert complete > 3, f"Only {complete} compact rows fit"
    one, two = 1001, 2001
    tick1 = row(page, one).locator('input[form="club-bulk"]')
    tick2 = row(page, two).locator('input[form="club-bulk"]')
    bulk = page.locator("[data-club-when-ticked]")
    expect(bulk).to_be_hidden()
    tick1.check()
    tick2.check()
    expect(bulk).to_be_visible()
    expect(page.locator("[data-club-editor]")).to_have_count(0)
    toggle = row(page, one).locator('[data-club-action="toggle"]')
    with session.wait_response(f"/club/player/{one}/toggle", method="POST"):
        toggle.click()
    expect(toggle).to_have_attribute("aria-checked", "false")
    expect(page.locator("[data-club-editor]")).to_have_count(0)
    expect(tick1).to_be_checked()
    expect(tick2).to_be_checked()
    assert not details

    editor = open_actions(page, one, keyboard=True)
    expect(disclosure(page, one)).to_be_focused()
    expect(editor.locator('[data-club-action="group-a"]')).to_be_visible()
    for action in ("new-picture", "new-face", "flag"):
        expect(editor.locator(f'[data-club-action="{action}"]')).to_have_count(0)
    open_actions(page, two)
    expect(disclosure(page, one)).to_have_attribute("aria-expanded", "false")
    expect(tick1).to_be_checked()
    expect(tick2).to_be_checked()
    group = row(page, two).locator('[data-club-action="group-b"]')
    group.focus()
    group.press("Escape")
    expect(disclosure(page, two)).to_be_focused()
    expect(page.locator("[data-club-editor]")).to_have_count(0)

    # An actual failed read gives a retry control without discarding the picks.
    def fail_detail(route):
        if detail_request(route.request):
            route.fulfill(status=503, body="synthetic browser fault")
        else:
            route.fallback()

    page.route("**/club?*", fail_detail)
    session.expected_http[("/club", 503)] = 1
    with session.wait_response("/club", status=503):
        disclosure(page, one).press("Space")
    page.unroute("**/club?*", fail_detail)
    retry = row(page, one).locator("[data-club-editor] button")
    expect(retry).to_be_visible()
    with page.expect_response(lambda response: detail_request(response.request)):
        retry.click()
    expect(row(page, one).locator('[data-club-action="group-c"]')).to_be_visible()
    expect(tick1).to_be_checked()
    expect(tick2).to_be_checked()

    with wait_fragment(session), database() as conn:
        conn.execute("UPDATE players SET name=? WHERE unique_id=1001", ("아주긴이름" * 20,))
    expect(row(page, one).locator(".club-row-name")).to_contain_text("아주긴이름")
    expect(disclosure(page, one)).to_have_attribute("aria-expanded", "false")
    page.set_viewport_size({"width": 440, "height": 800})
    editor = open_actions(page, one)
    for action in ("group-a", "group-b", "group-c", "auto"):
        control = editor.locator(f'[data-club-action="{action}"]')
        control.scroll_into_view_if_needed()
        expect(control).to_be_visible()
        assert control.evaluate(
            "el => {const r=el.getBoundingClientRect();return r.left>=0 && r.right<=innerWidth;}"
        )
    assert "CA " not in row(page, one).inner_text()
    assert "PA " not in row(page, one).inner_text()


def posted_fields(request):
    """Decode the actual browser body, retaining repeated bulk UIDs."""
    content_type = request.headers["content-type"]
    if content_type.startswith("application/x-www-form-urlencoded"):
        return Counter(parse_qsl(request.post_data, keep_blank_values=True))
    message = BytesParser(policy=policy.default).parsebytes(
        f"Content-Type: {content_type}\r\n\r\n".encode() + request.post_data_buffer
    )
    return Counter(
        (part.get_param("name", header="content-disposition"), part.get_content())
        for part in message.iter_parts()
    )


def pin(uid):
    with database() as conn:
        return conn.execute("SELECT pin FROM players WHERE unique_id=?", (uid,)).fetchone()[0]


def queued_kind(uid):
    with database() as conn:
        return conn.execute(
            "SELECT kind FROM jobs WHERE unique_id=? AND status='queued'", (uid,)
        ).fetchone()[0]


def club_inline_actions(session):
    from playwright.sync_api import expect

    seed_queue(members=3, total=3)
    page = session.page
    # A newer snapshot can already be applied via a forced fetch while
    # older EventSource updates are in transit. Observe actual stream delivery.
    page.add_init_script("""{
        const Source = window.EventSource;
        window.EventSource = class extends Source {
            constructor(...args) {
                super(...args);
                this.addEventListener("club", event => {
                    window.lastClubRevision = JSON.parse(event.data).rev;
                });
            }
        };
    }""")
    route = "/club?sort=name"
    with session.wait_response("/events"):
        session.goto(route)
    step_portraits(session, 3)
    expect(page.locator("img.club-pic")).to_have_count(3)
    target, neighbor = 1001, 2001
    csrf = page.locator("#csrf").input_value()

    def submit(action, expected, path):
        editor = open_actions(page, target)
        button = editor.locator(f'[data-club-action="{action}"]')
        with session.wait_response(path, method="POST") as result:
            button.click()
        response = result.value
        assert response.json()["ok"]
        assert posted_fields(response.request) == Counter(
            [("csrf_token", csrf), ("career_id", "1"), ("next", route), *expected]
        )
        expect(row(page, target)).not_to_have_attribute("aria-busy", "true")
        expect(disclosure(page, target)).to_be_focused()
        expect(page.locator("[data-club-editor]")).to_have_count(0)
        assert pin(neighbor) is None
        wait_portraits(page, current_portraits())

    toggle_path = f"/club/player/{target}/toggle"
    for group in "abc":
        submit(f"group-{group}", [("mode", "apply"), ("group", group)], toggle_path)
        assert pin(target) == group
    submit("auto", [("mode", "auto")], toggle_path)
    assert pin(target) is None
    for action, kind in (("new-picture", "redraw"), ("new-face", "reroll")):
        submit(action, [("action", action), ("uid", str(target))], "/club/action")
        assert queued_kind(target) == kind
        with wait_fragment(session):
            assert step_portraits(session, 1) == {target}
        expect(row(page, target).locator("[data-club-status]")).to_have_text(
            re.compile("made|in FM27")
        )
    submit("flag", [("action", "flag"), ("uid", str(target))], "/club/action")
    editor = open_actions(page, target)
    expect(editor.locator('[data-club-action="flag"]')).to_have_count(0)
    expect(row(page, target).locator("[data-club-status]")).to_contain_text("Review")
    disclosure(page, target).click()

    # Bulk controls still submit their original native form and only checked UIDs.
    for action in ("unapply", "apply", "auto", "new-picture", "new-face"):
        for uid in (target, neighbor):
            row(page, uid).locator('input[form="club-bulk"]').check()
        # A native navigation would cancel an in-flight reconciliation after
        # flagging or drawing. Wait for the live page to apply the committed revision.
        revision = page.evaluate(
            """async () => {
                const path = document.querySelector('[data-club-page]').dataset.refresh;
                const response = await fetch(path, {headers: {Accept: 'application/json'}});
                if (!response.ok) throw new Error('club revision read failed');
                return (await response.json()).rev;
            }"""
        )
        page.wait_for_function("rev => window.lastClubRevision === rev", arg=revision)
        expect(page.locator("[data-club-page]")).to_have_attribute("data-rev", revision)
        current_url = urlsplit(page.url)
        next_value = current_url.path + ("?" + current_url.query if current_url.query else "")
        button = page.locator(f'#club-bulk button[value="{action}"]')
        with (
            session.wait_response("/club/action", method="POST", status=303) as result,
            session.wait_response("/events"),
            page.expect_navigation(),
        ):
            button.click()
        assert posted_fields(result.value.request) == Counter(
            [
                ("csrf_token", csrf),
                ("career_id", "1"),
                ("next", next_value),
                ("action", action),
                ("uid", str(target)),
                ("uid", str(neighbor)),
            ]
        )
        assert urlsplit(page.url).path == "/club"
        wait_portraits(page, current_portraits())
        if action in ("apply", "unapply", "auto"):
            assert pin(target) == pin(neighbor)
            assert (pin(target) == "never") == (action == "unapply")
        else:
            kind = "redraw" if action == "new-picture" else "reroll"
            assert queued_kind(target) == queued_kind(neighbor) == kind
            assert step_portraits(session, 2) == {target, neighbor}
            expect(row(page, target).locator("[data-club-status]")).to_have_text(
                re.compile("made|in FM27")
            )
            expect(row(page, neighbor).locator("[data-club-status]")).to_have_text(
                re.compile("made|in FM27")
            )
        assert pin(2002) is None


def club_inline_stale(session):
    from playwright.sync_api import expect

    seed_queue(members=3, total=3)
    page = session.page
    observe(page)
    with session.wait_response("/events"):
        session.goto("/club?sort=name")
    one, two = 1001, 2001
    tick = row(page, two).locator('input[form="club-bulk"]')
    tick.check()
    held = []

    def hold(route):
        if detail_request(route.request) and parse_qs(urlsplit(route.request.url).query)[
            "actions"
        ] == [str(one)]:
            held.append((route, route.fetch()))
            page.evaluate("window.heldClubRead = true")
        else:
            route.fallback()

    page.route("**/club?*", hold)
    disclosure(page, one).click()
    page.wait_for_function("window.heldClubRead === true")
    expect(row(page, one).locator("[data-club-editor]")).to_have_attribute("aria-busy", "true")
    open_actions(page, two)
    route, response = held.pop()
    with page.expect_response(lambda reply: detail_request(reply.request)):
        route.fulfill(response=response)
    expect(row(page, one).locator("[data-club-editor]")).to_have_count(0)
    expect(row(page, two).locator("[data-club-editor] .club-row-actions")).to_be_visible()
    expect(tick).to_be_checked()
    disclosure(page, two).click()

    # Completing this player's real synthetic job invalidates the held read.
    page.evaluate("window.heldClubRead = false")
    disclosure(page, one).click()
    page.wait_for_function("window.heldClubRead === true")
    disclosure(page, one).focus()
    with wait_fragment(session):
        assert step_portraits(session, 1) == {one}
    expect(row(page, one).locator("img.club-pic")).to_have_count(1)
    expect(disclosure(page, one)).to_be_focused()
    expect(disclosure(page, one)).to_have_attribute("aria-expanded", "false")
    route, response = held.pop()
    with page.expect_response(lambda reply: detail_request(reply.request)):
        route.fulfill(response=response)
    expect(page.locator("[data-club-editor]")).to_have_count(0)
    expect(tick).to_be_checked()
    page.unroute("**/club?*", hold)
    editor = open_actions(page, one)
    expect(editor.locator('[data-club-action="flag"]')).to_be_visible()

    # Two accepted writes still reach the same UID in order if the user changes
    # disclosures while the first committed response is held.
    post_path = f"/club/player/{one}/toggle"

    def hold_post(route):
        if ("group", "a") in posted_fields(route.request):
            held.append((route, route.fetch()))
        else:
            route.fallback()

    page.route("**" + post_path, hold_post)
    editor.locator('[data-club-action="group-a"]').click()
    expect(page.locator("[data-club-pending]")).to_be_visible()
    assert len(held) == 1 and pin(one) == "a"
    editor.locator('[data-club-action="group-b"]').click()
    open_actions(page, two)
    assert pin(one) == "a"
    route, response = held.pop()
    with page.expect_response(
        lambda reply: (
            urlsplit(reply.url).path == post_path and ("group", "b") in posted_fields(reply.request)
        )
    ):
        route.fulfill(response=response)
    page.unroute("**" + post_path, hold_post)
    expect(page.locator("[data-club-pending]")).to_be_hidden()
    assert pin(one) == "b" and pin(two) is None
    expect(tick).to_be_checked()
    expect(row(page, two).locator("[data-club-editor]")).to_be_visible()

    # Filter navigation drops the old editor and respects the selected roster.
    with page.expect_navigation():
        page.locator('a[data-summary-chip="queued"]').click()
    expect(row(page, one)).to_have_count(0)
    expect(page.locator("[data-club-editor]")).to_have_count(0)


CASES = {
    "club-compact-inline-ko": club_compact_ko,
    "club-inline-actions": club_inline_actions,
    "club-inline-stale": club_inline_stale,
}
