"""My Club's committed roster reads through the real browser and synthetic worker."""

import hashlib
import json
import re
import struct
import tempfile
import zlib
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from support.browser_cases.gallery_metadata import database, png, sync_revision


def seed_queue(*, members=25, total=115):
    """Keep the real fixture's first job and populate the remaining synthetic queue."""
    with database() as conn:
        conn.execute("UPDATE jobs SET status='cancelled' WHERE unique_id!=1001")
        assert conn.execute(
            "SELECT COUNT(*) FROM jobs WHERE unique_id=1001 AND status='queued'"
        ).fetchone() == (1,)
        # Copy the existing synthetic player facts, including renderer inputs.
        columns = [
            row[1]
            for row in conn.execute("PRAGMA table_info(players)")
            if row[1] not in ("unique_id", "name", "at_my_club", "club_id")
        ]
        fields = ",".join(columns)
        rival = conn.execute("SELECT club_id FROM players WHERE unique_id=1002").fetchone()[0]
        home = conn.execute("SELECT club_id FROM players WHERE unique_id=1001").fetchone()[0]
        for uid in range(2001, 2000 + total):
            mine = uid < 2000 + members
            conn.execute(
                f"INSERT INTO players(unique_id,name,at_my_club,club_id,{fields})"
                f" SELECT ?,?,?,?,{fields} FROM players WHERE unique_id=1001",
                (uid, f"Synthetic {uid}", mine, home if mine else rival),
            )
            conn.execute(
                "INSERT INTO jobs(career_id,unique_id,kind,group_name,tier,rank,status,"
                "target_club_id,reason,created_at,updated_at)"
                " SELECT career_id,?,kind,group_name,tier+10,rank,'queued',?,reason,"
                "created_at,updated_at FROM jobs WHERE unique_id=1001 AND status='queued'",
                (uid, home if mine else rival),
            )


def is_club_fragment(request):
    return (
        request.method == "GET"
        and urlsplit(request.url).path == "/club"
        and request.headers.get("accept") == "application/json"
        and "actions" not in parse_qs(urlsplit(request.url).query)
    )


def wait_fragment(session):
    return session.page.expect_response(lambda r: is_club_fragment(r.request) and r.status == 200)


def observe(page, *, polling=False):
    page.add_init_script(
        """(() => {
            window.clubEvents = 0;
            window.statusEvents = 0;
            window.openStreams = 0;
            window.closedStreams = 0;
            if (POLLING) { window.EventSource = undefined; return; }
            const Source = window.EventSource;
            window.EventSource = class extends Source {
                constructor(...args) {
                    super(...args);
                    window.openStreams++;
                    this.addEventListener("club", () => window.clubEvents++);
                    this.addEventListener("status", () => window.statusEvents++);
                }
                close() { window.closedStreams++; super.close(); }
            };
        })()""".replace("POLLING", str(polling).lower())
    )
    requests = []

    def record(request):
        if is_club_fragment(request):
            requests.append("fragment")
        elif (
            request.method == "GET"
            and urlsplit(request.url).path == "/club"
            and request.is_navigation_request()
        ):
            requests.append("document")

    page.on("request", record)
    return requests


def row(page, uid):
    return page.locator(f'[data-club-row][data-uid="{uid}"]')


def chip(page, status):
    return page.locator(f'[data-summary-chip="{status}"]')


def change(conn, uid, status):
    conn.execute("UPDATE jobs SET status=? WHERE unique_id=?", (status, uid))


def club_completion(session):
    from playwright.sync_api import expect

    seed_queue()
    page = session.page
    requests = observe(page)
    with session.wait_response("/events"):
        session.goto("/club")
    page.wait_for_function("window.clubEvents === 1")
    expect(chip(page, "queued")).to_have_text("Queued 25")
    expect(page.locator("[data-side-text]")).to_contain_text("115 left")
    expect(page.locator('[data-tab-total="first_team"]')).to_have_text("25")
    expect(page.locator('[data-tab-applied="first_team"]')).to_have_text("25")
    target, neighbor = row(page, 1001), row(page, 2001)
    tick = neighbor.locator('input[form="club-bulk"]')
    tick.check()
    tick.focus()
    neighbor.evaluate("el => window.keptRow = el")
    initial_url = page.url
    date = page.locator("[data-club-date]")
    expect(date).to_be_visible()
    initial_date = date.inner_text()
    date.evaluate("el => window.keptDate = el.firstChild")
    scroll = page.evaluate("window.scrollY")
    with session.wait_response("/__browser__/step", method="POST"):
        session.step_worker()
    expect(target.locator("img.club-pic")).to_be_visible()
    expect(chip(page, "queued")).to_have_text("Queued 24")
    assert abs(page.evaluate("window.scrollY") - scroll) <= 1
    target.locator("img.club-pic").scroll_into_view_if_needed()
    page.wait_for_function(
        """() => { const img = document.querySelector('[data-uid="1001"] img.club-pic');
                   return img && img.complete && img.naturalWidth > 0; }"""
    )
    expect(target.locator("[data-club-status]")).to_have_text(re.compile("made|in FM27"))
    expect(chip(page, "queued")).to_have_text("Queued 24")
    expect(page.locator("[data-side-text]")).to_contain_text("114 left")
    expect(page.locator('[data-tab-applied="first_team"]')).to_have_text("25")
    expect(tick).to_be_checked()
    expect(tick).to_be_focused()
    assert neighbor.evaluate("el => el === window.keptRow")
    assert page.url == initial_url and requests.count("document") == 1
    expect(page.locator("[data-old-kit-banner]")).to_have_count(0)
    expect(date).to_have_text(initial_date)
    assert date.evaluate("el => el.firstChild === window.keptDate")

    # External portrait metadata affects the old-kit state even without a queue change.
    with wait_fragment(session), database() as conn:
        conn.execute(
            """UPDATE images SET render=json_set(COALESCE(render,'{}'),
            '$.kit_source','custom','$.kit_signature','obsolete') WHERE unique_id=1001"""
        )
    expect(page.locator("[data-old-kit-banner]")).to_contain_text("1 club portrait")
    expect(target.locator(".club-row-tags")).to_contain_text("Old kit")

    # Complete one waiting job and enqueue another in the same committed state.
    with wait_fragment(session), database() as conn:
        change(conn, 2001, "done")
        master = Path(tempfile.gettempdir()) / "data" / "masters" / "club-live-2001.png"
        assert master.parent.is_dir()
        master.write_bytes(png((30, 90, 150)))
        conn.execute(
            "INSERT INTO images(career_id,unique_id,version,reason,group_name,model,prompt,"
            "negative_prompt,seed,master_path,is_current,created_at,check_result,render)"
            " VALUES(1,2001,1,'initial','a','synthetic','','',1,'masters/club-live-2001.png',"
            "1,'2026-12-30T12:00:00',?,?)",
            ('{"passed":true}', '{"kit_source":"game"}'),
        )
        change(conn, 1001, "queued")
    expect(chip(page, "queued")).to_have_text("Queued 24")
    expect(target.locator("[data-club-status]")).to_contain_text("queued")
    expect(page.locator("[data-side-text]")).to_contain_text("114 left")
    expect(neighbor.locator("[data-club-status]")).to_have_text("made")
    expect(neighbor.locator("img.club-pic")).to_have_count(1)
    expect(page.locator("[data-old-kit-banner]")).to_have_count(0)
    expect(tick).to_be_checked()
    expect(tick).to_be_focused()

    # A non-club cancellation updates only the sidebar. Wait for the actual status event.
    reads = requests.count("fragment")
    with database() as conn:
        change(conn, 2025, "cancelled")
    expect(page.locator("[data-side-text]")).to_contain_text("113 left")
    # A second distinct status event guarantees the first committed change was
    # observed by the stream without relying on a wall-clock delay.
    with database() as conn:
        change(conn, 2026, "cancelled")
    expect(page.locator("[data-side-text]")).to_contain_text("112 left")
    assert requests.count("fragment") == reads
    assert page.evaluate("window.openStreams") == 1

    # Cancellation of a visible row is reflected separately from the unrelated cancellation.
    with wait_fragment(session), database() as conn:
        change(conn, 2003, "cancelled")
    expect(row(page, 2003).locator("[data-club-status]")).not_to_contain_text("queued")
    expect(chip(page, "queued")).to_have_text("Queued 23")

    # A filtered roster loses its last member when the fake worker completes it.
    with database() as conn:
        conn.execute("UPDATE jobs SET tier=-100 WHERE unique_id=2002 AND status='queued'")
    with session.wait_response("/events"):
        session.goto("/club?status=queued&q=2002")
    expect(row(page, 2002)).to_have_count(1)
    with session.wait_response("/__browser__/step", method="POST"):
        session.step_worker()
    expect(row(page, 2002)).to_have_count(0)
    expect(page.locator("[data-club-empty]")).to_be_visible()
    expect(page.locator("[data-club-row-count]")).to_have_text("0 members")
    expect(chip(page, "queued")).to_have_text("Queued 22")
    assert page.url.endswith("/club?status=queued&q=2002")
    with database() as conn:
        assert conn.execute("SELECT status FROM jobs WHERE unique_id=2002").fetchone() == ("done",)


def grayscale_mask():
    def chunk(kind, data):
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    scanline = b"\x00" + bytes(30) + bytes([255]) * 30
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 60, 80, 8, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(scanline * 80))
        + chunk(b"IEND", b"")
    )


def thumbnail_pixels(image):
    image.scroll_into_view_if_needed()
    return image.evaluate(
        """async img => {
            await img.decode();
            const canvas = document.createElement('canvas');
            canvas.width = img.naturalWidth;
            canvas.height = img.naturalHeight;
            const ctx = canvas.getContext('2d');
            ctx.drawImage(img, 0, 0);
            return {
                left: [...ctx.getImageData(5, 20, 1, 1).data],
                right: [...ctx.getImageData(canvas.width - 5, 20, 1, 1).data],
                pixels: canvas.toDataURL()
            };
        }"""
    )


def club_renditions(session):
    from playwright.sync_api import expect

    data = Path(tempfile.gettempdir()) / "data"
    master = data / "masters" / "club-rendition.png"
    master.parent.mkdir(exist_ok=True)
    master.write_bytes(png((30, 90, 150)))
    mask = data / "masks" / "club-rendition.png"
    mask.parent.mkdir(exist_ok=True)
    kits = data / "custom-kits.json"
    with database() as conn:
        club = conn.execute("SELECT club_id FROM players WHERE unique_id=1001").fetchone()[0]
        change(conn, 1001, "done")
        image_id = conn.execute(
            "INSERT INTO images(career_id,unique_id,version,reason,group_name,model,prompt,"
            "negative_prompt,seed,master_path,is_current,created_at,check_result,render)"
            " VALUES(1,1001,1,'initial','a','synthetic','','',1,'masters/club-rendition.png',"
            "1,'2026-12-30T12:00:00','{\"passed\":true}','{\"card_style\":\"legacy_bordered\"}')"
            " RETURNING id"
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO image_masks(image_id,master_path,model,status)"
            " VALUES(?,'masters/club-rendition.png','birefnet_lite_matting','running')",
            (image_id,),
        )
        conn.execute(
            "INSERT OR REPLACE INTO settings(key,value,updated_at)"
            " VALUES('picture.background','\"cutout\"','today')"
        )

    def write_kit(colour):
        content = {
            "format": 1,
            "clubs": {str(club): {"home": {"shirt": [colour]}, "goalkeeper": {"shirt": ["green"]}}},
        }
        temp = kits.with_suffix(".tmp")
        temp.write_text(json.dumps(content), encoding="utf-8")
        temp.replace(kits)

    write_kit("red")
    page = session.page
    requests = observe(page)
    with session.wait_response("/events"):
        session.goto("/club")
    page.wait_for_function("window.clubEvents === 1")
    image = row(page, 1001).locator("img.club-pic")
    picture_path = f"/pictures/{image_id}"
    original = image.get_attribute("src")
    assert original.startswith(picture_path + "?size=96&v=t1-")
    before = thumbnail_pixels(image)
    assert before["left"][3] == before["right"][3] == 255

    # Finish the already-running mask in place, preserving the original picture
    # ID, path and file. Commit the same metadata written by masks.finish.
    mask.write_bytes(grayscale_mask())
    stamp = master.stat()
    with wait_fragment(session), database() as conn:
        conn.execute(
            "UPDATE image_masks SET status='done',revision=revision+1,source_sha256=?,"
            "source_size=?,source_mtime_ns=?,mask_path='masks/club-rendition.png'"
            " WHERE image_id=?",
            (
                hashlib.sha256(master.read_bytes()).hexdigest(),
                stamp.st_size,
                stamp.st_mtime_ns,
                image_id,
            ),
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS picture_revisions"
            " (career_id INTEGER PRIMARY KEY REFERENCES careers(id) ON DELETE CASCADE,revision INTEGER NOT NULL)"
        )
        conn.execute(
            "INSERT INTO picture_revisions VALUES(1,1)"
            " ON CONFLICT(career_id) DO UPDATE SET revision=revision+1"
        )
    expect(image).not_to_have_attribute("src", original)
    assert image.get_attribute("src").startswith(picture_path + "?size=96&v=t1-")
    after = thumbnail_pixels(image)
    assert after["left"][3] == 0 and after["right"][3] == 255

    # Legacy Gunzo cards use the current club kit colours, also for the same master.
    cutout = image.get_attribute("src")
    with wait_fragment(session), database() as conn:
        conn.execute("UPDATE settings SET value='\"gunzo\"' WHERE key='picture.background'")
    expect(image).not_to_have_attribute("src", cutout)
    red = image.get_attribute("src")
    red_pixels = thumbnail_pixels(image)["pixels"]
    with wait_fragment(session):
        write_kit("blue")
    expect(image).not_to_have_attribute("src", red)
    assert image.get_attribute("src").startswith(picture_path + "?size=96&v=t1-")
    assert thumbnail_pixels(image)["pixels"] != red_pixels
    assert requests.count("document") == 1
    assert page.url.endswith("/club")


def club_lifetime(session):
    from playwright.sync_api import expect

    page = session.page
    requests = observe(page)
    with session.wait_response("/events"):
        session.goto("/club?sort=name")
    page.wait_for_function("window.clubEvents === 1")
    initial = page.locator("[data-club-page]").get_attribute("data-rev")
    assert requests.count("fragment") == 0
    page.evaluate(
        "window.dispatchEvent(new CustomEvent('kitshot:native-visibility',{detail:false}))"
    )
    page.wait_for_function("window.closedStreams === 1")
    with database() as conn:
        conn.execute("UPDATE players SET name='Hidden rename' WHERE unique_id=1001")
    expect(row(page, 1001).locator(".club-row-name")).to_contain_text("Mine Player")
    with wait_fragment(session):
        page.evaluate(
            "window.dispatchEvent(new CustomEvent('kitshot:native-visibility',{detail:true}))"
        )
    expect(row(page, 1001).locator(".club-row-name")).to_contain_text("Hidden rename")
    expect(page.locator("[data-club-page]")).not_to_have_attribute("data-rev", initial)
    assert page.evaluate("window.openStreams - window.closedStreams") == 1

    # A membership change with a name that sorts before the prior member.
    with wait_fragment(session), database() as conn:
        conn.execute(
            "UPDATE players SET at_my_club=1,in_scope=1, name='AAA Joined',"
            "club_id=(SELECT club_id FROM players WHERE unique_id=1001) WHERE unique_id=1002"
        )
        sync_revision(conn)
    expect(page.locator("[data-club-row]").first).to_have_attribute("data-uid", "1002")
    expect(page.locator('[data-tab-total="first_team"]')).to_have_text("2")
    with wait_fragment(session), database() as conn:
        conn.execute("UPDATE players SET at_my_club=0 WHERE unique_id=1001")
    expect(row(page, 1001)).to_have_count(0)
    expect(page.locator('[data-tab-total="first_team"]')).to_have_text("1")

    # A different managed club in the same career changes the kit editor's
    # target, which requires the explicit refresh fallback.
    with wait_fragment(session), database() as conn:
        other = conn.execute(
            "SELECT club_id FROM clubs WHERE career_id=1 AND club_id!="
            "(SELECT managed_club_id FROM careers WHERE id=1) ORDER BY club_id LIMIT 1"
        ).fetchone()[0]
        conn.execute("UPDATE careers SET managed_club_id=? WHERE id=1", (other,))
        conn.execute("UPDATE players SET at_my_club=(club_id IS ?) WHERE career_id=1", (other,))
        sync_revision(conn)
    expect(page.locator("[data-club-pending]")).to_be_visible()
    refresh = page.locator("[data-club-refresh]")
    refresh.focus()
    with page.expect_navigation():
        refresh.press("Enter")
    expect(page.locator("[data-club-page]")).to_have_attribute("data-managed-club", str(other))
    expect(page.locator("[data-club-pending]")).to_be_hidden()
    assert page.url.endswith("/club?sort=name")

    with page.expect_navigation(), database() as conn:
        conn.execute(
            "INSERT INTO careers(id,key,display_name,fingerprint,created_at,updated_at,"
            "last_save_mtime) VALUES(2,'second','Second','[]','today','today',999999999999)"
        )
    expect(page.locator("body")).to_have_attribute("data-view-career", "2")
    expect(row(page, 1002)).to_have_count(0)


def club_polling(session):
    from playwright.sync_api import expect

    page = session.page
    requests = observe(page, polling=True)
    with session.wait_response("/events"):
        session.goto("/club")
    assert requests.count("fragment") == 0
    with wait_fragment(session), database() as conn:
        conn.execute("UPDATE players SET name='Polled rename' WHERE unique_id=1001")
    expect(row(page, 1001).locator(".club-row-name")).to_contain_text("Polled rename")
    expect(page.locator("[data-club-page]")).to_have_attribute("data-topic", "club")
    assert page.evaluate("window.openStreams") == 0


def club_delayed_action(session):
    from playwright.sync_api import expect

    page = session.page
    observe(page)
    with database() as conn:
        conn.execute(
            "UPDATE players SET at_my_club=1,in_scope=1, club_id="
            "(SELECT club_id FROM players WHERE unique_id=1001) WHERE unique_id=1002"
        )
    with session.wait_response("/events"):
        session.goto("/club")
    page.wait_for_function("window.clubEvents === 1")
    player = row(page, 1001)
    tick = player.locator('input[form="club-bulk"]')
    tick.check()
    button = player.locator('[data-club-action="toggle"]')
    held = []

    def hold(route):
        held.append((route, route.fetch()))

    page.route("**/club/player/1001/toggle", hold)
    button.click()
    # The intercepted POST reached the real app and committed, but its response
    # cannot update the browser until released. The subsequent commit is newer.
    expect(page.locator("[data-club-pending]")).to_be_visible()
    assert len(held) == 1
    with wait_fragment(session), database() as conn:
        conn.execute("UPDATE players SET name='Latest committed' WHERE unique_id=1001")
    expect(page.locator("[data-club-pending]")).to_be_visible()
    expect(player.locator(".club-row-name")).to_contain_text("Mine Player")
    refresh = page.locator("[data-club-refresh]")
    refresh.focus()
    expect(refresh).to_be_focused()
    refresh.press("Enter")
    # Return focus to the accepted action while its response is still pending.
    button.focus()
    route, response = held.pop()
    with wait_fragment(session):
        route.fulfill(response=response)
    expect(player.locator(".club-row-name")).to_contain_text("Latest committed")
    expect(page.locator("[data-club-pending]")).to_be_hidden()
    expect(tick).to_be_checked()
    expect(button).to_be_focused()
    assert page.url.endswith("/club")
    assert not player.locator(".club-row-meta").inner_text().count("CA ")

    # Policy saves also hold the live merge while preserving control edits and the kit editor.
    page.unroute("**/club/player/1001/toggle", hold)
    page.route("**/club/policy", hold)
    policy = page.locator('[data-policy-input][name="facepacks.ignore_at_my_club"]')
    checked = not policy.is_checked()
    kit = page.locator("[data-kit-editor]")
    kit.locator("summary").click()
    kit_input = kit.locator('select[name="home.trim"]')
    trim = "white" if kit_input.input_value() == "black" else "black"
    kit_input.select_option(trim)
    policy.set_checked(checked)
    expect(page.locator("[data-club-pending]")).to_be_visible()
    assert len(held) == 1
    with wait_fragment(session), database() as conn:
        conn.execute("UPDATE players SET name='Policy catch-up' WHERE unique_id=1001")
    expect(player.locator(".club-row-name")).to_contain_text("Latest committed")
    route, response = held.pop()
    with wait_fragment(session):
        route.fulfill(response=response)
    expect(player.locator(".club-row-name")).to_contain_text("Policy catch-up")
    expect(policy).to_be_checked(checked=checked)
    expect(kit).to_have_attribute("open", "")
    expect(kit_input).to_have_value(trim)
    expect(tick).to_be_checked()
    expect(page.locator("[data-club-pending]")).to_be_hidden()
    page.unroute("**/club/policy", hold)

    # The live view still uses the real CSRF and career checks for all writes.
    path = "/club/player/1001/toggle"
    for status, field, value in (
        (403, "csrf_token", None),
        (409, "career_id", "999"),
    ):
        session.expected_http[(path, status)] = 1
        with session.wait_response(path, method="POST", status=status):
            actual = page.evaluate(
                """async ([field, value]) => {
                    const form = document.querySelector('#club-toggle-1001');
                    const body = new FormData(form);
                    body.set('mode', 'auto');
                    if (value === null) body.delete(field);
                    else body.set(field, value);
                    return (await fetch(form.action, {method:'POST', body,
                        headers:{Accept:'application/json'}})).status;
                }""",
                [field, value],
            )
        assert actual == status
    result = page.evaluate(
        """async () => {
            const form = document.querySelector('#club-toggle-1001');
            const body = new FormData(form);
            body.set('mode', 'auto');
            body.set('next', '//untrusted.invalid/');
            const response = await fetch(form.action, {method:'POST',body});
            return new URL(response.url).pathname;
        }"""
    )
    assert result == "/club"


CASES = {
    "club-live-completion": club_completion,
    "club-live-renditions": club_renditions,
    "club-live-lifetime": club_lifetime,
    "club-live-polling": club_polling,
    "club-live-delayed-action": club_delayed_action,
}
