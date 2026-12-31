"""Same-rendition metadata refresh through the real Gallery and Dashboard."""

import hashlib
import re
import sqlite3
import struct
import tempfile
import zlib
from contextlib import closing, contextmanager
from pathlib import Path
from urllib.parse import urlsplit


def png(rgb):
    def chunk(kind, data):
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 60, 80, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress((b"\x00" + bytes(rgb) * 60) * 80))
        + chunk(b"IEND", b"")
    )


@contextmanager
def database():
    path = Path(tempfile.gettempdir()) / "data" / "facegen.db"
    assert path.is_file()
    with closing(sqlite3.connect(path)) as conn, conn:
        yield conn


def sync_revision(conn):
    conn.execute(
        "INSERT INTO sync_runs(career_id,started_at,finished_at,save_file,counts)"
        " VALUES(1,'2026-12-30T12:00:00','2026-12-30T12:00:00','synthetic.fm','{}')"
    )


def seed():
    data = Path(tempfile.gettempdir()) / "data"
    master = data / "masters" / "synthetic.png"
    master.parent.mkdir(exist_ok=True)
    pixels = png((20, 80, 140))
    master.write_bytes(pixels)
    with database() as conn:
        club = conn.execute("SELECT club_id FROM players WHERE unique_id=1001").fetchone()[0]
        conn.execute("UPDATE players SET name='Alpha Player' WHERE unique_id=1001")
        conn.execute("UPDATE players SET name='Bravo Custom',club_id=NULL WHERE unique_id=1002")
        for uid, name in [(2001, "Charlie Player"), *[(i, f"Zed {i}") for i in range(2100, 2154)]]:
            conn.execute(
                "INSERT INTO players(career_id,unique_id,name,ca,club_id,is_newgen,in_scope,"
                "at_my_club,in_my_league,in_continental,academy)"
                " VALUES(1,?,?,100,?,1,1,1,1,0,0)",
                (uid, name, club),
            )
        for uid in (1001, 2001, *range(2100, 2154)):
            conn.execute(
                "INSERT INTO images(career_id,unique_id,version,reason,group_name,model,prompt,"
                "negative_prompt,seed,master_path,is_current,created_at,check_result)"
                " VALUES(1,?,1,'initial','a','synthetic','','',1,'masters/synthetic.png',1,"
                "'2026-12-30T12:00:00','{\"passed\":true}')",
                (uid,),
            )
        conn.execute(
            "INSERT INTO custom_portraits(career_id,unique_id,digest,png) VALUES(1,1002,?,?)",
            (hashlib.sha256(pixels).hexdigest(), pixels),
        )
        sync_revision(conn)


def update(name, *, first=False):
    with database() as conn:
        conn.execute("UPDATE players SET name=? WHERE unique_id=1001", (name,))
        if first:
            conn.execute(
                "UPDATE players SET club_id=NULL,is_staff=1,staff_job='coach' WHERE unique_id=1001"
            )
            conn.execute(
                "UPDATE players SET name='Delta Custom',club_id="
                "(SELECT club_id FROM players WHERE unique_id=2001),is_staff=1,staff_job='scout'"
                " WHERE unique_id=1002"
            )
            conn.execute("UPDATE players SET name='Able Player' WHERE unique_id=2001")
        sync_revision(conn)


def gallery_metadata(session):
    from playwright.sync_api import expect

    seed()
    page = session.page
    page.set_viewport_size({"width": 1000, "height": 720})
    page.emulate_media(reduced_motion="reduce")
    page.add_init_script(
        """(() => {
          const Source = window.EventSource;
          window.pictureEvents = 0;
          window.appliedParts = 0;
          window.EventSource = class extends Source {
            constructor(...args) {
              super(...args);
              this.addEventListener('pictures', () => window.pictureEvents++);
            }
          };
          document.addEventListener('live:after', () => window.appliedParts++);
        })()"""
    )
    requests = []
    page.on("request", lambda request: requests.append(request.url))
    with session.wait_response("/events"):
        session.goto("/gallery?sort=name")

    def card(uid):
        return page.locator(f'.thumb-card:has(.thumb-name[href="/players/{uid}"])')

    target, neighbor, hidden = (card(uid) for uid in (1001, 2001, 2153))
    custom = page.locator('[data-gallery-custom-uid="1002"]')
    image = target.locator("img").first
    custom_image = custom.locator("img").first
    button = neighbor.locator(".thumb-acts button").first
    for node in (image, custom_image):
        expect(node).to_be_visible()
        expect(node).to_have_js_property("complete", True)
        assert node.evaluate("img => img.naturalWidth > 0")
    expect(hidden.locator("img").first).to_have_attribute("data-gallery-src", re.compile(".+"))
    expect(custom.locator(".thumb-club")).to_have_count(0)
    initial_club = neighbor.locator(".thumb-club").inner_text()
    key = target.get_attribute("data-id")
    old_url = image.evaluate("img => img.currentSrc")
    custom_url = custom_image.evaluate("img => img.currentSrc")
    image.evaluate("img => window.originalPortrait = img")
    custom_image.evaluate("img => window.originalCustom = img")
    button.focus()
    expect(button).to_be_focused()
    start = len(requests)
    with session.wait_response("/gallery/part") as response:
        update("Echo Player", first=True)
    fragment = response.value.text()
    assert "Echo Player" in fragment and "Delta Custom" in fragment
    assert f'data-id="{key}"' in fragment
    expect(target.locator(".thumb-name")).to_have_text("Echo Player")
    expect(target.locator(".thumb-role")).to_have_text("Coach")
    expect(target.locator(".thumb-club")).to_have_text("free agent")
    expect(target.locator(".thumb-pic")).to_have_accessible_name("Echo Player")
    expect(image).to_have_attribute("alt", "Echo Player")
    expect(target.locator(".gallery-tick")).to_have_attribute("aria-label", "Select Echo Player")
    expect(target.locator(".thumb-acts")).to_have_attribute("aria-label", "Echo Player")
    expect(custom.locator(".thumb-name")).to_have_text("Delta Custom")
    expect(custom.locator(".thumb-club")).to_have_text(initial_club)
    expect(custom.locator(".thumb-role")).to_have_text("Scout")
    expect(custom.locator(".thumb-pic")).to_have_accessible_name("Delta Custom")
    expect(custom_image).to_have_attribute("alt", "Delta Custom")
    expect(custom.locator(".gallery-tick, .thumb-acts")).to_have_count(0)
    expect(page.locator("#wall-grid .thumb-card").first.locator(".thumb-name")).to_have_text(
        "Able Player"
    )
    expect(button).to_be_focused()
    assert image.evaluate("img => img === window.originalPortrait && img.naturalWidth > 0")
    assert custom_image.evaluate("img => img === window.originalCustom && img.naturalWidth > 0")
    assert image.evaluate("img => img.currentSrc") == old_url
    assert custom_image.evaluate("img => img.currentSrc") == custom_url
    assert not any(
        urlsplit(url).path in {urlsplit(old_url).path, urlsplit(custom_url).path}
        and "size=" in urlsplit(url).query
        for url in requests[start:]
    )
    assert hidden.locator("img").first.evaluate("img => !img.hasAttribute('src') && img.hidden")

    for current, caption in [(target, "Echo Player · v1"), (custom, "Delta Custom")]:
        with session.wait_response(
            urlsplit(current.locator(".thumb-pic").get_attribute("href")).path
        ):
            current.locator(".thumb-pic").click()
        expect(page.locator("#lightbox .lb-caption a")).to_contain_text(caption)
        expect(page.locator("#lightbox .lb-caption a")).to_have_attribute(
            "href", current.locator(".thumb-name").get_attribute("href")
        )
        lightbox_image = page.locator("#lightbox .lb-img")
        expect(lightbox_image).to_have_js_property("complete", True)
        assert lightbox_image.evaluate("img => img.naturalWidth > 0")
        if current is target:
            when = page.locator("#lightbox .lb-when")
            count = page.locator("#lightbox .lb-count")
            expect(when).not_to_be_empty()
            expect(count).to_have_text(re.compile(r"\d+ / \d+"))
            caption_details = (when.inner_text(), count.inner_text())
            page.evaluate("""() => {
                window.openDetails = [...document.querySelectorAll(
                    '#lightbox .lb-when, #lightbox .lb-count, #lightbox .lb-img')];
            }""")
            start = len(requests)
            with session.wait_response("/gallery/part") as response:
                update("Echo Renamed")
            assert "Echo Renamed" in response.value.text()
            expect(page.locator("#lightbox .lb-caption a")).to_have_text("Echo Renamed · v1")
            expect(lightbox_image).to_have_attribute("alt", "Echo Renamed · v1")
            assert (when.inner_text(), count.inner_text()) == caption_details
            assert page.evaluate("""() => window.openDetails.every((node, index) =>
                node === document.querySelectorAll(
                    '#lightbox .lb-when, #lightbox .lb-count, #lightbox .lb-img')[index])""")
            assert not any(urlsplit(url).path == urlsplit(old_url).path for url in requests[start:])
        page.keyboard.press("Escape")
        expect(page.locator("#lightbox")).not_to_be_visible()

    # Add a new card below the admission margin, then admit it by scrolling.
    start = len(requests)
    with session.wait_response("/gallery/part"), database() as conn:
        conn.execute(
            "INSERT INTO players(career_id,unique_id,name,ca,is_newgen,in_scope,"
            "at_my_club,in_my_league,in_continental,academy)"
            " VALUES(1,2154,'Zzz New',100,1,1,0,0,0,0)"
        )
        conn.execute(
            "INSERT INTO images(career_id,unique_id,version,reason,group_name,model,prompt,"
            "negative_prompt,seed,master_path,is_current,created_at,check_result)"
            " VALUES(1,2154,1,'initial','a','synthetic','','',1,'masters/synthetic.png',1,"
            "'2026-12-30T12:00:00','{\"passed\":true}')"
        )
        sync_revision(conn)
    added = card(2154).locator("img").first
    expect(added).to_have_attribute("data-gallery-src", re.compile(".+"))
    added_path = urlsplit(added.get_attribute("data-gallery-src")).path
    assert added.evaluate("img => img.hidden && !img.hasAttribute('src')")
    expect(card(2154).locator("noscript img")).to_have_count(0)
    assert card(2154).evaluate("card => card.getBoundingClientRect().top > innerHeight + 160")
    assert not any(urlsplit(url).path == added_path for url in requests[start:])
    with session.wait_response(added_path):
        card(2154).scroll_into_view_if_needed()
    expect(added).to_have_js_property("complete", True)
    assert added.evaluate("img => img.naturalWidth > 0")
    page.evaluate("window.scrollTo(0, 0)")

    page.locator("#gallery-select").click()
    tick = target.locator(".gallery-tick")
    tick.check()
    expect(tick).to_be_checked()
    start = len(requests)
    applied = page.evaluate("window.appliedParts")
    for name in ("Foxtrot Player", "Golf Player"):
        events = page.evaluate("window.pictureEvents")
        update(name)
        page.wait_for_function("(prior) => window.pictureEvents > prior", arg=events)
        expect(tick).to_be_checked()
        expect(target.locator(".thumb-name")).to_have_text("Echo Renamed")
    assert not any(urlsplit(url).path == "/gallery/part" for url in requests[start:])
    with session.wait_response("/gallery/part") as response:
        page.locator("[data-gallery-cancel]").click()
    assert "Golf Player" in response.value.text()
    expect(target.locator(".thumb-name")).to_have_text("Golf Player")
    expect(tick).not_to_be_checked()
    expect(tick).to_have_attribute("aria-label", "Select Golf Player")
    assert page.evaluate("window.appliedParts") == applied + 1
    assert image.evaluate("img => img === window.originalPortrait")

    master = Path(tempfile.gettempdir()) / "data" / "masters" / "synthetic-new.png"
    master.write_bytes(png((180, 40, 20)))
    with session.wait_response("/gallery/part"), database() as conn:
        conn.execute(
            "UPDATE images SET master_path='masters/synthetic-new.png' WHERE unique_id=1001"
        )
        conn.execute("UPDATE images SET is_current=0 WHERE unique_id=2001")
        conn.execute("UPDATE players SET club_id=NULL WHERE unique_id=1002")
        sync_revision(conn)
    expect(target).not_to_have_attribute("data-id", key)
    expect(neighbor).to_have_count(0)
    expect(custom.locator(".thumb-club")).to_have_count(0)
    page.wait_for_function(
        """() => {
          const img = document.querySelector('.thumb-card:has(.thumb-name[href="/players/1001"]) img');
          return img && img !== window.originalPortrait && img.complete && img.naturalWidth > 0;
        }"""
    )
    assert image.evaluate("img => img.currentSrc") != old_url
    red, green, blue = image.evaluate(
        """img => {
          const canvas = document.createElement('canvas');
          canvas.width = canvas.height = 1;
          const ctx = canvas.getContext('2d');
          ctx.drawImage(img, 0, 0, 1, 1);
          return [...ctx.getImageData(0, 0, 1, 1).data].slice(0, 3);
        }"""
    )
    assert red > green + 80 and red > blue + 80
    assert custom_image.evaluate("img => img === window.originalCustom")

    # An unknown custom portrait still has the same digest and image, but
    # the name link, caption link and role disappear with its roster record.
    custom.locator(".thumb-pic").click()
    lightbox_image = page.locator("#lightbox .lb-img")
    expect(lightbox_image).to_have_js_property("complete", True)
    lightbox_image.evaluate("img => window.originalLightbox = img")
    with session.wait_response("/gallery/part"), database() as conn:
        conn.execute("DELETE FROM players WHERE unique_id=1002")
        sync_revision(conn)
    expect(custom.locator(".thumb-name")).to_have_text("1002")
    expect(custom.locator("a.thumb-name, .thumb-role, [data-player]")).to_have_count(0)
    expect(custom.locator(".thumb-pic")).to_have_accessible_name("1002")
    expect(custom_image).to_have_attribute("alt", "1002")
    expect(custom.locator(".thumb-pic")).to_have_attribute("data-caption", "1002 · Custom")
    assert custom_image.evaluate("img => img === window.originalCustom")
    expect(page.locator("#lightbox .lb-caption a")).to_have_count(0)
    expect(page.locator("#lightbox .lb-caption")).to_contain_text("1002 · Custom")
    expect(lightbox_image).to_have_attribute("alt", "1002 · Custom")
    assert lightbox_image.evaluate("img => img === window.originalLightbox")
    page.keyboard.press("Escape")
    expect(page.locator("#lightbox")).not_to_be_visible()

    # A new active career invalidates even an active selection.
    page.locator("#gallery-select").click()
    target.locator(".gallery-tick").check()
    with page.expect_navigation(wait_until="load"), database() as conn:
        conn.execute(
            "INSERT INTO careers(key,display_name,fingerprint,created_at,updated_at,last_save_mtime)"
            " VALUES('synthetic-other','Other career','synthetic-other','2026-12-30',"
            "'2026-12-30',9999999999)"
        )
    expect(page.locator("body")).to_have_attribute("data-view-career", "2")
    expect(page.locator(".thumb-card")).to_have_count(0)
    assert page.evaluate("sessionStorage.getItem('kitshot.gallery.picks')") is None


def dashboard_metadata(session):
    from playwright.sync_api import expect

    seed()
    page = session.page
    with session.wait_response("/events"):
        session.goto("/")
    card = page.locator("#recent .thumb-card").first
    name = card.locator(".thumb-name")
    image = card.locator("img")
    uid = int(name.get_attribute("href").split("/")[-1])
    image.scroll_into_view_if_needed()
    expect(image).to_have_js_property("complete", True)
    assert image.evaluate("img => img.naturalWidth > 0")
    image.evaluate("img => window.originalRecent = img")
    picture_path = urlsplit(image.evaluate("img => img.currentSrc")).path
    key = card.get_attribute("data-id")
    requests = []
    page.on("request", lambda request: requests.append(request.url))

    # Keep a real /status response for the recent cards and inject a synthetic
    # drawing panel, since the fixture worker has no running background loop.
    with database() as conn:
        drawing_id = conn.execute("SELECT id FROM images WHERE unique_id=1001").fetchone()[0]
    drawing_path = f"/pictures/{drawing_id}"
    drawing_label = "Drawing first"

    def drawing_fragment(route):
        response = route.fetch(max_redirects=0)
        assert response.ok
        panel = (
            '<section class="card now" id="now"><div class="now-pic">'
            f'<img data-live-current="{drawing_id}" decoding="async" '
            f'src="{drawing_path}?size=384" alt="{drawing_label} portrait"></div>'
            f'<div class="now-main">{drawing_label}</div></section>'
        )
        body, count = re.subn(
            r'<section class="card now" id="now">.*?</section>',
            panel,
            response.text(),
            count=1,
            flags=re.DOTALL,
        )
        assert count == 1
        route.fulfill(response=response, body=body)

    status_url = session.url + "/status"
    page.route(status_url, drawing_fragment)
    with session.wait_response("/status"), database() as conn:
        sync_revision(conn)
    drawing = page.locator("#now img[data-live-current]")
    expect(drawing).to_have_js_property("complete", True)
    assert drawing.evaluate("img => img.naturalWidth > 0")
    drawing.evaluate("img => window.originalDrawing = img")
    drawing_label = "Drawing later"
    requests.clear()
    with session.wait_response("/status") as response, database() as conn:
        conn.execute("UPDATE players SET name='Recent Renamed' WHERE unique_id=?", (uid,))
        sync_revision(conn)
    assert "Recent Renamed" in response.value.text()
    expect(card).to_have_attribute("data-id", key)
    expect(name).to_have_text("Recent Renamed")
    expect(card.locator(".thumb-acts")).to_have_attribute("aria-label", "Recent Renamed")
    expect(image).to_have_attribute("alt", "Recent Renamed")
    expect(card.locator(".thumb-pic")).to_have_accessible_name("Recent Renamed")
    assert image.evaluate("img => img === window.originalRecent")
    assert image.evaluate("img => img.complete && img.naturalWidth > 0")
    repeated = [url for url in requests if urlsplit(url).path == picture_path]
    assert not repeated, repeated
    expect(page.locator("#now .now-main")).to_have_text("Drawing later")
    expect(drawing).to_have_attribute("alt", "Drawing later portrait")
    assert drawing.evaluate(
        "img => img === window.originalDrawing && img.complete && img.naturalWidth > 0"
    )
    assert not any(urlsplit(url).path == drawing_path for url in requests)
    page.unroute(status_url, drawing_fragment)
    card.locator(".thumb-pic").press("Enter")
    expect(page.locator("#lightbox .lb-caption a")).to_have_text("Recent Renamed · v1")
    expect(page.locator("#lightbox .lb-img")).to_have_js_property("complete", True)
    page.keyboard.press("Escape")
    with session.wait_response("/status"), database() as conn:
        conn.execute(
            "UPDATE images SET storage_state='purged',is_current=0 WHERE unique_id=?", (uid,)
        )
        sync_revision(conn)
    expect(page.locator(f'#recent [data-id="{key}"]')).to_have_count(0)


CASES = {"gallery-metadata": gallery_metadata, "dashboard-metadata": dashboard_metadata}
