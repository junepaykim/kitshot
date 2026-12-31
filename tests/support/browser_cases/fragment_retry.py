"""Recovery from a missed event through real loopback fragment reads."""

from urllib.parse import urlsplit

from support.browser_cases.gallery_metadata import database, seed, sync_revision, update


def fragment_retry(session):
    from playwright.sync_api import expect

    seed()
    page = session.page
    page.emulate_media(reduced_motion="reduce")
    page.add_init_script(
        """(() => {
          // Log exercises the real polling fallback. The other pages keep
          // Chromium's EventSource and expose its delivered event counts.
          if (location.pathname === '/log') {
            window.EventSource = undefined;
            return;
          }
          const Source = window.EventSource;
          window.delivered = {status: 0, pictures: 0};
          window.connections = 0;
          window.EventSource = class extends Source {
            constructor(...args) {
              super(...args);
              window.connections++;
              for (const name of Object.keys(window.delivered)) {
                this.addEventListener(name, () => window.delivered[name]++);
              }
            }
          };
        })()"""
    )
    requests = []
    page.on("request", lambda request: requests.append((request.method, request.url)))

    def count(path):
        return sum(urlsplit(url).path == path and method == "GET" for method, url in requests)

    def native(show):
        page.evaluate(
            """show => window.dispatchEvent(
                new CustomEvent('kitshot:native-visibility', {detail: show}))""",
            show,
        )

    part = "/gallery/part"
    with session.wait_response("/events"):
        session.goto("/gallery?sort=name")
    page.wait_for_function("window.delivered.pictures === 1")
    name = page.locator('.thumb-name[href="/players/1001"]')
    expect(name).to_have_text("Alpha Player")
    feedback = page.locator("[data-live-error]")
    old_key = name.locator("..").get_attribute("data-id")
    assert old_key
    session.fault_http(part)
    with (
        session.wait_response(part) as success,
        session.wait_response(part, status=503),
        database() as conn,
    ):
        conn.execute("UPDATE players SET name='Recovered Player' WHERE unique_id=1001")
        conn.execute("UPDATE images SET is_current=0 WHERE unique_id=1001")
        conn.execute(
            "INSERT INTO images(career_id,unique_id,version,reason,group_name,model,prompt,"
            "negative_prompt,seed,master_path,is_current,created_at,check_result)"
            " SELECT career_id,unique_id,2,'redraw',group_name,model,prompt,negative_prompt,"
            "seed,master_path,1,'2026-12-30T12:01:00',check_result"
            " FROM images WHERE unique_id=1001 AND version=1"
        )
        sync_revision(conn)
    assert "Recovered Player" in success.value.text()
    expect(name).to_have_text("Recovered Player")
    expect(page.locator(f'[data-id="{old_key}"]')).to_have_count(0)
    assert name.locator("..").get_attribute("data-id") != old_key
    expect(feedback).to_be_hidden()
    assert count(part) == 2
    assert page.evaluate("window.delivered.pictures") == 2
    assert page.evaluate("window.connections") == 1

    # A permanent read error leaves the old card and an accessible retry.
    session.fault_http(part, 403)
    with session.wait_response(part, status=403):
        update("Manual Player")
    expect(feedback.get_by_role("alert")).to_have_text(
        "Could not refresh this view. Try again to see the latest changes."
    )
    expect(name).to_have_text("Recovered Player")
    retry = feedback.get_by_role("button", name="Retry refresh")
    retry.focus()
    expect(retry).to_be_focused()
    with session.wait_response(part):
        retry.press("Enter")
    expect(name).to_have_text("Manual Player")
    expect(feedback).to_be_hidden()
    assert count(part) == 4

    # A hidden session cannot read even if the DB advances. Reopen with
    # the current revision from the new stream and no replay of mutations.
    native(False)
    update("Hidden Player")
    legacy = page.evaluate(
        """async () => {
          const response = await fetch('/events?view=1&once=1');
          return response.json();
        }"""
    )
    assert set(legacy) == {"status", "log", "pictures", "manager"}
    assert count(part) == 4
    expect(name).to_have_text("Manual Player")
    with session.wait_response(part):
        native(True)
    expect(name).to_have_text("Hidden Player")
    assert count(part) == 5
    assert page.evaluate("window.connections") == 2

    # A different visible streamed topic still merges its real fragment.
    with session.wait_response("/events"):
        session.goto("/")
    page.wait_for_function("window.delivered.status >= 1")
    # The seeded gallery contains more cards than Dashboard shows. Change
    # all the regular synthetic names so a recent card is guaranteed to update.
    old = page.locator("#recent .thumb-name").first.inner_text()
    with session.wait_response("/status"), database() as conn:
        conn.execute("UPDATE players SET name='Dashboard Player' WHERE name=?", (old,))
        sync_revision(conn)
    expect(page.locator("#recent .thumb-name").first).to_have_text("Dashboard Player")
    assert count("/status") >= 1

    # Without EventSource, repeated real polls deliver the same revision.
    # A permanent response must stay exhausted across those polls.
    with session.wait_response("/events"):
        session.goto("/log")
    log = page.locator("#log-sync")
    expect(log).to_contain_text("synthetic.fm")
    session.fault_http("/log/part", 403)
    with session.wait_response("/log/part", status=403), database() as conn:
        conn.execute(
            "INSERT INTO sync_runs(career_id,started_at,finished_at,save_file,counts)"
            " VALUES(1,'2026-12-30T13:00:00','2026-12-30T13:00:00','retry.fm','{}')"
        )
    expect(feedback).to_be_visible()
    for _ in range(2):
        with session.wait_response("/events"):
            pass
    expect(feedback).to_be_visible()
    expect(log).to_contain_text("synthetic.fm")
    assert count("/log/part") == 1
    with session.wait_response("/log/part"):
        feedback.get_by_role("button", name="Retry refresh").click()
    expect(log).to_contain_text("retry.fm")
    expect(feedback).to_be_hidden()
    assert count("/log/part") == 2
    assert not [url for method, url in requests if method == "POST"]


CASES = {"fragment-retry": fragment_retry}
