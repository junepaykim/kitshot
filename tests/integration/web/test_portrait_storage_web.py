"""FEAT-013 step 5: the Storage card's portrait cleanup section over HTTP.

Counts come from the queue, committed counters and the hold index without touching a
picture; "Clean up now" wakes the same service that expires work by itself, never shortening
grace; failed work can be retried; held pre-upgrade history resolves per person."""

from __future__ import annotations

import json
import re
import shutil
import threading
import time
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from queue import Queue
from urllib.parse import unquote

import pytest
from factories import RIVAL, player
from fastapi.testclient import TestClient
from PIL import Image
from support.paths import ROOT
from support.portrait_io import portrait_io
from support.web import KOREAN_WINDOWS, MINE, client_for, synced

from kitshot.core.retention import RETENTION_GRACE_SECONDS
from kitshot.i18n import Translator
from kitshot.persistence import db, publication, retention_backfill
from kitshot.persistence.retention import reconcile_retention, stamp_image
from kitshot.persistence.retention_owners import ensure_owner, promote_owner
from kitshot.persistence.retention_status import CleanupStatus, cleanup_status
from kitshot.persistence.settings import load_settings
from kitshot.pipeline.retention_cleanup import run_due_batch
from kitshot.platform.procs import run_quiet
from kitshot.runtime import retention_service
from kitshot.runtime.retention_service import RetentionService
from kitshot.web.presentation import HtmlText, create_templates

ADVANCED = "/settings/advanced"
RIVAL_PLAYER = 2002
"""At another club: never in the first-team album, so the Standard policy applies."""


@dataclass
class History:
    conn: object
    client: TestClient
    root: Path
    db_path: Path
    owner: int
    ids: list[int]
    deadline: int


def _history(config_file: Path, *, album: bool) -> Iterator[History]:
    uid = MINE if album else RIVAL_PLAYER
    db_path = synced(
        config_file,
        [player(MINE, name="Kept Mine"), player(RIVAL_PLAYER, name="Rival Kept", club_id=RIVAL)],
    )
    with closing(db.connect(db_path)) as conn, client_for(config_file, db_path) as client:
        root = load_settings(conn, config_file).paths.data_dir
        career, key = conn.execute("SELECT id,key FROM careers").fetchone()
        folder = Path("masters") / key / str(uid)
        (root / folder).mkdir(parents=True, exist_ok=True)
        ids = []
        eligible = int(time.time()) - RETENTION_GRACE_SECONDS - 60
        with db.transaction(conn):
            publication.finish(conn)
            owner = ensure_owner(conn, career, uid)
            if album:
                promote_owner(conn, owner)
            for version in (1, 2, 3):
                master = folder / f"v{version:03d}.png"
                Image.new("RGB", (64, 96), (40 * version, 80, 120)).save(root / master)
                ids.append(
                    conn.execute(
                        "INSERT INTO images(career_id,unique_id,version,reason,group_name,model,"
                        " prompt,negative_prompt,seed,created_at,master_path,is_current,check_result)"
                        """ VALUES(?,?,?,'redraw','a','m','p','n',7,'2025-01-01',?,?,'{"passed":true}')"""
                        " RETURNING id",
                        (career, uid, version, master.as_posix(), version == 3),
                    ).fetchone()[0]
                )
                stamp_image(conn, owner, ids[-1])
            reconcile_retention(conn, owner, changed=ids, now=eligible)
        deadline = conn.execute(
            "SELECT scheduled_at FROM portrait_cleanup WHERE image_id=?", (ids[0],)
        ).fetchone()[0]
        yield History(conn, client, root, db_path, owner, ids, deadline)


@pytest.fixture
def album(config_file: Path) -> Iterator[History]:
    yield from _history(config_file, album=True)


@pytest.fixture
def standard(config_file: Path) -> Iterator[History]:
    yield from _history(config_file, album=False)


def card(page: str) -> str:
    found = re.search(r'<div class="card" id="portrait-storage">.*?\n</div>', page, re.DOTALL)
    assert found is not None
    return found[0]


def count(part: str, name: str) -> str:
    found = re.search(rf'data-count="{name}">(.*?)</dd>', part, re.DOTALL)
    assert found is not None
    return re.sub(r"<[^>]+>|\s+", " ", found[1]).strip()


def message(response) -> tuple[str, str]:
    location = unquote(response.headers["location"])
    assert location.endswith("#portrait-storage")
    kind = "err" if "err=" in location else "msg"
    return kind, location.split(f"{kind}=", 1)[1].split("#", 1)[0]


@pytest.mark.parametrize("due", [0, 1])
def test_portrait_history_summary_markup(due: int) -> None:
    t = Translator("en")
    status = CleanupStatus(
        waiting=2,
        due=due,
        working=0,
        to_archive=1,
        to_delete=0,
        next_at=1_893_456_000,
        errors=1,
        parked=0,
        archived_versions=0,
        deleted_versions=0,
        freed_bytes=0,
        archive_bytes=0,
        held_versions=0,
        held_people=0,
        held_active_career_id=None,
        held_active_career_people=0,
        held_active_career_versions=0,
        held_page=1,
        held_page_size=20,
        held_total_pages=1,
        held_scope="all",
        held=(),
        backfill_pass="done",
        backfill_step=0,
        backfill_percent=100,
    )
    markup = (
        create_templates()
        .get_template("_portrait_storage.html")
        .render(
            t=HtmlText(t),
            tr=t,
            portrait_storage=status,
            csrf_token="test-token",
        )
    )
    for key in ("waiting", "due", "plan", "done", "saved", "problems"):
        assert f'data-count="{key}"' in markup
    assert count(markup, "due") == str(due)
    assert 'class="info"' in markup
    assert 'class="portrait-cleanup"' in markup
    assert bool(re.search(r'<button data-busy="[^"]+" disabled', markup)) == (due == 0)
    assert 'action="/storage/portraits/retry"' in markup


def test_card_counts_come_from_the_queue_and_counters_without_picture_io(
    album: History, monkeypatch: pytest.MonkeyPatch
) -> None:
    with portrait_io(monkeypatch, album.root) as calls:
        page = album.client.get(ADVANCED)
    assert page.status_code == 200
    assert [c for c in calls if "/thumb-cache" not in c[1].as_posix()] == []
    part = card(page.text)
    assert "Portrait history" in part
    assert 'class="info"' in part and 'class="portrait-cleanup"' in part
    assert not re.search(r'<button data-busy="[^"]+" disabled', part)
    assert count(part, "due") == "1"
    assert count(part, "plan") == "1 to archive · 0 to delete"
    assert count(part, "done") == "0 archived · 0 deleted"
    assert 'action="/storage/portraits/cleanup"' in part
    assert "초상화 기록" in album.client.get(ADVANCED, headers=KOREAN_WINDOWS).text


@pytest.mark.parametrize("action", ["archive", "delete"])
def test_sweeps_count_archives_deletions_and_actual_bytes(
    request: pytest.FixtureRequest, action: str
) -> None:
    history: History = request.getfixturevalue("album" if action == "archive" else "standard")
    old = (
        history.root
        / history.conn.execute(
            "SELECT master_path FROM images WHERE id=?", (history.ids[0],)
        ).fetchone()[0]
    )
    size = old.stat().st_size
    run_due_batch(history.conn, history.root, clock=lambda: history.deadline)
    archived, deleted, freed, kept = history.conn.execute(
        "SELECT archived_versions,deleted_versions,freed_bytes,archive_bytes"
        " FROM portrait_cleanup_totals"
    ).fetchone()
    assert not old.exists() and freed == size
    if action == "archive":
        path = history.conn.execute(
            "SELECT archive_path FROM images WHERE id=?", (history.ids[0],)
        ).fetchone()[0]
        assert (archived, deleted, kept) == (1, 0, (history.root / path).stat().st_size)
    else:
        assert (archived, deleted, kept) == (0, 1, 0)
    part = card(history.client.get(ADVANCED).text)
    assert count(part, "done") == (
        "1 archived · 0 deleted" if action == "archive" else "0 archived · 1 deleted"
    )
    assert count(part, "due") == "0"


def test_clean_up_now_wakes_the_running_service_and_never_shortens_grace(
    album: History, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [album.deadline - 10_000]
    polls: Queue[int] = Queue()
    run = retention_service.run_due_batch

    def observe(conn, *args, **kwargs):
        done = run(conn, *args, **kwargs)
        polls.put(done)
        return done

    monkeypatch.setattr(retention_service, "run_due_batch", observe)
    # Its own deadline is far away: only the button can wake it within this test.
    service = RetentionService(
        album.db_path, album.root, clock=lambda: clock[0], fallback_seconds=3600
    )
    service.start()
    try:
        assert polls.get(timeout=10) == 0
        waiting = album.client.post("/storage/portraits/cleanup")
        assert message(waiting)[0] == "msg"
        assert polls.get(timeout=10) == 0
        assert (
            album.conn.execute(
                "SELECT scheduled_at FROM portrait_cleanup WHERE image_id=?", (album.ids[0],)
            ).fetchone()[0]
            == album.deadline
        )
        clock[0] = album.deadline
        response = album.client.post("/storage/portraits/cleanup")
        assert message(response) == ("msg", "Cleaning up 1 due versions now.")
        assert polls.get(timeout=10) == 1
        assert (
            album.conn.execute(
                "SELECT storage_state FROM images WHERE id=?", (album.ids[0],)
            ).fetchone()[0]
            == "archived"
        )
    finally:
        service.stop()


def test_clean_up_now_reports_the_next_grace_end_and_a_missing_service(
    standard: History,
) -> None:
    # No service in this process: the request says so and changes nothing.
    response = standard.client.post("/storage/portraits/cleanup")
    assert message(response) == ("err", "Portrait cleanup is not running in this process.")
    standard.conn.execute(
        "UPDATE portrait_cleanup SET scheduled_at=? WHERE image_id=?",
        (int(time.time()) + 3 * 86400, standard.ids[0]),
    )
    part = card(standard.client.get(ADVANCED).text)
    assert count(part, "due") == "0"
    assert re.search(r'<button data-busy="[^"]+" disabled', part)
    event = threading.Event()
    from kitshot.persistence import retention_events

    with retention_events.listen(standard.db_path, event):
        response = standard.client.post("/storage/portraits/cleanup")
    assert event.is_set()
    kind, text = message(response)
    assert kind == "msg" and text.startswith("Nothing is due yet. The next cleanup is on ")


def test_retry_makes_failed_work_runnable_without_touching_grace_or_leases(
    standard: History,
) -> None:
    now = int(time.time())
    conn = standard.conn
    failed, in_grace = standard.ids[0], standard.ids[1]
    conn.execute(
        "UPDATE portrait_cleanup SET scheduled_at=?,attempts=3,last_error='OSError: busy'"
        " WHERE image_id=?",
        (now + 3600, failed),
    )
    conn.execute(
        "INSERT OR REPLACE INTO portrait_cleanup(image_id,action,phase,eligible_at,scheduled_at)"
        " VALUES(?,'delete_version','waiting',?,?)",
        (in_grace, now, now + RETENTION_GRACE_SECONDS),
    )
    part = card(standard.client.get(ADVANCED).text)
    assert "1 failed and will retry" in count(part, "problems")
    response = standard.client.post("/storage/portraits/retry")
    assert message(response) == ("msg", "Retrying 1 failed cleanups.")
    rows = dict(conn.execute("SELECT image_id,scheduled_at FROM portrait_cleanup").fetchall())
    assert now <= rows[failed] <= int(time.time())
    assert rows[in_grace] == now + RETENTION_GRACE_SECONDS


@pytest.mark.parametrize("choice", ["album", "standard"])
def test_held_history_resolves_per_person_with_fresh_grace(standard: History, choice: str) -> None:
    conn, owner, old = standard.conn, standard.owner, standard.ids[0]
    with db.transaction(conn):
        conn.execute("UPDATE images SET legacy_hold=1 WHERE id=?", (old,))
        reconcile_retention(conn, owner, changed=[old])
    assert (
        conn.execute("SELECT 1 FROM portrait_cleanup WHERE image_id=?", (old,)).fetchone() is None
    )
    part = card(standard.client.get(ADVANCED).text)
    assert (
        "First-team membership before this update is unknown. People on hold: 1 · Versions: 1"
        in part
    )
    assert f'href="/players/{RIVAL_PLAYER}">Rival Kept</a>' in part
    assert f'name="owner" value="{owner}"' in part
    before = int(time.time())
    response = standard.client.post(
        "/storage/portraits/hold", data={"owner": owner, "choice": choice}
    )
    assert message(response)[0] == "msg"
    tier, evidence = conn.execute(
        "SELECT is_archive_tier,identity_evidence FROM portrait_retention_owners WHERE id=?",
        (owner,),
    ).fetchone()
    action, eligible = conn.execute(
        "SELECT action,eligible_at FROM portrait_cleanup WHERE image_id=?", (old,)
    ).fetchone()
    assert conn.execute("SELECT legacy_hold FROM images WHERE id=?", (old,)).fetchone()[0] == 0
    assert eligible >= before
    if choice == "album":
        assert (tier, action) == (1, "archive_version")
    else:
        assert (tier, action) == (0, "delete_version")
        assert json.loads(evidence)["legacy_standard"] == 1
    again = standard.client.post("/storage/portraits/hold", data={"owner": owner, "choice": choice})
    assert message(again) == ("err", "That person has no history on hold.")
    assert (
        standard.client.post(
            "/storage/portraits/hold", data={"owner": "x", "choice": choice}
        ).status_code
        == 404
    )


def test_card_shows_resumable_migration_progress(
    album: History, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Opening a connection drains a tiny migration; hold this one mid-pass for the page.
    monkeypatch.setattr(retention_backfill, "backfill_batch", lambda *a, **kw: False)
    album.conn.execute(
        "UPDATE portrait_retention_backfill SET pass='versions',cursor_key=?,"
        " upper_bounds=json_set(upper_bounds,'$.images',?)",
        (json.dumps({"after": album.ids[0]}), album.ids[0] * 4),
    )
    part = card(album.client.get(ADVANCED).text)
    assert 'data-migration="versions"' in part
    assert "Sorting portrait history from before this update: step 2 of 3 (25%)." in part
    album.conn.execute("UPDATE portrait_retention_backfill SET pass='done',cursor_key=NULL")
    assert "data-migration" not in card(album.client.get(ADVANCED).text)


def test_due_and_in_progress_follow_the_worker_due_query_and_live_leases(
    standard: History,
) -> None:
    conn, now = standard.conn, int(time.time())
    expired, retrying = standard.ids[0], standard.ids[1]
    live = standard.ids[2]
    rows = (
        # A crashed preparation whose lease ran out: the worker recovers it now.
        (expired, "preparing", now - 5, None),
        # A sweep waiting out its retry backoff: a problem, not work in progress.
        (retrying, "sweeping", now + 600, "PermissionError: in use"),
        (live, "preparing", now + 60, None),
    )
    for image_id, phase, at, error in rows:
        conn.execute(
            "INSERT OR REPLACE INTO portrait_cleanup(image_id,action,phase,eligible_at,"
            " scheduled_at,token,last_error) VALUES(?,'delete_version',?,0,?,'t',?)",
            (image_id, phase, at, error),
        )
    status = cleanup_status(conn, now)
    assert (status.due, status.working, status.errors, status.waiting) == (1, 1, 1, 0)


def test_held_person_of_another_career_is_listed_without_a_link(standard: History) -> None:
    conn, owner, old = standard.conn, standard.owner, standard.ids[0]
    with db.transaction(conn):
        conn.execute("UPDATE images SET legacy_hold=1 WHERE id=?", (old,))
        reconcile_retention(conn, owner, changed=[old])
        # A newer save of another career makes that one active; /players shows its people.
        conn.execute(
            "INSERT INTO careers(key,display_name,fingerprint,created_at,updated_at,last_save_mtime)"
            " VALUES('other','Other','y','0','0',9e18)"
        )
    part = card(standard.client.get(ADVANCED).text)
    assert "Rival Kept" in part and f"/players/{RIVAL_PLAYER}" not in part


@pytest.mark.parametrize("member", [False, True])
def test_standard_choice_releases_every_hold_and_never_demotes(
    request: pytest.FixtureRequest, member: bool
) -> None:
    history: History = request.getfixturevalue("album" if member else "standard")
    conn, owner, old = history.conn, history.owner, history.ids[0]
    for attempt in range(2):  # an owner already resolved to Standard is released again
        with db.transaction(conn):
            conn.execute("UPDATE images SET legacy_hold=1 WHERE id=?", (old,))
            reconcile_retention(conn, owner, changed=[old])
        response = history.client.post(
            "/storage/portraits/hold", data={"owner": owner, "choice": "standard"}
        )
        expected = (
            "Their older versions will each keep one WebP in the album after 30 days."
            if member
            else "Their older versions follow the Standard policy after 30 days."
        )
        assert message(response) == ("msg", expected), attempt
        assert conn.execute("SELECT legacy_hold FROM images WHERE id=?", (old,)).fetchone()[0] == 0
        tier = conn.execute(
            "SELECT is_archive_tier FROM portrait_retention_owners WHERE id=?", (owner,)
        ).fetchone()[0]
        action = conn.execute(
            "SELECT action FROM portrait_cleanup WHERE image_id=?", (old,)
        ).fetchone()[0]
        assert (tier, action) == ((1, "archive_version") if member else (0, "delete_version"))


HOLDS = "/storage/portraits/holds"
HOLD = "/storage/portraits/hold"
BULK = "/storage/portraits/hold/bulk"
JSON_HEADERS = {"Accept": "application/json"}


def _add_hold(conn, career, uid, name):
    owner = conn.execute(
        "INSERT INTO portrait_retention_owners(career_id,unique_id,current_identity,"
        " identity_evidence) VALUES(?,?,0,?) RETURNING id",
        (career, uid, json.dumps({"name": name})),
    ).fetchone()[0]
    image = conn.execute(
        "INSERT INTO images(career_id,unique_id,retention_owner,version,reason,group_name,model,"
        " prompt,negative_prompt,seed,created_at,master_path,apply_seq,legacy_hold,storage_state)"
        " VALUES(?,?,?,1,'initial','a','m','p','n',0,'0','masters/synthetic.png',1,1,'full')"
        " RETURNING id",
        (career, uid, owner),
    ).fetchone()[0]
    return owner, image


def test_held_pages_and_async_resolution_without_picture_io(
    standard: History, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn, client = standard.conn, standard.client
    active = conn.execute("SELECT id FROM careers").fetchone()[0]
    with db.transaction(conn):
        conn.execute("UPDATE images SET legacy_hold=1 WHERE id=?", (standard.ids[0],))
        reconcile_retention(conn, standard.owner, changed=[standard.ids[0]])
        other = conn.execute(
            "INSERT INTO careers(key,display_name,fingerprint,created_at,updated_at)"
            " VALUES('other','Other Career','other','0','0') RETURNING id"
        ).fetchone()[0]
        for uid in range(100, 120):
            owner, image = _add_hold(conn, other, uid, "Rival Kept")
    with portrait_io(monkeypatch, standard.root) as calls:
        page = client.get(ADVANCED)
        partial = client.get(HOLDS, params={"page": "9" * 5000})
        last = client.get(HOLDS, params={"page": 100}, headers=JSON_HEADERS)
        scoped = client.get(HOLDS, params={"scope": "active_career"}, headers=JSON_HEADERS)
    assert [c for c in calls if "/thumb-cache" not in c[1].as_posix()] == []
    assert page.status_code == partial.status_code == last.status_code == scoped.status_code == 200
    assert partial.headers["cache-control"] == last.headers["cache-control"] == "no-store"
    assert "<details data-hold-details>" in page.text
    assert 'data-hold-src="/pictures/' in page.text
    assert "Previous identity" in partial.text and "Other Career" in partial.text
    assert "2 / 2" in partial.text
    assert last.json()["page"] == 2 and last.json()["held_people"] == 21
    assert f'name="owner" value="{owner}"' in last.json()["html"]
    assert f'data-hold-src="/pictures/{image}?size=96"' in last.json()["html"]
    assert scoped.json()["page"] == 1 and scoped.json()["scope"] == "active_career"
    assert f'name="career_id" value="{active}"' in scoped.json()["html"]
    response = client.post(
        HOLD, data={"owner": owner, "choice": "album", "page": 2}, headers=JSON_HEADERS
    )
    assert response.status_code == 200
    result = response.json()
    assert result["ok"] and result["page"] == 1 and result["held_people"] == 20
    assert f'name="owner" value="{owner}"' not in result["html"]


def test_bulk_hold_requires_consent_and_current_career(
    standard: History, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kitshot.persistence import retention_events

    conn, client = standard.conn, standard.client
    active = conn.execute("SELECT id FROM careers").fetchone()[0]
    with db.transaction(conn):
        conn.execute("UPDATE images SET legacy_hold=1 WHERE id=?", (standard.ids[0],))
        reconcile_retention(conn, standard.owner, changed=[standard.ids[0]])
        other = conn.execute(
            "INSERT INTO careers(key,display_name,fingerprint,created_at,updated_at)"
            " VALUES('other','Other Career','other','0','0') RETURNING id"
        ).fetchone()[0]
        _, image = _add_hold(conn, other, 777, "Other Person")

    wakes = []
    monkeypatch.setattr(retention_events, "_wake_database", lambda path: wakes.append(path))
    fields = {
        "choice": "album",
        "scope": "active_career",
        "career_id": str(active),
        "confirmed": "yes",
    }
    for change in (
        {"confirmed": ""},
        {"choice": "bad"},
        {"scope": "bad"},
        {"scope": ""},
        {"career_id": ""},
        {"career_id": "bad"},
        {"career_id": str(other)},
        {"people": "99"},
    ):
        response = client.post(BULK, data=fields | change, headers=JSON_HEADERS)
        assert response.status_code in (400, 409)
        assert not response.json()["ok"]
    assert client.post(BULK, data=fields, headers={"X-CSRF-Token": "bad"}).status_code == 403
    assert (
        client.post(BULK, data=fields, headers={"Origin": "https://example.com"}).status_code == 403
    )
    assert client.get(HOLDS, headers={"X-CSRF-Token": "bad"}).status_code == 403
    assert client.get(HOLDS, headers={"Host": "example.com"}).status_code == 403
    assert client.get(HOLDS, headers={"Origin": "https://example.com"}).status_code == 403
    assert client.get(HOLDS, params={"scope": "bogus"}).status_code == 400
    assert cleanup_status(conn, 0).held_people == 2 and wakes == []
    response = client.post(BULK, data=fields, headers=JSON_HEADERS)
    assert response.status_code == 200
    result = response.json()
    assert (result["resolved_people"], result["album_people"], result["released_versions"]) == (
        1,
        1,
        1,
    )
    assert result["held_people"] == 1 and len(wakes) == 1
    assert conn.execute("SELECT legacy_hold FROM images WHERE id=?", (image,)).fetchone()[0] == 1
    response = client.post(
        BULK,
        data={
            "choice": "standard",
            "scope": "all",
            "confirmed": "yes",
            "next": "https://example.com/",
        },
    )
    assert response.status_code == 303 and message(response)[0] == "msg"
    assert cleanup_status(conn, 0).held_people == 0 and len(wakes) == 2


def test_held_history_browser_script() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is needed to exercise browser JavaScript")
    run_quiet(
        [
            node,
            Path(__file__).with_name("portrait_holds.cjs"),
            ROOT / "src/kitshot/web/static/app-settings.js",
        ],
        check=True,
        timeout=15,
    )


def test_held_markup_uses_snapshot_and_defers_thumbnails(conn) -> None:
    career = conn.execute(
        "INSERT INTO careers(key,display_name,fingerprint,created_at,updated_at)"
        " VALUES('sample','Sample Career','sample','0','0') RETURNING id"
    ).fetchone()[0]
    owner, image = _add_hold(conn, career, 42, "Sample Person")
    status = cleanup_status(conn, 0)
    t = Translator("en")
    markup = (
        create_templates()
        .get_template("_portrait_storage.html")
        .render(t=HtmlText(t), tr=t, portrait_storage=status, csrf_token="test-token")
    )
    assert "<details data-hold-details>" in markup
    assert f'name="owner" value="{owner}"' in markup
    assert f'name="career_id" value="{career}"' in markup
    assert f'data-hold-src="/pictures/{image}?size=96"' in markup
    assert "Sample Career" in markup and "Previous identity" in markup
    assert 'name="confirmed" value="yes" required' in markup
    assert "People: 1 · Versions: 1" in markup and "fresh 30-day grace period" in markup
