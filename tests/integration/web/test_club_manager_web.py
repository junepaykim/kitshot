"""My Club manager cards for opted-out staff, guarded updates and exact pack downloads."""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass, replace
from html import unescape
from io import BytesIO
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

import pytest
from factories import player, snapshot, staff_member
from PIL import Image
from support.web import KOREAN_WINDOWS, client_for, form_token

from kitshot.core.job_records import Career
from kitshot.i18n import Translator
from kitshot.persistence import db, portrait_locks, publication
from kitshot.persistence.settings import Settings, load_settings, set_overrides
from kitshot.pipeline import manager_portrait as manager
from kitshot.pipeline import publish
from kitshot.pipeline.custom_portraits import set_portrait
from kitshot.pipeline.sync import run_sync
from kitshot.web import live, queries
from kitshot.web.context import AppContext
from kitshot.web.presentation import create_templates, text_context

UID = 3401
OTHER = 3402
NAME = "김 감독"
CLUB = "/club?tab=loans&q=absent&status=queued&page=2"
JSON = {"Accept": "application/json"}


@dataclass
class World:
    conn: sqlite3.Connection
    settings: Settings
    career: Career
    config: Path

    def image(self, version, *, current=False, held=None, passed=True):
        master = Path("masters") / self.career.key / str(UID) / f"v{version:03}.png"
        path = self.settings.paths.data_dir / master
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (12, 16), (24, version, 80)).save(path)
        return self.conn.execute(
            "INSERT INTO images (career_id,unique_id,version,reason,group_name,model,prompt,"
            "negative_prompt,seed,master_path,check_result,is_current,created_at,held)"
            " VALUES (?,?,?,'redraw','a','model','','',42,?,?,?,'today',?) RETURNING id",
            (
                self.career.id,
                UID,
                version,
                str(master),
                '{"passed":true}' if passed else '{"passed":false}',
                current,
                held,
            ),
        ).fetchone()[0]

    def publish(self, image):
        manager.publish(self.conn, self.career.id, UID, image, self.settings)
        state = manager.publication_state(self.conn, self.settings, self.career, UID)
        assert state.state == "published"
        return self.settings.paths.fm_user_dir / state.relative_path


@pytest.fixture
def world(config_file):
    path = load_settings(defaults_path=config_file).paths.db_path
    with closing(db.connect(path)) as conn:
        settings = set_overrides(
            conn, {"staff.enabled": False, "staff.include_human_manager": False}, config_file
        )
        career = run_sync(
            conn,
            snapshot(
                [player(1001)],
                staff=[
                    staff_member(UID, name=NAME, human=True),
                    staff_member(OTHER, name="Alex Lee", human=True),
                ],
            ),
            settings,
            save_file="career.fm",
        ).career
        yield World(conn, settings, career, config_file)


@pytest.fixture
def client(world):
    client = client_for(world.config, world.settings.paths.db_path, token_path=None)
    try:
        yield client
    finally:
        client.close()


def card(page: str, uid: int = UID) -> str:
    match = re.search(rf'<section [^>]*id="club-manager-{uid}"[^>]*>.*?</section>', page, re.DOTALL)
    assert match is not None
    return match[0]


def test_cards_above_filtered_roster_and_empty_after_resync(world, client):
    page = client.get(CLUB).text
    first = card(page)
    assert NAME in first and "No portrait yet" in first and "Generate manager portrait" in first
    assert "Alex Lee" in card(page, OTHER)
    assert page.index("<h1>") < page.index(first) < page.index('class="card club-header"')
    assert 'data-topic="manager" data-rev="' in page
    assert page.count('id="portrait-editor"') == 1
    policy = re.search(r'<form [^>]*action="/club/policy".*?</form>', first, re.DOTALL)[0]
    assert set(re.findall(r'name="original\.([^"]+)"', policy)) == {"staff.include_human_manager"}
    assert 'name="next" value="' + CLUB.replace("&", "&amp;") + '"' in policy
    assert (
        client.get("/club?tab=staff").text.count('name="original.staff.include_human_manager"') == 3
    )
    part = client.get("/club/manager/part", params={"next": CLUB}).text
    assert card(part) == first and "club-roster" not in part
    ko = card(client.get(CLUB, headers=KOREAN_WINDOWS).text)
    assert "내 감독" in ko and "감독 그림 만들기" in ko
    run_sync(world.conn, snapshot([player(1001)]), world.settings, save_file="career.fm")
    none = client.get(CLUB).text
    assert "The latest sync found no manager of yours." in none
    assert "data-manager-action" not in none


@pytest.mark.parametrize("script", [False, True], ids=["form", "json"])
def test_all_six_actions_and_retry_without_another_job(world, client, script):
    token = form_token(client, "/club")
    headers = {**JSON, "X-CSRF-Token": token} if script else {}
    fields = {"career_id": world.career.id, "next": CLUB}
    if not script:
        fields["csrf_token"] = token

    def post(action, **selection):
        response = client.post(
            f"/club/manager/{UID}/{action}", data=fields | selection, headers=headers
        )
        if script:
            assert response.status_code == 200, response.text
            body = response.json()
            assert body["ok"] and body["message"]
            if action in {"choose", "publish"}:
                assert body["message"].endswith(Translator("en")("msg.reload_hint"))
            return card(body["card_html"])
        assert response.status_code == 303
        target = response.headers["location"]
        assert target.startswith(CLUB + "&msg=")
        if action in {"choose", "publish"}:
            assert parse_qs(urlsplit(target).query)["msg"][0].endswith(
                Translator("en")("msg.reload_hint")
            )
        return card(client.get(target).text)

    world.conn.execute("UPDATE players SET pin='never' WHERE unique_id=?", (UID,))
    assert "No portrait yet" in post("enable")
    assert "Cancel request" in post("generate")
    world.conn.execute("UPDATE jobs SET status='done' WHERE unique_id=?", (UID,))
    earlier = world.image(1, held="locked")
    current = world.image(2, current=True)
    assert "Kept" in post("keep", image_id=current)
    assert portrait_locks.image_id(world.conn, world.career.id, UID) == current
    assert "Keep this portrait" in post("unlock")
    chosen = post("choose", image_id=earlier, expected_image_id=current)
    assert f"/pictures/{earlier}?size=384" in chosen and "Applied to FM27" in chosen
    assert portrait_locks.image_id(world.conn, world.career.id, UID) == earlier
    state = manager.publication_state(world.conn, world.settings, world.career, UID)
    (world.settings.paths.fm_user_dir / state.relative_path).unlink()
    assert "Needs applying again" in card(client.get(CLUB).text)

    def jobs():
        return list(map(tuple, world.conn.execute("SELECT * FROM jobs ORDER BY id")))

    before = jobs()
    repaired = post("publish", expected_image_id=earlier)
    assert "Save PNG" in repaired and jobs() == before
    assert world.conn.execute("SELECT id FROM images WHERE is_current").fetchone()[0] == earlier


@pytest.mark.parametrize("action", ["generate", "enable", "keep", "unlock", "choose", "publish"])
def test_manager_action_guards_and_safe_redirects(world, client, action):
    url = f"/club/manager/{UID}/{action}"
    fields = {"career_id": world.career.id, "image_id": 88, "expected_image_id": 88}
    assert client.post(url, data=fields, headers=JSON).status_code == 403
    token = form_token(client, "/club")
    headers = {**JSON, "X-CSRF-Token": token}
    for endpoint, data, status, code in (
        (url, fields | {"career_id": "99"}, 409, "career_changed"),
        (f"/club/manager/1001/{action}", fields, 400, "not_manager"),
    ):
        reply = client.post(endpoint, data=data, headers=headers)
        assert reply.status_code == status and reply.json()["code"] == code
        assert reply.json()["ok"] is False
    reply = client.post(
        url, data=fields | {"csrf_token": token, "career_id": "99", "next": "//elsewhere"}
    )
    assert reply.status_code == 303 and reply.headers["location"].startswith("/club?err=")


@pytest.mark.parametrize("action", ["keep", "choose", "publish"])
def test_stale_image_returns_current_card(world, client, action):
    old = world.image(1)
    current = world.image(2, current=True)
    reply = client.post(
        f"/club/manager/{UID}/{action}",
        headers=JSON,
        data={
            "career_id": world.career.id,
            "image_id": old,
            "expected_image_id": old,
            "csrf_token": form_token(client, "/club"),
        },
    )
    assert reply.status_code == 400 and reply.json()["code"] == "picture_changed"
    assert f"/pictures/{current}?size=384" in card(reply.json()["card_html"])


def test_history_then_never_then_custom_selection(world, client):
    old = world.image(1)
    held = world.image(3, held="locked")
    bad = world.image(4, passed=False)
    page = card(client.get(CLUB).text)
    assert "No portrait in use" in page and "Choose from history" in page
    assert page.index(f"/pictures/{held}?size=96") < page.index(f"/pictures/{old}?size=96")
    assert f"/pictures/{bad}" not in page and ">New<" in page
    assert 'name="expected_image_id" value=""' in page
    world.conn.execute("UPDATE players SET pin='never' WHERE unique_id=?", (UID,))
    pinned = card(client.get(CLUB).text)
    assert "Never draw is on" in pinned and "Enable manager portraits" in pinned
    assert f"/pictures/{held}?size=96" in pinned
    world.conn.execute("UPDATE players SET pin=NULL WHERE unique_id=?", (UID,))
    ai = world.image(5, current=True)
    data = BytesIO()
    Image.new("RGB", (16, 16), "orange").save(data, "PNG")
    set_portrait(world.conn, world.settings, world.career.id, UID, data.getvalue())
    world.conn.execute("UPDATE custom_portraits SET published=0")
    page = card(client.get(CLUB).text)
    custom = f"/custom-portraits/{UID}/image?career_id={world.career.id}"
    assert f'src="{custom}"' in page and f"/pictures/{ai}?size=384" not in page
    assert 'data-locked="true"' in page and "data-change-portrait" in page
    assert "Not in FM27 yet" in page and "Settings → Reload Skin" in page
    digest = re.search(r'name="custom_digest" value="([^"]+)"', page)[1]
    headers = {**JSON, "X-CSRF-Token": form_token(client, "/club")}
    endpoint = f"/club/manager/{UID}/publish"
    fields = {"career_id": world.career.id}
    stale = client.post(endpoint, headers=headers, data=fields | {"expected_image_id": ai})
    assert stale.status_code == 400 and stale.json()["code"] == "picture_changed"
    success = client.post(endpoint, headers=headers, data=fields | {"custom_digest": digest})
    assert "Applied to FM27" in card(success.json()["card_html"])
    state = manager.publication_state(world.conn, world.settings, world.career, UID)
    assert (
        client.get(f"/club/manager/{UID}/portrait.png", params=fields).content
        == (world.settings.paths.fm_user_dir / state.relative_path).read_bytes()
    )


def test_save_png_requires_verified_pack_manager_and_career(world, client, tmp_path, monkeypatch):
    url = f"/club/manager/{UID}/portrait.png"
    query = {"career_id": str(world.career.id)}
    image = world.image(1, current=True)
    assert client.get(url, params=query).status_code == 404
    path = world.publish(image)
    saved = client.get(url, params=query)
    assert saved.status_code == 200 and saved.content == path.read_bytes()
    assert saved.headers["content-type"] == "image/png"
    assert saved.headers["content-disposition"] == (
        f"attachment; filename=\"manager-{UID}.png\"; filename*=UTF-8''{quote(NAME)}-{UID}.png"
    )
    assert client.get(url, params={"career_id": 999}).status_code == 404
    assert client.get(url).status_code == 404
    assert client.get("/club/manager/1001/portrait.png", params=query).status_code == 404
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"private")
    state = manager.PortraitPublication("published", image, outside)
    with monkeypatch.context() as patch:
        patch.setattr(manager, "publication_state", lambda *args: state)
        assert client.get(url, params=query).status_code == 404
    path.with_name("config.xml").unlink()
    assert client.get(url, params=query).status_code == 404
    assert not path.with_name("config.xml").exists()


def test_publish_failure_wakes_recovery(world, client, monkeypatch):
    from unittest.mock import Mock

    from kitshot.web.dependencies import AppDependencies

    image = world.image(1, current=True)
    wake = Mock()
    monkeypatch.setattr(AppDependencies, "wake_publication", wake)

    def fail(*args, **kwargs):
        raise publish.PublishError("disk full")

    monkeypatch.setattr(publish, "publish_pack", fail)
    reply = client.post(
        f"/club/manager/{UID}/publish",
        headers=JSON,
        data={
            "csrf_token": form_token(client, "/club"),
            "career_id": world.career.id,
            "expected_image_id": image,
        },
    )
    assert reply.status_code == 500 and reply.json()["code"] == "publish_failed"
    wake.assert_called_once()


def test_person_return_path_survives_action(world, client):
    link = re.search(rf'href="(/players/{UID}\?[^"]+)"', card(client.get(CLUB).text))[1]
    target = unescape(link)
    page = client.get(target).text
    assert f'href="{CLUB.replace("&", "&amp;")}">← My Club' in page
    for form in re.findall(rf'<form [^>]*action="/players/{UID}/[^"]+".*?</form>', page, re.DOTALL):
        assert f'name="next" value="{link}"' in form
    response = client.post(
        f"/players/{UID}/pin",
        data={
            "career_id": world.career.id,
            "csrf_token": form_token(client, "/club"),
            "pin": "never",
            "next": target,
        },
    )
    assert response.status_code == 303
    assert parse_qs(urlsplit(response.headers["location"]).query)["back"] == [CLUB]
    for back in ("https://example.com", "//example.com", "/players", ""):
        page = client.get(f"/players/{UID}", params={"back": back}).text
        assert "← My Club" not in page


def test_live_revision_tracks_queue_drawing_completion_and_publication(world):
    """Exercise the fragment and its event fingerprint even without an HTTP loop."""
    ctx = AppContext(world.settings.paths.db_path, world.config)
    conn, career = world.conn, world.career
    template = create_templates().get_template("_club_manager.html")

    def render(settings):
        cards = queries.manager_cards(conn, career, settings, uid=UID)
        return template.render(
            **text_context(Translator("en"), settings),
            managers=cards,
            career=career,
            values=settings.values,
            here=CLUB,
            csrf_token="fixture",
        )

    def revision():
        return live.snapshot(ctx, conn)["manager"]["rev"]

    revisions = [revision()]
    conn.execute("UPDATE sync_runs SET finished_at='later'")
    conn.execute("UPDATE players SET pin='never' WHERE unique_id=1001")
    assert revision() == revisions[0]
    manager.generate(conn, career.id, UID, world.settings)
    assert "queued:" in render(world.settings)
    revisions.append(revision())
    conn.execute("UPDATE jobs SET status='running' WHERE unique_id=?", (UID,))
    assert "generating" in render(world.settings)
    revisions.append(revision())
    conn.execute("UPDATE jobs SET status='done' WHERE unique_id=?", (UID,))
    image = world.image(1, current=True)
    assert "Not in FM27 yet" in render(world.settings)
    revisions.append(revision())
    world.publish(image)
    revisions.append(revision())
    assert len(set(revisions)) == len(revisions)
    assert "Applied to FM27" in render(world.settings)
    no_folder = replace(world.settings, paths=replace(world.settings.paths, fm_user_dir=None))
    assert 'href="/settings/basic#folders"' in render(no_folder)


def test_manager_revision_tracks_selection_history_and_pending_pack(world):
    conn, career_id = world.conn, world.career.id

    def revision():
        return live.manager_revision(conn, career_id)

    image = world.image(1, current=True)
    publication.finish(conn)
    initial = revision()
    publication.mark_pending(conn)
    assert revision() != initial
    publication.finish(conn)
    assert revision() == initial
    revisions = [initial]
    portrait_locks.set_lock(conn, career_id, UID, image)
    revisions.append(revision())
    history = world.image(2)
    revisions.append(revision())
    conn.execute("UPDATE images SET held='locked' WHERE id=?", (history,))
    revisions.append(revision())
    conn.execute("UPDATE players SET pin='never' WHERE unique_id=?", (OTHER,))
    revisions.append(revision())
    assert len(set(revisions)) == len(revisions)
