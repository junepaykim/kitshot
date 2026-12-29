"""My manager page for opted-out staff, guarded updates and exact pack downloads."""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass, replace
from html import unescape
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, quote, urlsplit

import pytest
from factories import player, snapshot, staff_member
from PIL import Image
from support.web import KOREAN_WINDOWS, client_for, form_token

from kitshot.core.job_records import Career
from kitshot.core.manager_studio import StudioSettings
from kitshot.core.traits import sample_sheet
from kitshot.i18n import Translator
from kitshot.persistence import club_queries, db, portrait_locks, publication
from kitshot.persistence.settings import Settings, load_settings, set_overrides
from kitshot.persistence.sheet_store import select_sheet, store_sheet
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
PAGE = f"/manager?uid={UID}"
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
            "negative_prompt,seed,master_path,check_result,is_current,created_at,held,applied_at)"
            " VALUES (?,?,?,'redraw','a','model','','',42,?,?,?,'today',?,?) RETURNING id",
            (
                self.career.id,
                UID,
                version,
                str(master),
                '{"passed":true}' if passed else '{"passed":false}',
                current,
                held,
                "2026-01-01" if current or (not held and passed) else None,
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


def upload_bytes(fmt, colour):
    out = BytesIO()
    Image.new("RGB", (32, 16), colour).save(out, fmt)
    return out.getvalue()


@pytest.mark.parametrize(("fmt", "extension"), [("PNG", "png"), ("JPEG", "jpg"), ("WEBP", "webp")])
def test_import_publishes_shaped_png_and_reverts_to_exact_previous(world, client, fmt, extension):
    world.settings = settings = set_overrides(
        world.conn, {"picture.aspect": "3:4", "groups.a.published_long_edge": 256}, world.config
    )
    previous = world.image(1, current=True)
    previous_bytes = world.publish(previous).read_bytes()
    headers = {**JSON, "X-CSRF-Token": form_token(client, PAGE)}
    base = f"/manager/{UID}"
    key = {"career_id": world.career.id}
    reply = client.post(
        base + "/import-portrait",
        data={**key, "expected_image_id": previous},
        headers=headers,
        files={"image": (f"photo.{extension}", upload_bytes(fmt, "red"))},
    )
    assert reply.status_code == 200, reply.text
    assert reply.json()["ok"] and f"/pictures/{previous}?size=96" in reply.json()["card_html"]
    state = manager.publication_state(world.conn, settings, world.career, UID)
    assert state.state == "published" and isinstance(state.selection, str)
    png = (settings.paths.fm_user_dir / state.relative_path).read_bytes()
    with Image.open(BytesIO(png)) as exported:
        assert exported.format == "PNG" and exported.size == (192, 256)
        assert exported.getpixel((96, 128))[0] > 240
    assert client.get(base + "/portrait.png", params=key).content == png
    restored = client.post(
        base + "/revert", data={**key, "custom_digest": state.selection}, headers=headers
    )
    assert restored.status_code == 200, restored.text
    assert client.get(base + "/portrait.png", params=key).content == previous_bytes
    old_upload = f"{base}/imports/{state.selection}.png"
    assert old_upload in restored.json()["card_html"]
    assert client.get(old_upload, params=key).content == png
    assert client.get(old_upload, params={"career_id": 999}).status_code == 404
    assert client.get(old_upload.replace(str(UID), str(OTHER), 1), params=key).status_code == 404
    restored_upload = client.post(
        base + "/choose",
        data={**key, "expected_image_id": previous, "image_digest": state.selection},
        headers=headers,
    )
    assert restored_upload.status_code == 200, restored_upload.text
    assert client.get(base + "/portrait.png", params=key).content == png


def test_import_replaces_existing_upload_and_rejects_stale_or_invalid_files(world, client):
    key = {"career_id": world.career.id}
    base = f"/manager/{UID}"
    headers = {**JSON, "X-CSRF-Token": form_token(client, PAGE)}

    def upload(data, *, fields=key, uid=UID, expected="", auth=headers):
        select = {"custom_digest": expected} if expected else {"expected_image_id": ""}
        return client.post(
            f"/manager/{uid}/import-portrait",
            data=fields | select,
            headers=auth,
            files={"image": ("photo.png", data, "image/png")},
        )

    png = upload_bytes("PNG", "green")
    assert upload(png, auth=JSON).status_code == 403
    assert upload(png, uid=1001).json()["code"] == "not_manager"
    assert upload(png, fields={"career_id": 999}).json()["code"] == "career_changed"
    assert upload(upload_bytes("GIF", "blue")).json()["code"] == "invalid_image"
    assert upload(b"not a PNG").json()["code"] == "invalid_image"
    first = upload(png)
    assert first.status_code == 200, first.text
    first_png = client.get(base + "/portrait.png", params=key).content
    first_digest = manager.publication_state(
        world.conn, world.settings, world.career, UID
    ).selection
    assert upload(png).json()["code"] == "picture_changed"
    assert upload(png, expected=first_digest).status_code == 200
    assert not club_queries.applied_history(
        world.conn, world.career.id, UID, world.settings.paths.data_dir
    )
    second = upload(upload_bytes("PNG", "blue"), expected=first_digest)
    assert second.status_code == 200, second.text
    second_digest = manager.publication_state(
        world.conn, world.settings, world.career, UID
    ).selection
    assert second_digest != first_digest
    stale = client.post(
        base + "/revert", data=key | {"custom_digest": first_digest}, headers=headers
    )
    assert stale.json()["code"] == "picture_changed"
    restored = client.post(
        base + "/revert", data=key | {"custom_digest": second_digest}, headers=headers
    )
    assert restored.status_code == 200, restored.text
    assert client.get(base + "/portrait.png", params=key).content == first_png


def test_manager_import_retries_publication_without_losing_previous(world, client, monkeypatch):
    from kitshot.pipeline import custom_portraits

    previous = world.image(1, current=True)
    world.publish(previous)
    base = f"/manager/{UID}"
    fields = {"career_id": world.career.id, "expected_image_id": previous}
    token = form_token(client, PAGE)
    upload = {"image": ("manager.png", upload_bytes("PNG", "teal"))}
    with monkeypatch.context() as patch:
        patch.setattr(custom_portraits, "MAX_MULTIPART_BYTES", 32)
        too_large = client.post(
            base + "/import-portrait",
            data=fields,
            files=upload,
            headers={**JSON, "X-CSRF-Token": token},
        )
        assert too_large.status_code == 413 and too_large.json()["code"] == "too_large"
        assert (
            manager.publication_state(world.conn, world.settings, world.career, UID).selection
            == previous
        )

    def disk_full(*args, **kwargs):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(publish, "publish_pack", disk_full)
        response = client.post(
            base + "/import-portrait",
            data=fields | {"csrf_token": token},
            files=upload,
            headers=JSON,
        )
    assert response.status_code == 500 and response.json()["code"] == "publish_failed"
    assert_card_identity(response.json(), world)
    assert publication.pending(world.conn)
    pending = manager.publication_state(world.conn, world.settings, world.career, UID)
    assert pending.state == "pending"
    publish.publish_active(world.conn, world.settings)
    assert (
        manager.publication_state(world.conn, world.settings, world.career, UID).state
        == "published"
    )
    reverted = client.post(
        base + "/revert",
        data={
            "career_id": world.career.id,
            "custom_digest": pending.selection,
            "csrf_token": token,
        },
        headers=JSON,
    )
    assert reverted.status_code == 200
    assert (
        manager.publication_state(world.conn, world.settings, world.career, UID).selection
        == previous
    )


def test_import_reencodes_if_portrait_dimensions_change_during_decode(world, client, monkeypatch):
    from kitshot.pipeline import custom_portraits

    normalize = custom_portraits.normalize_picture
    sizes = []

    def resize(data, *, manager_shape):
        sizes.append(manager_shape)
        if len(sizes) == 1:
            set_overrides(
                world.conn,
                {"picture.aspect": "3:4", "groups.a.published_long_edge": 256},
                world.config,
            )
        return normalize(data, manager_shape=manager_shape)

    monkeypatch.setattr(custom_portraits, "normalize_picture", resize)
    fields = {"career_id": world.career.id, "expected_image_id": ""}
    base = f"/manager/{UID}"
    reply = client.post(
        base + "/import-portrait",
        data=fields,
        headers={**JSON, "X-CSRF-Token": form_token(client, PAGE)},
        files={"image": ("manager.png", upload_bytes("PNG", "white"))},
    )
    assert reply.status_code == 200
    assert len(sizes) == 2 and sizes[0] != sizes[1]
    with Image.open(BytesIO(client.get(base + "/portrait.png", params=fields).content)) as picture:
        assert picture.size == (192, 256)


def test_import_rechecks_career_after_waiting_for_publish_lock(world, client, monkeypatch):
    from contextlib import contextmanager

    lock = publish.publish_lock

    @contextmanager
    def switch_save(data_dir):
        world.conn.execute(
            "INSERT INTO careers (key,display_name,fingerprint,created_at,updated_at,last_save_mtime)"
            " VALUES ('new','New','[]','now','now',9999999999)"
        )
        with lock(data_dir):
            yield

    monkeypatch.setattr(publish, "publish_lock", switch_save)
    reply = client.post(
        f"/manager/{UID}/import-portrait",
        data={"career_id": world.career.id, "expected_image_id": ""},
        headers={**JSON, "X-CSRF-Token": form_token(client, PAGE)},
        files={"image": ("manager.png", upload_bytes("PNG", "red"))},
    )
    assert reply.status_code == 409 and reply.json()["code"] == "career_changed"
    assert reply.json()["card_html"] is None and "manager_rev" not in reply.json()
    assert publication.pending(world.conn)
    row = world.conn.execute("SELECT career_id, published FROM custom_portraits").fetchone()
    assert tuple(row) == (world.career.id, 0)
    assert not list(world.settings.paths.fm_user_dir.rglob("*.png"))


def card(page: str, uid: int = UID) -> str:
    match = re.search(
        rf'<section [^>]*id="manager-current"[^>]*data-manager-uid="{uid}"[^>]*>.*?</section>',
        page,
        re.DOTALL,
    )
    assert match is not None
    assert 'tabindex="-1"' in match[0].split(">", 1)[0]
    return match[0]


def assert_card_identity(body, world):
    assert (body["career_id"], body["manager_uid"], body["manager_rev"]) == (
        world.career.id,
        UID,
        live.manager_revision(world.conn, world.career.id),
    )
    assert f'data-career="{world.career.id}"' in card(body["card_html"], UID)


def test_action_revision_and_card_share_the_post_action_snapshot(world, client, monkeypatch):
    token = form_token(client, "/club")
    original = live.manager_revision
    expected = []

    def concurrent_edit(conn, career_id):
        expected.append(original(world.conn, career_id))
        world.conn.execute("UPDATE players SET name='Concurrent rename' WHERE unique_id=?", (UID,))
        return original(conn, career_id)

    monkeypatch.setattr(live, "manager_revision", concurrent_edit)
    response = client.post(
        f"/manager/{UID}/enable",
        data={"career_id": world.career.id, "csrf_token": token},
        headers=JSON,
    )
    assert response.status_code == 200
    body = response.json()
    assert body["manager_rev"] == expected[0] != original(world.conn, world.career.id)
    assert NAME in card(body["card_html"]) and "Concurrent rename" not in body["card_html"]
    missing = client.post(
        "/manager/1001/enable",
        data={"career_id": world.career.id, "csrf_token": token},
        headers=JSON,
    )
    assert missing.status_code == 400 and missing.json()["card_html"] is None
    assert "manager_rev" not in missing.json()


def test_page_selects_manager_and_moves_card_out_of_club(world, client):
    page = client.get(PAGE).text
    first = card(page)
    assert NAME in first and "No portrait yet" in first and "Generate manager portrait" in first
    assert re.search(
        rf'<h2><a href="/players/{UID}">{NAME}</a></h2>\s*<p [^>]*manager-metadata[^>]*>',
        first,
    )
    assert first.index("manager-metadata") < first.index("data-club-policy")
    assert "Alex Lee" in card(client.get("/manager").text, OTHER)
    club = client.get("/club").text
    assert 'href="/manager" class=""' in club and 'href="/club" class="on"' in club
    assert 'href="/manager" class="on"' in page and 'href="/club" class=""' in page
    assert 'id="manager-current"' not in club and 'data-topic="manager"' not in club
    assert page.count('id="portrait-editor"') == 1
    fields = {"uid": UID, "career_id": world.career.id}
    response = client.get("/manager/part", params=fields)
    assert response.headers["X-Manager-Revision"] == live.manager_revision(
        world.conn, world.career.id
    )
    part = response.text
    assert (
        card(part) == first
        and 'id="manager-pictures"' in part
        and 'id="manager-studio"' not in part
    )
    assert client.get("/manager/part", params=fields | {"career_id": 99}).text == ""
    assert client.get("/manager/part", params=fields | {"uid": 1001}).text == ""
    assert "감독 그림 만들기" in client.get(PAGE, headers=KOREAN_WINDOWS).text
    world.conn.execute("UPDATE players SET present=0 WHERE unique_id=?", (OTHER,))
    assert NAME in card(client.get("/manager").text)
    run_sync(world.conn, snapshot([player(1001)]), world.settings, save_file="career.fm")
    assert "The latest sync found no manager of yours." in client.get("/manager").text


def test_page_before_first_career(config_file):
    settings = load_settings(defaults_path=config_file)
    with client_for(config_file, settings.paths.db_path, token_path=None) as client:
        assert "The latest sync found no manager of yours." in client.get("/manager").text


@pytest.mark.parametrize("script", [False, True], ids=["form", "json"])
def test_actions_and_retry_without_another_job(world, client, script):
    token = form_token(client, "/club")
    headers = {**JSON, "X-CSRF-Token": token} if script else {}
    fields = {"career_id": world.career.id, "next": PAGE}
    if not script:
        fields["csrf_token"] = token

    def post(action, **selection):
        response = client.post(f"/manager/{UID}/{action}", data=fields | selection, headers=headers)
        if script:
            assert response.status_code == 200, response.text
            body = response.json()
            assert body["ok"] and body["message"]
            assert_card_identity(body, world)
            if action in {"choose", "publish", "revert"}:
                assert body["message"].endswith(Translator("en")("msg.reload_hint"))
            return card(body["card_html"])
        assert response.status_code == 303
        target = response.headers["location"]
        assert target.startswith(PAGE + "&msg=")
        if action in {"choose", "publish", "revert"}:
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

    def assert_lock(html, *, locked):
        assert html.count("data-manager-lock") == 1
        assert ("data-portrait-locked" in html) == locked
        assert "manager-file-actions" in html and "manager-state-actions" in html
        assert f'data-tip="{Translator("en")("manager.lock_tip")}"' in html
        if locked:
            assert f'action="/manager/{UID}/unlock"' in html and "Locked</button>" in html
        else:
            assert f'action="/manager/{UID}/keep"' in html and "Lock this picture</button>" in html

    assert_lock(post("keep", image_id=current), locked=True)
    assert portrait_locks.image_id(world.conn, world.career.id, UID) == current
    assert_lock(post("unlock"), locked=False)
    assert portrait_locks.image_id(world.conn, world.career.id, UID) is None
    assert_lock(post("keep", image_id=current), locked=True)
    chosen = post("choose", image_id=earlier, expected_image_id=current)
    assert f"/pictures/{earlier}?size=384" in chosen and "Applied to FM27" in chosen
    assert portrait_locks.image_id(world.conn, world.career.id, UID) == earlier
    state = manager.publication_state(world.conn, world.settings, world.career, UID)
    (world.settings.paths.fm_user_dir / state.relative_path).unlink()
    assert "Needs applying again" in card(client.get(PAGE).text)

    def jobs():
        return list(map(tuple, world.conn.execute("SELECT * FROM jobs ORDER BY id")))

    before = jobs()
    repaired = post("publish", expected_image_id=earlier)
    assert "Save PNG" in repaired and jobs() == before
    assert world.conn.execute("SELECT id FROM images WHERE is_current").fetchone()[0] == earlier
    reverted = post("revert", expected_image_id=earlier)
    assert f"/pictures/{current}?size=384" in reverted


@pytest.mark.parametrize(
    "action",
    ["generate", "enable", "keep", "unlock", "choose", "publish", "draw", "choose_draft", "revert"],
)
def test_manager_action_guards_and_safe_redirects(world, client, action):
    url = f"/manager/{UID}/{action}"
    fields = {
        "career_id": world.career.id,
        "image_id": 88,
        "expected_image_id": 88,
        "attempt": 0,
        "index": 0,
        "gender": "man",
    }
    assert client.post(url, data=fields, headers=JSON).status_code == 403
    token = form_token(client, "/club")
    headers = {**JSON, "X-CSRF-Token": token}
    for endpoint, data, status, code in (
        (url, fields | {"career_id": "99"}, 409, "career_changed"),
        (f"/manager/1001/{action}", fields, 400, "not_manager"),
    ):
        reply = client.post(endpoint, data=data, headers=headers)
        assert reply.status_code == status and reply.json()["code"] == code
        assert reply.json()["ok"] is False
    reply = client.post(
        url, data=fields | {"csrf_token": token, "career_id": "99", "next": "//elsewhere"}
    )
    assert reply.status_code == 303 and reply.headers["location"].startswith(PAGE + "&err=")


@pytest.mark.parametrize("action", ["keep", "choose", "publish", "revert"])
def test_stale_image_returns_current_card(world, client, action):
    old = world.image(1)
    current = world.image(2, current=True)
    reply = client.post(
        f"/manager/{UID}/{action}",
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
    assert_card_identity(reply.json(), world)


def test_live_current_portrait_reserves_space_and_history_stays_lazy(world, client):
    world.image(1)
    active = world.image(2, current=True)
    for path in (PAGE, f"/manager/part?uid={UID}&career_id={world.career.id}"):
        html = client.get(path).text
        current = re.findall(r"<img[^>]*data-live-current[^>]*>", html)
        assert len(current) == 1 and f'data-live-current="{active}" decoding="async"' in current[0]
        assert 'loading="lazy"' not in current[0] and "alt=" in current[0]
        thumbs = re.findall(r"<img[^>]*>", html.split('id="manager-history"')[1])
        assert thumbs and all(
            'loading="lazy"' in image for image in thumbs if "/pictures/" in image
        )


def test_history_then_never_then_custom_selection(world, client):
    old = world.image(1)
    held = world.image(3, held="locked")
    bad = world.image(4, passed=False)
    page = client.get(PAGE).text
    assert "No portrait in use" in page and "Applied history (1)" in page
    assert page.index(f"/pictures/{held}?size=96") < page.rindex(f"/pictures/{old}?size=96")
    assert f"/pictures/{bad}" not in page
    history = page.split('id="manager-history"', 1)[1]
    assert re.search(
        rf'<div class="manager-picture">\s*<a href="/pictures/{old}" data-lightbox=.*?</a>\s*'
        rf'<form method="post" action="/manager/{UID}/choose" data-manager-action '
        r'class="manager-picture-action">.*?<button>Apply</button>.*?</form>\s*</div>'
        r'\s*<figcaption><time datetime="2026-01-01">',
        history,
        re.DOTALL,
    )
    assert 'name="expected_image_id" value=""' in history
    world.conn.execute("UPDATE players SET pin='never' WHERE unique_id=?", (UID,))
    pinned = card(client.get(PAGE).text)
    assert "Never draw is on" in pinned and "Enable manager portraits" in pinned
    assert f"/pictures/{held}?size=96" in client.get(PAGE).text
    world.conn.execute("UPDATE players SET pin=NULL WHERE unique_id=?", (UID,))
    ai = world.image(5, current=True)
    generated = card(client.get(PAGE).text)
    assert f'data-live-current="{ai}"' in generated
    data = BytesIO()
    Image.new("RGB", (16, 16), "orange").save(data, "PNG")
    set_portrait(world.conn, world.settings, world.career.id, UID, data.getvalue())
    world.conn.execute("UPDATE custom_portraits SET published=0")
    page = card(client.get(PAGE).text)
    custom = f"/custom-portraits/{UID}/image?career_id={world.career.id}"
    assert f'src="{custom}"' in page and f"/pictures/{ai}?size=384" not in page
    assert 'data-locked="true"' in page and "data-change-portrait" in page
    assert "Not in FM27 yet" in page and "Settings → Reload Skin" in page
    digest = re.search(r'name="custom_digest" value="([^"]+)"', page)[1]
    assert f'data-live-current="{digest}"' in page
    headers = {**JSON, "X-CSRF-Token": form_token(client, "/club")}
    endpoint = f"/manager/{UID}/publish"
    fields = {"career_id": world.career.id}
    stale = client.post(endpoint, headers=headers, data=fields | {"expected_image_id": ai})
    assert stale.status_code == 400 and stale.json()["code"] == "picture_changed"
    success = client.post(endpoint, headers=headers, data=fields | {"custom_digest": digest})
    assert "Applied to FM27" in card(success.json()["card_html"])
    state = manager.publication_state(world.conn, world.settings, world.career, UID)
    assert (
        client.get(f"/manager/{UID}/portrait.png", params=fields).content
        == (world.settings.paths.fm_user_dir / state.relative_path).read_bytes()
    )


def test_save_png_requires_verified_pack_manager_and_career(world, client, tmp_path, monkeypatch):
    url = f"/manager/{UID}/portrait.png"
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
    assert client.get("/manager/1001/portrait.png", params=query).status_code == 404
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
        f"/manager/{UID}/publish",
        headers=JSON,
        data={
            "csrf_token": form_token(client, "/club"),
            "career_id": world.career.id,
            "expected_image_id": image,
        },
    )
    assert reply.status_code == 500 and reply.json()["code"] == "publish_failed"
    wake.assert_called_once()


def test_person_links_to_manager_and_retired_routes_are_gone(world, client):
    assert f'href="{PAGE}"' in client.get(f"/players/{UID}").text
    assert 'href="/manager?uid=1001"' not in client.get("/players/1001").text
    for path in (
        "/club/manager/part",
        f"/club/manager/{UID}/studio",
        f"/club/manager/{UID}/portrait.png",
    ):
        assert client.get(path).status_code in (404, 405)
    token = form_token(client, PAGE)
    for path in (f"/club/manager/{UID}/choose", f"/club/manager/{UID}/studio/look"):
        assert client.post(path, data={"csrf_token": token}).status_code in (404, 405)


def test_live_revision_tracks_queue_drawing_completion_and_publication(world):
    """Exercise the fragment and its event fingerprint even without an HTTP loop."""
    ctx = AppContext(world.settings.paths.db_path, world.config)
    conn, career = world.conn, world.career
    template = create_templates().get_template("_my_manager_cards.html")

    def render(settings):
        cards = queries.manager_cards(conn, career, settings, uid=UID)
        return template.render(
            **text_context(Translator("en"), settings),
            m=cards[0],
            base=f"/manager/{UID}",
            career=career,
            values=settings.values,
            here=PAGE,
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


def test_live_manager_card_sends_updated_appearance_defaults(world, client):
    import json

    from kitshot.core.swatch import sample_hair_swatch

    def defaults(html):
        return json.loads(re.search(r"data-appearance-defaults='([^']+)'", card(html))[1])

    def part():
        return client.get("/manager/part", params={"uid": UID, "career_id": world.career.id}).text

    conn = world.conn
    before = live.manager_revision(conn, world.career.id)
    first = defaults(part())
    assert first == defaults(client.get(PAGE).text)
    conn.execute("UPDATE players SET fm_hair_colour=4 WHERE unique_id=?", (UID,))
    hair = live.manager_revision(conn, world.career.id)
    updated = defaults(part())
    assert hair != before
    assert updated != first and updated == defaults(client.get(PAGE).text)
    ginger = sample_hair_swatch("faithful", 4, world.career.key, UID, 1, fallback_colour="brown")
    assert all(ginger.shade in prompt for prompt in updated.values())
    conn.execute("UPDATE players SET fm_skin_tone=19 WHERE unique_id=?", (UID,))
    assert live.manager_revision(conn, world.career.id) != hair
    assert defaults(part()) == defaults(client.get(PAGE).text) != updated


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


def test_studio_suggestions_follow_palette_until_a_sheet_is_allocated(world, client):
    from kitshot.core.job_records import JobFilter
    from kitshot.persistence import jobs

    conn, career = world.conn, world.career
    path = f"/manager/{UID}"
    form = {"career_id": career.id, "gender": "woman", "csrf_token": form_token(client, PAGE)}

    def suggestion(face):
        reply = client.post(path + "/preview", data=form | {"face": face})
        assert reply.status_code == 200
        preview = reply.json()
        suggested = preview["default_appearance_prompt"]
        assert suggested in preview["assembled_prompt_preview"]
        return suggested

    faithful = suggestion("keep")
    assert "data-auto-appearance" in client.get(PAGE).text
    revision = live.manager_revision(conn, career.id)
    settings = set_overrides(conn, {"style.palette_mode": "free"}, world.config)
    assert live.manager_revision(conn, career.id) != revision
    free = suggestion("keep")
    assert free != faithful
    assert not conn.execute("SELECT 1 FROM traits WHERE unique_id=?", (UID,)).fetchone()

    assert client.post(path + "/draw", data=form, headers=JSON).status_code == 200
    queued = next(j for j in jobs.queued_jobs(conn, career.id, JobFilter()) if j.unique_id == UID)
    job = jobs.claim(conn, career.id, queued)
    _, sheet = jobs.allocate_sheet(
        conn, career, job, settings.body, settings.personality.weight, settings=settings
    )
    assert sheet.palette_mode == "free"
    set_overrides(conn, {"style.palette_mode": "faithful"}, world.config)
    assert suggestion("keep") == free
    assert suggestion("new") != free
    page = client.get(PAGE).text
    assert (
        unescape(
            re.search(r'<textarea [^>]*name="appearance_prompt"[^>]*>(.*?)</textarea>', page)[1]
        )
        == free
    )


@pytest.mark.parametrize("appearance", [None, "", "small freckles"])
def test_realism_studio_defaults_and_preview_preserve_intent(world, client, appearance):
    from kitshot.core.face_structure import resolve_face_realism

    conn, career = world.conn, world.career
    seed = next(
        n
        for n in range(100)
        if resolve_face_realism(n, mode="realistic", appearance_schema=2, photo=True).active
    )
    sheet = replace(
        sample_sheet(career.key, UID, 1, manager=True, palette_mode="faithful"), base_seed=seed
    )
    store_sheet(conn, career.id, UID, 1, sheet)
    select_sheet(conn, career.id, UID, 1)
    club_queries.store_studio(
        conn, career.id, UID, StudioSettings("woman", "a navy coat", appearance)
    )
    set_overrides(conn, {"style.staff_model": "realvis"}, world.config)
    token = form_token(client, PAGE)
    fields = {
        "csrf_token": token,
        "career_id": career.id,
        "gender": "woman",
        "outfit_prompt": "a navy coat",
    }
    if appearance is not None:
        fields["appearance_prompt"] = appearance

    def state(mode):
        page = client.get(PAGE).text
        assert ("data-auto-appearance" in page) == (appearance is None)
        shown = unescape(re.search(r"<pre data-preview-output[^>]*>(.*?)</pre>", page)[1])
        reply = client.post(f"/manager/{UID}/preview", data=fields)
        assert reply.status_code == 200
        assert reply.json()["face_realism"] == mode
        assert reply.json()["assembled_prompt_preview"] == shown
        return shown, live.manager_revision(conn, career.id)

    realistic, before = state("realistic")
    set_overrides(conn, {"style.face_realism": "standard"}, world.config)
    standard, after = state("standard")
    assert before != after
    assert ("Unretouched team ID" in realistic) == (appearance is None)
    assert (realistic != standard) == (appearance is None)
    if appearance is not None:
        assert appearance in standard
    set_overrides(conn, {"style.face_realism": "realistic"}, world.config)
    assert client.post(f"/manager/{UID}/draw", data=fields, headers=JSON).status_code == 200
    assert club_queries.studio_settings(conn, career.id, UID).appearance_prompt == appearance


def test_staff_model_label_and_prompt_follow_settings_history(world, client):
    import json

    token = form_token(client, PAGE)
    headers = {**JSON, "X-CSRF-Token": token}
    params = {"uid": UID, "career_id": world.career.id}
    form = {
        "career_id": world.career.id,
        "gender": "woman",
        "appearance_prompt": "small freckles",
        "outfit_prompt": "a silver coat",
    }

    def state(key, name):
        label = f"New drafts use the Staff model ({name})."
        page = client.get(PAGE).text
        assert f'data-studio-model title="{label}" aria-label="{label}">{name}</span>' in page
        fragment = client.get("/manager/part", params=params).text
        assert f'data-staff-model="{label}" data-staff-model-name="{name}"' in fragment
        context = json.loads(re.search(r"data-preview-context='([^']+)'", card(fragment))[1])
        assert context[1] == key
        response = client.post(f"/manager/{UID}/preview", headers=headers, data=form)
        assert response.status_code == 200, response.text
        queued = response.json()
        assert queued["model_key"] == key
        assert "small freckles" in queued["assembled_prompt_preview"]
        assert "a silver coat" in queued["assembled_prompt_preview"]
        return context, queued

    def save(**changes):
        response = client.post("/settings/save", data=changes, headers=headers)
        assert response.status_code == 200 and response.json()["ok"], response.text

    def history(action):
        response = client.post("/settings", data={"action": action}, headers=headers)
        assert response.status_code in (200, 303), response.text

    original = state("animagine", "Animagine XL 4.0")
    save(**{"style.model": "realvis"})
    inherited = state("realvis", "RealVisXL V5.0")
    assert inherited[1]["assembled_prompt_preview"] != original[1]["assembled_prompt_preview"]
    save(**{"style.staff_model": "zimage_turbo"})
    pinned = state("zimage_turbo", "Z-Image-Turbo")
    translated = client.get(PAGE, headers=KOREAN_WINDOWS).text
    assert "새 시안은 스태프 모델(Z-Image-Turbo)로 그립니다." in translated

    history("undo")
    assert state("realvis", "RealVisXL V5.0") == inherited
    history("redo")
    assert state("zimage_turbo", "Z-Image-Turbo") == pinned
    save(**{"style.model": "animagine"})
    assert state("zimage_turbo", "Z-Image-Turbo") == pinned
    save(**{"style.journalist_model": "realvis"})
    assert state("zimage_turbo", "Z-Image-Turbo") == pinned


@pytest.mark.parametrize("gender", ["man", "woman"])
def test_auto_outfit_preset_follows_effective_staff_model(world, client, gender):
    import json

    from kitshot.core import manager_prompt
    from kitshot.core.records import HUMAN_MANAGER_JOB
    from kitshot.core.traits import derive_seed
    from kitshot.core.wardrobe import outfit_for
    from kitshot.core.zimage_kit import outfit_clothes_and_prop

    conn, career = world.conn, world.career
    # Select a deterministic track jacket whose wording differs between model families.
    career = replace(career, key="studio-auto-1")
    conn.execute("UPDATE careers SET key=? WHERE id=?", (career.key, career.id))
    club_queries.store_studio(conn, career.id, UID, StudioSettings(gender))
    person = manager.studio_person(conn, career.id, UID)
    shirts, source = queries.club_kits_with_source(person["club_id"], world.settings)
    home = manager_prompt.NEUTRAL_KIT if source == "fallback" else shirts.home
    age = person["age"]
    seed = derive_seed("seed", career.key, UID, 1)
    wardrobe = outfit_for(home, HUMAN_MANAGER_JOB, age, seed, 1)
    legacy = manager_prompt.auto_outfit(home, career.key, UID, age)
    zimage, _ = outfit_clothes_and_prop(wardrobe, woman=gender == "woman")
    assert zimage != legacy

    def state(expected_auto, expected_outfit, appearance=None):
        page = client.get(PAGE).text
        outfit = unescape(
            re.search(r'<textarea [^>]*name="outfit_prompt"[^>]*>(.*?)</textarea>', page)[1]
        )
        auto = re.search(r'<button [^>]*data-preset-id="auto"[^>]*>', page)[0]
        assert unescape(re.search(r'data-preset-prompt="([^"]*)"', auto)[1]) == expected_auto
        assert outfit == expected_outfit
        assert f'aria-pressed="{str(expected_auto == expected_outfit).lower()}"' in auto
        fragment = client.get("/manager/part", params={"uid": UID, "career_id": career.id}).text
        refreshed = json.loads(re.search(r"data-preset-prompts='([^']+)'", card(fragment))[1])
        assert refreshed["auto"] == expected_auto
        if appearance is not None:
            assert (
                unescape(
                    re.search(
                        r'<textarea [^>]*name="appearance_prompt"[^>]*>(.*?)</textarea>', page
                    )[1]
                )
                == appearance
            )

    set_overrides(conn, {"style.model": "realvis", "style.staff_model": "same"}, world.config)
    state(legacy, legacy)
    set_overrides(conn, {"style.staff_model": "zimage_turbo"}, world.config)
    state(zimage, zimage)
    set_overrides(conn, {"style.model": "animagine"}, world.config)
    state(zimage, zimage)

    appearance = "작은 주근깨 & 안경"
    # Choosing Auto with custom appearance submits the resolved preset as editable text.
    club_queries.store_studio(conn, career.id, UID, StudioSettings(gender, zimage, appearance))
    state(zimage, zimage, appearance)
    set_overrides(conn, {"style.staff_model": "same"}, world.config)
    state(legacy, zimage, appearance)
    club_queries.store_studio(conn, career.id, UID, StudioSettings(gender, "", appearance))
    state(legacy, "", appearance)


def test_live_studio_preview_tracks_model_framing_and_next_image(world, client):
    import json

    conn, career = world.conn, world.career
    club_queries.store_studio(conn, career.id, UID, StudioSettings("woman", "", ""))

    def state():
        part = client.get("/manager/part", params={"uid": UID, "career_id": career.id}).text
        return live.manager_revision(conn, career.id), json.loads(
            re.search(r"data-preview-context='([^']+)'", card(part))[1]
        )

    assert "data-auto-appearance" not in client.get(PAGE).text
    before, context = state()
    for key, value in (("style.model", "realvis"), ("style.framing", "face")):
        set_overrides(conn, {key: value}, world.config)
        after, updated = state()
        assert after != before and updated != context
        before, context = after, updated
    world.image(1, passed=False)
    after, updated = state()
    assert after != before and updated[0] == context[0] + 1


@pytest.mark.parametrize("count", [1, 2, 4, 8])
def test_draw_counts_queue_exact_redraw_request(world, client, count):
    career = world.career
    store_sheet(world.conn, career.id, UID, 1, sample_sheet(career.key, UID, 1, manager=True))
    select_sheet(world.conn, career.id, UID, 1)
    result = client.post(
        f"/manager/{UID}/draw",
        data={
            "career_id": career.id,
            "csrf_token": form_token(client, PAGE),
            "gender": "man",
            "drafts": str(count),
        },
        headers=JSON,
    )
    assert result.status_code == 200, result.text
    payload = result.json()
    assert payload["ok"]
    noun = "draft" if count == 1 else "drafts"
    assert f"{count} {noun} queued" in payload["card_html"]
    assert [
        tuple(row)
        for row in world.conn.execute(
            "SELECT status, kind, drafts FROM jobs WHERE career_id=? AND unique_id=?",
            (career.id, UID),
        )
    ] == [("queued", "redraw", count)]


@pytest.mark.parametrize("count", ["0", "3", "5", "9", "many", ""])
def test_draw_rejects_unsupported_counts_with_localized_error(world, client, count):
    career = world.career
    fields = {
        "career_id": career.id,
        "csrf_token": form_token(client, PAGE),
        "gender": "man",
        "drafts": count,
    }
    for language, expected in (
        ({}, "Choose 1, 2, 4, or 8 drafts."),
        (KOREAN_WINDOWS, "시안 수는 1장, 2장, 4장, 8장 중에서 선택해 주세요."),
    ):
        result = client.post(f"/manager/{UID}/draw", data=fields, headers=JSON | language)
        assert result.status_code == 400, result.text
        assert result.json()["code"] == "draft_count"
        assert result.json()["message"] == expected
    assert (
        world.conn.execute(
            "SELECT 1 FROM jobs WHERE career_id=? AND unique_id=?", (career.id, UID)
        ).fetchone()
        is None
    )


@pytest.mark.parametrize("script", [False, True])
def test_draw_and_preset_forms(world, client, script):
    page = client.get(PAGE).text
    assert (
        'id="manager-studio"' in page and 'maxlength="300"' in page and 'value="4" selected' in page
    )
    assert 'name="face" value="keep" checked' in page
    counts = re.search(r'<select name="drafts">(.*?)</select>', page)[1]
    assert re.findall(r'<option value="(\d+)"( selected)?>', counts) == [
        ("1", ""),
        ("2", ""),
        ("4", " selected"),
        ("8", ""),
    ]
    assert re.search(
        r'<header class="manager-studio-head">.*?name="gender".*?</header>', page, re.DOTALL
    )
    assert re.search(
        r'class="manager-field-label">.*?data-appearance-reset.*?</div>', page, re.DOTALL
    )
    assert re.search(
        r'class="manager-field-label">[^<]*<label[^>]*>[^<]*</label>\s*'
        r"<button [^>]*data-outfit-clear",
        page,
    )
    assert "data-open-preset" in page
    assert re.search(
        r'<details[^>]+id="manager-final-prompt".*?</details>\s*<div class="manager-footer">'
        r'.*?data-preview-toggle aria-controls="manager-final-prompt" aria-expanded="false" hidden',
        page,
        re.DOTALL,
    )
    assert 'name="appearance_prompt"' in page and 'name="outfit_prompt"' in page
    assert "{accent}" not in page and "{primary}" not in page and "{club}" not in page
    assert re.search(r'<details [^>]*data-prompt-preview="[^"]+"\s*>', page)
    assert "45 years old" in unescape(
        re.search(r"<pre data-preview-output[^>]*>(.*?)</pre>", page)[1]
    )
    fields = {"career_id": world.career.id, "csrf_token": form_token(client, PAGE), "next": PAGE}
    headers = JSON if script else {}
    text = "짙은 눈썹, 남색 재킷 <안경> & 미소"
    # Old forms supplied just the outfit. The split form must also preserve an explicit
    # empty appearance on reload without saving any inferred traits in the outfit preset.
    inputs = {"appearance_prompt": "", "outfit_prompt": text} if script else {"prompt": text}
    args = fields | {"gender": "woman", **inputs}
    draw = f"/manager/{UID}/draw"
    bad = client.post(draw, data=args | {"gender": "bad"}, headers=JSON)
    assert bad.status_code == 400 and bad.json()["code"] == "studio_gender"
    result = client.post(draw, data=args, headers=headers)
    if script:
        assert "4 drafts queued" in result.json()["card_html"] and result.json()["ok"]
    else:
        assert result.status_code == 303 and result.headers["location"].startswith(PAGE + "&msg=")
    assert club_queries.studio_settings(world.conn, world.career.id, UID) == StudioSettings(
        "woman", text, "" if script else None
    )
    restored = unescape(client.get(PAGE).text)
    assert text in restored
    if script:
        assert re.search(r'<textarea [^>]*name="appearance_prompt"[^>]*></textarea>', restored)
        second = client.get(f"/manager?uid={OTHER}").text
        assert "45 years old" in second and text not in unescape(second)
    person = client.get(f"/players/{UID}").text
    assert Translator("en")("player.drawn_woman") in person
    presets = "/manager/presets"
    builtin = client.get(presets, headers=KOREAN_WINDOWS).json()["presets"]
    assert builtin[0] == {"id": "auto", "name": "자동", "prompt": "", "builtin": True}
    assert all(p["builtin"] for p in builtin) and len(builtin) == 5
    assert client.post(presets, data={"name": "Unauthenticated"}).status_code == 403
    saved = client.post(presets, data=args | {"name": " 테스트 "}, headers=headers)
    custom = client.get(presets).json()["presets"][-1]
    assert custom == {"id": custom["id"], "name": "테스트", "prompt": text, "builtin": False}
    if script:
        assert saved.json() == {"ok": True, "preset": custom}
    else:
        assert saved.status_code == 303 and saved.headers["location"].startswith(PAGE + "&msg=")
    duplicate = client.post(presets, data=args | {"name": "테스트"}, headers=headers)
    if script:
        assert duplicate.status_code == 400 and duplicate.json()["code"] == "preset_exists"
    else:
        assert duplicate.status_code == 303 and "&err=" in duplicate.headers["location"]
    target = f"{presets}/{custom['id']}"
    assert client.delete(target).status_code == 403
    token_headers = {**JSON, "X-CSRF-Token": fields["csrf_token"]}
    if script:
        assert client.delete(target, headers=token_headers).json() == {"ok": True}
    else:
        gone = client.post(target + "/delete", data=fields)
        assert gone.status_code == 303 and gone.headers["location"].startswith(PAGE + "&msg=")
    missing = client.delete(target, headers=token_headers)
    assert missing.status_code == 400 and missing.json()["code"] == "preset_missing"
    assert client.delete(presets + "/suit", headers=token_headers).status_code == 404
    assert client.post(presets + "/suit/delete", data=fields).status_code == 404


def test_face_mode_compares_saved_inputs_to_the_active_picture(world, client):
    from kitshot.persistence.sheet_store import sheet_for

    set_overrides(world.conn, {"style.framing": "varied"}, world.config)
    sheet_for(
        world.conn,
        world.career.id,
        world.career.key,
        UID,
        height_cm=None,
        strength=None,
        manager=True,
        palette_mode="faithful",
    )
    form = {"career_id": world.career.id, "csrf_token": form_token(client, PAGE)}
    image = world.image(1, current=True)
    world.conn.execute(
        """UPDATE images SET gender='man', render='{"appearance_prompt":"green eyes"}' WHERE id=?""",
        (image,),
    )
    for gender, appearance, mode in (
        ("man", "green eyes", "keep"),
        ("man", "", "new"),
        ("woman", "green eyes", "new"),
    ):
        club_queries.store_studio(
            world.conn, world.career.id, UID, StudioSettings(gender, "white jacket", appearance)
        )
        page = client.get(PAGE).text
        assert 'data-active-appearance="green eyes"' in card(page)
        assert f'name="face" value="{mode}" checked' in page
        reply = client.post(
            f"/manager/{UID}/preview",
            data=form
            | {
                "face": mode,
                "gender": gender,
                "appearance_prompt": appearance,
                "outfit_prompt": "white jacket",
            },
        )
        assert reply.status_code == 200
        assert reply.json()["assembled_prompt_preview"] == unescape(
            re.search(r"<pre data-preview-output[^>]*>(.*?)</pre>", page)[1]
        )

    # A pre-migration portrait has only its character sheet. Saving a new prompt
    # without applying the drafts must still suggest a new face after reloading.
    world.conn.execute("UPDATE images SET render='{}' WHERE id=?", (image,))
    club_queries.store_studio(
        world.conn, world.career.id, UID, StudioSettings("man", "white jacket", "")
    )
    assert 'name="face" value="new" checked' in client.get(PAGE).text


def test_studio_revision_and_page_render_without_http(world):
    from starlette.requests import Request

    from kitshot.web.dependencies import AppDependencies
    from kitshot.web.presentation import Presentation
    from kitshot.web.routes import manager as routes

    career, conn, settings = world.career, world.conn, world.settings
    deps = AppDependencies(AppContext(settings.paths.db_path, world.config))
    templates = create_templates()
    templates.env.globals["csrf_token"] = "synthetic-token"
    router = routes.create_router(deps, Presentation(deps, templates))
    route = next(r for r in router.routes if r.path == "/manager")

    def show():
        request = Request(
            {
                "type": "http",
                "method": "GET",
                "path": "/manager",
                "scheme": "http",
                "server": ("127.0.0.1", 80),
                "query_string": b"",
                "headers": [],
            }
        )
        with closing(deps.connect()) as read:
            return route.endpoint(request, UID, read).body.decode()

    def revision():
        return live.manager_revision(conn, career.id)

    revisions = [revision()]
    studio = StudioSettings("man", "파란 안경")
    club_queries.store_studio(conn, career.id, UID, studio)
    revisions.append(revision())
    set_overrides(conn, {"style.staff_gender": "male"}, world.config)
    conn.execute("UPDATE players SET female=1,nation=5 WHERE unique_id=?", (UID,))
    html = show()
    assert "Algeria" in html and 'value="man" checked' in html and ">파란 안경</textarea>" in html
    assert html.count("data-refresh=") == 1 and 'value="synthetic-token"' in html
    set_overrides(conn, {"style.staff_gender": "female"}, world.config)
    conn.execute("UPDATE players SET nation=NULL WHERE unique_id=?", (UID,))
    assert 'value="man" checked' in show() and "Algeria" not in show()
    manager.draw_drafts(conn, career.id, UID, studio, 2, settings)
    revisions.append(revision())
    assert "2 drafts queued" in show()
    conn.execute("UPDATE jobs SET drafts=4 WHERE unique_id=?", (UID,))
    revisions.append(revision())
    conn.execute("UPDATE jobs SET status='running' WHERE unique_id=?", (UID,))
    revisions.append(revision())
    assert "Drawing 4 drafts" in show()
    world.image(1, held="studio")
    revisions.append(revision())
    assert len(set(revisions)) == len(revisions)


@pytest.mark.parametrize("script", [True, False])
def test_studio_http_selects_only_passing_drafts(world, client, script):
    from fakes import FakeRenderer, FakeTagger

    from kitshot.core.job_records import JobFilter
    from kitshot.datasource.kits import load_kits
    from kitshot.persistence.jobs import load_career
    from kitshot.pipeline.worker import Worker

    c, conn = world.career, world.conn
    settings = set_overrides(conn, {"style.staff_gender": "female"}, world.config)
    path = f"/manager/{UID}"
    form = {
        "career_id": c.id,
        "csrf_token": form_token(client, PAGE),
        "gender": "woman",
        "drafts": "4",
    }
    reply = client.post(path + "/draw", data=form, headers=JSON)
    assert reply.status_code == 200 and reply.json()["ok"]
    tagger = FakeTagger(["pass", "sensitive", "pass", "sensitive"])
    w = Worker(
        conn,
        settings,
        load_kits(bundled=False),
        load_career(conn),
        renderer_factory=FakeRenderer,
        tagger_factory=lambda: tagger,
    )
    image = w.run_job(w.runnable(JobFilter())[0]).image_id
    page = client.get("/manager/part", params={"uid": UID, "career_id": c.id}).text
    assert page.count(f'action="{path}/choose_draft"') == 2
    assert (
        len(
            re.findall(
                rf'<div class="manager-picture">\s*<a [^>]*data-lightbox="draft-{image}".*?</a>\s*'
                rf'<form method="post" action="{path}/choose_draft" data-manager-action '
                r'class="manager-picture-action">',
                page,
                re.DOTALL,
            )
        )
        == 2
    )
    assert "Generated drafts (2)" in page
    assert 'name="index" value="1"' not in page
    assert 'name="index" value="3"' not in page
    form.update(image_id=image, expected_image_id="", attempt="0", index="2")
    ok = client.post(path + "/choose_draft", data=form, headers=JSON if script else {})
    if script:
        assert ok.status_code == 200 and ok.json()["ok"]
    else:
        assert ok.status_code == 303 and ok.headers["location"].startswith(PAGE + "&msg=")
    assert portrait_locks.image_id(conn, c.id, UID) == image
    assert "Applied to FM27" in client.get(PAGE).text
    stale = client.post(path + "/choose_draft", data=form, headers=JSON)
    assert stale.status_code == 400 and stale.json()["code"] == "picture_changed"


def test_card_says_when_staff_pictures_are_off(world, client):
    note = "is off, so nothing is drawn automatically."
    before = live.manager_revision(world.conn, world.career.id)
    assert note in client.get(PAGE).text
    set_overrides(world.conn, {"staff.enabled": True}, world.config)
    assert live.manager_revision(world.conn, world.career.id) != before
    assert note not in client.get(PAGE).text


@pytest.mark.parametrize("allocated", [False, True], ids=["first", "allocated"])
@pytest.mark.parametrize(
    ("model", "gender", "appearance", "drafts", "face"),
    [
        ("animagine", "man", "", 2, "keep"),
        ("realvis", "woman", "East Asian, 27 years old, green eyes", 1, "new"),
        ("zimage_turbo", "man", "East Asian, purple hair", 4, "keep"),
    ],
)
def test_manager_preview_is_the_exact_renderer_input(
    world, client, model, gender, appearance, drafts, face, allocated
):
    import json

    from fakes import FakeRenderer, FakeTagger

    from kitshot.core.job_records import JobFilter
    from kitshot.datasource.kits import load_kits
    from kitshot.persistence.sheet_store import sheet_for
    from kitshot.pipeline.worker import Worker

    c, conn = world.career, world.conn
    settings = set_overrides(
        conn,
        {
            "style.model": "realvis" if model == "animagine" else "animagine",
            "style.staff_model": model,
            "style.framing": "varied" if allocated else "face",
            "style.palette_mode": "free",
        },
        world.config,
    )
    if allocated:
        sheet_for(
            conn,
            c.id,
            c.key,
            UID,
            height_cm=None,
            strength=None,
            manager=True,
            palette_mode="faithful",
        )
    conn.execute(
        "UPDATE players SET age=51, fm_skin_tone=15, fm_hair_colour=4 "
        "WHERE career_id=? AND unique_id=?",
        (c.id, UID),
    )
    form = {
        "csrf_token": form_token(client, PAGE),
        "career_id": c.id,
        "gender": gender,
        "appearance_prompt": appearance,
        "outfit_prompt": "" if allocated and not appearance else "a silver coat with {accent} trim",
        "drafts": drafts,
        "face": face,
    }
    reply = client.post(f"/manager/{UID}/preview", data=form)
    assert reply.status_code == 200, reply.text
    assert reply.json()["model_key"] == model
    preview = reply.json()["assembled_prompt_preview"]
    assert "51 years old" in reply.json()["default_appearance_prompt"]
    assert (
        "51 years old" not in preview and "mustache" not in preview and "moustache" not in preview
    )
    assert ("a silver coat" in preview) == bool(form["outfit_prompt"])
    if appearance:
        assert appearance in preview
    else:
        assert "eyes" not in preview and "hair" not in preview and " skin" not in preview
    assert client.post(f"/manager/{UID}/draw", data=form, headers=JSON).status_code == 200
    renderer = FakeRenderer(model)

    def build(model_key):
        assert model_key == model
        return renderer

    worker = Worker(
        conn,
        settings,
        load_kits(data_dir=settings.paths.data_dir, install_dir=settings.paths.fm_install_dir),
        c,
        renderer_factory=build,
        tagger_factory=lambda: FakeTagger(default="boy" if gender == "man" else "pass"),
    )
    job = next(j for j in worker.runnable(JobFilter()) if j.unique_id == UID)
    image_id = worker.run_job(job).image_id
    assert [p.positive for p in renderer.prompts] == [preview] * drafts
    assert len({seed for kind, seed in renderer.calls if kind == "render"}) == drafts
    saved = conn.execute(
        "SELECT prompt, render, traits_version FROM images WHERE id=?", (image_id,)
    ).fetchone()
    assert saved["prompt"] == preview
    recorded = json.loads(saved["render"])
    assert recorded["appearance_prompt"] == appearance
    if form["outfit_prompt"]:
        assert "{accent}" not in recorded["outfit_prompt"] and recorded["outfit_prompt"] in preview
    else:
        assert recorded["outfit_prompt"] == ""
    assert (recorded["shot"]["crop"] != "face") == allocated
    assert saved["traits_version"] == (2 if allocated and face == "new" else 1)


@pytest.mark.parametrize("language", ["en", "ko"])
@pytest.mark.parametrize(
    ("build", "plugin_state", "expected"),
    [
        ("27.1.0.2520000", "current", "legacy"),
        (None, "current", "legacy"),
        ("unreadable", "current", "legacy"),
        ("27.2.0.2531741", "absent", "affected"),
        ("27.2.0.2531741", "current", "affected"),
        ("27.2.0.2531741", "update_available", "affected"),
        ("27.3.0.2540000", "owned", "local"),
    ],
)
def test_manager_distinguishes_published_pack_and_installed_dll(
    world, language, build, plugin_state, expected
):
    calls = []

    class Plugin:
        def status(self, *, manual_root, configured_root):
            calls.append(configured_root)
            return SimpleNamespace(build=build, plugin=plugin_state)

    t = Translator(language)
    headers = KOREAN_WINDOWS if language == "ko" else {}
    image = world.image(1, current=True)
    world.publish(image)
    fragment = f"/manager/part?uid={UID}&career_id={world.career.id}"
    with client_for(world.config, world.settings.paths.db_path, portrait_plugin=Plugin()) as client:
        for count, endpoint in enumerate((PAGE, fragment)):
            html = client.get(endpoint, headers=headers).text
            assert len(calls) == count
            assert f"/manager/{UID}/portrait.png" in html
            assert t("portrait_plugin.waiting") in html
            assert t("manager.plugin.dll_pending") in html
            assert 'class="manager-plugin-bar" id="manager-plugin-guide"' in html
            assert f"data-plugin-guide-label>{t('manager.plugin.guide')}</span>" in html
            assert "data-plugin-read" in html
            guide = html.split('class="manager-plugin-guide', 1)[1].split("</details>", 1)[0]
            assert t("manager.guidance") in guide
            assert "/settings/advanced#portrait-plugin" in guide
            html = checked_guidance(client, html, headers)
            assert len(calls) == count + 1
            if expected == "legacy":
                assert t("manager.status.published") in html
                assert "/settings/advanced#portrait-plugin" not in html
            else:
                assert t("manager.status.published") not in html
                assert t("manager.plugin.published") in html
                assert t(f"manager.plugin.{expected}") in html
                status = t(
                    "manager.plugin.dll_state", state=t(f"portrait_plugin.plugin.{plugin_state}")
                )
                assert status in html.split("</summary>")[0]
                assert html.index(t(f"manager.plugin.{expected}")) > html.index("</summary>")
                assert t("manager.places") not in html
                assert "/settings/advanced#portrait-plugin" in html
                assert (t("manager.plugin.installed") in html) == (plugin_state != "absent")
        world.conn.execute("UPDATE images SET published_path='old.png' WHERE id=?", (image,))
        assert (
            manager.publication_state(world.conn, world.settings, world.career, UID).state
            == "stale"
        )
        html = client.get(PAGE, headers=headers).text
        assert t("manager.status.repair") in html
        assert t("manager.plugin.published") not in html
        assert t("manager.plugin.installed") not in html


def checked_guidance(client, html, headers=None):
    link = re.search(r'<a href="([^"]+)" data-plugin-retry', html)
    assert link is not None
    response = client.get(unescape(link[1]), headers=headers)
    assert response.status_code == 200
    return response.text


def test_manager_unpublished_selection_does_not_probe_the_plugin(world):
    class NoProbe:
        def status(self, **kwargs):
            pytest.fail("a manager portrait must be published before inspecting the plugin")

    with client_for(
        world.config, world.settings.paths.db_path, portrait_plugin=NoProbe()
    ) as client:
        empty = client.get(PAGE).text
        assert Translator("en")("manager.status.empty") in empty and "data-plugin-read" not in empty
        world.image(1, current=True)
        pending = client.get(PAGE).text
        assert Translator("en")("manager.status.pending") in pending
        assert "data-plugin-read" not in pending


def test_manager_uses_the_manually_selected_installation(world, tmp_path):
    selected = tmp_path / "Another FM27"

    class Plugin:
        def status(self, *, manual_root, configured_root):
            build = "27.1.0.2520000" if manual_root == str(selected) else "27.2.0.2531741"
            return SimpleNamespace(build=build, plugin="absent")

    world.publish(world.image(1, current=True))
    with client_for(world.config, world.settings.paths.db_path, portrait_plugin=Plugin()) as client:
        assert Translator("en")("manager.plugin.affected") in checked_guidance(
            client, client.get(PAGE).text
        )
        select = client.post("/settings/portrait-plugin/select", data={"fm_install": str(selected)})
        assert select.status_code == 303
        assert Translator("en")("manager.status.published") in checked_guidance(
            client, client.get(PAGE).text
        )
        part = f"/manager/part?uid={UID}&career_id={world.career.id}"
        assert Translator("en")("manager.status.published") in checked_guidance(
            client, client.get(part).text
        )
        client.post("/settings/portrait-plugin/select", data={"fm_install": ""})
        assert Translator("en")("manager.plugin.affected") in checked_guidance(
            client, client.get(PAGE).text
        )


def test_manager_keeps_queued_status_while_explaining_published_pack(world):
    class Plugin:
        def status(self, **kwargs):
            return SimpleNamespace(build="27.2.0.2531741", plugin="absent")

    world.publish(world.image(1, current=True))
    manager.draw_drafts(world.conn, world.career.id, UID, StudioSettings("man"), 2, world.settings)
    with client_for(world.config, world.settings.paths.db_path, portrait_plugin=Plugin()) as client:
        html = client.get(PAGE).text
        assert "queued:" in html
        html = checked_guidance(client, html)
        assert "queued:" in html
        assert Translator("en")("manager.plugin.published") in html
        assert Translator("en")("manager.plugin.affected") in html


def test_manager_selection_versions_and_staff_age_counts_survive_later_imports(world, client):
    from collections import Counter

    from factories import RIVAL

    from kitshot.core.age import age_wording
    from kitshot.web.settings_view import age_columns

    conn, settings, career = world.conn, world.settings, world.career
    directory = settings.paths.data_dir
    world.image(3, held="locked")
    world.image(1, current=True)
    world.image(2, held="locked")

    def check(career_id, expected_ids, own_staff_ages):
        managers = club_queries.human_managers(conn, career_id, directory)
        assert [m["unique_id"] for m in managers] == expected_ids
        for uid in (UID, OTHER):
            selected = club_queries.human_managers(conn, career_id, directory, uid=uid)
            assert selected == [m for m in managers if m["unique_id"] == uid]
        counts = age_columns(conn, settings, career_id)["staff"].cells
        assert {look: cell.count for look, cell in counts.items() if cell.count} == Counter(
            age_wording(age, "a", True, settings.age, staff=True) for age in own_staff_ages
        )
        return managers

    cards = check(career.id, [OTHER, UID], [45, 45])
    assert [draft["version"] for draft in cards[1]["drafts_tab"]] == [3, 2]
    assert cards[1]["current"]["version"] == 1
    assert "Alex Lee" in card(client.get("/manager").text, OTHER)

    # A transferred human manager remains on My manager; only own-club staff contribute ages.
    moved = staff_member(UID, name=NAME, human=True, club_id=RIVAL, age=54)
    coach = staff_member(OTHER, name="Alex Lee", human=False, job="coach", age=25)
    run_sync(conn, snapshot([player(1001)], staff=[moved, coach]), settings, save_file="career.fm")
    check(career.id, [UID], [25])
    assert NAME in card(client.get("/manager").text, UID)

    other_career = run_sync(
        conn,
        snapshot(
            [player(1002)],
            career="second",
            file_name="second.fm",
            staff=[staff_member(OTHER, name="Second", human=True)],
        ),
        settings,
        save_file="second.fm",
        save_mtime=1900000000,
    ).career
    assert other_career.id != career.id
    check(other_career.id, [OTHER], [45])
    check(career.id, [UID], [25])
    assert "Second" in card(client.get("/manager").text, OTHER)
    run_sync(
        conn,
        snapshot([player(1002)], career="second", file_name="second.fm"),
        settings,
        save_file="second.fm",
        save_mtime=1900000001,
    )
    check(other_career.id, [], [])
    assert "The latest sync found no manager of yours." in client.get("/manager").text


def test_slow_status_leaves_manager_routes_available_and_drops_old_publication(world):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    started, release = Event(), Event()
    calls = []

    class Slow:
        def status(self, **kwargs):
            calls.append(kwargs)
            started.set()
            assert release.wait(10)
            return SimpleNamespace(build="27.2.0.2531741", plugin="absent")

    image = world.image(1, current=True)
    png = world.publish(image)
    with (
        client_for(world.config, world.settings.paths.db_path, portrait_plugin=Slow()) as c,
        ThreadPoolExecutor(1) as pool,
    ):
        page = c.get(PAGE)
        link = unescape(re.search(r'data-plugin-read="([^"]+)"', page.text)[1])
        assert not calls
        slow = pool.submit(c.get, link)
        try:
            assert started.wait(5)
            for path in (
                PAGE,
                f"/manager/part?uid={UID}&career_id={world.career.id}",
                "/settings/advanced?panels=1",
            ):
                assert c.get(path).status_code == 200
            out = c.post(
                f"/manager/{UID}/keep",
                data={"career_id": world.career.id, "image_id": image},
                headers=JSON,
            )
            assert (
                out.status_code == 200
                and out.json()["ok"]
                and "data-plugin-read" in out.json()["card_html"]
            )
            assert len(calls) == 1
            png.unlink()  # only the generated fixture's verified synthetic pack
        finally:
            release.set()
        assert slow.result(5).status_code == 409
        assert c.get(link).status_code == 409 and len(calls) == 1
        assert "data-plugin-read" not in c.get(PAGE).text


@pytest.mark.parametrize("language", ["en", "ko"])
def test_portrait_plugin_same_local_results_in_settings_and_manager(world, language):
    from kitshot.platform.portrait_plugin_evidence import ProbeResult
    from kitshot.setup.portrait_plugin import PluginStatus

    class Plugin:
        def status(self, **kwargs):
            return PluginStatus(
                Path("FM"),
                "manual",
                "27.2.1.2536568",
                "steam",
                "ready",
                plugin="current",
                installed_version="1.1.0",
                probe=self.probe,
            )

    plugin = Plugin()
    world.publish(world.image(1, current=True))
    t = Translator(language)
    headers = KOREAN_WINDOWS if language == "ko" else {}
    with client_for(world.config, world.settings.paths.db_path, portrait_plugin=plugin) as client:
        shell = client.get(PAGE, headers=headers).text
        for state, stage, repair in (
            ("pending", "", ""),
            ("checking", "assign.widget", ""),
            ("assigned", "binding.assigned", ""),
            ("incompatible", "hook.platform", "platform"),
            ("incompatible", "interop.stale-cache", "cache"),
            ("failed", "session.interrupted", "interrupted"),
            ("failed", "assign.widget-rejected", "retry"),
            ("storage", "", ""),
            ("identity", "", ""),
            ("legacy", "", ""),
            ("cache", "", ""),
        ):
            plugin.probe = ProbeResult(state, stage)
            system = client.get("/settings/portrait-plugin/status", headers=headers).text
            profile = checked_guidance(client, shell, headers)
            assert t("portrait_plugin.state." + state) in profile.split("</summary>")[0]
            for page in (system, profile):
                for key in ("portrait_plugin.state." + state, "portrait_plugin.probe." + state):
                    assert t.has(key) and t(key) in page
                assert (t("portrait_plugin.state.assigned") in page) == (state == "assigned")
                assert t("portrait_plugin.reason.build_untested") not in page
                if repair:
                    assert stage in page and t("portrait_plugin.repair." + repair) in page
