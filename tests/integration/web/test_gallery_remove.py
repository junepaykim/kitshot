"""Gallery removal through the real app and the synthetic worker and pack."""

from contextlib import closing
from io import BytesIO
from unittest.mock import patch

import pytest
from factories import player
from PIL import Image
from support.web import (
    KOREAN_WINDOWS,
    WorkerWebEnv,
    client_for,
    fake_worker,
    response_form_token,
    synced,
)

from kitshot.persistence.settings import load_settings
from kitshot.pipeline import manual, publish


@pytest.fixture
def wall(config_file):
    path = synced(
        config_file,
        [player(1001, ca=150, pa=160), player(1002, ca=150, pa=160), player(1003, ca=150, pa=160)],
    )
    worker = fake_worker(config_file, path)
    worker.step()
    worker.step()
    worker.step()
    with client_for(config_file, path, worker) as client:
        yield WorkerWebEnv(client, path, worker), config_file


def test_json_removal_and_skips(wall):
    env, config = wall
    with closing(env.conn()) as conn:
        settings = load_settings(conn, config)
        career = conn.execute("SELECT key FROM careers").fetchone()[0]
        pack = publish.pack_dir(settings.paths.fm_user_dir, career)
        master = (
            settings.paths.data_dir
            / conn.execute("SELECT master_path FROM images WHERE unique_id=1001").fetchone()[0]
        )
    assert (pack / "1001.png").is_file()
    output = BytesIO()
    Image.new("RGB", (80, 110), "red").save(output, format="PNG")
    assert env.client.post(
        "/custom-portraits/1002", params={"career_id": 1}, content=output.getvalue()
    ).json()["ok"]
    page = env.client.get("/gallery").text
    part = env.client.get("/gallery/part").text
    for markup in (page, part):
        assert markup.count('class="gallery-tick"') == 2
        assert 'value="1002" form="gallery-remove"' not in markup
        assert 'data-id="custom-1002-' in markup
        assert "data-gallery-srcset" in markup and "data-lightbox" in markup
        assert "/players/1001/new-picture" in markup
    assert page.index('id="gallery-remove"') < page.index('id="wall"')
    assert page.index('id="gallery-select"') < page.index('id="wall"')
    assert '<noscript><label><input type="checkbox" required>' in page

    def committed_before_wake():
        assert env.one("SELECT pin FROM players WHERE unique_id=1001") == "never"

    with patch.object(env.worker, "wake", side_effect=committed_before_wake) as wake:
        response = env.client.post(
            "/gallery/remove",
            data={"career_id": 1, "uid": ["1001", "1002", "999", "1001"]},
            headers={"Accept": "application/json", **KOREAN_WINDOWS},
        )
        wake.assert_called_once()
    assert response.status_code == 200
    result = response.json()
    assert (result["ok"], result["removed"], result["skipped"]) == (True, 1, 2)
    assert [item["uid"] for item in result["skipped_items"]] == [1002, 999]
    assert "999" in result["message"] and "no player" not in result["message"]
    assert result["skipped_items"][0]["reason"] != manual.REFUSALS["custom_portrait"]
    assert env.one("SELECT pin FROM players WHERE unique_id=1001") == "never"
    assert env.one("SELECT is_current FROM images WHERE unique_id=1001") == 0
    assert env.one("SELECT COUNT(*) FROM custom_portraits WHERE unique_id=1002") == 1
    assert master.is_file() and not (pack / "1001.png").exists()
    assert "person/1001/portrait" not in (pack / "config.xml").read_text()


def test_plain_form_redirect_and_validation(wall):
    env, _ = wall
    client = env.client
    page = client.get("/gallery")
    csrf = response_form_token(page)
    client.headers.clear()
    form = {"csrf_token": csrf, "career_id": 1, "uid": "1001"}
    response = client.post("/gallery/remove", data={**form, "next": "https://example.invalid"})
    assert response.status_code == 303
    assert response.headers["location"].startswith("/gallery?msg=")
    assert env.one("SELECT pin FROM players WHERE unique_id=1001") == "never"
    response = client.post(
        "/gallery/remove", data={**form, "uid": "1003", "next": "/gallery?page=99&sort=name"}
    )
    assert response.status_code == 303
    assert response.headers["location"].startswith("/gallery?page=99&sort=name&msg=")
    returned = client.get(response.headers["location"])
    assert returned.status_code == 200
    assert 'class="gallery-tick"' in returned.text
    assert 'value="1001" form="gallery-remove"' not in returned.text
    assert 'value="1003" form="gallery-remove"' not in returned.text
    assert 'value="1002" form="gallery-remove"' in returned.text


@pytest.mark.parametrize(
    ("data", "headers", "status"),
    [
        ({"uid": []}, {}, 400),
        ({"uid": "bad"}, {}, 400),
        ({"uid": "4294967296"}, {}, 400),
        ({"uid": "-1"}, {}, 400),
        ({"uid": ["1001"] * 61}, {}, 400),
        ({"career_id": 2}, {}, 409),
        ({"csrf_token": "invalid"}, {}, 403),
        ({}, {"Origin": "http://localhost:9999"}, 403),
        ({}, {"Host": "example.invalid"}, 403),
    ],
)
def test_rejected_without_mutation(wall, data, headers, status):
    env, _ = wall
    client = env.client
    csrf = response_form_token(client.get("/gallery"))
    client.headers.clear()
    response = client.post(
        "/gallery/remove",
        data={"uid": "1001", "career_id": 1, "csrf_token": csrf, **data},
        headers={"Accept": "application/json", **headers},
    )
    assert response.status_code == status
    assert env.one("SELECT is_current FROM images WHERE unique_id=1001") == 1
    assert env.one("SELECT pin FROM players WHERE unique_id=1001") is None


def test_retryable_conflict_and_missing_folder(wall, monkeypatch):
    env, config = wall

    with closing(env.conn()) as conn:
        settings = load_settings(conn, config)
        career = conn.execute("SELECT key FROM careers").fetchone()[0]
        pack = publish.pack_dir(settings.paths.fm_user_dir, career)
    before = {p.name: p.read_bytes() for p in pack.iterdir()}

    def post():
        return env.client.post(
            "/gallery/remove",
            data={"career_id": 1, "uid": "1001"},
            headers={"Accept": "application/json"},
        )

    with closing(env.conn()) as conn:
        conn.execute(
            "INSERT INTO journalist_pack_repairs SELECT career_id, ?, unique_id, id"
            " FROM images WHERE unique_id=?",
            (1001, 1003),
        )
    reply = post()
    assert reply.status_code == 409 and "try again" in reply.json()["error"]
    assert "Media ID" not in reply.json()["error"]
    assert {p.name: p.read_bytes() for p in pack.iterdir()} == before
    with closing(env.conn()) as conn:
        conn.execute("DELETE FROM journalist_pack_repairs")

    def fail_write(*args, **kwargs):
        raise OSError("synthetic publication failure")

    with monkeypatch.context() as scoped:
        scoped.setattr(publish, "write_config", fail_write)
        reply = post()
        assert reply.status_code == 500
        assert "synthetic" not in reply.json()["error"]
    assert {p.name: p.read_bytes() for p in pack.iterdir()} == before
    with closing(env.conn()) as conn:
        fm = load_settings(conn, config).paths.fm_user_dir
    fm.rename(fm.with_name("absent"))
    reply = post()
    assert reply.status_code == 409
    assert "absent" not in reply.json()["error"]
    assert env.one("SELECT is_current FROM images WHERE unique_id=1001") == 1
