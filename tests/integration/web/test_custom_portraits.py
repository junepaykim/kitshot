"""Custom uploads go directly from the roster to a career-scoped FM pack."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree

import pytest
from factories import ABROAD, player
from PIL import Image
from support.web import client_for, synced

from kitshot.persistence import db, player_queries
from kitshot.pipeline import custom_portraits
from kitshot.web.queries import dashboard as dashboard_reads


def photo(fmt: str = "WEBP", color: str = "red") -> bytes:
    out = BytesIO()
    Image.new("RGB", (110, 80), color).save(out, format=fmt)
    return out.getvalue()


@pytest.fixture
def roster(config_file):
    path = synced(config_file, [player(700, name="Away Player", ca=65, pa=90, club_id=ABROAD)])
    with client_for(config_file, path) as client:
        yield client, path


def test_search_and_upload_outside_current_filters(roster, config_file: Path):
    client, path = roster
    params = {"career_id": 1}
    result = client.get("/custom-portraits/search", params={**params, "q": "Away"}).json()
    assert [p["uid"] for p in result["players"]] == [700]
    assert not result["players"][0]["custom_override"]
    url = "/custom-portraits/700"
    response = client.post(url, params=params, content=photo("JPEG"))
    assert response.status_code == 200 and response.json()["ok"]
    picture = client.get(url + "/image", params=params)
    with Image.open(BytesIO(picture.content)) as im:
        assert (im.format, im.size) == ("PNG", (512, 512))
    thumb = client.get(url + "/image", params={**params, "size": 96})
    with Image.open(BytesIO(thumb.content)) as im:
        assert (im.format, im.size) == ("WEBP", (96, 96))
    gallery = client.get("/gallery?q=Away").text
    assert 'data-id="custom-700-' in gallery
    assert "/players/700/new-picture" not in gallery
    cached = client.get(
        url + "/image", params=params, headers={"If-None-Match": picture.headers["etag"]}
    )
    assert cached.status_code == 304
    config = next((config_file.parent / "fm/graphics/kitshot/!Kitshot_Custom").glob("config.xml"))
    maps = ElementTree.parse(config).findall(".//list/record")
    assert {r.attrib["to"] for r in maps} == {
        f"graphics/pictures/person/{uid}/portrait" for uid in ("700", "r-700")
    }
    assert (config.parent / (maps[0].attrib["from"] + ".png")).read_bytes() == picture.content
    conn = db.connect(path)
    try:
        for picture_filter, expected in (("yes", 1), ("no", 0)):
            f = player_queries.PlayerFilter(shown="targets", picture=picture_filter)
            rows, count = player_queries.players_page(conn, 1, f)
            assert count == expected
            assert all(row["custom_override"] for row in rows)
        assert player_queries.player_row(conn, 1, 700)["custom_override"]
        totals = dashboard_reads.counts(conn, 1)
        assert (totals["pictures"], totals["published"]) == (1, 1)
    finally:
        conn.close()
    assert client.post(url, params=params, content=photo(color="blue")).json()["ok"]
    assert client.get(url + "/image", params=params).headers["etag"] != picture.headers["etag"]
    assert client.post(url + "/remove", params=params).json()["ok"]
    assert client.get(url + "/image", params=params).status_code == 404


def test_unknown_uid_can_be_managed_without_creating_a_player(roster):
    client, path = roster
    uid = 4200000001
    params = {"career_id": 1}
    url = f"/custom-portraits/{uid}"
    for locked in (False, True):
        result = client.get("/custom-portraits/search", params={**params, "q": f"r-{uid}"}).json()
        assert result["players"] == [
            {"uid": uid, "name": None, "club": None, "custom_override": locked}
        ]
        if not locked:
            assert client.post(url, params=params, content=photo()).json()["ok"]
    assert f'data-id="custom-{uid}-' in client.get(f"/gallery?q={uid}").text
    conn = db.connect(path)
    try:
        assert player_queries.player_row(conn, 1, uid) is None
    finally:
        conn.close()
    assert client.post(url + "/remove", params={"career_id": 2}).status_code == 409
    assert client.get(url + "/image", params=params).status_code == 200
    assert client.post(url + "/remove", params=params).json()["ok"]


def test_rejected_uploads_keep_previous_photo(roster, monkeypatch):
    client, _ = roster
    url = "/custom-portraits/700?career_id=1"
    assert client.post(url, content=photo()).json()["ok"]
    old = client.get("/custom-portraits/700/image?career_id=1").content
    assert client.post(url, content=b"invalid").status_code == 400
    assert (
        client.post(url, content=photo(), headers={"Origin": "https://unrelated.test"}).status_code
        == 403
    )
    monkeypatch.setattr(custom_portraits, "MAX_UPLOAD_BYTES", 8)
    assert client.post(url, content=b"x" * 9).status_code == 413
    assert client.get("/custom-portraits/700/image?career_id=1").content == old


def test_cutout_preview_does_not_register_or_lock(roster, monkeypatch):
    client, _ = roster
    calls = []
    normalized = custom_portraits.normalize_picture(photo())

    def matte(data, *, remove_background, model_cache_dir=None):
        calls.append(remove_background)
        return normalized

    monkeypatch.setattr(custom_portraits, "normalize_picture", matte)
    result = client.post("/custom-portraits/preview?career_id=1", content=photo())
    assert calls == [True]
    assert result.headers["content-type"] == "image/png"
    assert result.content == normalized
    assert client.get("/custom-portraits/700/image?career_id=1").status_code == 404


def test_saved_lock_is_visible_when_fm_folder_needs_a_retry(roster, monkeypatch):
    client, _ = roster

    def unavailable(*args, **kwargs):
        raise OSError("cannot write config")

    monkeypatch.setattr(custom_portraits, "publish_active", unavailable)
    result = client.post("/custom-portraits/700?career_id=1", content=photo())
    assert result.status_code == 202
    assert result.json()["ok"] and "retry" in result.json()["message"]
    assert client.get("/custom-portraits/700/image?career_id=1").status_code == 200
