"""Read a portrait over HTTP before and after the retention worker's actual cutover."""

import io
import re
from contextlib import closing
from datetime import datetime
from pathlib import Path

import pytest
from factories import player
from PIL import Image
from support.web import KOREAN_WINDOWS, MINE, client_for, synced

from kitshot.persistence import db, publication
from kitshot.persistence.retention import reconcile_retention, stamp_image
from kitshot.persistence.retention_owners import ensure_owner, promote_owner
from kitshot.persistence.settings import load_settings, set_overrides
from kitshot.pipeline.retention_cleanup import run_due_batch


@pytest.fixture
def history(config_file):
    db_path = synced(config_file, [player(MINE)])
    with closing(db.connect(db_path)) as conn, client_for(config_file, db_path) as client:
        root = load_settings(conn, config_file).paths.data_dir
        career, key = conn.execute("SELECT id,key FROM careers").fetchone()
        folder = Path("masters") / key / str(MINE)
        (root / folder).mkdir(parents=True, exist_ok=True)
        gradient = Image.new("RGBA", (128, 64), (24, 80, 138))
        alpha = bytes(range(256)) * 32
        gradient.putalpha(Image.frombytes("L", gradient.size, alpha))
        ids = []
        with db.transaction(conn):
            publication.finish(conn)
            owner = ensure_owner(conn, career, MINE)
            promote_owner(conn, owner)
            for version in (1, 2, 3):
                master = folder / f"v{version:03d}.png"
                gradient.save(root / master)
                image_id = conn.execute(
                    "INSERT INTO images(career_id,unique_id,version,reason,group_name,model,"
                    " prompt,negative_prompt,seed,created_at,master_path,is_current,check_result)"
                    """ VALUES(?,?,?,'redraw','a','m','p','n',7,'2025-01-01',?,?,'{"passed":true}')"""
                    " RETURNING id",
                    (career, MINE, version, master.as_posix(), version == 3),
                ).fetchone()[0]
                ids.append(image_id)
                stamp_image(conn, owner, image_id)
            reconcile_retention(conn, owner, changed=ids, now=1_740_000_000)
        deadline = conn.execute(
            "SELECT scheduled_at FROM portrait_cleanup WHERE image_id=?", (ids[0],)
        ).fetchone()[0]
        yield conn, client, root, career, ids, deadline, alpha


def test_archive_history_lightbox_download_and_action_guards(history, config_file):
    conn, client, root, career, (old, previous, current), deadline, alpha = history
    url = f"/players/{MINE}"
    page = client.get(url)
    assert page.status_code == 200
    assert f"cleanup scheduled for {datetime.fromtimestamp(deadline).date()}" in page.text
    assert "Full version" in page.text
    assert f'name="image_id" value="{old}"' in page.text
    assert client.get(f"/pictures/{old}/download").status_code == 404

    run_due_batch(conn, root, clock=lambda: deadline)
    row = conn.execute(
        "SELECT storage_state,archive_path FROM images WHERE id=?", (old,)
    ).fetchone()
    assert row["storage_state"] == "archived"
    contents = (root / row["archive_path"]).read_bytes()
    # Today's configured frame would redraw the archive and destroy its alpha gradient.
    set_overrides(conn, {"picture.background": "gunzo"}, config_file)
    page = client.get(url)
    archived_row = next(
        r for r in re.findall(r"<tr>.*?</tr>", page.text, re.DOTALL) if "<td>v1</td>" in r
    )
    assert "Archived WebP" in archived_row
    assert f'href="/pictures/{old}" data-lightbox="versions"' in archived_row
    assert f'href="/pictures/{old}/download" download' in archived_row
    assert all(action not in archived_row for action in ("/restore", "/pick", "/files?"))
    assert f'name="image_id" value="{previous}"' in page.text
    assert "보관된 WebP" in client.get(url, headers=KOREAN_WINDOWS).text
    for endpoint in (f"/pictures/{old}", f"/pictures/{old}/download"):
        result = client.get(endpoint)
        assert result.status_code == 200 and result.headers["content-type"] == "image/webp"
        assert result.content == contents
        with Image.open(io.BytesIO(result.content)) as decoded:
            decoded.load()
            assert decoded.format == "WEBP" and decoded.size == (128, 64)
            assert decoded.getchannel("A").tobytes() == alpha
        if endpoint.endswith("/download"):
            assert (
                result.headers["content-disposition"]
                == f'attachment; filename="kitshot-{MINE}-v1.webp"'
            )
        assert (
            client.get(endpoint, headers={"If-None-Match": result.headers["etag"]}).status_code
            == 304
        )
    thumb = client.get(f"/pictures/{old}?size=96")
    with Image.open(io.BytesIO(thumb.content)) as decoded:
        assert decoded.size == (96, 48) and decoded.mode == "RGBA"

    for action, fields in (
        ("restore", {"image_id": old}),
        ("pick", {"version": 1, "attempt": 0, "index": 0}),
    ):
        response = client.post(
            f"{url}/{action}",
            data={"career_id": career, **fields},
            headers={"Accept": "application/json"},
        )
        assert response.status_code == 409
        assert response.json() == {
            "ok": False,
            "error": "v1 is archived. You can view or download its WebP.",
        }
        assert conn.execute("SELECT id FROM images WHERE is_current=1").fetchone()[0] == current


def test_history_and_asset_guards_with_damaged_private_metadata(history):
    conn, client, root, _, (old, _, current), deadline, _ = history
    conn.execute("UPDATE portrait_cleanup SET manifest='broken' WHERE image_id=?", (old,))
    assert client.get(f"/players/{MINE}").status_code == 200
    conn.execute(
        "UPDATE portrait_cleanup SET manifest=NULL,last_error='InvalidOwnership: redirected mask'"
        " WHERE image_id=?",
        (old,),
    )
    assert "InvalidOwnership: redirected mask" in client.get(f"/players/{MINE}").text
    run_due_batch(conn, root, clock=lambda: deadline)
    archive, owner = conn.execute(
        "SELECT archive_path,retention_owner FROM images WHERE id=?", (old,)
    ).fetchone()
    assert (root / archive).is_file()
    master = conn.execute("SELECT master_path FROM images WHERE id=?", (current,)).fetchone()[0]
    for path, recorded_owner in ((None, owner), (master, owner), (archive, None)):
        conn.execute(
            "UPDATE images SET archive_path=?,retention_owner=? WHERE id=?",
            (path, recorded_owner, old),
        )
        assert client.get(f"/pictures/{old}").status_code == 404
        assert client.get(f"/pictures/{old}/download").status_code == 404
    conn.execute("UPDATE images SET storage_state='purged' WHERE id=?", (old,))
    assert "<td>v1</td>" not in client.get(f"/players/{MINE}").text


def test_unreconstructable_matte_surfaces_in_player_history(history):
    conn, client, root, _, (old, _, _), deadline, _ = history
    conn.execute("UPDATE images SET published_background='cutout' WHERE id=?", (old,))
    run_due_batch(conn, root, clock=lambda: deadline)
    row = conn.execute(
        "SELECT i.storage_state,i.master_path,q.last_error FROM images i"
        " JOIN portrait_cleanup q ON q.image_id=i.id WHERE i.id=?",
        (old,),
    ).fetchone()
    assert row["storage_state"] == "full" and (root / row["master_path"]).is_file()
    assert row["last_error"].startswith("UnreconstructableAppearance:")
    page = client.get(f"/players/{MINE}")
    assert page.status_code == 200
    assert "Full version kept" in page.text
    assert "cleanup scheduled for" not in page.text
    assert row["last_error"].partition(": ")[2] in page.text
    assert f'name="image_id" value="{old}"' in page.text
