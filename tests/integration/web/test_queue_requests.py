"""Queue group edits should keep the original request and its cancellation semantics."""

import pytest
from factories import ABROAD, NEWGEN, RIVAL, player, snapshot

from kitshot.pipeline import manual, queue_requests
from kitshot.pipeline.sync import run_sync


def test_group_change_preserves_promotion_and_rolls_back_stale_batch(conn, settings):
    people = [player(NEWGEN, club_id=RIVAL, pa=180), player(1001, club_id=ABROAD)]
    run_sync(conn, snapshot(people), settings, save_file="test.fm")
    manual.generate(conn, 1, [1001], settings, "b")
    assert manual.prioritize(conn, 1, NEWGEN, settings)
    conn.execute("UPDATE jobs SET skipped=7 WHERE unique_id=?", (NEWGEN,))

    def state():
        return [
            tuple(row)
            for row in conn.execute(
                "SELECT j.unique_id,j.group_name,p.pin,j.reason,j.skipped,j.rank,j.id"
                " FROM jobs j JOIN players p USING(career_id,unique_id)"
                " WHERE j.status='queued' ORDER BY j.unique_id"
            )
        ]

    def change(ids):
        queue_requests.change_group(
            conn, 1, ids, settings, "c", active_only=True, read_settings=lambda: settings
        )

    before = state()
    with pytest.raises(manual.ManualError):
        change([1001, 999999])
    assert state() == before
    change([NEWGEN, 1001])
    generated, promoted = state()
    assert generated == (1001, "c", "c", "requested: generate as C", *before[0][4:])
    assert promoted == (NEWGEN, "c", None, "requested: prioritize", 7, *before[1][5:])
    manual.cancel_many(conn, 1, [1001, NEWGEN], settings)
    assert conn.execute("SELECT pin FROM players WHERE unique_id=1001").fetchone()[0] is None
    assert [r[0] for r in state()] == [NEWGEN]


def test_redraw_uses_selected_quality_and_respects_lock(config_file):
    from contextlib import closing

    from PIL import Image
    from support.portrait_fixtures import insert_portrait
    from support.web import client_for, players_world, synced

    from kitshot.persistence import db
    from kitshot.persistence.settings import load_settings

    path = synced(config_file, players_world())
    settings = load_settings(defaults_path=config_file)
    with closing(db.connect(path)) as conn, client_for(config_file, path) as client:
        image_id = insert_portrait(
            conn,
            settings.paths.data_dir,
            {
                "career_id": 1,
                "unique_id": 1002,
                "version": 1,
                "master_path": "masters/sample.png",
                "is_current": 1,
            },
            Image.new("RGB", (16, 16)),
        )
        fields = {"career_id": "1", "action": "redraw", "uid": 1002, "group": "c"}
        assert 'value="redraw"' in client.get("/queue/search?quick=1002&quick_group=c").text
        conn.execute("INSERT INTO portrait_locks VALUES (1,1002,?,'today')", (image_id,))
        assert 'value="redraw"' not in client.get("/queue/search?quick=1002&quick_group=c").text
        assert (
            client.post(
                "/queue/action", data=fields, headers={"Accept": "application/json"}
            ).status_code
            == 409
        )
        conn.execute("DELETE FROM portrait_locks WHERE unique_id=1002")
        assert client.post("/queue/action", data=fields).status_code == 303
        row = conn.execute(
            "SELECT kind,group_name,manual FROM jobs WHERE unique_id=1002 AND status='queued'"
        ).fetchone()
        assert tuple(row) == ("redraw", "c", 1)
