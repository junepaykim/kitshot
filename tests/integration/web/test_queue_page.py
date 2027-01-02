"""The queue page and actions against synthetic save snapshots."""

import re
from contextlib import closing
from urllib.parse import parse_qs, urlsplit

from factories import ABROAD, NEWGEN, RIVAL, player
from support.web import KOREAN_WINDOWS, client_for, fake_worker, players_world, synced

from kitshot.persistence import db
from kitshot.persistence.settings import set_overrides


def ids(html):
    return [int(uid) for uid in re.findall(r'data-queue-uid="(\d+)"', html)]


def test_queue_filters_pagination_and_dashboard_order(config_file):
    world = [
        player(NEWGEN + i, name=f"Person {105 - i:03}", pa=180, club_id=RIVAL) for i in range(105)
    ]
    path = synced(config_file, world)
    with closing(db.connect(path)) as conn:
        conn.execute("UPDATE jobs SET tier=2,rank=unique_id,group_name='b'")
        conn.execute("UPDATE jobs SET tier=0,manual=1 WHERE unique_id=?", (NEWGEN,))
        conn.execute("UPDATE jobs SET tier=1 WHERE unique_id=?", (NEWGEN + 1,))
        conn.execute("UPDATE jobs SET status='running' WHERE unique_id=?", (NEWGEN + 2,))
        conn.execute("UPDATE jobs SET skipped=1 WHERE unique_id=?", (NEWGEN + 3,))
        set_overrides(conn, {"display.hide_abilities": True}, config_file)
    with client_for(config_file, path) as client:
        visible = ids(client.get("/queue").text)
        rest = ids(client.get("/queue?page=2").text)
        expected = [NEWGEN + 2, NEWGEN, NEWGEN + 1]
        expected += list(range(NEWGEN + 104, NEWGEN + 3, -1)) + [NEWGEN + 3]
        assert visible == expected[:100]
        assert rest == expected[100:]
        assert ids(client.get("/queue?scope=manual").text) == [NEWGEN]
        assert ids(client.get("/queue?scope=auto&group=a").text) == []
        assert ids(client.get(f"/queue?q={NEWGEN + 8}").text) == [NEWGEN + 8]
        assert ids(client.get("/queue?q=Person+001").text) == [NEWGEN + 104]
        assert ids(client.get(f"/queue?q=Club+{RIVAL}").text) == visible
        assert ids(client.get("/queue/part?page=2").text) == rest
        dashboard = client.get("/status").text
        preview = dashboard.split('id="queue-list"')[1].split("</details>")[0]
        assert [
            int(uid) for uid in re.findall(r'<td><a href="/players/(\d+)">', preview)
        ] == expected[:15]
        assert 'href="/queue?scope=manual"' in dashboard
        assert 'href="/queue">View all' in dashboard
        with closing(db.connect(path)) as conn:
            set_overrides(conn, {"display.hide_abilities": False}, config_file)
        expected = [NEWGEN + 2, NEWGEN, NEWGEN + 1]
        expected += list(range(NEWGEN + 4, NEWGEN + 105)) + [NEWGEN + 3]
        assert ids(client.get("/queue").text) == expected[:100]
        dashboard = client.get("/status").text
        preview = dashboard.split('id="queue-list"')[1].split("</details>")[0]
        assert [
            int(uid) for uid in re.findall(r'<td><a href="/players/(\d+)">', preview)
        ] == expected[:15]


def test_queue_quick_search_and_management_json_and_native(config_file):
    path = synced(
        config_file,
        players_world()
        + [
            player(2001, name="Second Person", club_id=ABROAD),
            player(2002, name="Unknown Age", age=None, club_id=ABROAD),
        ],
    )
    with closing(db.connect(path)) as conn:
        conn.execute("INSERT INTO photos(unique_id,game) VALUES(1002,1)")
    worker = fake_worker(config_file, path)
    with client_for(config_file, path, worker) as client:
        page = client.get("/queue?quick=Famous&quick_group=c").text
        assert "Famous Striker" in page and 'value="generate"' in page
        assert "Existing photo" in page
        assert 'name="group" value="c"' in page
        refusal = client.get("/queue/search?quick=Unknown").text
        assert "Unknown Age" in refusal and "disabled" in refusal
        assert 'value="generate"' not in refusal
        korean = client.get("/queue", headers=KOREAN_WINDOWS).text
        assert "대기열" in korean and "빠른 추가" in korean

        def post(action, uid, *, native=False, **fields):
            return client.post(
                "/queue/action",
                data={"career_id": "1", "action": action, "uid": uid, **fields},
                headers={} if native else {"Accept": "application/json"},
            )

        def state(uid):
            with closing(db.connect(path)) as conn:
                return conn.execute(
                    "SELECT j.*,p.pin FROM jobs j JOIN players p USING(career_id,unique_id)"
                    " WHERE j.unique_id=? AND j.status='queued'",
                    (uid,),
                ).fetchone()

        assert post("generate", 1002, group="c").json()["ok"]
        assert (state(1002)["group_name"], state(1002)["manual"], state(1002)["pin"]) == (
            "c",
            1,
            "c",
        )
        native = post("generate", 2001, native=True, group="a", next="/queue?scope=manual")
        assert native.status_code == 303
        assert parse_qs(urlsplit(native.headers["location"]).query)["scope"] == ["manual"]
        assert state(2001)["group_name"] == "a"
        assert 'value="front"' in client.get("/queue?scope=manual").text
        before = state(1002)["rank"]
        assert post("front", 1002).json()["ok"]
        assert state(1002)["rank"] < before
        assert post("group", [1002, 2001], group="b").json()["ok"]
        assert state(1002)["group_name"] == state(2001)["group_name"] == "b"
        auto = NEWGEN + 2
        pin = state(auto)["pin"]
        assert post("prioritize", auto).json()["ok"]
        assert (state(auto)["manual"], state(auto)["tier"], state(auto)["pin"]) == (1, 0, pin)
        cancellation = post("cancel", [1002, 2001, auto], native=True)
        assert cancellation.status_code == 303 and "msg=" in cancellation.headers["location"]
        assert state(1002) is None and state(2001) is None
        assert state(auto)["manual"] == 0
        assert post("never", auto).json()["ok"]
        assert state(auto) is None
        with closing(db.connect(path)) as conn:
            assert (
                conn.execute("SELECT pin FROM players WHERE unique_id=?", (auto,)).fetchone()[0]
                == "never"
            )
        stale = post("generate", 1002, career_id="2")
        assert stale.status_code == 409 and not stale.json()["ok"]
        assert state(1002) is None
        missing = client.post(
            "/queue/action",
            data={"career_id": "1", "action": "generate", "uid": 1002},
            headers={"X-CSRF-Token": "bad", "Accept": "application/json"},
        )
        assert missing.status_code == 403
        assert state(1002) is None


def test_queue_stale_job_actions_do_not_change_running_or_manual_job(config_file):
    path = synced(config_file, players_world())
    with client_for(config_file, path) as client, closing(db.connect(path)) as conn:
        job = conn.execute("SELECT id,revision FROM jobs WHERE unique_id=1001").fetchone()
        fields = {"career_id": "1", "uid": "1001", "job": job["id"], "revision": job["revision"]}
        conn.execute("UPDATE jobs SET status='running' WHERE id=?", (job["id"],))
        for operation in ("never", "prioritize", "group", "front", "cancel"):
            response = client.post(
                "/queue/action",
                data={**fields, "action": operation},
                headers={"Accept": "application/json"},
            )
            if operation != "cancel":
                assert response.status_code == 409
            assert (
                conn.execute("SELECT status FROM jobs WHERE id=?", (job["id"],)).fetchone()[0]
                == "running"
            )
        conn.execute("UPDATE jobs SET manual=1,status='queued',tier=0 WHERE id=?", (job["id"],))
        response = client.post(
            "/queue/action",
            data={**fields, "action": "never"},
            headers={"Accept": "application/json"},
        )
        assert response.status_code == 409
        assert conn.execute("SELECT manual FROM jobs WHERE id=?", (job["id"],)).fetchone()[0] == 1


def test_quick_redraw_selected_group_and_refusals(config_file):
    from PIL import Image
    from support.portrait_fixtures import insert_portrait

    from kitshot.persistence.settings import load_settings

    path = synced(config_file, players_world())
    with closing(db.connect(path)) as conn:
        settings = load_settings(conn, config_file)
        image = insert_portrait(
            conn,
            settings.paths.data_dir,
            {
                "career_id": 1,
                "unique_id": 1002,
                "version": 1,
                "master_path": "synthetic.png",
                "is_current": 1,
            },
            Image.new("RGB", (8, 8)),
        )
    with client_for(config_file, path) as client, closing(db.connect(path)) as conn:
        fragment = client.get("/queue/search?quick=1002&quick_group=c").text
        assert 'value="redraw"' in fragment
        assert 'name="group" value="c"' in fragment
        form = {"career_id": "1", "uid": 1002, "group": "c", "action": "redraw"}
        conn.execute(
            "INSERT INTO portrait_locks(career_id,unique_id,image_id,locked_at) VALUES(1,1002,?,'today')",
            (image,),
        )
        locked = client.get("/queue/search?quick=1002&quick_group=c").text
        assert "disabled" in locked and 'value="redraw"' not in locked
        assert (
            client.post(
                "/queue/action", data=form, headers={"Accept": "application/json"}
            ).status_code
            == 409
        )
        conn.execute("DELETE FROM portrait_locks WHERE unique_id=1002")
        response = client.post("/queue/action", data=form, headers={"Accept": "application/json"})
        assert response.json()["ok"]
        job = conn.execute(
            "SELECT j.kind,j.group_name,j.manual,p.pin FROM jobs j JOIN players p USING(career_id,unique_id)"
            " WHERE j.unique_id=1002 AND j.status='queued'"
        ).fetchone()
        assert tuple(job) == ("redraw", "c", 1, None)


def test_queue_worker_bar_skip_and_generate_now(config_file):
    from dataclasses import replace
    from unittest.mock import Mock

    from kitshot.core.job_records import JobFilter
    from kitshot.persistence import jobs
    from kitshot.runtime.contracts import WorkerControl, WorkerStatus

    path = synced(config_file, players_world())
    with closing(db.connect(path)) as conn:
        current = jobs.queued_jobs(conn, 1, JobFilter())[0]
        conn.execute("UPDATE jobs SET status='running' WHERE id=?", (current.id,))
    worker = Mock(spec=WorkerControl)
    worker.status.return_value = WorkerStatus(
        "running",
        "Drawing",
        current,
        False,
        False,
        False,
        True,
        0,
        0,
        None,
        (),
        reason="drawing",
        values={"name": current.name, "kind": current.kind, "group": current.group},
    )
    worker.skip.return_value = True
    worker.generate_now.return_value = True
    with client_for(config_file, path, worker) as client:
        page = client.get("/queue").text
        assert 'action="/worker/skip" data-queue-action' in page
        assert current.name in page
        assert 'action="/worker/generate-now" data-queue-action' not in page
        form = {"career_id": "1", "job": current.id, "revision": current.revision, "next": "/queue"}
        response = client.post(
            "/worker/skip", data={**form, "career_id": "2"}, headers={"Accept": "application/json"}
        )
        assert response.status_code == 409
        worker.skip.assert_not_called()
        assert client.post(
            "/worker/skip", data=form, headers={"Accept": "application/json"}
        ).json()["ok"]
        worker.skip.assert_called_once_with(current.id, revision=current.revision)
        worker.status.return_value = replace(
            worker.status.return_value,
            state="waiting",
            reason="fm_running",
            current=None,
        )
        page = client.get("/queue/part").text
        assert 'action="/worker/generate-now" data-queue-action' in page
        assert 'action="/worker/skip" data-queue-action' not in page
        response = client.post("/worker/generate-now", data={"career_id": "1", "next": "/queue"})
        assert response.status_code == 303 and response.headers["location"] == "/queue"
        worker.generate_now.assert_called_once_with(1)
