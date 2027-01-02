"""Queue ordering and whole-save search against synthetic careers."""

from factories import ABROAD, NEWGEN, RIVAL, player, snapshot, staff_member

from kitshot.core.job_records import JobFilter
from kitshot.persistence import jobs
from kitshot.pipeline.sync import run_sync
from kitshot.web.filters import QueueFilter
from kitshot.web.queries import dashboard, queue


def test_queue_order_filters_and_pagination(conn, settings):
    people = [
        player(NEWGEN + i, name=f"Player {120 - i:03}", club_id=RIVAL, pa=180) for i in range(120)
    ]
    run_sync(conn, snapshot(people, staff=[staff_member(4001)]), settings, save_file="career.fm")
    conn.execute("UPDATE jobs SET tier=2,rank=-unique_id,group_name='a'")
    conn.execute("UPDATE jobs SET tier=0,manual=1 WHERE unique_id=?", (NEWGEN,))
    conn.execute("UPDATE jobs SET tier=1 WHERE unique_id=?", (NEWGEN + 1,))
    conn.execute("UPDATE jobs SET status='running' WHERE unique_id=?", (NEWGEN + 2,))
    conn.execute("UPDATE jobs SET skipped=1 WHERE unique_id=?", (NEWGEN + 3,))
    models = ("player", "staff", "journalist")

    def ids(rows):
        return [r["unique_id"] for r in rows]

    visible, total = queue.queue_page(
        conn, 1, hide_abilities=False, role_models=models, resident_model="staff", per_page=200
    )
    expected = [NEWGEN + 2] + [
        j.unique_id
        for j in jobs.queued_jobs(conn, 1, JobFilter(), role_models=models, resident_model="staff")
    ]
    assert total == 121
    assert ids(visible) == expected
    first, _ = queue.queue_page(conn, 1)
    second, _ = queue.queue_page(conn, 1, QueueFilter(page=2))
    assert len(first) == 100 and len(second) == 21
    hidden = first + second
    assert ids(hidden[:3]) == [NEWGEN + 2, NEWGEN, NEWGEN + 1]
    assert ids(hidden[-1:]) == [NEWGEN + 3]
    names = [r["name"].lower() for r in hidden[3:-1]]
    assert names == sorted(names)
    assert dashboard.queue(conn, 1) == first[:15]
    assert queue.queue_counts(conn, 1) == {
        "total": 121,
        "manual": 1,
        "auto": 120,
        "a": 121,
        "b": 0,
        "c": 0,
        "queued": 120,
    }
    assert ids(queue.queue_page(conn, 1, QueueFilter(scope="manual"))[0]) == [NEWGEN]
    assert not queue.queue_page(conn, 1, QueueFilter(group="b"))[0]
    assert ids(queue.queue_page(conn, 1, QueueFilter(q=str(NEWGEN + 1)))[0]) == [NEWGEN + 1]


def test_quick_search_includes_people_outside_picture_targets(conn, settings):
    run_sync(
        conn,
        snapshot(
            [
                player(1001, name="Synthetic Star", club_id=ABROAD),
                player(1002, name="Synthetic Unknown", age=None, club_id=ABROAD),
            ]
        ),
        settings,
        save_file="career.fm",
    )
    rows = queue.quick_search(conn, 1, "Synthetic", settings)
    assert [(r["unique_id"], r["action"], r["refusal"]) for r in rows] == [
        (1001, "generate", None),
        (1002, None, "age_unknown"),
    ]
    assert queue.quick_search(conn, 1, "1001", settings) == rows[:1]
    conn.execute("UPDATE players SET present=0 WHERE unique_id=1001")
    assert not queue.quick_search(conn, 1, "1001", settings)
