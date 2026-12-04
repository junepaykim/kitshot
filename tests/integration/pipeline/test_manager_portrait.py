"""Manager actions through the same database and pack writer as My Club."""

from dataclasses import replace

import pytest
from factories import player, snapshot, staff_member
from PIL import Image

from kitshot.persistence import club_queries, portrait_locks
from kitshot.pipeline import manager_portrait as manager
from kitshot.pipeline import manual, publish
from kitshot.pipeline.custom_portraits import clear_portrait, set_portrait
from kitshot.pipeline.sync import run_sync

UID = 4321
COACH = 4322


@pytest.fixture
def world(conn, settings, tmp_path):
    settings = replace(
        settings,
        staff=replace(settings.staff, enabled=False, include_human_manager=False),
        paths=replace(settings.paths, fm_user_dir=tmp_path / "fm", data_dir=tmp_path / "store"),
    )
    staff = [
        staff_member(UID, name="Sam", human=True),
        staff_member(COACH, name="Coach"),
        staff_member(UID + 2, name="Alex", human=True),
        staff_member(UID + 3, name="Sam", human=True),
    ]
    c = run_sync(
        conn, snapshot([player(1001)], staff=staff), settings, save_file="career.fm"
    ).career
    return c, settings


def add_image(conn, career, settings, version, *, current=False, passed=True, held=None):
    path = f"masters/{career.key}/{UID}/v{version:03}.png"
    master = settings.paths.data_dir / path
    master.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (12, 16), (version, 20, 70)).save(master)
    return conn.execute(
        "INSERT INTO images (career_id,unique_id,version,reason,group_name,model,prompt,negative_prompt,"
        " seed,master_path,check_result,is_current,created_at,held)"
        " VALUES (?,?,?,'redraw','a','model','p','n',42,?,?,?,'today',?) RETURNING id",
        (
            career.id,
            UID,
            version,
            path,
            '{"passed":true}' if passed else '{"passed":false}',
            current,
            held,
        ),
    ).fetchone()[0]


def test_manager_read_model_includes_every_present_manager(conn, world):
    career, settings = world
    current = add_image(conn, career, settings, 5, current=True)
    kept = add_image(conn, career, settings, 2, held="locked")
    add_image(conn, career, settings, 1, passed=False)
    missing = add_image(conn, career, settings, 3)
    path = conn.execute("SELECT master_path FROM images WHERE id=?", (missing,)).fetchone()[0]
    (settings.paths.data_dir / path).unlink()
    conn.execute("UPDATE players SET pin='never',in_scope=0,club_id=NULL WHERE unique_id=?", (UID,))
    manager.keep(conn, career.id, UID, current, settings)
    manager.generate(conn, career.id, UID + 2, settings)
    conn.execute("UPDATE jobs SET status='failed' WHERE unique_id=?", (UID + 2,))
    manager.generate(conn, career.id, UID + 3, settings)
    rows = club_queries.human_managers(conn, career.id, settings.paths.data_dir)
    assert [r["unique_id"] for r in rows] == [UID + 2, UID, UID + 3]
    failed, row, waiting = rows
    assert failed["latest_failed"] and failed["current"] is None
    assert row["club"] is None and not row["in_scope"] and row["pin"] == "never"
    assert row["group_name"] is None and row["current"]["id"] == row["locked_image_id"] == current
    assert row["current"]["version"] == 5 and row["current"]["qc_passed"]
    assert [(i["id"], i["held"], i["display_kind"]) for i in row["history"]] == [
        (kept, "locked", "redraw")
    ]
    assert (
        waiting["job_status"] == "queued"
        and waiting["job_manual"]
        and waiting["job_display_kind"] == "initial"
    )
    conn.execute("UPDATE players SET present=0 WHERE unique_id=?", (UID + 3,))
    assert len(club_queries.human_managers(conn, career.id, settings.paths.data_dir)) == 2


def test_generate_deduplicates_and_enable_only_clears_never(conn, world):
    c, s = world
    manual.set_pin(conn, c.id, [UID], "never", s)
    manager.enable(conn, c.id, UID, s)
    pin = "SELECT pin FROM players WHERE unique_id=?"
    assert conn.execute(pin, (UID,)).fetchone()[0] is None
    manual.set_pin(conn, c.id, [UID], "never", s)
    manager.generate(conn, c.id, UID, s)
    manager.generate(conn, c.id, UID, s)
    manager.enable(conn, c.id, UID, s)
    assert conn.execute(pin, (UID,)).fetchone()[0] == "a"
    jobs = "SELECT kind,group_name,manual FROM jobs WHERE unique_id=? AND status='queued'"
    assert [tuple(r) for r in conn.execute(jobs, (UID,))] == [("initial", "a", 1)]
    conn.execute("UPDATE jobs SET status='running' WHERE unique_id=?", (UID,))
    with pytest.raises(manual.ManualError) as busy:
        manager.generate(conn, c.id, UID, s)
    assert busy.value.code == "drawing"
    conn.execute("UPDATE jobs SET status='done' WHERE unique_id=?", (UID,))
    add_image(conn, c, s, 1, current=True)
    manual.set_pin(conn, c.id, [UID], "b", s)
    manager.generate(conn, c.id, UID, s)
    assert [tuple(r) for r in conn.execute(jobs, (UID,))] == [("redraw", "b", 1)]


def test_choose_locks_and_publishes_then_keep_unlock_and_reject_unsafe(conn, world):
    c, s = world
    first = add_image(conn, c, s, 1)
    second = add_image(conn, c, s, 2, current=True)
    bad = add_image(conn, c, s, 3, passed=False)
    manager.choose(conn, c.id, UID, second, s, expected_current=second)
    assert portrait_locks.image_id(conn, c.id, UID) == second
    with pytest.raises(manual.ManualError) as error:
        manager.generate(conn, c.id, UID, s)
    assert error.value.code == "portrait_locked"
    with pytest.raises(manual.ManualError) as error:
        manager.choose(conn, c.id, UID, bad, s, expected_current=second)
    assert error.value.code == "failed_check"
    result = manager.choose(conn, c.id, UID, first, s, expected_current=second)
    assert result.version == 1 and result.publication.active
    assert portrait_locks.image_id(conn, c.id, UID) == first
    assert manager.publication_state(conn, s, c, UID).state == "published"
    for action in (
        lambda: manager.choose(conn, c.id, UID, second, s, expected_current=second),
        lambda: manager.choose(conn, c.id, UID, second, s, expected_current=None),
        lambda: manager.keep(conn, c.id, UID, second, s),
        lambda: manager.publish(conn, c.id, UID, second, s),
    ):
        with pytest.raises(manual.ManualError) as error:
            action()
        assert error.value.code == "picture_changed"
    assert portrait_locks.image_id(conn, c.id, UID) == first
    manager.unlock(conn, c.id, UID, s)
    assert portrait_locks.image_id(conn, c.id, UID) is None


@pytest.mark.parametrize(
    "action",
    [
        lambda db, c, uid, s: manager.generate(db, c, uid, s),
        lambda db, c, uid, s: manager.enable(db, c, uid, s),
        lambda db, c, uid, s: manager.keep(db, c, uid, 42, s),
        lambda db, c, uid, s: manager.unlock(db, c, uid, s),
        lambda db, c, uid, s: manager.choose(db, c, uid, 42, s, expected_current=None),
        lambda db, c, uid, s: manager.publish(db, c, uid, 42, s),
    ],
)
def test_action_requires_present_manager_and_active_career(conn, world, action):
    c, s = world
    conn.execute("UPDATE players SET present=0 WHERE unique_id=?", (UID,))
    for uid in (COACH, 1001, UID, 999999):
        with pytest.raises(manual.ManualError) as error:
            action(conn, c.id, uid, s)
        assert error.value.code == "not_manager"
    run_sync(
        conn, snapshot(career="two", file_name="two.fm"), s, save_file="two.fm", save_mtime=1000
    )
    with pytest.raises(manual.CareerChanged):
        action(conn, c.id, UID, s)


def test_publication_state_checks_both_aliases_and_retry_keeps_selection(conn, world, monkeypatch):
    c, s = world
    no_folder = replace(s, paths=replace(s.paths, fm_user_dir=None))
    assert manager.publication_state(conn, no_folder, c, UID).state == "no_folder"

    def state():
        return manager.publication_state(conn, s, c, UID)

    assert state().state == "nothing"
    assert not s.paths.fm_user_dir.exists()
    image = add_image(conn, c, s, 1, current=True)
    with pytest.raises(publish.FolderNotSetError):
        manager.publish(conn, c.id, UID, image, s, read_settings=lambda: no_folder)
    conn.execute("UPDATE players SET pin='never' WHERE unique_id=?", (UID,))
    assert state().state == "never"
    conn.execute("UPDATE players SET pin=NULL WHERE unique_id=?", (UID,))
    assert state().state == "pending"
    conn.execute("UPDATE images SET published_path='somewhere-else' WHERE id=?", (image,))
    assert state().state == "stale"
    assert not s.paths.fm_user_dir.exists()

    def identities():
        return [
            list(map(tuple, conn.execute(q)))
            for q in (
                "SELECT * FROM jobs ORDER BY id",
                "SELECT id,is_current,seed,master_path FROM images ORDER BY id",
            )
        ]

    before = identities()
    with monkeypatch.context() as patch:

        def fail(*args, **kwargs):
            raise OSError("disk full")

        patch.setattr(publish, "write_config", fail)
        with pytest.raises(OSError, match="disk full"):
            manager.publish(conn, c.id, UID, image, s)
    assert identities() == before
    result = manager.publish(conn, c.id, UID, image, s)
    png = s.paths.fm_user_dir / state().relative_path
    assert result.publication.active and state().state == "published"
    xml = png.parent / "config.xml"
    good = xml.read_text()
    for contents in (
        None,
        "<broken",
        good + "<bad>",
        good.replace(f"r-{UID}", f"r-{COACH}"),
        good.replace(f'from="{UID}"', 'from="wrong"', 1),
        good.replace(
            f'from="{UID}" to="graphics/pictures/person/r-',
            'from="wrong" to="graphics/pictures/person/r-',
        ),
        "<!DOCTYPE record>" + good,
        b'<?xml version="1.0" encoding="zyx-fake"?>' + good.encode(),
    ):
        if contents is None:
            xml.unlink()
        elif isinstance(contents, bytes):
            xml.write_bytes(contents)
        else:
            xml.write_text(contents)
        assert state().state == "mapping_missing"
    xml.write_text(good)
    with monkeypatch.context() as patch:
        patch.setattr(manager, "_MAX_CONFIG_BYTES", 10)
        assert state().state == "mapping_missing"
    png.unlink()
    assert state().state == "file_missing"
    manager.publish(conn, c.id, UID, image, s)
    assert identities() == before and state().state == "published"
    run_sync(
        conn, snapshot(career="two", file_name="two.fm"), s, save_file="two.fm", save_mtime=1000
    )
    assert state().state == "inactive"
    with pytest.raises(manual.CareerChanged):
        manager.publish(conn, c.id, UID, image, s, active_only=False)


def test_custom_selection_with_never_pin_uses_digest_and_preserves_ai_lock(conn, world):
    c, s = world
    image = add_image(conn, c, s, 1, current=True)
    manager.keep(conn, c.id, UID, image, s)
    manual.set_pin(conn, c.id, [UID], "never", s)
    from io import BytesIO

    data = BytesIO()
    Image.new("RGB", (12, 16), "blue").save(data, "PNG")
    set_portrait(conn, s, c.id, UID, data.getvalue())
    selected = manager.publication_state(conn, s, c, UID)
    assert selected.state == "published" and isinstance(selected.selection, str)
    assert selected.relative_path.name == f"{UID}-{selected.selection}.png"
    row = next(
        r
        for r in club_queries.human_managers(conn, c.id, s.paths.data_dir)
        if r["unique_id"] == UID
    )
    assert (
        row["custom_portrait"]
        and row["custom_published"]
        and row["custom_digest"] == selected.selection
    )
    assert row["locked_image_id"] == image
    with pytest.raises(manual.ManualError) as error:
        manager.keep(conn, c.id, UID, image, s)
    assert error.value.code == "picture_changed"
    with pytest.raises(manual.ManualError) as error:
        manager.publish(conn, c.id, UID, "old-digest", s)
    assert error.value.code == "picture_changed"
    conn.execute("UPDATE custom_portraits SET published=0")
    assert manager.publication_state(conn, s, c, UID).state == "pending"
    manager.publish(conn, c.id, UID, selected.selection, s)
    assert manager.publication_state(conn, s, c, UID).state == "published"
    clear_portrait(conn, s, c.id, UID)
    assert portrait_locks.image_id(conn, c.id, UID) == image
    assert manager.publication_state(conn, s, c, UID).state == "never"


def test_choose_commits_checked_selection_and_lock_together_before_failed_publish(
    conn, world, monkeypatch
):
    c, s = world
    old = add_image(conn, c, s, 1, held="locked")
    current = add_image(conn, c, s, 2, current=True)

    def interrupted(*args, **kwargs):
        assert not conn.in_transaction
        assert portrait_locks.image_id(conn, c.id, UID) == old
        assert conn.execute("SELECT id FROM images WHERE is_current=1").fetchone()[0] == old
        raise publish.PublishError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(publish, "publish_pack", interrupted)
        with pytest.raises(publish.PublishError, match="interrupted"):
            manager.choose(conn, c.id, UID, old, s, expected_current=current)
    assert manager.publication_state(conn, s, c, UID).state == "pending"
    manager.publish(conn, c.id, UID, old, s)
    assert manager.publication_state(conn, s, c, UID).state == "published"
    assert portrait_locks.image_id(conn, c.id, UID) == old


def test_retry_rechecks_selection_after_waiting_for_publication_lock(conn, world, monkeypatch):
    from contextlib import contextmanager

    c, s = world
    image = add_image(conn, c, s, 1, current=True)
    take_lock = publish.publish_lock

    @contextmanager
    def switch_while_waiting(data_dir):
        conn.execute("UPDATE images SET is_current=0 WHERE id=?", (image,))
        add_image(conn, c, s, 2, current=True)
        with take_lock(data_dir):
            yield

    monkeypatch.setattr(publish, "publish_lock", switch_while_waiting)
    with pytest.raises(manual.ManualError) as error:
        manager.publish(conn, c.id, UID, image, s)
    assert error.value.code == "picture_changed" and not s.paths.fm_user_dir.exists()


def test_keep_validates_current_master_and_its_check(conn, world):
    c, s = world
    image = add_image(conn, c, s, 1, current=True, passed=False)
    with pytest.raises(manual.ManualError) as error:
        manager.keep(conn, c.id, UID, image, s)
    assert error.value.code == "failed_check"
    conn.execute("""UPDATE images SET check_result='{"passed":true}',master_path='missing.png'""")
    with pytest.raises(manual.ManualError) as error:
        manager.keep(conn, c.id, UID, image, s)
    assert error.value.code == "file_missing"
    assert portrait_locks.image_id(conn, c.id, UID) is None


def test_pending_policy_for_another_person_does_not_hide_a_live_export(conn, world):
    from kitshot.persistence import publication

    c, s = world
    image = add_image(conn, c, s, 1, current=True)
    manager.publish(conn, c.id, UID, image, s)
    publication.mark_pending(conn)
    conn.execute("INSERT INTO photos VALUES (?,1,0)", (COACH,))
    assert manager.publication_state(conn, s, c, UID).state == "published"
    conn.execute("INSERT INTO photos VALUES (?,1,0)", (UID,))
    assert manager.publication_state(conn, s, c, UID).state == "pending"
