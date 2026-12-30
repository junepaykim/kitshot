"""Manager actions through the same database and pack writer as My Club."""

import json
from dataclasses import asdict, replace
from unittest.mock import Mock

import pytest
from factories import MY_CLUB, player, snapshot, staff_member
from fakes import FakeRenderer, FakeTagger
from PIL import Image
from support.portrait_fixtures import insert_portrait

from kitshot.core.job_records import Job, JobFilter
from kitshot.core.kit_values import ClubKits, GameShirt, Kit, KitTable, game_kits
from kitshot.core.manager_studio import StudioSettings
from kitshot.core.settings_values import IMAGE_MODELS
from kitshot.core.traits import sample_sheet
from kitshot.persistence import club_queries, jobs, masks, portrait_locks, publication
from kitshot.persistence.settings import set_override
from kitshot.persistence.sheet_store import load_man_sheet, load_sheet, select_sheet, store_sheet
from kitshot.pipeline import manager_portrait as manager
from kitshot.pipeline import manual, publish
from kitshot.pipeline.custom_portraits import clear_portrait, set_portrait
from kitshot.pipeline.draw_files import job_from_wire
from kitshot.pipeline.portrait_setup import studio_preview
from kitshot.pipeline.sync import run_sync
from kitshot.pipeline.worker import Worker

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
    master = f"masters/{career.key}/{UID}/v{version:03}.png"
    row = {"career_id": career.id, "unique_id": UID, "version": version, "master_path": master}
    row.update(model="model", prompt="p", negative_prompt="n", seed=42, created_at="today")
    row.update(is_current=current, held=held, applied_at=None)
    row["check_result"] = '{"passed":true}' if passed else '{"passed":false}'
    portrait = Image.new("RGB", (12, 16), (version, 20, 70))
    return insert_portrait(conn, settings.paths.data_dir, row, portrait)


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
    assert [(i["id"], i["held"]) for i in row["drafts_tab"]] == [(kept, "locked")]
    assert row["applied"] == [] and row["revert_target"] is None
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
        lambda db, c, uid, s: manager.revert(db, c, uid, s, expected_current=None),
        lambda db, c, uid, s: manager.draw_drafts(db, c, uid, StudioSettings("man"), 2, s),
        lambda db, c, uid, s: manager.choose_draft(
            db, c, "one", uid, 42, 0, 0, s, expected_current=None
        ),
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


@pytest.mark.parametrize("action", ["choose", "publish"])
def test_explicit_choice_pins_the_selected_image_group_over_a_game_photo(conn, world, action):
    c, s = world
    s = replace(s, facepacks=replace(s.facepacks, ignore_at_my_club=False))
    current = add_image(conn, c, s, 1, current=True)
    selected = add_image(conn, c, s, 2) if action == "choose" else current
    conn.execute("UPDATE images SET group_name='b' WHERE id=?", (selected,))
    conn.execute("INSERT INTO photos (unique_id,game) VALUES (?,1)", (UID,))
    assert publish.withheld_reason(conn, c.id, UID, False, s.paths.data_dir) == "game_photo"
    if action == "choose":
        manager.choose(conn, c.id, UID, selected, s, expected_current=current)
    else:
        manager.publish(conn, c.id, UID, selected, s)
    state = manager.publication_state(conn, s, c, UID)
    assert state.state == "published" and state.selection == selected
    assert conn.execute("SELECT pin FROM players WHERE unique_id=?", (UID,)).fetchone()[0] == "b"


def test_publish_with_failed_quality_check_keeps_pin_and_pack_empty(conn, world):
    c, s = world
    s = replace(s, facepacks=replace(s.facepacks, ignore_at_my_club=False))
    image = add_image(conn, c, s, 1, current=True, passed=False)
    conn.execute("INSERT INTO photos (unique_id,game) VALUES (?,1)", (UID,))
    assert publish.withheld_reason(conn, c.id, UID, False, s.paths.data_dir) == "quality_check"
    result = manager.publish(conn, c.id, UID, image, s)
    assert result.publication.mapped == 0
    state = manager.publication_state(conn, s, c, UID)
    assert state.state == "pending" and not (s.paths.fm_user_dir / state.relative_path).exists()
    assert conn.execute("SELECT pin FROM players WHERE unique_id=?", (UID,)).fetchone()[0] is None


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
    s = replace(s, facepacks=replace(s.facepacks, ignore_at_my_club=False))
    image = add_image(conn, c, s, 1, current=True)
    conn.execute("INSERT INTO photos (unique_id,game) VALUES (?,1)", (UID,))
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
    assert conn.execute("SELECT pin FROM players WHERE unique_id=?", (UID,)).fetchone()[0] is None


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


@pytest.fixture
def studio_worker(conn, world):
    _, settings = world
    career = jobs.load_career(conn)
    settings = replace(
        settings,
        style=replace(settings.style, staff_gender="male"),
        groups=replace(settings.groups, a=replace(settings.groups.a, candidates=2)),
        reference=replace(settings.reference, enabled=True),
        facepacks=replace(settings.facepacks, ignore_at_my_club=False),
    )
    renderer = FakeRenderer()
    tagger = FakeTagger(default="boy")
    kits = KitTable({}, ClubKits(Kit(("red",)), Kit(("green",))))
    worker = Worker(
        conn,
        settings,
        kits,
        career,
        renderer_factory=lambda _: renderer,
        tagger_factory=lambda: tagger,
        fm_check=lambda: False,
        log=lambda *_: None,
    )
    return worker, renderer, tagger


def test_studio_draw_refusals_and_atomic_queue(conn, world):
    c, s = world
    original = StudioSettings("man", outfit_prompt="원래 모습")
    club_queries.store_studio(conn, c.id, UID, original)
    with pytest.raises(manual.ManualError) as exc:
        manager.draw_drafts(conn, c.id, UID, StudioSettings("bad"), 4, s)
    assert exc.value.code == "studio_gender"

    def draw(n=2, uid=UID):
        manager.draw_drafts(conn, c.id, uid, StudioSettings("man", outfit_prompt="새 모습"), n, s)

    for count in (0, 3, 5, None, 2.5, True):
        with pytest.raises(manual.ManualError, match="1, 2, 4, or 8") as invalid:
            draw(count)
        assert invalid.value.code == "draft_count"
    with pytest.raises(manual.ManualError) as wrong:
        draw(uid=COACH)
    assert wrong.value.code == "not_manager"
    conn.execute("UPDATE players SET pin='never' WHERE unique_id=?", (UID,))
    with pytest.raises(manual.ManualError, match="Enable"):
        draw()
    manager.enable(conn, c.id, UID, s)
    manager.generate(conn, c.id, UID, s)
    jid = conn.execute("SELECT id FROM jobs WHERE unique_id=?", (UID,)).fetchone()[0]
    conn.execute("UPDATE jobs SET status='running' WHERE id=?", (jid,))
    with pytest.raises(manual.ManualError) as busy:
        draw()
    assert busy.value.code == "busy"
    assert club_queries.studio_settings(conn, c.id, UID) == original
    conn.execute("UPDATE jobs SET status='queued' WHERE id=?", (jid,))
    draw()
    draw(4)
    assert [
        tuple(r)
        for r in conn.execute("SELECT id, manual, kind, drafts FROM jobs WHERE unique_id=?", (UID,))
    ] == [(jid, 1, "initial", 4)]
    assert club_queries.studio_settings(conn, c.id, UID) == StudioSettings("man", "새 모습")


@pytest.mark.parametrize(
    ("drafts", "gender", "model"),
    [(2, "woman", "realvis"), (8, "man", "animagine"), (4, "man", "zimage_turbo")],
)
def test_varied_studio_preview_drafts_and_detail_share_one_composition(
    conn, world, drafts, gender, model
):
    career, settings = world
    settings = replace(
        settings,
        style=replace(settings.style, model=model, framing="varied", palette_mode="free"),
        groups=replace(settings.groups, a=replace(settings.groups.a, detail="smaller")),
    )
    studio = StudioSettings(gender, outfit_prompt="", appearance_prompt="")
    manager.draw_drafts(conn, career.id, UID, studio, drafts, settings)
    renderer = FakeRenderer(model)
    renderer.detail = Mock(wraps=renderer.detail)
    worker = Worker(
        conn,
        settings,
        KitTable({}, ClubKits(Kit(("red",)), Kit(("green",)))),
        career,
        renderer_factory=lambda _: renderer,
        tagger_factory=lambda: FakeTagger(default="boy" if gender == "man" else "pass"),
        fm_check=lambda: False,
    )
    preview = worker.preview(JobFilter(), 1)[0]
    shot = preview.shot
    assert shot.role == "studio" and shot.mode == "free"
    assert shot.crop in {"bust", "upper", "waist"}
    words = (
        shot.tag_words()
        if model == "animagine"
        else shot.sentence_words("he" if gender == "man" else "she")
    )
    if model == "zimage_turbo":
        from kitshot.core.zimage_prompt import _framing_and_posture_clauses

        frame, posture = _framing_and_posture_clauses(shot, pronoun="He", poss="His")
        assert frame in preview.prompt.positive and posture in preview.prompt.positive
    else:
        assert words in preview.prompt.positive
    assert ("looking at viewer" in preview.prompt.positive) == (
        model == "animagine" and shot.gaze == "viewer"
    )
    outcome = worker.run_job(preview.job)
    assert renderer.prompts == [preview.prompt] * drafts
    assert renderer.trips == [[preview.prompt]]
    assert renderer.detail.call_count == 1 and renderer.detail.call_args.args[1] == preview.prompt
    row = conn.execute(
        "SELECT prompt, negative_prompt, render, check_result FROM images WHERE id=?",
        (outcome.image_id,),
    ).fetchone()
    assert (row["prompt"], row["negative_prompt"]) == (
        preview.prompt.positive,
        preview.prompt.negative,
    )
    render = json.loads(row["render"])
    assert render["appearance_prompt"] == render["outfit_prompt"] == ""
    assert all(render["shot"][k] == v for k, v in shot.context().items())
    seeds = [candidate["seed"] for candidate in json.loads(row["check_result"])["candidates"]]
    assert len(set(seeds)) == drafts
    assert [seed for kind, seed in renderer.calls if kind == "render"] == seeds


@pytest.mark.parametrize("mode", ["realistic", "standard"])
@pytest.mark.parametrize("framing", ["face", "varied"])
@pytest.mark.parametrize(
    ("model", "gender"),
    [("animagine", "woman"), ("realvis", "man"), ("zimage_turbo", "woman"), ("imagine_xl", "man")],
)
def test_studio_preview_before_queue_matches_worker_and_saved_draw(
    conn, world, monkeypatch, model, gender, framing, mode
):
    if model == "imagine_xl":
        monkeypatch.setitem(
            IMAGE_MODELS,
            model,
            replace(
                IMAGE_MODELS["animagine"],
                name="Imagine XL",
                repo="fixture/imagine-xl",
                dialect="sentences",
            ),
        )
    career, settings = world
    settings = replace(
        settings,
        style=replace(
            settings.style, model=model, framing=framing, palette_mode="free", face_realism=mode
        ),
    )
    colours = ClubKits(Kit(("red",), trim="white"), Kit(("green",)))
    kits = KitTable({MY_CLUB: colours}, colours)
    worker = Worker(
        conn,
        settings,
        kits,
        career,
        renderer_factory=FakeRenderer,
        tagger_factory=lambda: FakeTagger(default="boy" if gender == "man" else "pass"),
        fm_check=lambda: False,
    )
    studio = StudioSettings(gender)
    changes = conn.total_changes
    preview = studio_preview(conn, career, UID, studio, settings, kit=kits.kit_for(MY_CLUB, False))
    assert conn.total_changes == changes
    assert preview.gender == gender
    assert set(preview.appearance_defaults) == {"woman", "man"}
    assert preview.appearance_defaults[gender] == preview.appearance_prompt
    assert preview.appearance_prompt and preview.outfit_prompt
    assert bool(preview.prompt.negative) == IMAGE_MODELS[model].negative
    assert (preview.setup.shot.crop == "face") == (framing == "face")

    manager.draw_drafts(conn, career.id, UID, studio, 2, settings)
    queued = worker.preview(JobFilter(), 1)[0]
    assert queued.prompt == preview.prompt
    assert queued.shot == preview.setup.shot
    outcome = worker.run_job(queued.job)
    assert outcome.held and worker.renderer.prompts == [preview.prompt] * 2
    row = conn.execute(
        "SELECT version, model, prompt, negative_prompt, render FROM images WHERE id=?",
        (outcome.image_id,),
    ).fetchone()
    assert row["version"] == preview.version == 1
    assert row["model"] == IMAGE_MODELS[model].repo
    assert (row["prompt"], row["negative_prompt"]) == (
        preview.prompt.positive,
        preview.prompt.negative,
    )
    record = json.loads(row["render"])
    assert record["appearance_prompt"] == preview.appearance_prompt
    assert record["outfit_prompt"] == preview.outfit_prompt
    assert record["gender"] == gender
    if model == "zimage_turbo":
        assert record["prompt_recipe"] == "zimage_v2"
    else:
        assert "prompt_recipe" not in record
    assert record["shot"].items() >= preview.setup.shot.context().items()
    assert record["face_realism"] == mode
    if model == "zimage_turbo":
        assert record["effective"]["face_structure"]["words"] in row["prompt"]
        assert ("face_realism" in record["effective"]) == preview.realism.active
        if preview.realism.active:
            assert record["effective"]["face_realism"] == asdict(preview.realism)
        assert "85mm portrait lens" in row["prompt"]
    elif preview.realism.active:
        assert record["effective"]["face_realism"] == asdict(preview.realism)
        assert record["effective"]["face_structure"]["words"] in row["prompt"]
        assert "Unretouched team ID" in row["prompt"]
    else:
        assert "face_realism" not in record["effective"]


@pytest.mark.parametrize("model", ["realvis", "zimage_turbo"])
@pytest.mark.parametrize("appearance", ["", "a handsome face with styled hair and makeup"])
def test_authored_studio_appearance_is_untouched_by_realism(conn, world, appearance, model):
    career, settings = world
    settings = replace(
        settings, style=replace(settings.style, model=model, face_realism="realistic")
    )
    standard = replace(settings, style=replace(settings.style, face_realism="standard"))
    colours = ClubKits(Kit(("red",)), Kit(("green",)))
    kits = KitTable({MY_CLUB: colours}, colours)
    kit = kits.kit_for(MY_CLUB, False)
    studio = StudioSettings("woman", "a silver blazer", appearance)
    preview = studio_preview(conn, career, UID, studio, settings, kit=kit)
    polished = studio_preview(conn, career, UID, studio, standard, kit=kit)
    assert preview.prompt == polished.prompt
    assert preview.appearance_prompt == appearance
    assert not preview.realism.active
    manager.draw_drafts(conn, career.id, UID, studio, 2, settings)
    worker = Worker(
        conn,
        settings,
        kits,
        career,
        renderer_factory=FakeRenderer,
        tagger_factory=FakeTagger,
        fm_check=lambda: False,
    )
    queued = worker.preview(JobFilter(), 1)[0]
    assert queued.prompt == preview.prompt
    outcome = worker.run_job(queued.job, publish=False)
    row = conn.execute("SELECT * FROM images WHERE id=?", (outcome.image_id,)).fetchone()
    assert (row["prompt"], row["negative_prompt"]) == (
        preview.prompt.positive,
        preview.prompt.negative,
    )
    record = json.loads(row["render"])
    assert record["face_realism"] == "realistic"
    if model == "zimage_turbo":
        assert record["prompt_recipe"] == "zimage_v2"
    else:
        assert "prompt_recipe" not in record
    assert record["effective"] == {
        "appearance_prompt": appearance,
        "outfit_prompt": "a silver blazer",
    }


@pytest.mark.parametrize(
    ("primary", "staff", "effective"),
    [
        ("realvis", "same", "realvis"),
        ("zimage_turbo", "animagine", "animagine"),
        ("animagine", "zimage_turbo", "zimage_turbo"),
    ],
)
def test_studio_preview_and_queued_prompt_use_the_effective_staff_model(
    conn, world, primary, staff, effective
):
    career, settings = world
    settings = replace(
        settings,
        style=replace(
            settings.style,
            model=primary,
            staff_model=staff,
            journalist_model="zimage_turbo",
            framing="varied",
            palette_mode="free",
        ),
    )
    colours = ClubKits(Kit(("red",), trim="white"), Kit(("green",)))
    kits = KitTable({MY_CLUB: colours}, colours)
    kit = kits.kit_for(MY_CLUB, False)
    factory = Mock(side_effect=AssertionError("preview attempted to load a renderer"))
    tagger_factory = Mock(side_effect=AssertionError("preview attempted to load a tagger"))
    worker = Worker(
        conn, settings, kits, career, renderer_factory=factory, tagger_factory=tagger_factory
    )
    studio = StudioSettings("woman", "silver raincoat")
    current = add_image(conn, career, settings, 1, current=True)
    conn.execute("UPDATE images SET model=? WHERE id=?", (IMAGE_MODELS[effective].repo, current))
    changes = conn.total_changes

    preview = studio_preview(conn, career, UID, studio, settings, kit=kit)
    assert preview.model_key == effective
    assert preview.version == 2
    assert preview.gender == "woman"
    assert bool(preview.prompt.negative) == IMAGE_MODELS[effective].negative

    all_same = replace(
        settings,
        style=replace(settings.style, model=effective, staff_model="same", journalist_model="same"),
    )
    assert preview == studio_preview(conn, career, UID, studio, all_same, kit=kit)
    journalists_changed = replace(
        settings, style=replace(settings.style, journalist_model="realvis")
    )
    assert preview == studio_preview(conn, career, UID, studio, journalists_changed, kit=kit)
    assert conn.total_changes == changes

    manager.draw_drafts(conn, career.id, UID, studio, 2, settings)
    changes = conn.total_changes
    queued = worker.preview(JobFilter(), 1)[0]
    assert queued.job.unique_id == UID and queued.job.drafts == 2
    assert queued.prompt == preview.prompt
    assert queued.shot == preview.setup.shot
    assert queued.reference_scale is None
    assert conn.total_changes == changes
    factory.assert_not_called()
    tagger_factory.assert_not_called()


@pytest.mark.parametrize("model", ["realvis", "animagine", "zimage_turbo"])
def test_studio_draw_records_resolved_preset_and_full_game_signature(conn, world, model):
    career, settings = world
    players = "realvis" if model == "zimage_turbo" else "zimage_turbo"
    settings = replace(settings, style=replace(settings.style, model=players, staff_model=model))
    colours = ((245, 245, 245), (255, 255, 255), (200, 16, 46))
    club = game_kits(GameShirt(42, colours), None)
    kits = KitTable({}, club, game={MY_CLUB: club})
    studio = StudioSettings("woman", "a silver coat with {accent} trim")
    preview = studio_preview(conn, career, UID, studio, settings, kit=kits.kit_for(MY_CLUB, False))
    accent = "red" if model == "zimage_turbo" else "white"
    assert preview.outfit_prompt == f"a silver coat with {accent} trim"
    assert preview.outfit_prompt in preview.prompt.positive
    assert preview.setup.wear.rank_tags() == {}
    manager.draw_drafts(conn, career.id, UID, studio, 2, settings)
    worker = Worker(
        conn,
        settings,
        kits,
        career,
        renderer_factory=FakeRenderer,
        tagger_factory=FakeTagger,
        fm_check=lambda: False,
    )
    queued = worker.preview(JobFilter(), 1)[0]
    assert queued.prompt == preview.prompt
    result = worker.run_job(queued.job)
    assert result.held
    record = json.loads(
        conn.execute("SELECT render FROM images WHERE id=?", (result.image_id,)).fetchone()[0]
    )
    assert record["kit_source"] == "game"
    assert record["kit_signature"] == "home|white+red|stripes|trim=|shorts="
    assert record["outfit_prompt"] == record["effective"]["outfit_prompt"] == preview.outfit_prompt


@pytest.mark.parametrize(
    ("staff_job", "media_role"),
    [("coach", None), (None, "press officer"), (None, "journalist")],
)
def test_reference_scope_applies_to_staff_and_media_redraws(studio_worker, staff_job, media_role):
    worker, _, _ = studio_worker
    job = Job(
        id=1,
        unique_id=1000,
        kind="redraw",
        group="a",
        target_club_id=MY_CLUB,
        target_band=None,
        name="Person",
        at_my_club=True,
        goalkeeper=False,
        height_cm=None,
        strength=None,
        age=40,
        staff=staff_job is not None,
        staff_job=staff_job,
        media_role=media_role,
    )
    outside = replace(job, at_my_club=False)
    assert worker.reference_scale(job) == 0.1
    assert worker.reference_scale(outside) is None
    assert worker.reference_scale(replace(job, kind="initial")) is None
    assert worker.reference_scale(replace(job, kind="reroll")) is None
    worker.settings = replace(
        worker.settings, reference=replace(worker.settings.reference, other_clubs=True)
    )
    assert worker.reference_scale(outside) == 0.1
    worker.settings = replace(
        worker.settings, reference=replace(worker.settings.reference, enabled=False)
    )
    assert worker.reference_scale(job) is None


def test_studio_glasses_follow_current_club_on_the_same_stored_face(conn, studio_worker):
    worker, _, _ = studio_worker
    career = worker.career
    worker.settings = replace(
        worker.settings,
        my_club=replace(worker.settings.my_club, banned_traits=frozenset({"glasses"})),
    )
    saved = replace(
        sample_sheet(career.key, UID, 3, manager=True, palette_mode="stylized"), accessory="glasses"
    )
    store_sheet(conn, career.id, UID, 3, saved)
    select_sheet(conn, career.id, UID, 3)
    studio = StudioSettings("woman")
    manager.draw_drafts(conn, career.id, UID, studio, 2, worker.settings)
    kit = worker.kits.kit_for(MY_CLUB, False)

    for at_my_club in (False, True, False):
        conn.execute("UPDATE players SET at_my_club=? WHERE unique_id=?", (at_my_club, UID))
        fields = studio_preview(conn, career, UID, studio, worker.settings, kit=kit)
        queued = worker.preview(JobFilter(), 1)[0]
        assert queued.sheet == saved
        assert ("glasses" in fields.appearance_prompt) == (not at_my_club)
        assert ("glasses" in queued.prompt.positive) == (not at_my_club)
        assert fields.prompt == queued.prompt


def test_studio_worker_choice_and_history(conn, studio_worker):
    w, renderer, tagger = studio_worker
    c, s = w.career, w.settings

    def draft(look, *, new_face=False):
        preview = studio_preview(
            conn, c, UID, look, s, kit=w.kits.kit_for(MY_CLUB, False), new_face=new_face
        )
        manager.draw_drafts(conn, c.id, UID, look, 4, s, new_face=new_face)
        queued = w.preview(JobFilter(), 1)[0]
        assert (queued.prompt, queued.shot) == (preview.prompt, preview.setup.shot)
        return queued

    look = StudioSettings("man", outfit_prompt="감색 재킷")
    first = draft(look)
    assert first.job.drafts == 4 and first.job.kind == "initial"
    assert job_from_wire(asdict(first.job)) == first.job
    assert first.job.gender_override == "man" and first.man
    tagger.verdicts[:] = ["boy", "sensitive", "boy", "sensitive"]
    outcome = w.run_job(first.job)
    assert outcome.held and not outcome.mask_queued
    assert len(renderer.render_sizes) == 4 and set(renderer.references) == {None}
    assert renderer.prompts[0] == first.prompt and look.outfit_prompt in first.prompt.positive

    def image(i):
        return conn.execute("SELECT * FROM images WHERE id=?", (i,)).fetchone()

    im = image(outcome.image_id)
    assert im["held"] == "studio" and not im["is_current"] and not im["published_path"]
    assert im["apply_seq"] is None and im["retention_owner"] is not None
    assert (
        conn.execute("SELECT 1 FROM portrait_cleanup WHERE image_id=?", (im["id"],)).fetchone()
        is None
    )
    assert im["applied_at"] is None
    assert not publication.worker_due(conn)
    selected_version = "SELECT active_traits_version FROM players WHERE unique_id=?"
    assert conn.execute(selected_version, (UID,)).fetchone()[0] is None
    render, check = json.loads(im["render"]), json.loads(im["check_result"])
    assert "hair_colour" not in check["result"]["traits"]
    assert "facial_hair" not in check["result"]["traits"]
    assert (
        render["studio_prompt"] == look.outfit_prompt
        and render["man_sheet"] == first.man.describe()
    )
    assert render["reference"] is None
    assert [a["attempt"] for a in check["candidates"]] == [0, 0, 0, 0]
    assert len({a["seed"] for a in check["candidates"]}) == 4

    def choose(img, index, expected, uid=UID, key=c.key):
        return manager.choose_draft(
            conn, c.id, key, uid, img, 0, index, s, expected_current=expected
        )

    # A setting edited while reviewing a draft applies only to the next new face.
    edited = set_override(conn, "style.palette_mode", "free", s.defaults_path)
    w.settings = s = replace(s, style=replace(s.style, palette_mode=edited.style.palette_mode))
    with pytest.raises(manual.ManualError) as failed:
        choose(im["id"], 1, None)
    assert failed.value.code == "candidate_failed"
    assert conn.execute(selected_version, (UID,)).fetchone()[0] is None
    with pytest.raises(manual.CareerChanged):
        choose(im["id"], 0, None, key="wrong")
    with pytest.raises(manual.ManualError) as wrong_person:
        choose(im["id"], 0, None, uid=UID + 2)
    assert wrong_person.value.code == "picture_changed"
    cards = club_queries.human_managers(conn, c.id, s.paths.data_dir, uid=UID)
    assert [a["index"] for a in cards[0]["drafts_tab"][0]["candidates"]] == [0, 2]
    choose(im["id"], check["chosen"]["index"], None)
    assert load_sheet(conn, c.id, UID) == (1, first.sheet)
    assert load_man_sheet(conn, c.id, UID, 1) == first.man
    assert first.man.palette_mode == "faithful"
    assert image(im["id"])["master_path"] == im["master_path"]
    assert image(im["id"])["applied_at"] == image(im["id"])["restored_at"] is not None
    assert manager.publication_state(conn, s, c, UID).state == "published"
    assert portrait_locks.image_id(conn, c.id, UID) == im["id"]
    with pytest.raises(manual.ManualError) as stale:
        choose(im["id"], 2, None)
    assert stale.value.code == "picture_changed"

    second = draft(look)
    assert second.job.kind == "redraw" and second.reference_scale is None
    unchosen = w.run_job(second.job)
    assert unchosen.held and image(unchosen.image_id)["traits_version"] == im["traits_version"]
    keep_seeds = [
        c["seed"] for c in json.loads(image(unchosen.image_id)["check_result"])["candidates"]
    ]
    assert keep_seeds[0] == im["seed"] and len(set(keep_seeds)) == len(keep_seeds)
    assert json.loads(image(unchosen.image_id)["render"])["reference"] is None
    second = draft(look, new_face=True)
    assert second.job.kind == "reroll"
    assert second.man.palette_mode == "free"
    next_id = w.run_job(second.job).image_id
    assert all(ref is None for ref in renderer.references)
    assert image(im["id"])["is_current"] and not image(next_id)["is_current"]
    second_check = json.loads(image(next_id)["check_result"])
    assert all(c["seed"] != im["seed"] for c in second_check["candidates"])
    alt = next(a for a in second_check["candidates"] if a["seed"] != second_check["chosen"]["seed"])
    # An explicit choice is publishable even if an external photo arrived after the draw.
    assert conn.execute("SELECT pin FROM players WHERE unique_id=?", (UID,)).fetchone()[0] is None
    conn.execute("INSERT OR REPLACE INTO photos (unique_id,facepack) VALUES (?,1)", (UID,))
    choose(next_id, alt["index"], im["id"])
    picked = image(next_id)
    assert picked["is_current"] and picked["seed"] == alt["seed"]
    assert picked["master_path"].endswith(f"-pick-a0c{alt['index']}.png")
    assert (s.paths.data_dir / picked["master_path"]).is_file()
    assert portrait_locks.image_id(conn, c.id, UID) == next_id
    assert manager.publication_state(conn, s, c, UID).state == "published"
    assert (
        conn.execute(selected_version, (UID,)).fetchone()[0]
        == picked["traits_version"]
        != im["traits_version"]
    )
    assert image(unchosen.image_id)["applied_at"] is None
    manual.restore_picture(conn, c.id, c.key, UID, unchosen.image_id, s)
    assert (
        image(unchosen.image_id)["applied_at"]
        == image(unchosen.image_id)["restored_at"]
        is not None
    )
    assert (
        image(unchosen.image_id)["is_current"]
        and portrait_locks.image_id(conn, c.id, UID) == unchosen.image_id
    )


@pytest.mark.parametrize(
    ("background", "installed"),
    [("cutout", True), ("gunzo", True), ("gunzo", False), ("studio", True)],
)
def test_only_selected_draft_masters_get_masks(
    conn, studio_worker, monkeypatch, background, installed
):
    w, _, _ = studio_worker
    c = w.career
    w.settings = s = replace(w.settings, picture=replace(w.settings.picture, background=background))
    monkeypatch.setattr("kitshot.setup.models.status", lambda _: Mock(ready=installed))

    manager.draw_drafts(conn, c.id, UID, StudioSettings("man"), 2, s)
    image_id = w.run_job(w.preview(JobFilter(), 1)[0].job).image_id
    assert conn.execute("SELECT count(*) FROM image_masks").fetchone()[0] == 0
    original, check = conn.execute(
        "SELECT master_path, check_result FROM images WHERE id=?", (image_id,)
    ).fetchone()
    chosen = json.loads(check)["chosen"]["index"]
    alternate = 1 - chosen

    def mask_paths():
        return {row[0] for row in conn.execute("SELECT master_path FROM image_masks")}

    # Select the alternate first. Its exported PNG is distinct from the automatic winner.
    manager.choose_draft(conn, c.id, c.key, UID, image_id, 0, alternate, s, expected_current=None)
    picked = conn.execute("SELECT master_path FROM images WHERE id=?", (image_id,)).fetchone()[0]
    assert original != picked
    eligible = background != "studio" and installed
    assert mask_paths() == ({picked} if eligible else set())
    manual.pick_candidate(conn, c.id, c.key, UID, 0, chosen, s)
    assert mask_paths() == ({original} if eligible else set())
    manager.choose_draft(
        conn, c.id, c.key, UID, image_id, 0, alternate, s, expected_current=image_id
    )
    assert mask_paths() == ({picked} if eligible else set())
    if eligible:
        task = masks.claim(conn, c.id)
        assert task and task.master == picked
        manager.choose_draft(
            conn, c.id, c.key, UID, image_id, 0, alternate, s, expected_current=image_id
        )
        assert masks.is_running(conn, task) and not masks.has_work(conn, c.id)


def test_saved_prompt_applies_to_ordinary_jobs(conn, studio_worker):
    w, renderer, _ = studio_worker
    c, s = w.career, w.settings
    manager.generate(conn, c.id, UID, s)
    before = w.preview(JobFilter(), 1)[0]
    studio = StudioSettings("man", "따뜻한 색 재킷")
    club_queries.store_studio(conn, c.id, UID, studio)
    preview = w.preview(JobFilter(), 1)[0]
    assert preview.job.drafts is None and preview.job.gender_override == "man"
    assert preview.prompt != before.prompt and studio.outfit_prompt in preview.prompt.positive
    outcome = w.run_job(preview.job)
    assert not outcome.held and renderer.prompts[0] == preview.prompt
    row = conn.execute("SELECT * FROM images WHERE id=?", (outcome.image_id,)).fetchone()
    assert json.loads(row["render"])["studio_prompt"] == studio.outfit_prompt
    assert row["is_current"] and row["applied_at"]


def test_failed_studio_draw_retries_group_count_and_stays_a_draft(conn, studio_worker):
    w, renderer, tagger = studio_worker
    c, s = w.career, w.settings
    manager.draw_drafts(conn, c.id, UID, StudioSettings("man"), 4, s)
    tagger.default = "sensitive"
    result = w.run_job(w.runnable(JobFilter())[0])
    assert result.status == "failed"
    assert len(renderer.render_sizes) == 4 + 2 * s.groups.a.candidates
    row = conn.execute("SELECT * FROM images WHERE id=?", (result.image_id,)).fetchone()
    assert not row["is_current"] and row["published_path"] is None
    records = json.loads(row["check_result"])["candidates"]
    assert [(r["attempt"], r["index"]) for r in records] == [
        (attempt, k)
        for attempt, width in enumerate((4, s.groups.a.candidates, s.groups.a.candidates))
        for k in range(width)
    ]
    assert [r["seed"] for r in records] == [
        seed for kind, seed in renderer.calls if kind == "render"
    ]
    assert all((s.paths.data_dir / r["path"]).is_file() and not r["passed"] for r in records)
    assert (s.paths.data_dir / row["master_path"]).is_file()
    manual.retry(conn, c.id, UID, s)
    job = w.runnable(JobFilter())[0]
    assert job.drafts == 4
    tagger.default = "boy"
    retry = w.run_job(job)
    assert retry.held
    assert conn.execute("SELECT COUNT(*) FROM images WHERE is_current").fetchone()[0] == 0


def test_other_staff_never_loads_manager_studio(conn, studio_worker):
    w, _, _ = studio_worker
    manual.generate(conn, w.career.id, [COACH], w.settings)
    queries = []
    conn.set_trace_callback(queries.append)
    try:
        job = w.preview(JobFilter(), 1)[0].job
        assert job.unique_id == COACH
        w.run_job(job, publish=False)
    finally:
        conn.set_trace_callback(None)
    assert not any(" FROM manager_studio " in q for q in queries)


def test_applied_order_exclusions_limit_and_revert(conn, world):
    c, s = world
    current = add_image(conn, c, s, 20, current=True)
    with pytest.raises(manual.ManualError) as exc:
        manager.revert(conn, c.id, UID, s, expected_current=current)
    assert exc.value.code == "no_previous"
    candidates = [add_image(conn, c, s, i) for i in range(1, 13)]
    add_image(conn, c, s, 13, passed=False)
    conn.execute("UPDATE images SET applied_at=printf('2020-01-%02d', 21-version)")
    add_image(conn, c, s, 15, held="locked")
    missing = add_image(conn, c, s, 16)
    conn.execute("UPDATE images SET applied_at='2025' WHERE id=?", (missing,))
    path = conn.execute("SELECT master_path FROM images WHERE id=?", (missing,)).fetchone()[0]
    (s.paths.data_dir / path).unlink()

    def history():
        return club_queries.human_managers(conn, c.id, s.paths.data_dir, uid=UID)[0]["applied"]

    assert [im["id"] for im in history()] == candidates[:10]
    with pytest.raises(manual.ManualError) as exc:
        manager.revert(conn, c.id, UID, s, expected_current=candidates[1])
    assert exc.value.code == "picture_changed"
    # The currently selected master was applied more recently than every other picture.
    conn.execute("UPDATE images SET applied_at='2026' WHERE id=?", (current,))
    for expected, previous in [(current, candidates[0]), (candidates[0], current)]:
        chosen = manager.revert(conn, c.id, UID, s, expected_current=expected)
        assert chosen.image_id == previous == portrait_locks.image_id(conn, c.id, UID)
        assert manager.publication_state(conn, s, c, UID).state == "published"
        assert history()[0]["id"] == expected


def test_worker_runs_a_legacy_three_draft_job(conn, world, studio_worker):
    career, settings = world
    worker, renderer, _ = studio_worker
    manager.draw_drafts(conn, career.id, UID, StudioSettings("man"), 2, settings)
    conn.execute("UPDATE jobs SET drafts=3 WHERE career_id=? AND unique_id=?", (career.id, UID))
    job = next(job for job in worker.runnable(JobFilter()) if job.unique_id == UID)
    assert job.drafts == 3
    assert worker.run_job(job).held
    assert len(renderer.render_sizes) == 3


def test_locked_result_leaves_drafts_once_applied(conn, world):
    c, s = world
    current = add_image(conn, c, s, 1, current=True)
    conn.execute("UPDATE images SET applied_at='2020' WHERE id=?", (current,))
    held = add_image(conn, c, s, 2, held="locked")

    def card():
        return club_queries.human_managers(conn, c.id, s.paths.data_dir, uid=UID)[0]

    assert [im["id"] for im in card()["drafts_tab"]] == [held]
    assert card()["applied"] == []
    manager.choose(conn, c.id, UID, held, s, expected_current=current)
    assert card()["drafts_tab"] == []
    assert [im["id"] for im in card()["applied"]] == [current]
    manager.revert(conn, c.id, UID, s, expected_current=held)
    assert card()["drafts_tab"] == []
    assert [im["id"] for im in card()["applied"]] == [held]


def test_global_presets(conn, world):
    c, _ = world

    def refused(code, fn, *args):
        with pytest.raises(manual.ManualError) as exc:
            fn(conn, *args)
        assert exc.value.code == code

    refused("preset_name", manager.create_preset, " ", "x")
    refused("preset_prompt", manager.create_preset, "Auto", " ")
    first = manager.create_preset(conn, " Auto ", " 코트  {club}")
    assert first == {"id": first["id"], "name": "Auto", "prompt": "코트 {club}"}
    refused("preset_exists", manager.create_preset, "AUTO", "x")
    others = [manager.create_preset(conn, str(i), "x") for i in range(29)]
    refused("preset_limit", manager.create_preset, "more", "x")
    assert manager.list_presets(conn) == [first, *others]
    manager.delete_preset(conn, first["id"])
    refused("preset_missing", manager.delete_preset, first["id"])
    conn.execute(
        "INSERT INTO careers (key,display_name,fingerprint,created_at,updated_at) VALUES ('new','New','[]','now','now')"
    )
    assert manager.list_presets(conn) == others
    # A career without players can be removed directly with foreign keys enabled.
    conn.execute("DELETE FROM careers WHERE id != ?", (c.id,))
    assert manager.list_presets(conn) == others


def test_legacy_manager_appearance_defaults_follow_the_applied_sheet(conn, world):
    from kitshot.core.man_traits import sample_man_sheet
    from kitshot.persistence.sheet_store import manager_appearance_defaults

    career, settings = world
    fields = {"age": 35, "nation": None, "fm_hair_colour": None, "fm_skin_tone": None}
    first = manager_appearance_defaults(conn, career, UID, **fields)
    for version, colour in [(2, "blue"), (3, "green")]:
        sheet = replace(
            sample_sheet(career.key, UID, version), eye_colour=colour, hair_style="braid"
        )
        store_sheet(conn, career.id, UID, version, sheet)
        man = replace(
            sample_man_sheet(career.key, UID, version), eye_colour=colour, facial_hair="goatee"
        )
        conn.execute(
            "UPDATE traits SET man_sheet=? WHERE career_id=? AND unique_id=? AND version=?",
            (man.to_json(), career.id, UID, version),
        )
    # A draft with a new sheet has never been applied.
    assert manager_appearance_defaults(conn, career, UID, **fields) == first
    image = add_image(conn, career, settings, 2, current=True)
    conn.execute("UPDATE images SET traits_version=2 WHERE id=?", (image,))
    applied = manager_appearance_defaults(conn, career, UID, **fields)
    assert "blue eyes" in applied["man"] and "a goatee" in applied["man"]
    assert "blue eyes" in applied["woman"] and "braid" in applied["woman"]


def test_mixed_manager_selections_displace_tenth_entry_in_upload_transaction(conn, world):
    c, s = world
    images = [add_image(conn, c, s, version) for version in range(1, 12)]
    previous = None
    for image_id in images:
        manager.choose(conn, c.id, UID, image_id, s, expected_current=previous)
        previous = image_id

    def pending():
        return dict(conn.execute("SELECT image_id,action FROM portrait_cleanup"))

    assert pending() == {}
    master = conn.execute("SELECT master_path FROM images WHERE id=?", (previous,)).fetchone()[0]
    png = (s.paths.data_dir / master).read_bytes()
    set_portrait(conn, s, c.id, UID, png)
    assert pending() == {images[0]: "delete_version"}
    upload = conn.execute("SELECT digest,apply_seq FROM manager_import_history").fetchone()
    assert upload["apply_seq"] == 12
    set_portrait(conn, s, c.id, UID, png)
    assert (
        conn.execute(
            "SELECT last_apply_seq FROM portrait_retention_owners WHERE unique_id=?", (UID,)
        ).fetchone()[0]
        == 12
    )
    # Ordering is independent of the clock. The underlying AI remains complete.
    conn.execute("UPDATE images SET applied_at='1999' WHERE id=?", (previous,))
    assert club_queries.applied_history(conn, c.id, UID, s.paths.data_dir)[0]["id"] == previous
    manager.revert(conn, c.id, UID, s, expected_current=upload["digest"])
    assert conn.execute("SELECT apply_seq FROM images WHERE id=?", (previous,)).fetchone()[0] == 13
    history = club_queries.applied_history(conn, c.id, UID, s.paths.data_dir)
    assert history[0]["digest"] == upload["digest"]
    assert pending() == {images[0]: "delete_version"}


@pytest.mark.parametrize("promoted", [False, True], ids=["standard", "archive"])
def test_manager_limits_keep_imports_fallback_and_studio_draft_through_cleanup(
    conn, studio_worker, promoted
):
    from io import BytesIO

    from kitshot.pipeline.retention_cleanup import run_due_batch

    worker, _, _ = studio_worker
    c, s = worker.career, worker.settings
    if promoted:
        # The same staff member previously held a qualifying appointment.
        for role in (staff_member(UID, job="chief scout"), staff_member(UID, human=True)):
            run_sync(conn, snapshot([player(1001)], staff=[role]), s, save_file="career.fm")
    owner = conn.execute(
        "SELECT id,was_human_manager,is_archive_tier FROM portrait_retention_owners"
        " WHERE career_id=? AND unique_id=? AND current_identity=1",
        (c.id, UID),
    ).fetchone()
    assert owner["was_human_manager"] and owner["is_archive_tier"] == promoted

    manager.draw_drafts(conn, c.id, UID, StudioSettings("man"), 2, s)
    draft = worker.run_job(worker.preview(JobFilter(), 1)[0].job)
    assert draft.held == "studio"
    draft_master, draft_check = conn.execute(
        "SELECT master_path,check_result FROM images WHERE id=?", (draft.image_id,)
    ).fetchone()
    draft_paths = [draft_master, *(v["path"] for v in json.loads(draft_check)["candidates"])]
    saved_draft = {p: (s.paths.data_dir / p).read_bytes() for p in draft_paths}

    generated = [add_image(conn, c, s, version) for version in (2, 3, 4)]
    selected = None
    for image_id in generated:
        manager.choose(conn, c.id, UID, image_id, s, expected_current=selected)
        selected = image_id
    manager.unlock(conn, c.id, UID, s)
    uploads = {}
    for index in range(12):
        source = BytesIO()
        Image.new("RGB", (12, 16), (0, index, 50)).save(source, "PNG")
        manager.import_portrait(conn, c.id, UID, source.getvalue(), s, expected_current=selected)
        selected, png = conn.execute(
            "SELECT digest,png FROM custom_portraits WHERE career_id=? AND unique_id=?", (c.id, UID)
        ).fetchone()
        uploads[selected] = png
        if index == 8:
            mixed = club_queries.applied_history(conn, c.id, UID, s.paths.data_dir)
            assert [r.get("digest") or r["id"] for r in mixed] == [
                *list(reversed(uploads))[1:],
                generated[2],
                generated[1],
            ]
    history = club_queries.applied_history(conn, c.id, UID, s.paths.data_dir)
    assert [r["digest"] for r in history] == list(reversed(uploads))[1:11]
    assert len(uploads) == 12
    assert portrait_locks.image_id(conn, c.id, UID) is None
    publish.publish_active(conn, s)
    ((expired, action, due),) = conn.execute(
        "SELECT image_id,action,scheduled_at FROM portrait_cleanup"
    )
    assert (expired, action) == (generated[0], "archive_version" if promoted else "delete_version")
    assert run_due_batch(conn, s.paths.data_dir, fm_user_dir=s.paths.fm_user_dir, clock=lambda: due)
    assert not conn.execute("SELECT 1 FROM portrait_cleanup").fetchone()
    rows = conn.execute(
        "SELECT id,master_path,storage_state,archive_path FROM images WHERE retention_owner=?",
        (owner["id"],),
    ).fetchall()
    full = {r["id"] for r in rows if r["storage_state"] == "full"}
    assert full == {draft.image_id, *generated[1:]}
    assert all((s.paths.data_dir / r["master_path"]).is_file() for r in rows if r["id"] in full)
    archives = [r for r in rows if r["storage_state"] == "archived"]
    assert [r["id"] for r in archives] == ([expired] if promoted else [])
    for row in archives:
        with Image.open(s.paths.data_dir / row["archive_path"]) as archived:
            archived.load()
            assert archived.format == "WEBP"
    assert not (s.paths.data_dir / f"masters/{c.key}/{UID}/v002.png").exists()
    assert {p: (s.paths.data_dir / p).read_bytes() for p in draft_paths} == saved_draft
    assert dict(conn.execute("SELECT digest,png FROM manager_import_history")) == uploads
    oldest = next(iter(uploads))
    assert club_queries.fetch_manager_import(conn, c.id, UID, oldest) == uploads[oldest]
    clear_portrait(conn, s, c.id, UID)
    assert manager.publication_state(conn, s, c, UID).selection == generated[-1]


def test_same_upload_has_independent_history_across_recycled_managers(conn, world):
    from datetime import date
    from io import BytesIO

    from kitshot.persistence.retention import prior_manager_uploads

    c, s = world
    source = BytesIO()
    Image.new("RGB", (12, 16), "steelblue").save(source, "PNG")
    same_png = source.getvalue()
    earlier = []
    for year in (1981, 1985, 1990):
        manager_record = replace(staff_member(UID, human=True), birth_date=date(year, 1, 1))
        run_sync(conn, snapshot([player(1001)], staff=[manager_record]), s, save_file="career.fm")
        owner = conn.execute(
            "SELECT id FROM portrait_retention_owners WHERE unique_id=? AND current_identity=1",
            (UID,),
        ).fetchone()[0]
        assert prior_manager_uploads(conn, c.id, UID, 10, owner=owner) == []
        manager.import_portrait(conn, c.id, UID, same_png, s, expected_current=None)
        selected = dict(
            conn.execute(
                "SELECT digest,applied_at,apply_seq FROM manager_import_history"
            ).fetchone()
        )
        assert selected["apply_seq"] == len(earlier) + 1
        assert prior_manager_uploads(conn, c.id, UID, 10, owner=owner) == []
        # Re-selecting the active digest is a no-op even after a collision.
        manager.import_portrait(conn, c.id, UID, same_png, s, expected_current=selected["digest"])
        for closed_owner, original in earlier:
            history = prior_manager_uploads(conn, c.id, UID, 10, owner=closed_owner)
            assert [dict(row) for row in history] == [original]
        earlier.append((owner, selected))
    assert conn.execute("SELECT count(*) FROM manager_import_history").fetchone()[0] == 1
    assert conn.execute("SELECT count(*) FROM closed_manager_imports").fetchone()[0] == 2
    clear_portrait(conn, s, c.id, UID)
    assert [dict(r) for r in prior_manager_uploads(conn, c.id, UID, 10)] == [selected]
    manager.import_portrait(conn, c.id, UID, same_png, s, expected_current=None)
    assert conn.execute("SELECT apply_seq FROM manager_import_history").fetchone()[0] == 4
    for closed_owner, original in earlier[:-1]:
        assert [
            dict(r) for r in prior_manager_uploads(conn, c.id, UID, 10, owner=closed_owner)
        ] == [original]
        assert prior_manager_uploads(conn, c.id + 1, UID, 10, owner=closed_owner) == []
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
