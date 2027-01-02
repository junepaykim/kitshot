"""Manual requests from the UI: generate, new face, new picture, pin, remove, retry, cancel."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass, replace
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import pytest
from factories import (
    ABROAD,
    MANUAL,
    NEWGEN,
    RIVAL,
    WOMENS,
    manual_cutoffs,
    player,
    snapshot,
    staff_member,
)
from fakes import FakeRenderer, FakeTagger
from PIL import Image

from kitshot.core.job_records import JobFilter
from kitshot.datasource import photos
from kitshot.datasource.kits import load_kits
from kitshot.persistence import db, image_checks, image_store, photo_index, publication
from kitshot.persistence.db import transaction
from kitshot.persistence.image_store import ImageStore
from kitshot.persistence.jobs import load_career, send_to_review
from kitshot.persistence.settings import Paths, Settings, set_overrides
from kitshot.pipeline import manual, publish
from kitshot.pipeline.custom_portraits import clear_portrait, normalize_picture, set_portrait
from kitshot.pipeline.manual import ManualError
from kitshot.pipeline.publish import publish_active
from kitshot.pipeline.reclassification import reclassify, reconcile_facepacks
from kitshot.pipeline.sync import run_sync
from kitshot.pipeline.worker import Worker
from kitshot.runtime.worker_service import WorkerService
from kitshot.web.filters import GalleryFilter
from kitshot.web.queries import dashboard as dashboard_reads
from kitshot.web.queries import gallery as gallery_reads
from kitshot.web.queries import players as players_reads
from kitshot.web.queries import review as review_reads

MINE = 1001  # pre-existing at my club: A
STAR = 1002  # pre-existing star at another club: in no group, picked by hand
OTHER = 1003  # pre-existing at a rival: in no group
B_NEWGEN = NEWGEN + 2  # rival in my league, PA 152: B
A_NEWGEN = NEWGEN + 4  # abroad, CA 160: A elsewhere
WOMAN = NEWGEN + 6  # women's club: ignored

ONLY_MANUAL = JobFilter(groups=frozenset(), manual_always=True)


def world() -> list:
    return [
        player(MINE, name="Mine", age=29),
        player(STAR, name="Star", ca=190, pa=195, club_id=ABROAD),
        player(OTHER, name="Other", ca=100, pa=110, club_id=RIVAL),
        player(B_NEWGEN, name="B Newgen", ca=90, pa=152, club_id=RIVAL),
        player(A_NEWGEN, name="A Newgen", ca=160, pa=170, club_id=ABROAD),
        player(WOMAN, name="Woman", ca=100, pa=190, club_id=WOMENS),
    ]


@dataclass
class Env:
    conn: sqlite3.Connection
    settings: Settings
    tmp: Path

    @property
    def cid(self) -> int:
        career = load_career(self.conn)
        assert career is not None
        return career.id

    @property
    def key(self) -> str:
        career = load_career(self.conn)
        assert career is not None
        return career.key

    def draw(self, f: JobFilter, tagger: FakeTagger | None = None) -> Worker:
        career = load_career(self.conn)
        assert career is not None
        renderer, tags = FakeRenderer(), tagger or FakeTagger()
        w = Worker(
            self.conn,
            self.settings,
            load_kits(),
            career,
            renderer_factory=lambda _model: renderer,
            tagger_factory=lambda: tags,
            fm_check=lambda: False,
            log=lambda *_: None,
        )
        w.run(f)
        return w

    def queue(self) -> list[tuple[int, str, str, int, int]]:
        """Queued jobs in queue order: (player, kind, group, manual, tier)."""
        return [
            tuple(r)
            for r in self.conn.execute(
                "SELECT unique_id, kind, group_name, manual, tier FROM jobs"
                " WHERE status = 'queued' ORDER BY tier, rank, id"
            )
        ]

    def player(self, uid: int) -> sqlite3.Row:
        return self.conn.execute("SELECT * FROM players WHERE unique_id = ?", (uid,)).fetchone()

    def active(self, uid: int) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM jobs WHERE unique_id = ? AND status IN ('queued', 'running')", (uid,)
        ).fetchall()


@pytest.fixture
def settings(settings: Settings) -> Settings:
    """Manual numbers: these tests are not about league shares (Phase 16)."""
    return manual_cutoffs(settings)  # type: ignore[return-value]


@pytest.fixture
def conn(conn: sqlite3.Connection) -> sqlite3.Connection:
    set_overrides(conn, MANUAL)
    return conn


@pytest.fixture
def env(conn: sqlite3.Connection, settings: Settings, tmp_path: Path) -> Env:
    s = replace(
        settings,
        paths=Paths(
            fm_user_dir=tmp_path / "fm",
            data_dir=tmp_path / "data",
            fm_install_dir=tmp_path / "fm-install",
        ),
    )
    run_sync(conn, snapshot(world()), s, save_file="career.fm")
    return Env(conn, s, tmp_path)


def test_career_switch_before_manual_write_refuses_previously_valid_target(env: Env) -> None:
    form_career_id = env.cid
    # The route has already validated the submitted ID when a sync wins the writer lock.
    run_sync(
        env.conn,
        snapshot(world(), career="two", file_name="two.fm"),
        env.settings,
        save_file="two.fm",
        save_mtime=1_800_000_000.0,
    )
    assert env.cid != form_career_id
    with pytest.raises(manual.CareerChanged):
        manual.set_pin(env.conn, form_career_id, [STAR], "b", env.settings, active_only=True)
    with pytest.raises(manual.CareerChanged):
        manual.prioritize(env.conn, form_career_id, MINE, env.settings, active_only=True)
    with pytest.raises(manual.CareerChanged):
        manual.cancel_many(env.conn, form_career_id, [MINE], env.settings, active_only=True)
    assert [
        r[0] for r in env.conn.execute("SELECT pin FROM players WHERE unique_id = ?", (STAR,))
    ] == [None, None]
    assert env.active(STAR) == []


def test_generate_hand_picks_a_pre_existing_player_from_another_club(env: Env) -> None:
    r = manual.generate(env.conn, env.cid, [STAR], env.settings)
    assert r.queued == [STAR] and r.summary() == "1 queued"
    p = env.player(STAR)
    assert (p["pin"], p["group_name"], p["tracked"]) == ("b", "b", 0)
    assert "pinned to B" in p["reasons"]
    # Manual requests go before every automatic job.
    assert env.queue()[0] == (STAR, "initial", "b", 1, 0)
    assert all(tier > 0 for *_, tier in env.queue()[1:])


def test_generate_refuses_players_outside_mens_football(env: Env) -> None:
    r = manual.generate(env.conn, env.cid, [WOMAN, STAR], env.settings, "a")
    assert r.queued == [STAR]
    assert r.skipped == [(WOMAN, "not in the chosen football")]
    assert env.player(WOMAN)["pin"] is None and env.active(WOMAN) == []
    with pytest.raises(ManualError):
        manual.generate(env.conn, env.cid, [999], env.settings)
    with pytest.raises(ManualError):
        manual.generate(env.conn, env.cid, [STAR], env.settings, "z")


def test_generate_takes_over_the_queued_automatic_job(env: Env) -> None:
    assert [(j["manual"], j["tier"]) for j in env.active(A_NEWGEN)] == [(0, 2)]
    manual.generate(env.conn, env.cid, [A_NEWGEN], env.settings, "a")
    assert [(j["manual"], j["tier"], j["kind"]) for j in env.active(A_NEWGEN)] == [
        (1, 0, "initial")
    ]


def test_generate_upgrades_a_lower_picture_and_keeps_a_better_one(env: Env) -> None:
    env.draw(JobFilter(groups=frozenset({"a", "b"})))
    r = manual.generate(env.conn, env.cid, [B_NEWGEN], env.settings, "a")
    assert r.queued == [B_NEWGEN]
    assert env.queue()[0] == (B_NEWGEN, "upgrade", "a", 1, 0)
    r = manual.generate(env.conn, env.cid, [A_NEWGEN], env.settings, "c")
    assert r.pinned == [A_NEWGEN] and r.queued == []
    assert env.player(A_NEWGEN)["pin"] == "c" and env.active(A_NEWGEN) == []


def test_the_newest_request_runs_first(env: Env) -> None:
    manual.generate(env.conn, env.cid, [STAR, OTHER], env.settings, now=100.0)
    manual.new_face(env.conn, env.cid, B_NEWGEN, env.settings, now=200.0)
    assert [uid for uid, *_ in env.queue()[:3]] == [B_NEWGEN, STAR, OTHER]


def test_new_face_draws_from_a_new_character_sheet(env: Env) -> None:
    env.draw(JobFilter(groups=frozenset({"a"})))
    first = env.conn.execute(
        "SELECT traits_version, prompt FROM images WHERE unique_id = ? AND is_current = 1",
        (A_NEWGEN,),
    ).fetchone()
    manual.new_face(env.conn, env.cid, A_NEWGEN, env.settings)
    assert env.queue()[0][:2] == (A_NEWGEN, "reroll")
    env.draw(ONLY_MANUAL)
    now = env.conn.execute(
        "SELECT version, reason, traits_version FROM images WHERE unique_id = ? AND is_current = 1",
        (A_NEWGEN,),
    ).fetchone()
    assert tuple(now) == (2, "reroll", first["traits_version"] + 1)
    versions = [
        r[0]
        for r in env.conn.execute("SELECT version FROM traits WHERE unique_id = ?", (A_NEWGEN,))
    ]
    assert sorted(versions) == [1, 2]


def test_new_picture_keeps_the_sheet_and_uses_a_reference_at_my_club(env: Env) -> None:
    with pytest.raises(ManualError, match="no picture"):
        manual.new_picture(env.conn, env.cid, A_NEWGEN, env.settings)
    env.draw(JobFilter(groups=frozenset({"a"})))
    manual.new_picture(env.conn, env.cid, A_NEWGEN, env.settings)
    manual.new_picture(env.conn, env.cid, MINE, env.settings)
    env.draw(ONLY_MANUAL)
    pictures = {
        r["unique_id"]: (r["version"], r["reason"], r["traits_version"], json.loads(r["render"]))
        for r in env.conn.execute("SELECT * FROM images WHERE is_current = 1")
    }
    # Same sheet both times; at my club the first picture is the reference, elsewhere none.
    mine, elsewhere = pictures[MINE], pictures[A_NEWGEN]
    assert mine[:3] == (2, "redraw", 1) and elsewhere[:3] == (2, "redraw", 1)
    assert mine[3]["reference"]["used"] and mine[3]["reference"]["version"] == 1
    assert elsewhere[3]["reference"] is None


def test_new_picture_for_many_skips_who_cannot_have_one(env: Env) -> None:
    env.draw(JobFilter(groups=frozenset({"a"})))
    r = manual.new_pictures(env.conn, env.cid, [MINE, OTHER, A_NEWGEN, WOMAN], env.settings)
    assert r.queued == [MINE, A_NEWGEN]
    assert dict(r.skipped) == {
        OTHER: "no picture to draw again; use Draw",
        WOMAN: "not in the chosen football",
    }
    # Ticked together, they run in the order given, before every automatic job.
    assert [q[:2] for q in env.queue() if q[3]] == [(MINE, "redraw"), (A_NEWGEN, "redraw")]
    assert env.queue()[:2] == [(MINE, "redraw", "a", 1, 0), (A_NEWGEN, "redraw", "a", 1, 0)]


def test_new_face_needs_a_group_or_a_picture(env: Env) -> None:
    with pytest.raises(ManualError, match="no group"):
        manual.new_face(env.conn, env.cid, OTHER, env.settings)
    with pytest.raises(ManualError, match="the chosen football"):
        manual.new_face(env.conn, env.cid, WOMAN, env.settings)


def test_single_redraw_refusal_rolls_back_the_action(env: Env) -> None:
    before = list(env.conn.iterdump())

    def read_settings() -> Settings:
        # An observable write under the action's lock distinguishes rollback from commit.
        env.conn.execute("UPDATE jobs SET status = 'running' WHERE unique_id = ?", (A_NEWGEN,))
        return env.settings

    for action in (manual.new_face, manual.new_picture):
        with pytest.raises(ManualError) as refused:
            action(env.conn, env.cid, A_NEWGEN, env.settings, read_settings=read_settings)
        assert (refused.value.code, refused.value.values) == ("drawing", {"name": "A Newgen"})
        assert list(env.conn.iterdump()) == before


def test_pin_to_never_cancels_and_clearing_the_pin_requeues(env: Env) -> None:
    manual.set_pin(env.conn, env.cid, [A_NEWGEN], "never", env.settings)
    p = env.player(A_NEWGEN)
    assert p["group_name"] is None and "pinned to never" in p["reasons"]
    assert env.active(A_NEWGEN) == []
    with pytest.raises(ManualError, match="never"):
        manual.new_face(env.conn, env.cid, A_NEWGEN, env.settings)
    manual.set_pin(env.conn, env.cid, [A_NEWGEN], None, env.settings)
    assert [(j["kind"], j["manual"]) for j in env.active(A_NEWGEN)] == [("initial", 0)]
    with pytest.raises(ManualError):
        manual.set_pin(env.conn, env.cid, [A_NEWGEN], "x", env.settings)


def test_remove_picture_brings_back_the_games_photo(env: Env) -> None:
    env.draw(JobFilter(groups=frozenset({"a"})))
    pack = env.settings.paths.fm_user_dir / "graphics" / "kitshot" / env.key
    assert (pack / f"{MINE}.png").is_file()
    master = env.conn.execute(
        "SELECT master_path FROM images WHERE unique_id = ?", (MINE,)
    ).fetchone()[0]

    assert manual.remove_picture(env.conn, env.cid, env.key, MINE, env.settings)
    assert not (pack / f"{MINE}.png").exists()
    assert f'from="{MINE}"' not in (pack / "config.xml").read_text()
    assert f'from="{A_NEWGEN}"' in (pack / "config.xml").read_text()
    assert env.player(MINE)["pin"] == "never"
    current = env.conn.execute(
        "SELECT COUNT(*) FROM images WHERE unique_id = ? AND is_current = 1", (MINE,)
    ).fetchone()[0]
    assert current == 0
    assert (env.settings.paths.data_dir / master).is_file()  # the master is kept
    # A new sync does not queue the player again.
    report = run_sync(env.conn, snapshot(world()), env.settings, save_file="career.fm")
    assert env.active(MINE) == [] and not report.enqueued


def test_bulk_remove_mixed_selection_is_one_transaction(env):
    env.draw(JobFilter(groups=frozenset({"a", "b"})))
    manual.generate(env.conn, env.cid, [STAR], env.settings)
    env.draw(ONLY_MANUAL)
    source = BytesIO()
    Image.new("RGB", (64, 64), "navy").save(source, "PNG")
    set_portrait(env.conn, env.settings, env.cid, STAR, normalize_picture(source.getvalue()))
    manual.new_picture(env.conn, env.cid, B_NEWGEN, env.settings)
    env.conn.execute(
        "UPDATE jobs SET status='running' WHERE unique_id=? AND status='queued'", (B_NEWGEN,)
    )
    manual.lock_portrait(env.conn, env.cid, MINE, _image(env, MINE, 1)["id"], env.settings)
    manual.flag(env.conn, env.cid, A_NEWGEN, env.settings)
    assert A_NEWGEN in _in_review(env)
    manual.new_picture(env.conn, env.cid, A_NEWGEN, env.settings)
    pack = publish.pack_dir(env.settings.paths.fm_user_dir, env.key)
    removed = [MINE, A_NEWGEN]
    skipped = [STAR, B_NEWGEN, OTHER]
    alias = pack / f"R-{MINE}.PNG"
    alias.write_bytes((pack / f"{MINE}.png").read_bytes())
    before = {
        (table, uid): env.conn.execute(
            f"SELECT * FROM {table} WHERE unique_id=?", (uid,)
        ).fetchall()
        for table in ("players", "jobs", "images", "custom_portraits")
        for uid in skipped
    }
    masters = [env.settings.paths.data_dir / _image(env, uid, 1)["master_path"] for uid in removed]
    statements = []
    env.conn.set_trace_callback(statements.append)
    with (
        patch.object(manual, "publish_lock", wraps=manual.publish_lock) as lock,
        patch.object(publish, "write_config", wraps=publish.write_config) as write,
    ):
        result = manual.remove_pictures(
            env.conn,
            env.cid,
            env.key,
            [*removed, *skipped, 999, MINE],
            env.settings,
            active_only=True,
        )
    env.conn.set_trace_callback(None)
    assert result.removed == removed
    assert [item.uid for item in result.snapshots] == removed
    assert result.undo_token is None
    assert result.skipped == [
        (STAR, manual.REFUSALS["custom_portrait"]),
        (B_NEWGEN, manual.REFUSALS["drawing"]),
        (OTHER, manual.REFUSALS["no_picture"]),
        (999, "no player 999 in this career"),
    ]
    assert lock.call_count == write.call_count == 1
    assert not alias.exists()
    assert statements.count("BEGIN IMMEDIATE") == statements.count("COMMIT") == 1
    for (table, uid), rows in before.items():
        assert (
            env.conn.execute(f"SELECT * FROM {table} WHERE unique_id=?", (uid,)).fetchall() == rows
        )
    for uid, master in zip(removed, masters, strict=True):
        assert env.player(uid)["pin"] == "never" and not env.active(uid)
        assert _image(env, uid, 1)["is_current"] == 0
        assert _image(env, uid, 1)["published_path"] is None
        assert not (pack / f"{uid}.png").exists()
        assert master.is_file()
        assert uid not in _in_review(env)
    assert env.conn.execute("SELECT * FROM portrait_locks").fetchall() == []
    assert (
        env.conn.execute(
            "SELECT status FROM jobs WHERE unique_id=? AND kind='redraw'", (A_NEWGEN,)
        ).fetchone()[0]
        == "cancelled"
    )
    assert (pack / "config.xml").read_text() == publish.config_xml([B_NEWGEN])


def test_bulk_removal_undo_restores_selection_and_pack_once(env):
    undo_store = manual.RemovalUndoStore()
    env.draw(JobFilter(groups=frozenset({"a", "b"})))
    manual.generate(env.conn, env.cid, [STAR], env.settings)
    env.draw(ONLY_MANUAL)
    manual.lock_portrait(env.conn, env.cid, MINE, _image(env, MINE, 1)["id"], env.settings)
    manual.flag(env.conn, env.cid, A_NEWGEN, env.settings)
    uids = [MINE, A_NEWGEN, STAR]
    expected = [
        manual.RemovedPicture(
            uid,
            _image(env, uid, 1)["id"],
            env.player(uid)["pin"],
            _image(env, uid, 1)["id"] if uid == MINE else None,
            _image(env, uid, 1)["flagged_at"],
        )
        for uid in uids
    ]
    folder = publish.pack_dir(env.settings.paths.fm_user_dir, env.key)
    before = {path.name: path.read_bytes() for path in folder.iterdir()}
    removed = manual.remove_pictures(
        env.conn, env.cid, env.key, uids, env.settings, undo_store=undo_store
    )
    assert removed.snapshots == expected
    assert removed.undo_token
    with (
        patch.object(manual, "publish_lock", wraps=manual.publish_lock) as lock,
        patch.object(publish, "write_config", wraps=publish.write_config) as write,
        patch.object(
            manual.retention,
            "reconcile_review_changes",
            wraps=manual.retention.reconcile_review_changes,
        ) as reconcile,
    ):
        restored = manual.restore_removed_pictures(
            env.conn, env.cid, env.key, removed.undo_token, env.settings, undo_store=undo_store
        )
    assert restored.restored == uids and restored.skipped == []
    assert lock.call_count == write.call_count == 1
    assert reconcile.call_count == len(uids)
    for item in expected:
        img = _image(env, item.uid, 1)
        assert img["is_current"] == 1 and img["published_path"]
        assert img["flagged_at"] == item.flagged_at
        assert env.player(item.uid)["pin"] == item.pin
        assert not env.active(item.uid)
    assert env.conn.execute("SELECT unique_id, image_id FROM portrait_locks").fetchone()[:] == (
        MINE,
        expected[0].image_id,
    )
    assert A_NEWGEN in _in_review(env)
    assert {path.name: path.read_bytes() for path in folder.iterdir()} == before
    assert publication.worker_generation(env.conn, env.cid) is None
    database = list(env.conn.iterdump())
    with pytest.raises(ManualError, match="expired or is invalid"):
        manual.restore_removed_pictures(
            env.conn, env.cid, env.key, removed.undo_token, env.settings, undo_store=undo_store
        )
    assert list(env.conn.iterdump()) == database


@pytest.mark.parametrize("missing", ["file", "archived", "image", "retention", "qc"])
def test_bulk_removal_undo_skips_modified_and_missing_targets(env, missing, monkeypatch):
    undo_store = manual.RemovalUndoStore()
    env.draw(JobFilter(groups=frozenset({"a", "b"})))
    uids = [MINE, A_NEWGEN, B_NEWGEN]
    removed = manual.remove_pictures(
        env.conn, env.cid, env.key, uids, env.settings, undo_store=undo_store
    )
    assert removed.undo_token
    env.conn.execute("UPDATE players SET pin='b' WHERE unique_id=?", (MINE,))
    item = _image(env, A_NEWGEN, 1)
    if missing == "file":
        (env.settings.paths.data_dir / item["master_path"]).unlink()
    elif missing == "archived":
        env.conn.execute("UPDATE images SET storage_state='archived' WHERE id=?", (item["id"],))
    elif missing == "image":
        env.conn.execute("DELETE FROM images WHERE id=?", (item["id"],))
    elif missing == "qc":
        env.conn.execute("UPDATE images SET check_result='{}' WHERE id=?", (item["id"],))
    else:
        reconcile = manual.retention.reconcile_review_changes

        def fail_one(conn, career_id, uids):
            if uids == [A_NEWGEN]:
                raise ValueError("Synthetic retention refusal")
            reconcile(conn, career_id, uids)

        monkeypatch.setattr(manual.retention, "reconcile_review_changes", fail_one)
    result = manual.restore_removed_pictures(
        env.conn, env.cid, env.key, removed.undo_token, env.settings, undo_store=undo_store
    )
    assert result.restored == [B_NEWGEN]
    assert [uid for uid, _ in result.skipped] == [MINE, A_NEWGEN]
    assert env.player(MINE)["pin"] == "b"
    assert env.player(A_NEWGEN)["pin"] == "never"
    assert _image(env, MINE, 1)["is_current"] == 0
    folder = publish.pack_dir(env.settings.paths.fm_user_dir, env.key)
    assert (folder / "config.xml").read_text() == publish.config_xml([B_NEWGEN])
    assert not (folder / f"{MINE}.png").exists()
    assert not (folder / f"{A_NEWGEN}.png").exists()
    assert (folder / f"{B_NEWGEN}.png").is_file()


def test_removal_undo_tokens_are_bounded_and_single_use(monkeypatch):
    undo_store = manual.RemovalUndoStore()
    monkeypatch.setattr(manual, "_UNDO_LIMIT", 2)
    snapshots = [manual.RemovedPicture(10, 20, None, None, None)]
    oldest = undo_store.remember(1, "one", snapshots)
    matching = undo_store.remember(1, "one", snapshots)
    other = undo_store.remember(2, "two", snapshots)
    for career, key, undo_token in (
        (1, "one", oldest),
        (2, "two", matching),
        (1, "two", matching),
        (1, "one", "forged"),
    ):
        with pytest.raises(ManualError, match="expired or is invalid"):
            undo_store.consume(career, key, undo_token)
    assert undo_store.consume(1, "one", matching) == tuple(snapshots)
    with pytest.raises(ManualError, match="expired or is invalid"):
        undo_store.consume(1, "one", matching)
    assert undo_store.consume(2, "two", other) == tuple(snapshots)


def test_removal_undo_isolated_between_app_stores(env):
    undo_store = manual.RemovalUndoStore()
    other_store = manual.RemovalUndoStore()
    env.draw(JobFilter(groups=frozenset({"a"})))
    removed = manual.remove_pictures(
        env.conn, env.cid, env.key, [MINE], env.settings, undo_store=undo_store
    )
    assert removed.undo_token
    folder = publish.pack_dir(env.settings.paths.fm_user_dir, env.key)
    before = {path.name: path.read_bytes() for path in folder.iterdir()}
    # Even an identical database with the same career key, IDs and selection cannot
    # consume another application's token.
    with closing(sqlite3.connect(":memory:")) as other_conn:
        env.conn.backup(other_conn)
        other_conn.row_factory = sqlite3.Row
        database = list(other_conn.iterdump())
        with pytest.raises(ManualError, match="expired or is invalid"):
            manual.restore_removed_pictures(
                other_conn,
                env.cid,
                env.key,
                removed.undo_token,
                env.settings,
                undo_store=other_store,
            )
        assert list(other_conn.iterdump()) == database
    assert {path.name: path.read_bytes() for path in folder.iterdir()} == before
    result = manual.restore_removed_pictures(
        env.conn, env.cid, env.key, removed.undo_token, env.settings, undo_store=undo_store
    )
    assert result.restored == [MINE]


@pytest.mark.parametrize("missing_root", [True, False])
def test_removal_undo_requires_fm_folder_before_commit(env, missing_root):
    undo_store = manual.RemovalUndoStore()
    env.draw(JobFilter(groups=frozenset({"a"})))
    removed = manual.remove_pictures(
        env.conn, env.cid, env.key, [MINE], env.settings, undo_store=undo_store
    )
    assert removed.undo_token
    root = None if missing_root else env.tmp / "missing-fm"
    settings = replace(env.settings, paths=replace(env.settings.paths, fm_user_dir=root))
    database = list(env.conn.iterdump())
    with pytest.raises(publish.FolderNotSetError):
        manual.restore_removed_pictures(
            env.conn, env.cid, env.key, removed.undo_token, settings, undo_store=undo_store
        )
    assert list(env.conn.iterdump()) == database
    result = manual.restore_removed_pictures(
        env.conn, env.cid, env.key, removed.undo_token, env.settings, undo_store=undo_store
    )
    assert result.restored == [MINE]


def test_bulk_removal_undo_rejects_stale_career_and_expired_token(env, monkeypatch):
    undo_store = manual.RemovalUndoStore()
    env.draw(JobFilter(groups=frozenset({"a"})))
    cid, key = env.cid, env.key
    removed = manual.remove_pictures(
        env.conn, cid, key, [MINE], env.settings, undo_store=undo_store
    )
    assert removed.undo_token
    run_sync(
        env.conn,
        snapshot(world(), career="two", file_name="two.fm"),
        env.settings,
        save_file="two.fm",
        save_mtime=1_800_000_000.0,
    )
    before = list(env.conn.iterdump())
    with patch.object(publish, "write_config", wraps=publish.write_config) as write:
        with pytest.raises(manual.CareerChanged):
            manual.restore_removed_pictures(
                env.conn, cid, key, removed.undo_token, env.settings, undo_store=undo_store
            )
        with pytest.raises(ManualError, match="expired or is invalid"):
            manual.restore_removed_pictures(
                env.conn, env.cid, env.key, removed.undo_token, env.settings, undo_store=undo_store
            )
        future = manual.time.monotonic() + manual._UNDO_TTL
        monkeypatch.setattr(manual.time, "monotonic", lambda: future)
        with pytest.raises(ManualError, match="expired or is invalid"):
            manual.restore_removed_pictures(
                env.conn,
                cid,
                key,
                removed.undo_token,
                env.settings,
                undo_store=undo_store,
                active_only=False,
            )
    assert write.call_count == 0
    assert list(env.conn.iterdump()) == before


@pytest.mark.parametrize(
    "failure",
    [
        "unlink",
        "xml",
        "xml_after_write",
        "database",
        "migration",
        "stale",
        "missing_folder",
        "nonexistent_folder",
    ],
)
def test_bulk_remove_failure_rolls_back_db_and_pack(env, monkeypatch, failure):
    env.draw(JobFilter(groups=frozenset({"a"})))
    manual.flag(env.conn, env.cid, A_NEWGEN, env.settings)
    pack = publish.pack_dir(env.settings.paths.fm_user_dir, env.key)
    before = {p.name: p.read_bytes() for p in pack.iterdir()}
    if failure == "migration":
        env.conn.execute(
            "INSERT INTO journalist_pack_repairs SELECT career_id, ?, unique_id, id"
            " FROM images WHERE unique_id=?",
            (MINE, A_NEWGEN),
        )
    database = list(env.conn.iterdump())
    unlink = Path.unlink
    write = publish.write_config

    def fail_unlink(path, *args, **kwargs):
        if path == pack / f"{A_NEWGEN}.png":
            raise OSError("synthetic unlink failure")
        return unlink(path, *args, **kwargs)

    def fail_xml(*args, **kwargs):
        if failure == "xml_after_write":
            write(*args, **kwargs)
        raise OSError("synthetic XML failure")

    def fail_database(*args, **kwargs):
        raise OSError("synthetic database action failure")

    settings, career_id = env.settings, env.cid
    error = OSError
    if failure == "unlink":
        monkeypatch.setattr(Path, "unlink", fail_unlink)
    elif failure == "database":
        monkeypatch.setattr(manual.retention, "reconcile_review_changes", fail_database)
    elif failure == "migration":
        error = publish.PublishConflictError
    elif failure in ("xml", "xml_after_write"):
        monkeypatch.setattr(publish, "write_config", fail_xml)
    elif failure == "stale":
        career_id += 1
        error = manual.CareerChanged
    else:
        root = None if failure == "missing_folder" else env.tmp / "missing-fm"
        settings = replace(settings, paths=replace(settings.paths, fm_user_dir=root))
        error = publish.FolderNotSetError
    with pytest.raises(error):
        manual.remove_pictures(
            env.conn, career_id, env.key, [MINE, A_NEWGEN], settings, active_only=True
        )
    assert list(env.conn.iterdump()) == database
    assert {p.name: p.read_bytes() for p in pack.iterdir()} == before


@pytest.mark.parametrize("change", ["unrelated", "mapping", "eligibility"])
def test_bulk_removal_revalidates_snapshot_and_keeps_pack_io_outside_write_lock(
    env, monkeypatch, change
):
    env.draw(JobFilter(groups=frozenset({"a", "b"})))
    manual.new_picture(env.conn, env.cid, A_NEWGEN, env.settings)
    cid, key = env.cid, env.key
    folder = publish.pack_dir(env.settings.paths.fm_user_dir, key)
    mine, other_selected = folder / f"{MINE}.png", folder / f"{A_NEWGEN}.png"
    remaining = folder / f"{B_NEWGEN}.png"
    original = {p: p.read_bytes() for p in (mine, other_selected, remaining, folder / "config.xml")}
    path = env.tmp / "bulk-removal.db"
    with closing(db.connect(path)) as conn, closing(db.connect(path, busy_timeout_ms=0)) as other:
        env.conn.backup(conn)
        stages = []
        unlink, write = Path.unlink, publish.write_config

        def probe(stage):
            stages.append(stage)
            assert not conn.in_transaction
            with transaction(other):
                assert (
                    other.execute(
                        "SELECT is_current FROM images WHERE unique_id=?", (MINE,)
                    ).fetchone()[0]
                    == 1
                )
                other.execute("UPDATE players SET name=? WHERE unique_id=?", (stage, OTHER))

        def check_unlink(path, *args, **kwargs):
            if path == mine:
                probe("unlink")
                # A new request must start from a fully restored pack.
                assert all(p.read_bytes() == data for p, data in original.items())
            return unlink(path, *args, **kwargs)

        def check_config(*args):
            probe("config")
            changed = write(*args)
            if stages.count("config") == 1:
                with transaction(other):
                    if change == "mapping":
                        other.execute(
                            "UPDATE players SET pin='never' WHERE unique_id=?", (B_NEWGEN,)
                        )
                    elif change == "eligibility":
                        other.execute(
                            "UPDATE jobs SET status='running' WHERE unique_id=? AND status='queued'",
                            (A_NEWGEN,),
                        )
            return changed

        monkeypatch.setattr(Path, "unlink", check_unlink)
        monkeypatch.setattr(publish, "write_config", check_config)
        if change != "unrelated":
            with pytest.raises(publish.PublishConflictError):
                manual.remove_pictures(
                    conn, cid, key, [MINE, A_NEWGEN], env.settings, active_only=True
                )
            assert stages == ["unlink", "config"]
            assert all(p.read_bytes() == data for p, data in original.items())
            assert conn.execute("SELECT count(*) FROM images WHERE is_current=1").fetchone()[0] == 3
        # A new request uses fresh eligibility and mapping information.
        result = manual.remove_pictures(
            conn, cid, key, [MINE, A_NEWGEN], env.settings, active_only=True
        )
        assert stages == ["unlink", "config"] * (1 if change == "unrelated" else 2)
        assert not mine.exists()
        assert remaining.read_bytes() == original[remaining]
        if change == "eligibility":
            assert result.removed == [MINE]
            assert result.skipped == [(A_NEWGEN, manual.REFUSALS["drawing"])]
            assert other_selected.read_bytes() == original[other_selected]
            assert (
                conn.execute("SELECT pin FROM players WHERE unique_id=?", (A_NEWGEN,)).fetchone()[0]
                is None
            )
            mapped = [A_NEWGEN, B_NEWGEN]
        else:
            assert result.removed == [MINE, A_NEWGEN]
            assert result.skipped == []
            assert not other_selected.exists()
            mapped = [] if change == "mapping" else [B_NEWGEN]
        assert (folder / "config.xml").read_text() == publish.config_xml(mapped)
        assert publication.worker_generation(conn, cid) is None


def test_bulk_removal_stale_during_file_io_restores_original_pack(env, monkeypatch):
    env.draw(JobFilter(groups=frozenset({"a"})))
    cid, key = env.cid, env.key
    folder = publish.pack_dir(env.settings.paths.fm_user_dir, key)
    original = {p.name: p.read_bytes() for p in folder.iterdir()}
    path = env.tmp / "bulk-stale.db"
    with closing(db.connect(path)) as conn, closing(db.connect(path, busy_timeout_ms=0)) as other:
        env.conn.backup(conn)
        write = publish.write_config

        def switch_career(*args):
            changed = write(*args)
            with transaction(other):
                other.execute(
                    "INSERT INTO careers (key, display_name, fingerprint, created_at, updated_at,"
                    " last_save_mtime) VALUES ('next', 'Next', 'next', '', '', 9999999999)"
                )
            return changed

        monkeypatch.setattr(publish, "write_config", switch_career)
        with pytest.raises(manual.CareerChanged):
            manual.remove_pictures(conn, cid, key, [MINE, A_NEWGEN], env.settings, active_only=True)
        for table in ("players", "jobs", "images", "portrait_locks", "worker_pack_due"):
            assert (
                conn.execute(f"SELECT * FROM {table}").fetchall()
                == env.conn.execute(f"SELECT * FROM {table}").fetchall()
            )
        assert {p.name: p.read_bytes() for p in folder.iterdir()} == original


def test_bulk_removal_retries_changed_settings_before_pack_io(env):
    env.draw(JobFilter(groups=frozenset({"a"})))
    fm = env.settings.paths.fm_user_dir
    folder = publish.pack_dir(fm, env.key)
    old_fm = env.tmp / "old-fm"
    old_folder = publish.pack_dir(old_fm, env.key)
    old_folder.mkdir(parents=True)
    sentinel = old_folder / f"{MINE}.png"
    sentinel.write_bytes(b"untouched")
    path = env.tmp / "bulk-settings.db"
    with closing(db.connect(path)) as conn, closing(db.connect(path, busy_timeout_ms=0)) as other:
        env.conn.backup(conn)
        reads = []

        def read_settings():
            if not reads:
                with transaction(other):
                    other.execute(
                        "INSERT INTO settings VALUES ('paths.fm_user_dir', ?, '')",
                        (json.dumps(str(fm)),),
                    )
            row = conn.execute(
                "SELECT value FROM settings WHERE key='paths.fm_user_dir'"
            ).fetchone()
            root = Path(json.loads(row[0])) if row else old_fm
            reads.append(root)
            return replace(env.settings, paths=replace(env.settings.paths, fm_user_dir=root))

        with patch.object(publish, "write_config", wraps=publish.write_config) as write:
            result = manual.remove_pictures(
                conn, env.cid, env.key, [MINE], env.settings, read_settings=read_settings
            )
        assert result.removed == [MINE]
        assert reads == [old_fm, fm]
        assert write.call_count == 1
    assert sentinel.read_bytes() == b"untouched"
    assert not (folder / f"{MINE}.png").exists()


def test_bulk_removal_preserves_older_pending_publication(env):
    env.draw(JobFilter(groups=frozenset({"a"})))
    publication.mark_worker_due(env.conn, env.cid)
    publication.mark_worker_due(env.conn, env.cid)
    assert publication.worker_generation(env.conn, env.cid) == 2
    result = manual.remove_pictures(env.conn, env.cid, env.key, [MINE], env.settings)
    assert result.removed == [MINE]
    assert publication.worker_generation(env.conn, env.cid) == 3
    publish_active(env.conn, env.settings)
    assert publication.worker_generation(env.conn, env.cid) is None


def test_bulk_removal_inactive_career_keeps_active_pack(env):
    env.draw(JobFilter(groups=frozenset({"a"})))
    cid, key = env.cid, env.key
    folder = publish.pack_dir(env.settings.paths.fm_user_dir, key)
    run_sync(
        env.conn,
        snapshot(world(), career="two", file_name="two.fm"),
        env.settings,
        save_file="two.fm",
        save_mtime=1_800_000_000.0,
    )
    env.draw(JobFilter(groups=frozenset({"a"})))
    active = publish.pack_dir(env.settings.paths.fm_user_dir, env.key)
    before = {p.name: p.read_bytes() for p in active.iterdir()}
    assert env.cid != cid
    result = manual.remove_pictures(env.conn, cid, key, [MINE], env.settings, active_only=False)
    assert result.removed == [MINE]
    assert not (folder / f"{MINE}.png").exists()
    assert (folder / f"{A_NEWGEN}.png").is_file()
    assert (folder / "config.xml").read_text() == publish.config_xml([])
    assert {p.name: p.read_bytes() for p in active.iterdir()} == before
    assert (
        env.conn.execute(
            "SELECT pin FROM players WHERE career_id=? AND unique_id=?", (cid, MINE)
        ).fetchone()[0]
        == "never"
    )
    assert (
        env.conn.execute(
            "SELECT pin FROM players WHERE career_id=? AND unique_id=?", (env.cid, MINE)
        ).fetchone()[0]
        is None
    )


def test_bulk_removal_all_skipped_leaves_db_and_pack_unchanged(env):
    env.draw(JobFilter(groups=frozenset({"a"})))
    folder = publish.pack_dir(env.settings.paths.fm_user_dir, env.key)
    before = list(env.conn.iterdump())
    files = {p.name: p.read_bytes() for p in folder.iterdir()}
    with patch.object(publish, "write_config", wraps=publish.write_config) as write:
        result = manual.remove_pictures(env.conn, env.cid, env.key, [OTHER, 999], env.settings)
    assert result.removed == []
    assert result.skipped == [
        (OTHER, manual.REFUSALS["no_picture"]),
        (999, "no player 999 in this career"),
    ]
    assert write.call_count == 0
    assert list(env.conn.iterdump()) == before
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == files


def test_bulk_removal_restores_remaining_paths_after_restore_failure(env, monkeypatch):
    env.draw(JobFilter(groups=frozenset({"a"})))
    folder = publish.pack_dir(env.settings.paths.fm_user_dir, env.key)
    first = folder / f"{MINE}.png"
    second = folder / f"{A_NEWGEN}.png"
    config = folder / "config.xml"
    before = {p: p.read_bytes() for p in (first, second, config)}
    database = list(env.conn.iterdump())
    atomic = publish._write_atomic
    write = publish.write_config
    original_error = OSError("synthetic XML failure")

    def fail_xml(*args):
        write(*args)
        raise original_error

    def fail_restore(path, data):
        if path == first:
            raise OSError("synthetic restoration failure")
        atomic(path, data)

    with monkeypatch.context() as patcher:
        patcher.setattr(publish, "write_config", fail_xml)
        patcher.setattr(publish, "_write_atomic", fail_restore)
        with pytest.raises(OSError) as failure:
            manual.remove_pictures(env.conn, env.cid, env.key, [MINE, A_NEWGEN], env.settings)
    assert failure.value is original_error
    assert any("synthetic restoration failure" in note for note in failure.value.__notes__)
    assert list(env.conn.iterdump()) == database
    assert not first.exists()
    assert second.read_bytes() == before[second]
    assert config.read_bytes() == before[config]
    publish_active(env.conn, env.settings)
    assert {p: p.read_bytes() for p in before} == before


def test_bulk_removal_interrupted_before_commit_is_repaired_by_worker_initial_publish(env):
    worker = env.draw(JobFilter(groups=frozenset({"a"})))
    folder = publish.pack_dir(env.settings.paths.fm_user_dir, env.key)
    original = {p.name: p.read_bytes() for p in folder.iterdir()}
    before = list(env.conn.iterdump())
    removed = [MINE, A_NEWGEN]
    # Simulate process loss after the file phase, before the action transaction.
    with publish.publish_lock(env.settings.paths.data_dir):
        paths = publish._prepare_bulk_removal(folder, env.settings.paths.fm_user_dir, removed, {})
        publish._finish_bulk_removal(
            folder,
            paths,
            env.settings,
            tuple(publish._current_pictures(env.conn, env.cid, published_only=True)),
            removed,
            active=True,
        )
    assert list(env.conn.iterdump()) == before
    assert not (folder / f"{MINE}.png").exists()
    assert (folder / "config.xml").read_text() == publish.config_xml([])
    assert publication.worker_generation(env.conn, env.cid) is None
    service = WorkerService(
        env.settings.paths.db_path,
        conn=env.conn,
        renderer_factory=lambda _: FakeRenderer(),
        tagger_factory=FakeTagger,
        fm_check=lambda: False,
    )
    assert service._publish_pending(worker)
    assert not service._initial_publish
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == original


@pytest.mark.parametrize("action", ["manual", "direct"])
def test_removal_retries_changed_mappings_and_keeps_pack_io_outside_write_lock(
    env: Env, monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    env.draw(JobFilter(groups=frozenset({"a"})))
    cid, key = env.cid, env.key
    fm = env.settings.paths.fm_user_dir
    folder = publish.pack_dir(fm, key)
    path = env.tmp / "removal.db"
    with closing(db.connect(path)) as conn, closing(db.connect(path, busy_timeout_ms=0)) as other:
        env.conn.backup(conn)
        if action == "direct":
            publication.mark_worker_due(conn, cid)  # One removal cannot flush other due pictures.
        expected_generation = 2 if action == "direct" else 1
        stages = []
        settings_reads = []
        repair, unlink, write = publish._repair_media_pack, Path.unlink, publish.write_config
        pictures = publish._current_pictures

        def probe(stage):
            stages.append(stage)
            assert not conn.in_transaction
            with transaction(other):
                assert publication.worker_generation(other, cid) == expected_generation
                assert other.execute(
                    "SELECT is_current, published_path FROM images WHERE unique_id=?", (MINE,)
                ).fetchone()[:] == (0, None)
                other.execute("UPDATE jobs SET updated_at='busy' WHERE unique_id=?", (MINE,))

        def check_repair(*args):
            probe("repair")
            return repair(*args)

        def check_pictures(*args, **kwargs):
            assert not conn.in_transaction
            return pictures(*args, **kwargs)

        def read_settings():
            with transaction(other):
                other.execute("UPDATE jobs SET updated_at='busy' WHERE unique_id=?", (MINE,))
                if not settings_reads:
                    other.execute(
                        "INSERT INTO settings VALUES ('paths.fm_user_dir', ?, '')",
                        (json.dumps(str(fm)),),
                    )
            # The first settings snapshot still sees the old destination.
            row = conn.execute(
                "SELECT value FROM settings WHERE key='paths.fm_user_dir'"
            ).fetchone()
            root = Path(json.loads(row[0])) if row else env.tmp / "old-fm"
            settings_reads.append(root)
            return replace(env.settings, paths=replace(env.settings.paths, fm_user_dir=root))

        def check_unlink(path, *args, **kwargs):
            if path == folder / f"{MINE}.png":
                probe("unlink")
            return unlink(path, *args, **kwargs)

        def check_config(*args):
            probe("config")
            changed = write(*args)
            if stages.count("config") == 1:
                # This edit changes the mappings after the first XML is already on disk.
                with transaction(other):
                    other.execute("UPDATE players SET pin='never' WHERE unique_id=?", (A_NEWGEN,))
            return changed

        monkeypatch.setattr(publish, "_repair_media_pack", check_repair)
        monkeypatch.setattr(publish, "_current_pictures", check_pictures)
        monkeypatch.setattr(Path, "unlink", check_unlink)
        monkeypatch.setattr(publish, "write_config", check_config)
        if action == "manual":
            assert manual.remove_picture(
                conn, cid, key, MINE, env.settings, read_settings=read_settings
            )
            assert settings_reads == [env.tmp / "old-fm", fm, fm, fm]
        else:
            assert publish.unpublish(conn, cid, key, MINE, fm, data_dir=env.settings.paths.data_dir)
        assert stages == ["repair", "unlink", "config", "config"]
        assert publication.worker_generation(conn, cid) == (2 if action == "direct" else None)
    assert (folder / "config.xml").read_text() == publish.config_xml([])


def test_interrupted_manual_removal_recovers_the_retired_png_and_xml(env, monkeypatch):
    env.draw(JobFilter(groups=frozenset({"a"})))
    cid, key = env.cid, env.key
    pack = publish.pack_dir(env.settings.paths.fm_user_dir, key)
    png = pack / f"{MINE}.png"
    unlink = Path.unlink

    def interrupt(path, *args, **kwargs):
        if path == png:
            raise OSError("interrupted removal")
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as patcher:
        patcher.setattr(Path, "unlink", interrupt)
        with pytest.raises(OSError, match="interrupted removal"):
            manual.remove_picture(env.conn, cid, key, MINE, env.settings)
    assert png.is_file() and env.player(MINE)["pin"] == "never"
    assert publication.worker_generation(env.conn, cid) == 1
    # A compact history tombstone is still evidence for withdrawing the retired slot.
    # Simulate the later cleanup cutover without running a filesystem worker.
    env.conn.execute(
        "UPDATE images SET storage_state='purged',master_path=NULL WHERE career_id=? AND unique_id=?",
        (cid, MINE),
    )
    assert not players_reads.player_detail(env.conn, cid, MINE)["images"]
    gallery, total = gallery_reads.gallery_page(env.conn, cid, GalleryFilter(q=str(MINE)))
    assert gallery == [] and total == 0
    report = publish.publish_pack(env.conn, env.settings, cid, key)
    assert report.withdrawn == 1 and not png.exists()
    assert (pack / "config.xml").read_text() == publish.config_xml([A_NEWGEN])
    assert publication.worker_generation(env.conn, cid) is None


def test_photo_protection_survives_pin_changes_restart_and_departure(env: Env) -> None:
    from support.photos import config_xml

    env.settings = replace(
        env.settings, facepacks=replace(env.settings.facepacks, ignore_at_my_club=False)
    )
    coach = 2005
    targets = [MINE, coach]
    roster = snapshot(world(), staff=[staff_member(coach)])
    run_sync(env.conn, roster, env.settings, save_file="career.fm")
    env.draw(JobFilter(groups=frozenset({"a"})))
    fm = env.settings.paths.fm_user_dir
    pack = fm / "graphics" / "kitshot" / env.key
    external = fm / "graphics" / "faces"
    external.mkdir()
    external_xml = config_xml(*targets)
    (external / "config.xml").write_bytes(external_xml)
    originals = {uid: (pack / f"{uid}.png").read_bytes() for uid in targets}
    for uid, data in originals.items():
        (external / f"{uid}.png").write_bytes(data)
    # v0.2.0 could leave a published override even after a coach was already excluded.
    scan = photos.scan(env.settings.paths)
    with transaction(env.conn):
        photo_index.store(env.conn, scan)
        env.conn.execute(
            "UPDATE players SET group_name = NULL, tracked = 0, why = ? WHERE unique_id = ?",
            ('[{"code": "staff_off"}]', coach),
        )
        assert reconcile_facepacks(env.conn, env.settings)
        assert publication.pending(env.conn)
    publish_active(env.conn, env.settings)

    def check(shown: bool) -> None:
        xml = (pack / "config.xml").read_text()
        for uid, data in originals.items():
            assert (pack / f"{uid}.png").exists() is shown
            for prefix in ("", "r-"):
                assert (f'person/{prefix}{uid}/portrait"' in xml) is shown
            row = _image(env, uid, 1)
            assert (
                row["is_current"] and (env.settings.paths.data_dir / row["master_path"]).is_file()
            )
            assert env.active(uid) == []
            assert (external / f"{uid}.png").read_bytes() == data
        assert (external / "config.xml").read_bytes() == external_xml

    check(False)
    for pin, shown in [("a", True), (None, False), ("never", False), ("c", True), ("never", False)]:
        manual.set_pin(env.conn, env.cid, targets, pin, env.settings)
        check(shown)
        with transaction(env.conn):
            assert not reconcile_facepacks(env.conn, env.settings)
        publish_active(env.conn, env.settings)
        check(shown)
    manual.set_pin(env.conn, env.cid, targets, None, env.settings)
    away = [replace(p, club_id=RIVAL) if p.unique_id == MINE else p for p in world()]
    run_sync(env.conn, snapshot(away), env.settings, save_file="career.fm")
    publish_active(env.conn, env.settings)
    assert not env.player(MINE)["at_my_club"] and not env.player(coach)["present"]
    check(False)


def test_never_withdraws_without_a_facepack_and_cancels_an_inflight_redraw(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    env.draw(JobFilter(groups=frozenset({"a"})))
    manual.new_picture(env.conn, env.cid, MINE, env.settings)
    render = FakeRenderer.render
    calls = []

    def pin_during_render(self, *args, **kwargs):
        calls.append(1)
        manual.set_pin(env.conn, env.cid, [MINE], "never", env.settings)
        return render(self, *args, **kwargs)

    monkeypatch.setattr(FakeRenderer, "render", pin_during_render)
    env.draw(ONLY_MANUAL)
    assert len(calls) == 1 and env.active(MINE) == []
    assert (
        env.conn.execute("SELECT count(*) FROM images WHERE unique_id = ?", (MINE,)).fetchone()[0]
        == 1
    )
    row = _image(env, MINE, 1)
    assert row["is_current"] and row["published_path"] is None
    pack = env.settings.paths.fm_user_dir / "graphics" / "kitshot" / env.key
    assert not (pack / f"{MINE}.png").exists()
    assert f'from="{MINE}"' not in (pack / "config.xml").read_text()
    # Removing the negative pin restores the retained master without another draw.
    manual.set_pin(env.conn, env.cid, [MINE], None, env.settings)
    assert (pack / f"{MINE}.png").exists() and env.active(MINE) == []


@pytest.mark.parametrize("scan_complete", [True, False])
@pytest.mark.parametrize("request_kind", ["automatic", "group pin", "manual reroll"])
def test_a_photo_scan_during_render_stops_only_automatic_jobs(
    env: Env, monkeypatch: pytest.MonkeyPatch, scan_complete: bool, request_kind: str
) -> None:
    env.settings = replace(
        env.settings, facepacks=replace(env.settings.facepacks, ignore_at_my_club=False)
    )
    if request_kind == "group pin":
        manual.generate(env.conn, env.cid, [MINE], env.settings, group="a")
    elif request_kind == "manual reroll":
        manual.new_face(env.conn, env.cid, MINE, env.settings)
    render = FakeRenderer.render
    calls = 0

    def scan_during_render(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            scan = (
                photos.PhotoScan({"configs": []}, photos.PhotoIndex(frozenset(), frozenset({MINE})))
                if scan_complete
                else photos.PhotoScan(
                    {"retry": True, "facepack_incomplete": True}, None, "unreadable config"
                )
            )
            run_sync(env.conn, snapshot(world()), env.settings, save_file="career.fm", photos=scan)
        return render(self, *args, **kwargs)

    monkeypatch.setattr(FakeRenderer, "render", scan_during_render)
    env.draw(JobFilter(my_club_only=True))
    recorded = env.conn.execute(
        "SELECT version FROM images WHERE unique_id = ?", (MINE,)
    ).fetchall()
    if request_kind == "automatic":
        assert calls == 1 and recorded == []
    else:
        assert [row[0] for row in recorded] == [1]
    shown = request_kind == "group pin" or (request_kind == "manual reroll" and not scan_complete)
    pack = env.settings.paths.fm_user_dir / "graphics" / "kitshot" / env.key
    assert (pack / f"{MINE}.png").exists() is shown
    assert env.active(MINE) == []


def test_pin_persists_publication_intent_on_a_disk_error(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kitshot.pipeline import manual_common

    env.draw(JobFilter(groups=frozenset({"a"})))

    def interrupted(*args, **kwargs):
        assert publication.pending(env.conn)
        raise OSError("pack unavailable")

    monkeypatch.setattr(manual_common, "publish_active", interrupted)
    with pytest.raises(OSError, match="pack unavailable"):
        manual.set_pin(env.conn, env.cid, [MINE], "never", env.settings)
    assert env.player(MINE)["pin"] == "never" and publication.pending(env.conn)
    publish_active(env.conn, env.settings)
    assert not publication.pending(env.conn) and _image(env, MINE, 1)["published_path"] is None


def test_custom_registration_during_ai_output_blocks_commit_and_later_requests(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    env.draw(JobFilter(my_club_only=True))
    manual.new_picture(env.conn, env.cid, MINE, env.settings)

    source = BytesIO()
    Image.new("RGB", (64, 64), "navy").save(source, "JPEG")
    png = normalize_picture(source.getvalue())
    save_master = ImageStore.save_master

    # The render has passed its last GPU cancellation check and written the new file.
    # Register the custom image immediately before the worker commits its version.
    def register_after_encoding(store, *args, **kwargs):
        save_master(store, *args, **kwargs)
        set_portrait(env.conn, env.settings, env.cid, MINE, png)

    with monkeypatch.context() as patcher:
        patcher.setattr(ImageStore, "save_master", register_after_encoding)
        env.draw(ONLY_MANUAL)
    assert env.active(MINE) == []
    assert [
        (r["version"], r["is_current"])
        for r in env.conn.execute(
            "SELECT version, is_current FROM images WHERE unique_id = ?", (MINE,)
        )
    ] == [(1, 1)]
    assert (
        env.conn.execute(
            "SELECT status FROM jobs WHERE unique_id = ? AND kind = 'redraw'", (MINE,)
        ).fetchone()[0]
        == "cancelled"
    )

    # A selection can mix custom and ordinary players. The remaining request still runs.
    result = manual.generate(env.conn, env.cid, [MINE, STAR], env.settings)
    assert result.skipped == [(MINE, manual.REFUSALS["custom_portrait"])]
    assert result.queued == [STAR]
    for action in (manual.new_picture, manual.new_face, manual.retry, manual.flag):
        with pytest.raises(ManualError, match="custom portrait"):
            action(env.conn, env.cid, MINE, env.settings)
    with pytest.raises(ManualError, match="custom portrait"):
        manual.remove_picture(env.conn, env.cid, env.key, MINE, env.settings)
    assert env.player(MINE)["pin"] is None

    older = [replace(p, age=49) if p.unique_id == MINE else p for p in world()]
    run_sync(env.conn, snapshot(older), env.settings, save_file="career.fm")
    assert env.active(MINE) == []
    clear_portrait(env.conn, env.settings, env.cid, MINE)
    assert [(j["kind"], j["manual"]) for j in env.active(MINE)] == [("age", 0)]


def test_nothing_is_queued_for_a_player_being_drawn(env: Env) -> None:
    env.conn.execute("UPDATE jobs SET status = 'running' WHERE unique_id = ?", (A_NEWGEN,))
    r = manual.generate(env.conn, env.cid, [A_NEWGEN], env.settings, "b")
    assert r.skipped == [(A_NEWGEN, "being drawn right now")]
    with pytest.raises(ManualError, match="right now"):
        manual.new_face(env.conn, env.cid, A_NEWGEN, env.settings)
    with pytest.raises(ManualError, match="right now"):
        manual.remove_picture(env.conn, env.cid, env.key, A_NEWGEN, env.settings)


def test_policy_upgrade_repairs_unrecorded_pack_files_and_mappings_once(env: Env) -> None:
    env.draw(JobFilter(groups=frozenset({"a"})))
    pack = env.settings.paths.fm_user_dir / "graphics" / "kitshot" / env.key
    # Start from an older database: one stale PNG and an allowed master that was withdrawn.
    env.conn.execute("DROP TABLE portrait_policy_revisions")
    env.conn.execute("UPDATE players SET pin = 'never' WHERE unique_id = ?", (MINE,))
    env.conn.execute("UPDATE images SET published_path = NULL")
    (pack / f"{A_NEWGEN}.png").unlink()
    assert (pack / f"{MINE}.png").is_file()
    with transaction(env.conn):
        assert reconcile_facepacks(env.conn, env.settings)
        assert publication.pending(env.conn)
    publish_active(env.conn, env.settings)
    assert not (pack / f"{MINE}.png").exists() and (pack / f"{A_NEWGEN}.png").is_file()
    xml = (pack / "config.xml").read_text()
    for prefix in ("", "r-"):
        assert f'person/{prefix}{MINE}/portrait"' not in xml
        assert f'person/{prefix}{A_NEWGEN}/portrait"' in xml
    with transaction(env.conn):
        assert not reconcile_facepacks(env.conn, env.settings)
        assert not publication.pending(env.conn)


def test_retry_refuses_a_failed_job_while_never_draw_is_set(env: Env) -> None:
    env.conn.execute("UPDATE jobs SET status = 'failed' WHERE unique_id = ?", (B_NEWGEN,))
    manual.set_pin(env.conn, env.cid, [B_NEWGEN], "never", env.settings)
    before = env.conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
    with pytest.raises(ManualError, match="pinned to never"):
        manual.retry(env.conn, env.cid, B_NEWGEN, env.settings)
    retried = manual.retry_many(env.conn, env.cid, [B_NEWGEN], env.settings)
    assert retried.queued == [] and retried.skipped == [(B_NEWGEN, manual.REFUSALS["never"])]
    assert env.conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == before


def test_retry_queues_a_review_job_again(env: Env) -> None:
    with pytest.raises(ManualError, match="B Newgen has nothing to retry") as refused:
        manual.retry(env.conn, env.cid, B_NEWGEN, env.settings)
    assert (refused.value.code, refused.value.values) == ("nothing_to_retry", {"name": "B Newgen"})
    with pytest.raises(ManualError, match="Woman: not in the chosen football") as refused:
        manual.retry(env.conn, env.cid, WOMAN, env.settings)
    assert (refused.value.code, refused.value.values) == ("not_mens", {"name": "Woman"})
    env.draw(JobFilter(groups=frozenset({"b"})), FakeTagger(["sensitive"] * 3))
    assert [i["unique_id"] for i in review_reads.review_items(env.conn, env.cid)] == [B_NEWGEN]
    manual.retry(env.conn, env.cid, B_NEWGEN, env.settings)
    assert env.queue()[0] == (B_NEWGEN, "initial", "b", 1, 0)
    assert review_reads.review_items(env.conn, env.cid) == []
    env.draw(ONLY_MANUAL)
    assert (
        env.conn.execute(
            "SELECT version FROM images WHERE unique_id = ? AND is_current = 1",
            (B_NEWGEN,),
        ).fetchone()[0]
        == 2
    )  # v1 was the rejected try; the retry draws v2 with new seeds


def test_bulk_retry_ranks_only_queued_players_and_uses_their_newest_failure(env: Env) -> None:
    env.conn.execute("UPDATE jobs SET status = 'failed'")
    manual.new_face(env.conn, env.cid, B_NEWGEN, env.settings)
    env.conn.execute(
        "UPDATE jobs SET status = 'failed', group_name = 'c' WHERE unique_id = ? AND kind = 'reroll'",
        (B_NEWGEN,),
    )

    selection = [STAR, B_NEWGEN, WOMAN, A_NEWGEN, B_NEWGEN, WOMAN]
    with patch.object(manual, "classify_and_plan", wraps=manual.classify_and_plan) as replan:
        result = manual.retry_many(env.conn, env.cid, selection, env.settings, now=1.0)
    # Once for the request, for its own players only (each once, in the order given).
    replan.assert_called_once_with(
        env.conn, env.cid, env.settings, only=[STAR, B_NEWGEN, WOMAN, A_NEWGEN]
    )
    assert result.queued == [B_NEWGEN, A_NEWGEN]
    assert result.skipped == [
        (STAR, "no failed picture to retry"),
        (WOMAN, "not in the chosen football"),
    ]
    jobs = env.conn.execute(
        "SELECT unique_id, kind, group_name, rank FROM jobs"
        " WHERE manual = 1 AND status = 'queued' ORDER BY rank"
    )
    assert [tuple(row) for row in jobs] == [
        (B_NEWGEN, "reroll", "c", -1_000_000),
        (A_NEWGEN, "initial", "a", -999_999),
    ]


def test_cancelling_a_generate_request_undoes_the_hand_pick(env: Env) -> None:
    manual.generate(env.conn, env.cid, [STAR], env.settings)
    assert manual.cancel(env.conn, env.cid, STAR, env.settings)
    p = env.player(STAR)
    assert (p["pin"], p["group_name"]) == (None, None) and env.active(STAR) == []
    assert not manual.cancel(env.conn, env.cid, STAR, env.settings)


def test_cancelling_a_new_face_keeps_the_pin(env: Env) -> None:
    manual.set_pin(env.conn, env.cid, [OTHER], "c", env.settings)
    manual.new_face(env.conn, env.cid, OTHER, env.settings)
    assert manual.cancel(env.conn, env.cid, OTHER, env.settings)
    assert env.player(OTHER)["pin"] == "c"
    # The rules queue the pinned player's own picture again.
    assert [(j["kind"], j["manual"]) for j in env.active(OTHER)] == [("initial", 0)]


def test_a_request_uses_the_settings_saved_while_it_waited_for_the_write_lock(env: Env) -> None:
    assert env.player(B_NEWGEN)["group_name"] == "b"  # PA 152, over the B bar of 151
    stale = env.settings  # what the page read
    cutoffs = replace(stale.cutoffs, manual={**stale.cutoffs.manual, "b_pa": 160})
    saved = replace(stale, cutoffs=cutoffs)  # saved (and applied) before the request writes
    reclassify(env.conn, env.cid, saved)
    assert env.player(B_NEWGEN)["group_name"] == "c"

    manual.set_pin(env.conn, env.cid, [B_NEWGEN], None, stale, read_settings=lambda: saved)
    assert env.player(B_NEWGEN)["group_name"] == "c"  # not B again, by the stale bar
    assert [(j["group_name"], j["manual"]) for j in env.active(B_NEWGEN)] == [("c", 0)]


def test_a_request_re_plans_only_its_own_players(env: Env) -> None:
    # Another player's stored group, as an earlier settings change left it, is not touched.
    env.conn.execute("UPDATE players SET group_name = 'a' WHERE unique_id = ?", (OTHER,))
    manual.set_pin(env.conn, env.cid, [STAR], "never", env.settings)
    manual.cancel(env.conn, env.cid, B_NEWGEN, env.settings)
    assert env.player(OTHER)["group_name"] == "a" and env.active(OTHER) == []
    assert (env.player(STAR)["pin"], env.player(STAR)["group_name"]) == ("never", None)
    # A full re-plan, as a settings change or a sync does, would set it right.
    reclassify(env.conn, env.cid, env.settings)
    assert env.player(OTHER)["group_name"] is None


def test_a_group_pin_is_a_hand_pick(env: Env) -> None:
    """The user's report (2026-11-11): Isco pinned to B got an automatic B job that the
    worker does not draw. A group pin queues a request, as Generate does."""
    r = manual.set_pin(env.conn, env.cid, [STAR], "b", env.settings)
    assert r.queued == [STAR]
    assert env.queue()[0] == (STAR, "initial", "b", 1, 0)
    # A player who already has a good enough picture is only pinned.
    env.draw(ONLY_MANUAL)
    assert manual.set_pin(env.conn, env.cid, [STAR], "c", env.settings).pinned == [STAR]
    # Players outside men's football are refused, as by Generate.
    assert manual.set_pin(env.conn, env.cid, [WOMAN], "a", env.settings).skipped


def test_pin_to_never_cancels_a_request_too(env: Env) -> None:
    manual.generate(env.conn, env.cid, [STAR], env.settings)
    manual.set_pin(env.conn, env.cid, [STAR], "never", env.settings)
    assert env.active(STAR) == []
    env.draw(ONLY_MANUAL)
    assert (
        env.conn.execute("SELECT COUNT(*) FROM images WHERE unique_id = ?", (STAR,)).fetchone()[0]
        == 0
    )


def test_clearing_a_pin_undoes_a_generate_request_but_not_a_new_face(env: Env) -> None:
    manual.generate(env.conn, env.cid, [STAR], env.settings)
    manual.set_pin(env.conn, env.cid, [STAR], None, env.settings)
    assert env.active(STAR) == [] and env.player(STAR)["group_name"] is None
    manual.new_face(env.conn, env.cid, B_NEWGEN, env.settings)
    manual.set_pin(env.conn, env.cid, [B_NEWGEN], None, env.settings)
    assert [(j["kind"], j["manual"]) for j in env.active(B_NEWGEN)] == [("reroll", 1)]


def _image(env: Env, uid: int, version: int) -> sqlite3.Row:
    return env.conn.execute(
        "SELECT * FROM images WHERE unique_id = ? AND version = ?", (uid, version)
    ).fetchone()


def test_restore_brings_back_an_earlier_picture_until_the_next_change(env: Env) -> None:
    env.draw(JobFilter(groups=frozenset({"a"})))
    manual.new_picture(env.conn, env.cid, A_NEWGEN, env.settings)
    env.draw(ONLY_MANUAL)
    v1, v2 = _image(env, A_NEWGEN, 1), _image(env, A_NEWGEN, 2)
    assert v2["is_current"] and not v1["is_current"]

    r = manual.restore_picture(env.conn, env.cid, env.key, A_NEWGEN, v1["id"], env.settings)
    assert r.version == 1 and not r.pinned_never
    assert r.publish.written == 1 and r.publish.active  # rewritten in FM27's pack
    v1, v2 = _image(env, A_NEWGEN, 1), _image(env, A_NEWGEN, 2)
    assert v1["is_current"] and v1["restored_at"] and v1["published_path"]
    assert not v2["is_current"] and v2["published_path"] is None
    assert (v1["restored_group"], v1["restored_club_id"], v1["restored_band"]) == (
        "a",
        ABROAD,
        "W03",
    )

    # The same save again: the restored picture counts as up to date.
    report = run_sync(env.conn, snapshot(world()), env.settings, save_file="career.fm")
    assert not report.enqueued and env.active(A_NEWGEN) == []
    # A transfer is a change: the tracked player is re-drawn in the new kit.
    moved = [p for p in world() if p.unique_id != A_NEWGEN]
    moved.append(player(A_NEWGEN, name="A Newgen", ca=160, pa=170, club_id=RIVAL))
    run_sync(env.conn, snapshot(moved), env.settings, save_file="career.fm")
    assert [(j["kind"], j["target_club_id"]) for j in env.active(A_NEWGEN)] == [("kit", RIVAL)]


def test_restore_refuses_what_must_not_be_shown(env: Env) -> None:
    env.draw(JobFilter(groups=frozenset({"a"})))
    v1 = _image(env, MINE, 1)
    with pytest.raises(ManualError, match="already the current"):
        manual.restore_picture(env.conn, env.cid, env.key, MINE, v1["id"], env.settings)
    with pytest.raises(ManualError, match="no picture"):
        manual.restore_picture(env.conn, env.cid, env.key, OTHER, v1["id"], env.settings)

    # A re-draw that failed the check three times is kept for review, never shown.
    manual.new_picture(env.conn, env.cid, MINE, env.settings)
    env.draw(ONLY_MANUAL, FakeTagger(["sensitive"] * 9))
    rejected = _image(env, MINE, 2)
    assert rejected["master_path"].endswith("-rejected.png")
    with pytest.raises(ManualError, match="failed the quality check"):
        manual.restore_picture(env.conn, env.cid, env.key, MINE, rejected["id"], env.settings)

    # A picture whose file is gone from data/ cannot come back either.
    manual.new_picture(env.conn, env.cid, MINE, env.settings)
    env.draw(ONLY_MANUAL)
    (env.settings.paths.data_dir / v1["master_path"]).unlink()
    with pytest.raises(ManualError, match="missing"):
        manual.restore_picture(env.conn, env.cid, env.key, MINE, v1["id"], env.settings)
    assert _image(env, MINE, 3)["is_current"]


def test_restore_after_remove_keeps_the_never_pin(env: Env) -> None:
    env.draw(JobFilter(groups=frozenset({"a"})))
    manual.remove_picture(env.conn, env.cid, env.key, MINE, env.settings)
    v1 = _image(env, MINE, 1)
    r = manual.restore_picture(env.conn, env.cid, env.key, MINE, v1["id"], env.settings)
    assert r.pinned_never and _image(env, MINE, 1)["is_current"]
    assert env.player(MINE)["pin"] == "never" and env.active(MINE) == []


def _check(row: sqlite3.Row) -> dict:
    return json.loads(row["check_result"])


def _picked_draw(env: Env) -> sqlite3.Row:
    """MINE's v2: candidate 0 failed the check, 1 and 2 passed; one of them chosen."""
    env.draw(JobFilter(groups=frozenset({"a"})))
    manual.new_picture(env.conn, env.cid, MINE, env.settings)
    env.draw(ONLY_MANUAL, FakeTagger(["sensitive", "pass", "pass"]))
    return _image(env, MINE, 2)


def test_pick_acquires_manual_encode_lock_before_sqlite_transaction(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    check = _check(_picked_draw(env))
    other = next(
        c for c in check["candidates"] if c["passed"] and c["index"] != check["chosen"]["index"]
    )
    transactions_at_lock = []
    file_lock = image_store.file_lock

    def observe_lock(path: Path, *, blocking: bool = True):
        transactions_at_lock.append(env.conn.in_transaction)
        return file_lock(path, blocking=blocking)

    monkeypatch.setattr(image_store, "file_lock", observe_lock)
    manual.pick_candidate(
        env.conn, env.cid, env.key, MINE, other["attempt"], other["index"], env.settings
    )
    assert transactions_at_lock == [False]


@pytest.mark.parametrize("selection", ["automatic", "manual", "back_to_auto"])
def test_archive_preserves_applied_selection_after_redraws(env: Env, monkeypatch, selection):
    from kitshot.persistence.retention_owners import promote_owner
    from kitshot.pipeline import retention_cleanup

    # The synthetic high-quality generator exercises both reuse and rejection on a
    # genuinely accepted detail pass that shares its seed with the lower-resolution base.
    monkeypatch.setattr(image_store, "CANDIDATE_WEBP_QUALITY", 93)
    row = _picked_draw(env)
    check = _check(row)
    auto = check["chosen"]
    other = next(c for c in check["candidates"] if c["passed"] and c["index"] != auto["index"])
    data = env.settings.paths.data_dir
    assert json.loads(row["render"])["detail"]["used"]
    if selection != "automatic":
        manual.pick_candidate(env.conn, env.cid, env.key, MINE, 0, other["index"], env.settings)
    if selection == "back_to_auto":
        manual.pick_candidate(env.conn, env.cid, env.key, MINE, 0, auto["index"], env.settings)
    row = _image(env, MINE, 2)
    chosen = _check(row)["chosen"]
    selected = next(c for c in check["candidates"] if c["index"] == chosen["index"])
    master = data / row["master_path"]
    with Image.open(master) as image, Image.open(data / selected["path"]) as candidate:
        assert row["seed"] == selected["seed"]
        if selection == "manual":
            assert image.size == candidate.size and image.tobytes() == candidate.tobytes()
            expected = (data / selected["path"]).read_bytes()
        else:
            assert image.size != candidate.size
            encoded = BytesIO()
            image.save(
                encoded, "WEBP", lossless=False, quality=94, method=4, alpha_quality=100, exact=True
            )
            expected = encoded.getvalue()
    with transaction(env.conn):
        promote_owner(env.conn, row["retention_owner"])
    for _ in range(2):
        manual.new_picture(env.conn, env.cid, MINE, env.settings)
        env.draw(ONLY_MANUAL)
    job = env.conn.execute(
        "SELECT * FROM portrait_cleanup WHERE image_id=?", (row["id"],)
    ).fetchone()
    assert job["action"] == "archive_version"
    for _ in range(5):
        retention_cleanup.run_due_batch(env.conn, data, clock=lambda: job["scheduled_at"])
        archived = _image(env, MINE, 2)
        if archived["storage_state"] == "archived":
            break
    assert archived["storage_state"] == "archived" and archived["master_path"] is None
    assert (data / archived["archive_path"]).read_bytes() == expected
    assert not master.exists() and not any((data / c["path"]).exists() for c in check["candidates"])
    assert json.loads(archived["render"])["archive"]["reused"] == (selection == "manual")


def test_pick_shows_another_candidate_and_the_automatic_pick_comes_back(env: Env) -> None:
    v2 = _picked_draw(env)
    data = env.settings.paths.data_dir
    check = _check(v2)
    auto = check["chosen"]
    other = next(c for c in check["candidates"] if c["passed"] and c["index"] != auto["index"])
    published = Path(v2["published_path"])
    before = published.read_bytes()

    # A live preparation can refer to the former selection. A genuine pick must
    # cancel its snapshot without touching the claim's private paths or token.
    env.conn.execute(
        "INSERT INTO portrait_cleanup(image_id,action,phase,eligible_at,scheduled_at,token,manifest)"
        " VALUES(?,'archive_version','preparing',0,1,'token',?)",
        (v2["id"], json.dumps({"master": v2["master_path"]})),
    )
    r = manual.pick_candidate(
        env.conn, env.cid, env.key, MINE, other["attempt"], other["index"], env.settings
    )
    assert r.version == 2 and r.publish.written == 1 and r.publish.active
    row = _image(env, MINE, 2)
    claim = env.conn.execute(
        "SELECT token,phase,manifest FROM portrait_cleanup WHERE image_id=?", (row["id"],)
    ).fetchone()
    assert tuple(claim[:2]) == ("token", "preparing")
    assert json.loads(claim["manifest"]) == {"master": v2["master_path"], "replacement": None}
    assert row["is_current"] and row["seed"] == other["seed"]
    assert row["master_path"].endswith(f"v002-pick-a0c{other['index']}.png")
    assert row["published_path"] == str(published) and published.read_bytes() != before
    from PIL import Image

    with Image.open(data / row["master_path"]) as im, Image.open(data / other["path"]) as cand:
        assert im.format == "PNG" and im.size == cand.size
        metadata = json.loads(im.info["facegen"])
        assert metadata["seed"] == other["seed"]
        for key in ("sdxl_late_cfg_skip", "tagger_keep_on_gpu"):
            assert metadata[key] is json.loads(v2["render"])[key] is True
    check = _check(row)
    assert check["chosen"] == {
        "attempt": other["attempt"],
        "index": other["index"],
        "seed": other["seed"],
    }
    assert check["auto"]["master"] == v2["master_path"] and check["auto"]["seed"] == v2["seed"]
    assert image_checks.restorable(
        row["master_path"],
        check,
        version=row["version"],
        seed=row["seed"],
        render=json.loads(row["render"]),
    )

    # Picking the check's own choice again puts its master (the detail pass) back.
    manual.pick_candidate(
        env.conn, env.cid, env.key, MINE, auto["attempt"], auto["index"], env.settings
    )
    row = _image(env, MINE, 2)
    assert (row["master_path"], row["seed"]) == (v2["master_path"], v2["seed"])
    assert "auto" not in _check(row) and _check(row)["chosen"] == auto
    assert published.read_bytes() == before

    # The next picture replaces a hand pick like any other.
    manual.pick_candidate(
        env.conn, env.cid, env.key, MINE, other["attempt"], other["index"], env.settings
    )
    manual.new_picture(env.conn, env.cid, MINE, env.settings)
    env.draw(ONLY_MANUAL)
    assert _image(env, MINE, 3)["is_current"] and not _image(env, MINE, 2)["is_current"]


def test_a_pick_from_a_page_showing_an_older_picture_is_refused(env: Env) -> None:
    """The form names the picture it showed: a candidate of a picture drawn since (the same
    attempt and index) is not picked in its place."""
    v2 = _picked_draw(env)
    check = _check(v2)
    other = next(
        c for c in check["candidates"] if c["passed"] and c["index"] != check["chosen"]["index"]
    )
    with pytest.raises(ManualError) as e:
        manual.pick_candidate(
            env.conn,
            env.cid,
            env.key,
            MINE,
            other["attempt"],
            other["index"],
            env.settings,
            version=1,
        )
    assert e.value.code == "picture_changed" and e.value.values == {"version": 2}
    row = _image(env, MINE, 2)
    assert (row["master_path"], row["seed"]) == (v2["master_path"], v2["seed"])
    r = manual.pick_candidate(
        env.conn, env.cid, env.key, MINE, other["attempt"], other["index"], env.settings, version=2
    )
    assert r.version == 2 and _image(env, MINE, 2)["seed"] == other["seed"]


@pytest.mark.parametrize("style", [None, "legacy_bordered", "classic"])
def test_picking_again_finishes_a_publish_that_failed(
    env: Env, monkeypatch: pytest.MonkeyPatch, style: str | None
) -> None:
    """The pick is stored before the pack is written. When writing fails, the same pick again
    publishes it instead of saying it is already in use."""
    from kitshot.pipeline import publish

    v2 = _picked_draw(env)
    if style is not None:
        render = json.loads(v2["render"])
        render["card_style"] = style
        env.conn.execute("UPDATE images SET render=? WHERE id=?", (json.dumps(render), v2["id"]))
        env.settings = replace(
            env.settings, picture=replace(env.settings.picture, background="gunzo")
        )
        publish_active(env.conn, env.settings)
        v2 = _image(env, MINE, 2)
        assert v2["published_background"].startswith("gunzo:")
        if style == "legacy_bordered":
            # Recreate a pre-upgrade publication with its original recipe and key.
            render = json.loads(v2["render"])
            assert "style" not in render["selected_appearance"]["card"]
            del render["card_style"]
            env.conn.execute(
                "UPDATE images SET render=? WHERE id=?", (json.dumps(render), v2["id"])
            )
    check = _check(v2)
    other = next(
        c for c in check["candidates"] if c["passed"] and c["index"] != check["chosen"]["index"]
    )
    published = Path(v2["published_path"])
    before = published.read_bytes()
    real = publish._write_atomic

    def full_disk(path: Path, data: bytes) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(publish, "_write_atomic", full_disk)
    with pytest.raises(OSError):
        manual.pick_candidate(
            env.conn, env.cid, env.key, MINE, other["attempt"], other["index"], env.settings
        )
    row = _image(env, MINE, 2)
    assert row["apply_seq"] == v2["apply_seq"] + 1
    assert row["seed"] == other["seed"] and row["published_path"] is None
    assert published.read_bytes() == before  # FM27 still shows the old one
    if style is not None:
        render = json.loads(row["render"])
        assert render["card_style"] == style
        assert "card" not in render["selected_appearance"]

    monkeypatch.setattr(publish, "_write_atomic", real)
    r = manual.pick_candidate(
        env.conn, env.cid, env.key, MINE, other["attempt"], other["index"], env.settings
    )
    assert _image(env, MINE, 2)["apply_seq"] == row["apply_seq"]
    assert r.publish.written == 1 and published.read_bytes() != before
    if style is not None:
        render = json.loads(_image(env, MINE, 2)["render"])
        assert render["card_style"] == style
        assert render["selected_appearance"]["card"].get("style", "legacy_bordered") == style
    with pytest.raises(ManualError) as e:  # now it is in FM27
        manual.pick_candidate(
            env.conn, env.cid, env.key, MINE, other["attempt"], other["index"], env.settings
        )
    assert e.value.code == "already_picked"


def test_pick_refuses_what_must_not_be_shown(env: Env) -> None:
    v2 = _picked_draw(env)
    check = _check(v2)
    failed = next(c for c in check["candidates"] if not c["passed"])
    chosen = check["chosen"]
    other = next(c for c in check["candidates"] if c["passed"] and c["index"] != chosen["index"])

    def pick(uid: int, attempt: int, index: int) -> None:
        manual.pick_candidate(env.conn, env.cid, env.key, uid, attempt, index, env.settings)

    with pytest.raises(ManualError) as e:
        pick(MINE, failed["attempt"], failed["index"])
    assert e.value.code == "candidate_failed"
    with pytest.raises(ManualError) as e:
        pick(MINE, chosen["attempt"], chosen["index"])
    assert e.value.code == "already_picked"
    with pytest.raises(ManualError) as e:
        pick(MINE, 9, 9)
    assert e.value.code == "no_candidate"
    with pytest.raises(ManualError) as e:
        pick(OTHER, 0, 0)
    assert e.value.code == "no_current"

    (env.settings.paths.data_dir / other["path"]).unlink()
    with pytest.raises(ManualError) as e:
        pick(MINE, other["attempt"], other["index"])
    assert e.value.code == "candidate_missing"

    manual.new_picture(env.conn, env.cid, MINE, env.settings)
    env.conn.execute("UPDATE jobs SET status = 'running' WHERE status = 'queued'")
    with pytest.raises(ManualError) as e:
        pick(MINE, other["attempt"], other["index"])
    assert e.value.code == "busy"
    assert not (env.settings.paths.data_dir / "manual-encodes.active").exists()
    row = _image(env, MINE, 2)
    assert (row["master_path"], row["seed"]) == (v2["master_path"], v2["seed"])


# -- Send to Review and Skip (Phase 17m) -------------------------------------------------------


def _flagged(env: Env, uid: int) -> str | None:
    row = env.conn.execute(
        "SELECT flagged_at FROM images WHERE unique_id = ? AND is_current = 1", (uid,)
    ).fetchone()
    return row[0] if row else None


def _in_review(env: Env) -> list[int]:
    items = review_reads.review_items(env.conn, env.cid)
    assert review_reads.review_count(env.conn, env.cid) == len(items)
    return [it["unique_id"] for it in items]


B_ONLY = JobFilter(groups=frozenset({"b"}))


def test_send_to_review_lists_the_picture_until_a_new_one_passes(env: Env) -> None:
    """D7: nothing is queued and the picture stays in FM27; a replacement under way takes the
    player off the list, a failed one brings them back as failed, a passed one clears it."""
    with pytest.raises(ManualError, match="B Newgen has no picture") as refused:
        manual.flag(env.conn, env.cid, B_NEWGEN, env.settings)
    assert refused.value.code == "no_current"
    env.draw(B_ONLY)
    v1 = _image(env, B_NEWGEN, 1)
    assert manual.flag(env.conn, env.cid, B_NEWGEN, env.settings)
    assert not manual.flag(env.conn, env.cid, B_NEWGEN, env.settings)  # already there
    assert _flagged(env, B_NEWGEN) and env.active(B_NEWGEN) == []
    assert _image(env, B_NEWGEN, 1)["published_path"] == v1["published_path"] is not None
    [item] = review_reads.review_items(env.conn, env.cid)
    assert (item["unique_id"], item["job_id"], item["kind"], item["image"]) == (
        B_NEWGEN, None, None, None,
    )  # fmt: skip
    assert item["flagged"] and item["current_id"] == v1["id"] and item["group_name"] == "b"

    manual.new_picture(env.conn, env.cid, B_NEWGEN, env.settings)
    assert _in_review(env) == []  # the replacement is queued
    env.draw(ONLY_MANUAL, FakeTagger(["sensitive"] * 3))  # it fails the check
    [item] = review_reads.review_items(env.conn, env.cid)
    assert item["unique_id"] == B_NEWGEN and item["job_id"] and item["flagged"]
    assert _image(env, B_NEWGEN, 1)["is_current"]  # still the picture in FM27

    manual.retry(env.conn, env.cid, B_NEWGEN, env.settings)
    env.draw(ONLY_MANUAL)
    assert _in_review(env) == [] and _flagged(env, B_NEWGEN) is None
    assert _image(env, B_NEWGEN, 1)["flagged_at"] and not _image(env, B_NEWGEN, 1)["is_current"]


def test_keep_never_draw_restore_and_remove_take_a_picture_off_review(env: Env) -> None:
    env.draw(JobFilter(groups=frozenset({"a"})))
    manual.flag(env.conn, env.cid, MINE, env.settings)
    assert manual.keep_picture(env.conn, env.cid, MINE, env.settings)
    assert not manual.keep_picture(env.conn, env.cid, MINE, env.settings)
    assert _in_review(env) == []

    manual.flag(env.conn, env.cid, MINE, env.settings)
    manual.set_pin(env.conn, env.cid, [MINE], "never", env.settings)  # no replacement coming
    assert _in_review(env) == [] and _image(env, MINE, 1)["is_current"]
    manual.set_pin(env.conn, env.cid, [MINE], None, env.settings)

    manual.new_picture(env.conn, env.cid, A_NEWGEN, env.settings)
    env.draw(ONLY_MANUAL)
    manual.flag(env.conn, env.cid, A_NEWGEN, env.settings)
    v1 = _image(env, A_NEWGEN, 1)
    manual.restore_picture(env.conn, env.cid, env.key, A_NEWGEN, v1["id"], env.settings)
    assert _in_review(env) == [] and _flagged(env, A_NEWGEN) is None
    manual.flag(env.conn, env.cid, A_NEWGEN, env.settings)
    v2 = _image(env, A_NEWGEN, 2)
    manual.restore_picture(env.conn, env.cid, env.key, A_NEWGEN, v2["id"], env.settings)
    assert _flagged(env, A_NEWGEN) is None  # the one restored is not on the list either

    manual.flag(env.conn, env.cid, A_NEWGEN, env.settings)
    manual.remove_picture(env.conn, env.cid, env.key, A_NEWGEN, env.settings)
    assert _in_review(env) == []


def test_picking_another_candidate_takes_the_picture_off_review(env: Env) -> None:
    v2 = _picked_draw(env)
    manual.flag(env.conn, env.cid, MINE, env.settings)
    check = _check(v2)
    other = next(
        c for c in check["candidates"] if c["passed"] and c["index"] != check["chosen"]["index"]
    )
    manual.pick_candidate(
        env.conn, env.cid, env.key, MINE, other["attempt"], other["index"], env.settings
    )
    assert _flagged(env, MINE) is None and _in_review(env) == []


def test_a_skipped_job_waits_behind_the_rest_until_a_new_request(env: Env) -> None:
    """D8: the job being drawn goes behind every other queued job, keeping its sheet; a sync
    keeps that order, a new request for the player brings it forward."""
    from kitshot.persistence import jobs

    def order() -> list[int]:
        return [j.unique_id for j in jobs.queued_jobs(env.conn, env.cid, JobFilter())]

    first = order()
    assert first == [MINE, A_NEWGEN, B_NEWGEN]
    career = load_career(env.conn)
    assert career is not None

    def draw_and_skip() -> int:
        job = jobs.claim(env.conn, env.cid, jobs.queued_jobs(env.conn, env.cid, JobFilter())[0])
        jobs.allocate_sheet(
            env.conn, career, job, env.settings.body, env.settings.personality.weight
        )
        assert jobs.skip(env.conn, job.id)
        assert not jobs.skip(env.conn, job.id)  # no longer running
        return job.id

    mine = draw_and_skip()
    assert order() == [A_NEWGEN, B_NEWGEN, MINE]
    draw_and_skip()
    assert order() == [B_NEWGEN, MINE, A_NEWGEN]  # the latest skip goes last
    row = env.conn.execute("SELECT * FROM jobs WHERE id = ?", (mine,)).fetchone()
    assert (row["status"], row["skipped"], row["traits_version"]) == ("queued", 1, 1)
    assert [
        q["unique_id"] for q in dashboard_reads.queue(env.conn, env.cid)
    ] == order()  # dashboard

    run_sync(env.conn, snapshot(world()), env.settings, save_file="career.fm")
    assert order() == [B_NEWGEN, MINE, A_NEWGEN]
    manual.new_face(env.conn, env.cid, A_NEWGEN, env.settings)
    assert order() == [A_NEWGEN, B_NEWGEN, MINE]
    assert env.active(A_NEWGEN)[0]["skipped"] == 0


def test_apply_players_uses_part_tier_and_fallbacks_and_republishes_without_redraw(
    env: Env,
) -> None:
    from factories import MY_CLUB, media_person

    from kitshot.persistence import jobs

    YOUTH = 1010
    LOANEE = 1011
    STAFF = 1012
    PRESS = 1013
    CUSTOM = 1014
    roster = snapshot(
        [
            *world(),
            player(YOUTH, name="Youth", team_slot=1, ca=40, pa=60),
            player(LOANEE, name="Loanee", club_id=RIVAL, loan_parent=MY_CLUB, ca=40, pa=60),
            player(CUSTOM, name="Custom", ca=70, pa=80),
        ],
        staff=[staff_member(STAFF, name="Coach")],
        media=[media_person(PRESS, role="press officer", club_id=MY_CLUB)],
    )
    run_sync(env.conn, roster, env.settings, save_file="career.fm")
    buf = BytesIO()
    Image.new("RGB", (64, 64), "red").save(buf, "PNG")
    set_portrait(env.conn, env.settings, env.cid, CUSTOM, normalize_picture(buf.getvalue()))

    # Switch every club part to Manual only and turn staff off so only Apply decides.
    updated = set_overrides(
        env.conn,
        {
            "cutoffs.my_club.first_team": "-",
            "cutoffs.my_club.youth": "-",
            "cutoffs.my_club.loans": "-",
            "staff.enabled": False,
        },
    )
    updated = replace(updated, paths=env.settings.paths)
    env.settings = updated
    reclassify(env.conn, env.cid, env.settings)
    assert env.player(MINE)["group_name"] is None
    assert env.player(YOUTH)["group_name"] is None

    # Apply resolves fallbacks ("a" for first_team/staff, "b" for youth/loans/press) & skips refusals.
    res = manual.apply_players(
        env.conn,
        env.cid,
        [MINE, YOUTH, LOANEE, STAFF, PRESS, CUSTOM, WOMAN],
        env.settings,
    )
    assert res.queued == [MINE, YOUTH, LOANEE, STAFF, PRESS]
    assert dict(res.skipped) == {
        CUSTOM: manual.REFUSALS["custom_portrait"],
        WOMAN: manual.REFUSALS["not_mens"],
    }
    assert env.player(MINE)["pin"] == "a"
    assert env.player(YOUTH)["pin"] == "b"
    assert env.player(LOANEE)["pin"] == "b"
    assert env.player(STAFF)["pin"] == "a"
    assert env.player(PRESS)["pin"] == "b"

    # Draw them all, then verify Unapply withdraws published files & cancels jobs + flags,
    # keeping masters so a subsequent Apply republishes immediately without queueing.
    env.draw(ONLY_MANUAL)
    pack = env.settings.paths.fm_user_dir / "graphics" / "kitshot" / env.key
    assert (pack / f"{MINE}.png").is_file()
    assert (pack / f"{YOUTH}.png").is_file()

    # Flag YOUTH and queue a redraw for MINE to verify unapply clears both.
    manual.flag(env.conn, env.cid, YOUTH, env.settings)
    manual.new_picture(env.conn, env.cid, MINE, env.settings)
    # Put MINE's job in running state to verify unapply cancels running jobs too.
    career = load_career(env.conn)
    assert career is not None
    jobs.claim(env.conn, env.cid, jobs.queued_jobs(env.conn, env.cid, JobFilter())[0])

    un = manual.unapply_players(env.conn, env.cid, [MINE, YOUTH, CUSTOM], env.settings)
    assert un.pinned == [MINE, YOUTH]
    assert un.skipped == [(CUSTOM, manual.REFUSALS["custom_portrait"])]
    assert env.player(MINE)["pin"] == "never"
    assert env.player(YOUTH)["pin"] == "never"
    assert env.active(MINE) == [] and env.active(YOUTH) == []
    assert _flagged(env, YOUTH) is None
    assert not (pack / f"{MINE}.png").exists()
    assert not (pack / f"{YOUTH}.png").exists()
    xml = (pack / "config.xml").read_text()
    assert f"person/{MINE}/portrait" not in xml and f"person/r-{MINE}/portrait" not in xml

    # Re-apply MINE (existing master at A) and YOUTH (existing master at B): no redraw!
    reapply = manual.apply_players(env.conn, env.cid, [MINE, YOUTH], env.settings)
    assert reapply.queued == []
    assert reapply.pinned == [MINE, YOUTH]
    assert env.active(MINE) == [] and env.active(YOUTH) == []
    assert (pack / f"{MINE}.png").is_file()
    assert (pack / f"{YOUTH}.png").is_file()
    xml = (pack / "config.xml").read_text()
    assert f"person/{MINE}/portrait" in xml and f"person/r-{MINE}/portrait" in xml

    # Single-player apply at higher group upgrades existing B master to A.
    up = manual.apply(env.conn, env.cid, YOUTH, env.settings, group="a")
    assert up.queued == [YOUTH]
    assert env.queue()[0][:3] == (YOUTH, "upgrade", "a")

    with pytest.raises(ManualError):
        manual.apply_players(env.conn, env.cid, [MINE], env.settings, group="z")


def test_apply_uses_configured_my_club_tier_when_not_manual_only(env: Env) -> None:
    updated = set_overrides(env.conn, {"cutoffs.my_club.first_team": "c"})
    env.settings = replace(updated, paths=env.settings.paths)
    res = manual.apply(env.conn, env.cid, MINE, env.settings)
    assert res.queued == [MINE]
    assert env.player(MINE)["pin"] == "c"
    assert env.queue()[0][:3] == (MINE, "initial", "c")


def test_reset_to_manual_only_keeps_master_withdrawn_until_policy_allows_it(env: Env) -> None:
    updated = set_overrides(env.conn, {"cutoffs.my_club.first_team": "-"})
    env.settings = replace(updated, paths=env.settings.paths)
    reclassify(env.conn, env.cid, env.settings)
    manual.apply(env.conn, env.cid, MINE, env.settings)
    env.draw(ONLY_MANUAL)
    pack = env.settings.paths.fm_user_dir / "graphics" / "kitshot" / env.key
    master = env.settings.paths.data_dir / _image(env, MINE, 1)["master_path"]
    before = master.read_bytes()
    manual.unapply(env.conn, env.cid, MINE, env.settings)
    manual.set_pin(env.conn, env.cid, [MINE], None, env.settings)
    # A later full pack rebuild must respect the same exclusion as the pin transaction.
    publish_active(env.conn, env.settings)
    assert env.player(MINE)["group_name"] is None
    assert not (pack / f"{MINE}.png").exists()
    xml = (pack / "config.xml").read_text()
    assert all(f"person/{key}/portrait" not in xml for key in (MINE, f"r-{MINE}"))
    assert master.read_bytes() == before and _image(env, MINE, 1)["is_current"]

    updated = set_overrides(env.conn, {"cutoffs.my_club.first_team": "a"})
    env.settings = replace(updated, paths=env.settings.paths)
    reclassify(env.conn, env.cid, env.settings)
    publish_active(env.conn, env.settings)
    assert (pack / f"{MINE}.png").is_file()
    assert not env.active(MINE)

    # Turning it off again withdraws an existing automatic image, even with no explicit pin.
    updated = set_overrides(env.conn, {"cutoffs.my_club.first_team": "-"})
    env.settings = replace(updated, paths=env.settings.paths)
    reclassify(env.conn, env.cid, env.settings)
    publish_active(env.conn, env.settings)
    assert not (pack / f"{MINE}.png").exists() and master.read_bytes() == before
    # The exclusion ends on transfer and the historical pack copy can be restored normally.
    transferred = [replace(p, club_id=RIVAL) if p.unique_id == MINE else p for p in world()]
    run_sync(env.conn, snapshot(transferred), env.settings, save_file="career.fm")
    publish_active(env.conn, env.settings)
    assert env.player(MINE)["group_name"] is None and (pack / f"{MINE}.png").is_file()


def test_manual_only_policy_during_automatic_render_cancels_before_commit(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_master = ImageStore.save_master

    def flip_after_encoding(store, *args, **kwargs):
        save_master(store, *args, **kwargs)
        updated = set_overrides(env.conn, {"cutoffs.my_club.first_team": "-"})
        env.settings = replace(updated, paths=env.settings.paths)
        reclassify(env.conn, env.cid, env.settings)

    monkeypatch.setattr(ImageStore, "save_master", flip_after_encoding)
    env.draw(JobFilter(my_club_only=True))
    assert env.player(MINE)["group_name"] is None
    assert (
        env.conn.execute("SELECT status FROM jobs WHERE unique_id=?", (MINE,)).fetchone()[0]
        == "cancelled"
    )
    assert not env.conn.execute("SELECT id FROM images WHERE unique_id=?", (MINE,)).fetchone()
    pack = env.settings.paths.fm_user_dir / "graphics" / "kitshot" / env.key
    assert not (pack / f"{MINE}.png").exists()


def test_adequate_master_supersedes_only_the_earlier_generate_request(env: Env) -> None:
    manual.apply(env.conn, env.cid, MINE, env.settings, "b")
    env.draw(ONLY_MANUAL)
    assert manual.apply(env.conn, env.cid, MINE, env.settings, "a").queued == [MINE]
    assert manual.apply(env.conn, env.cid, MINE, env.settings, "b").pinned == [MINE]
    assert env.active(MINE) == []
    manual.new_face(env.conn, env.cid, MINE, env.settings)
    manual.apply(env.conn, env.cid, MINE, env.settings, "b")
    assert [job["kind"] for job in env.active(MINE)] == ["reroll"]


def test_reapply_keeps_master_after_age_change_and_tracks_following_change(env: Env) -> None:
    manual.apply(env.conn, env.cid, MINE, env.settings, "b")
    env.draw(ONLY_MANUAL)
    manual.unapply(env.conn, env.cid, MINE, env.settings)
    with pytest.raises(ManualError, match="pinned to never"):
        manual.flag(env.conn, env.cid, MINE, env.settings)
    older = [replace(p, age=50) if p.unique_id == MINE else p for p in world()]
    run_sync(env.conn, snapshot(older), env.settings, save_file="career.fm")
    assert manual.apply(env.conn, env.cid, MINE, env.settings, "b").pinned == [MINE]
    assert not env.active(MINE)
    reclassify(env.conn, env.cid, env.settings)
    assert not env.active(MINE)
    young = [replace(p, age=18) if p.unique_id == MINE else p for p in world()]
    run_sync(env.conn, snapshot(young), env.settings, save_file="career.fm")
    assert [job["kind"] for job in env.active(MINE)] == ["age"]
    assert _image(env, MINE, 1)["restored_at"] is None


def test_reapply_without_the_retained_master_queues_a_replacement(env: Env) -> None:
    manual.apply(env.conn, env.cid, MINE, env.settings, "b")
    env.draw(ONLY_MANUAL)
    manual.unapply(env.conn, env.cid, MINE, env.settings)
    master = env.settings.paths.data_dir / _image(env, MINE, 1)["master_path"]
    master.unlink()
    assert manual.apply(env.conn, env.cid, MINE, env.settings, "b").queued == [MINE]
    assert [job["kind"] for job in env.active(MINE)] == ["initial"]
    env.draw(ONLY_MANUAL)
    assert _image(env, MINE, 2)["published_path"]


def test_locked_manual_actions_and_restore_removal(env: Env) -> None:
    uid = B_NEWGEN
    env.draw(JobFilter(groups=frozenset({"b"})))
    manual.new_picture(env.conn, env.cid, uid, env.settings)
    env.draw(ONLY_MANUAL)
    v1, v2 = _image(env, uid, 1), _image(env, uid, 2)
    manual.lock_portrait(env.conn, env.cid, uid, v2["id"], env.settings)
    for action in (manual.new_face, manual.new_picture, manual.retry):
        with pytest.raises(ManualError) as error:
            action(env.conn, env.cid, uid, env.settings)
        assert error.value.code == "portrait_locked"
    why = manual.REFUSALS["portrait_locked"]
    for action in (manual.new_faces, manual.new_pictures, manual.retry_many):
        assert action(env.conn, env.cid, [uid], env.settings).skipped == [(uid, why)]
    assert manual.apply_players(env.conn, env.cid, [uid], env.settings, "a").skipped == [(uid, why)]
    with pytest.raises(ManualError) as error:
        manual.apply(env.conn, env.cid, uid, env.settings, "a")
    assert error.value.code == "portrait_locked"
    assert env.player(uid)["pin"] is None
    assert manual.apply_players(env.conn, env.cid, [uid], env.settings, "b").pinned == [uid]
    assert manual.set_pin(env.conn, env.cid, [uid], None, env.settings).pinned == [uid]
    assert not env.active(uid)
    manual.restore_picture(env.conn, env.cid, env.key, uid, v1["id"], env.settings)
    assert env.conn.execute("SELECT image_id FROM portrait_locks").fetchone()[0] == v1["id"]
    manual.remove_picture(env.conn, env.cid, env.key, uid, env.settings)
    assert env.conn.execute("SELECT image_id FROM portrait_locks").fetchone() is None


def test_pick_candidate_preserves_a_portrait_lock(env: Env) -> None:
    v2 = _picked_draw(env)
    check = _check(v2)
    other = next(
        c for c in check["candidates"] if c["passed"] and c["index"] != check["chosen"]["index"]
    )
    manual.lock_portrait(env.conn, env.cid, MINE, v2["id"], env.settings)
    manual.pick_candidate(
        env.conn, env.cid, env.key, MINE, other["attempt"], other["index"], env.settings
    )
    assert env.conn.execute("SELECT image_id FROM portrait_locks").fetchone()[0] == v2["id"]
    assert _image(env, MINE, 2)["seed"] == other["seed"]


def test_retention_tracks_applied_order_through_restore_and_removal(env: Env) -> None:
    uid = A_NEWGEN
    env.draw(JobFilter(groups=frozenset({"a"})))
    for _ in range(4):
        manual.new_picture(env.conn, env.cid, uid, env.settings)
        env.draw(ONLY_MANUAL)

    def scheduled():
        return dict(
            env.conn.execute(
                "SELECT i.version,c.action FROM portrait_cleanup c JOIN images i ON i.id=c.image_id"
                " WHERE i.career_id=? AND i.unique_id=?",
                (env.cid, uid),
            )
        )

    assert scheduled() == dict.fromkeys([1, 2, 3], "delete_version")
    old = _image(env, uid, 2)
    manual.restore_picture(env.conn, env.cid, env.key, uid, old["id"], env.settings)
    assert _image(env, uid, 2)["apply_seq"] == 6
    assert scheduled() == dict.fromkeys([1, 3, 4], "delete_version")
    manual.remove_picture(env.conn, env.cid, env.key, uid, env.settings)
    assert scheduled() == dict.fromkeys([1, 3, 4, 5], "delete_version")
    assert (env.settings.paths.data_dir / old["master_path"]).is_file()


def test_rejected_draws_schedule_displaced_image_and_follow_custom_review(env: Env) -> None:
    uid = B_NEWGEN
    env.draw(B_ONLY, FakeTagger(["sensitive"] * 9))
    first = _image(env, uid, 1)
    manual.retry(env.conn, env.cid, uid, env.settings)
    env.draw(ONLY_MANUAL, FakeTagger(["sensitive"] * 9))
    second = _image(env, uid, 2)

    def pending():
        return {r[0] for r in env.conn.execute("SELECT image_id FROM portrait_cleanup")}

    assert first["id"] in pending() and second["id"] not in pending()
    assert review_reads.review_items(env.conn, env.cid)[0]["image"]["id"] == second["id"]
    # Uploading removes the failed job from Review. Removing it exposes the same
    # rejected result again without needing another draw or a filesystem inventory.
    source = BytesIO()
    Image.new("RGB", (2, 2)).save(source, "PNG")
    set_portrait(env.conn, env.settings, env.cid, uid, normalize_picture(source.getvalue()))
    assert {first["id"], second["id"]} <= pending()
    clear_portrait(env.conn, env.settings, env.cid, uid)
    assert review_reads.review_items(env.conn, env.cid)[0]["image"]["id"] == second["id"]
    assert first["id"] in pending() and second["id"] not in pending()

    manual.retry(env.conn, env.cid, uid, env.settings)
    assert second["id"] in pending()
    assert manual.cancel(env.conn, env.cid, uid, env.settings)
    assert second["id"] not in pending()
    manual.retry(env.conn, env.cid, uid, env.settings)
    [retry] = env.active(uid)
    assert send_to_review(env.conn, retry["id"], "driver failed before rendering")
    assert review_reads.review_items(env.conn, env.cid)[0]["image"]["id"] == second["id"]
    assert first["id"] in pending() and second["id"] not in pending()


def test_recovery_after_next_pick_preserves_committed_alternate(env: Env, monkeypatch):
    from kitshot.persistence import encode_journal

    img = _picked_draw(env)
    check = _check(img)
    auto = check["chosen"]
    other = next(c for c in check["candidates"] if c["passed"] and c["index"] != auto["index"])
    with monkeypatch.context() as patch:
        # The first selection committed, but the process did not acknowledge its journal.
        patch.setattr(encode_journal, "forget_batch", lambda *_: None)
        manual.pick_candidate(
            env.conn, env.cid, env.key, MINE, other["attempt"], other["index"], env.settings
        )
    data = env.settings.paths.data_dir
    alternate = data / _image(env, MINE, 2)["master_path"]
    assert encode_journal.pending(data)
    manual.pick_candidate(
        env.conn, env.cid, env.key, MINE, auto["attempt"], auto["index"], env.settings
    )
    image_store.begin_encode_session(data, env.settings.paths.fm_user_dir, database=env.conn)
    assert alternate.is_file() and not encode_journal.pending(data)


def test_alternate_from_later_round_is_selectable_after_rejected_originals_are_released(env):
    env.draw(JobFilter(groups=frozenset({"a"})))
    manual.new_picture(env.conn, env.cid, MINE, env.settings)
    env.draw(ONLY_MANUAL, FakeTagger(["sensitive"] * 3 + ["pass"] * 3))
    row = _image(env, MINE, 2)
    check = _check(row)
    assert [c["attempt"] for c in check["candidates"]] == [0, 0, 0, 1, 1, 1]
    assert all((env.settings.paths.data_dir / c["path"]).is_file() for c in check["candidates"])
    other = next(
        c for c in check["candidates"] if c["passed"] and c["index"] != check["chosen"]["index"]
    )
    manual.pick_candidate(
        env.conn, env.cid, env.key, MINE, other["attempt"], other["index"], env.settings
    )
    current = _image(env, MINE, 2)
    assert current["is_current"] and current["seed"] == other["seed"]
    with (
        Image.open(env.settings.paths.data_dir / current["master_path"]) as master,
        Image.open(env.settings.paths.data_dir / other["path"]) as candidate,
    ):
        assert master.convert("RGB").tobytes() == candidate.convert("RGB").tobytes()


def test_prioritize_and_bulk_cancel_keep_automatic_pins(env: Env):
    from kitshot.persistence import jobs

    manual.generate(env.conn, env.cid, [STAR, OTHER], env.settings, now=1)
    before = env.active(MINE)[0]
    env.conn.execute("UPDATE jobs SET skipped=2 WHERE id=?", (before["id"],))
    assert manual.prioritize(env.conn, env.cid, MINE, env.settings, now=2)
    promoted = env.active(MINE)[0]
    assert (
        promoted["id"],
        promoted["manual"],
        promoted["tier"],
        promoted["rank"],
        promoted["skipped"],
        promoted["reason"],
    ) == (before["id"], 1, 0, -2_000_000, 0, "requested: prioritize")
    assert manual.prioritize(env.conn, env.cid, STAR, env.settings, now=3)
    assert env.active(STAR)[0]["reason"] == "requested: generate as B"
    assert [j.unique_id for j in jobs.queued_jobs(env.conn, env.cid, JobFilter())][:3] == [
        STAR,
        MINE,
        OTHER,
    ]
    untouched = dict(env.active(B_NEWGEN)[0])
    assert manual.cancel_many(env.conn, env.cid, [STAR, MINE, STAR, B_NEWGEN], env.settings) == [
        STAR,
        MINE,
    ]
    assert not env.active(STAR)
    assert not env.active(MINE)[0]["manual"]
    assert dict(env.active(B_NEWGEN)[0]) == untouched
    assert env.active(OTHER)[0]["manual"]
    assert (
        env.conn.execute("SELECT pin FROM players WHERE unique_id=?", (STAR,)).fetchone()[0] is None
    )


def test_promoted_season_outfit_keeps_targets_and_returns_to_automatic(env: Env):
    from kitshot.persistence import jobs

    settings = replace(env.settings, outfits=replace(env.settings.outfits, seasonal=True))
    env.conn.execute("UPDATE careers SET season_first='2026-08-01',last_game_date='2026-12-01'")
    env.conn.execute("UPDATE players SET outfit_cadence=3 WHERE unique_id=?", (MINE,))
    job = env.active(MINE)[0]
    env.conn.execute(
        "INSERT INTO images(career_id,unique_id,version,reason,group_name,model,prompt,"
        " negative_prompt,seed,is_current,created_at,club_id,age_band,outfit_period)"
        " VALUES(?,?,1,'initial','a','synthetic','','',1,1,'now',?,?,'2026:0/3')",
        (env.cid, MINE, job["target_club_id"], job["target_band"]),
    )
    reclassify(env.conn, env.cid, settings)
    queued = env.active(MINE)[0]
    assert queued["kind"] == "redraw" and queued["target_outfit"] == "2026:1/3"
    assert manual.prioritize(env.conn, env.cid, MINE, settings, now=42)
    promoted = jobs.queued_jobs(env.conn, env.cid, JobFilter(), job_id=queued["id"])[0]
    assert promoted.manual and promoted.season_outfit and promoted.target_outfit == "2026:1/3"
    assert dashboard_reads.queue(env.conn, env.cid)[0]["display_kind"] == "season_outfit"
    assert manual.cancel(env.conn, env.cid, MINE, settings)
    restored = env.active(MINE)[0]
    assert not restored["manual"] and restored["target_outfit"] == "2026:1/3"
