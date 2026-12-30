from __future__ import annotations

import csv
import functools
import io
import os
from contextlib import ExitStack, closing
from pathlib import Path

import pytest
from factories import ABROAD, MY_CLUB, NEWGEN, player, snapshot, staff_member
from support.config import old_style

from kitshot.cli import Gpu, main
from kitshot.core.records import Snapshot
from kitshot.core.settings_values import MODEL_CHOICES
from kitshot.datasource.base import UnsupportedSaveError
from kitshot.persistence import db, publication
from kitshot.persistence.settings import DEFAULTS_PATH
from kitshot.platform import native

FM_USER_LINE = 'fm_user_dir = ""'
FM_INSTALL_LINE = 'fm_install_dir = ""'


class FakeSource:
    def __init__(self, snap: Snapshot | Exception) -> None:
        self.snap = snap
        self.paths: list[Path] = []

    def load(self, path: Path) -> Snapshot:
        self.paths.append(path)
        if isinstance(self.snap, Exception):
            raise self.snap
        return self.snap


@pytest.fixture
def env(tmp_path: Path) -> dict[str, Path]:
    fm = tmp_path / "fm"
    games = fm / "games"
    games.mkdir(parents=True)
    save = games / "Career.fm"
    save.write_bytes(b"not really a save")
    os.utime(save, (1_700_000_000, 1_700_000_000))
    text = old_style(DEFAULTS_PATH.read_text(encoding="utf-8"))
    assert FM_USER_LINE in text and FM_INSTALL_LINE in text
    text = text.replace(FM_USER_LINE, f'fm_user_dir = "{fm.as_posix()}"')
    install = tmp_path / "fm-install"
    text = text.replace(FM_INSTALL_LINE, f'fm_install_dir = "{install.as_posix()}"')
    text = text.replace('data_dir = "data"', f'data_dir = "{(tmp_path / "data").as_posix()}"')
    config = tmp_path / "test.toml"
    config.write_text(text, encoding="utf-8")
    return {
        "config": config,
        "games": games,
        "save": save,
        "data": tmp_path / "data",
        "install": install,
    }


def world() -> Snapshot:
    return snapshot(
        [
            player(1001, name="Old Hand", ca=120, pa=125),
            player(NEWGEN + 1, name="Young Star", ca=160, pa=180, club_id=ABROAD),
        ],
        file_name="Career.fm",
    )


def run(env: dict[str, Path], *args: str, source: FakeSource | None = None) -> tuple[int, str]:
    out = io.StringIO()
    src = source or FakeSource(world())
    code = main(["--config", str(env["config"]), *args], source_factory=lambda: src, out=out)
    return code, out.getvalue()


def test_sync_dry_run_reads_a_copy_and_stores_nothing(env: dict[str, Path]) -> None:
    source = FakeSource(world())
    code, text = run(env, "sync", "--dry-run", source=source)
    assert code == 0
    assert "DRY RUN" in text
    assert "Groups      A 2 (1 at my club)" in text
    assert "Would queue initial A 2" in text
    assert "Old Hand" in text and "Young Star" in text
    # It parsed the snapshot copy, never the game's own file.
    assert source.paths == [(env["data"] / "snapshots" / "Career.fm").resolve()]
    _, status = run(env, "status")
    assert "No careers yet" in status


def test_sync_reads_fm27s_photo_list_and_picks_pre_existing_players_without_one(
    env: dict[str, Path],
) -> None:
    from support.photos import catalog, config_xml

    from kitshot.datasource.photos import CATALOG_DIR

    snap = snapshot(
        [
            player(1001, name="Old Hand", ca=120, pa=125),
            player(1002, name="Faceless Star", ca=170, pa=175, club_id=ABROAD),
            player(1003, name="Famous Star", ca=170, pa=175, club_id=ABROAD),
            player(1004, name="Facepack Star", ca=170, pa=175, club_id=ABROAD),
        ],
        file_name="Career.fm",
    )
    folder = env["install"] / CATALOG_DIR
    folder.mkdir(parents=True)
    (folder / "catalog_info.bin").write_bytes(catalog(1003))
    (folder / "catalog_info.hash").write_text("v1")
    pack = env["games"].parent / "graphics" / "some-facepack"
    pack.mkdir(parents=True)
    (pack / "config.xml").write_bytes(config_xml(1004))
    # Our own packs never count as a facepack.
    ours = env["games"].parent / "graphics" / "kitshot" / "another-career"
    ours.mkdir(parents=True)
    (ours / "config.xml").write_bytes(config_xml(1002))
    config = env["config"].read_text(encoding="utf-8")
    off = "[no_photo]\n" + config.split("[no_photo]\n", 1)[1].split("enabled = false", 1)[0]
    env["config"].write_text(
        config.replace(off + "enabled = false", off + "enabled = true"), encoding="utf-8"
    )

    code, text = run(env, "sync", source=FakeSource(snap))
    assert code == 0
    assert "Queued      initial A 2" in text  # Old Hand (my club) and Faceless Star
    assert "Faceless Star" in text and "no photo, CA 170 (165+)" in text
    assert "Famous Star" not in text and "Facepack Star" not in text
    assert "No photo    2 pre-existing players (2 have one); 1 of them in a group" in text
    code, text = run(env, "sync", source=FakeSource(snap))
    assert "no new jobs" in text and "1 of them in a group" in text


def test_sync_warns_when_fm27s_photo_list_is_missing(env: dict[str, Path]) -> None:
    code, text = run(env, "sync")
    assert code == 0
    assert "FM27's photo list" in text and "could not be read" in text
    assert "No photo" not in text


def test_sync_then_status(env: dict[str, Path]) -> None:
    code, text = run(env, "sync")
    assert code == 0 and "Sync stored." in text and "Queued      initial A 2" in text
    code, text = run(env, "sync")
    assert "no new jobs" in text
    code, status = run(env, "status")
    assert code == 0
    assert "groups  A 2  B 0  C 0  tracked 2" in status
    assert "jobs    queued 2" in status


def test_sync_writes_the_player_table(env: dict[str, Path], tmp_path: Path) -> None:
    out_csv = tmp_path / "out" / "players.csv"
    code, text = run(env, "sync", "--dry-run", "--csv", str(out_csv))
    assert code == 0 and "players to" in text
    with out_csv.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    star = next(r for r in rows if r["name"] == "Young Star")
    assert (star["group"], star["is_newgen"], star["club"]) == ("A", "True", f"Club {ABROAD}")


@pytest.mark.parametrize(
    "filename",
    [
        "games/Career.fm",
        "skins/theme.txt",
        "graphics/other/config.xml",
        "graphics/facegen/old.png",
        "graphics/kitshot/config.xml",
    ],
)
def test_sync_refuses_csv_in_fm_before_opening_db(env: dict[str, Path], filename: str) -> None:
    target = env["games"].parent / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"preserve me")

    code, text = run(env, "sync", "--csv", str(target))

    assert code == 2 and "--csv" in text
    assert target.read_bytes() == b"preserve me"
    assert not env["data"].exists()


def test_sync_refuses_csv_directory_link_into_fm(env: dict[str, Path], tmp_path: Path) -> None:
    alias = tmp_path / "exports"
    try:
        alias.symlink_to(env["games"], target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"cannot create a directory symlink: {exc}")
    code, text = run(env, "sync", "--dry-run", "--csv", str(alias / "new" / "table.csv"))
    assert code == 2 and "--csv" in text
    assert not (env["games"] / "new").exists()
    assert not env["data"].exists()


def test_sync_rechecks_csv_after_reading_the_save(env: dict[str, Path], tmp_path: Path) -> None:
    alias = tmp_path / "exports"
    try:
        alias.symlink_to(tmp_path, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"cannot create a directory symlink: {exc}")

    class ReroutingSource(FakeSource):
        def load(self, path: Path) -> Snapshot:
            alias.unlink()
            alias.symlink_to(env["games"], target_is_directory=True)
            return super().load(path)

    target = alias / env["save"].name
    original = env["save"].read_bytes()
    code, text = run(
        env, "sync", "--dry-run", "--csv", str(target), source=ReroutingSource(world())
    )
    assert code == 2 and "--csv" in text
    assert env["save"].read_bytes() == original


def test_sync_with_an_explicit_save(env: dict[str, Path], tmp_path: Path) -> None:
    other = tmp_path / "elsewhere" / "Other.fm"
    other.parent.mkdir()
    other.write_bytes(b"x")
    source = FakeSource(world())
    code, _ = run(env, "sync", "--dry-run", "--save", str(other), source=source)
    assert code == 0
    assert source.paths == [(env["data"] / "snapshots" / "Other.fm").resolve()]


def test_snapshot_already_in_the_snapshots_folder_is_read_in_place(env: dict[str, Path]) -> None:
    snap = env["data"] / "snapshots" / "kept.fm"
    snap.parent.mkdir(parents=True)
    snap.write_bytes(b"x")
    source = FakeSource(world())
    run(env, "sync", "--dry-run", "--save", str(snap), source=source)
    assert source.paths == [snap]


def test_unsupported_save_is_reported_and_recorded(env: dict[str, Path]) -> None:
    source = FakeSource(UnsupportedSaveError("FM28 is not supported", build="28.0.0"))
    code, text = run(env, "sync", source=source)
    assert code == 3
    assert "FM28 is not supported" in text and "unchanged" in text
    assert "Kitshot update" in text  # says what would fix it
    code, status = run(env, "status")
    assert "No careers yet" in status
    assert "Last sync failed (Career.fm): FM28 is not supported" in status
    assert "Kitshot update" in status


def test_a_save_that_cannot_be_read_is_not_called_unsupported(env: dict[str, Path]) -> None:
    from kitshot.datasource.base import SaveReadError

    code, text = run(env, "sync", source=FakeSource(SaveReadError("damaged")))
    assert code == 3 and "damaged" in text and "Kitshot update" not in text


def test_status_marks_the_active_career(env: dict[str, Path]) -> None:
    run(env, "sync")
    _, status = run(env, "status")
    assert "(active: FM27 is shown this pack)" in status


def test_status_says_whether_the_rust_extension_is_in_use(env: dict[str, Path]) -> None:
    _, status = run(env, "status")
    line = next(x for x in status.splitlines() if x.startswith("Rust code"))
    assert ("in use (kitshot-native" in line) == (native.ext is not None)
    assert ("the Python versions run" in line) == (native.ext is None)


def test_missing_saves(env: dict[str, Path]) -> None:
    env["save"].unlink()
    code, text = run(env, "sync")
    assert code == 2 and "No save found" in text
    code, text = run(env, "sync", "--save", str(env["games"] / "nope.fm"))
    assert code == 2 and "No such save" in text


def test_my_club_players_are_listed_first(env: dict[str, Path]) -> None:
    _code, text = run(env, "sync", "--dry-run")
    lines = [line for line in text.splitlines() if line.strip()[:2] in ("1.", "2.")]
    assert "A, my club" in lines[0] and f"Club {MY_CLUB}" in lines[0]


def run_gpu(
    env: dict[str, Path], *args: str, fm: bool | None = False, gpu: Gpu | None = None
) -> tuple[int, str]:
    from fakes import FakeRenderer, FakeTagger

    out = io.StringIO()
    if gpu is None:
        gpu = Gpu(renderer=FakeRenderer, tagger=FakeTagger, fm_check=lambda: fm)
    code = main(
        ["--config", str(env["config"]), *args],
        source_factory=lambda: FakeSource(world()),
        gpu=gpu,
        out=out,
    )
    return code, out.getvalue()


def test_run_needs_a_career(env: dict[str, Path]) -> None:
    code, text = run_gpu(env, "run")
    assert code == 2 and "Run `kitshot sync`" in text


def test_publish_needs_the_requested_career(env: dict[str, Path]) -> None:
    code, text = run(env, "publish")
    assert code == 2 and text.strip() == "No careers yet. Run `kitshot sync`."
    run(env, "sync")
    code, text = run(env, "publish", "--career", "absent")
    assert code == 2 and text.strip() == "No career 'absent'."


def test_run_dry_run_prints_prompts_and_draws_nothing(env: dict[str, Path]) -> None:
    run(env, "sync")
    code, text = run_gpu(env, "run", "--group", "a", "--my-club", "--dry-run")
    assert code == 0 and "DRY RUN: 1 jobs would run" in text
    assert "Old Hand" in text and "Young Star" not in text  # my club only
    assert "+ 1girl, safe, solo, " in text
    negative = next(line[2:] for line in map(str.strip, text.splitlines()) if line.startswith("- "))
    assert {"worst quality", "nsfw", "explicit", "multiple views"} <= set(negative.split(", "))
    _, status = run(env, "status")
    assert "jobs    queued 2" in status and "pictures 0 current" in status


def test_run_publish_and_status(env: dict[str, Path]) -> None:
    from fakes import FakeRenderer, FakeTagger

    run(env, "sync")
    renderer, tagger = FakeRenderer(), FakeTagger()
    gpu = Gpu(renderer=lambda _model: renderer, tagger=lambda: tagger, fm_check=lambda: False)
    code, text = run_gpu(env, "run", "--group", "a", "--my-club", gpu=gpu)
    assert code == 0, text
    assert renderer.closed == tagger.closed == 1
    assert "Done        1 pictures, 0 sent to review" in text
    assert "Published   1 pictures" in text and "Reload Skin" in text
    packs = list((env["games"].parent / "graphics" / "kitshot").iterdir())
    assert len(packs) == 1 and sorted(p.name for p in packs[0].iterdir()) == [
        "1001.png",
        "config.xml",
    ]
    assert not (env["data"] / "masters" / packs[0].name / "index.html").exists()
    _, status = run(env, "status")
    assert "pictures 1 current, 1 published" in status and "done 1" in status

    # Re-running changes nothing.
    code, text = run_gpu(env, "run", "--group", "a", "--my-club")
    assert code == 0 and "Done        0 pictures" in text and "nothing changed" in text
    code, text = run(env, "publish")
    assert code == 0 and "nothing changed" in text


@pytest.mark.parametrize("flags", [(), ("--no-publish",)])
@pytest.mark.parametrize("holds", [("locked",), ("studio",), ("locked", "studio")])
def test_run_reports_held_results(
    env: dict[str, Path], flags: tuple[str, ...], holds: tuple[str, ...]
) -> None:
    from kitshot.core.manager_studio import StudioSettings
    from kitshot.persistence.settings import load_settings
    from kitshot.pipeline import manager_portrait, manual

    snap = snapshot(
        [player(1001)] if "locked" in holds else [],
        staff=[staff_member(4321, human=True)],
        file_name="Career.fm",
    )
    assert run(env, "sync", source=FakeSource(snap))[0] == 0
    if "locked" in holds:
        assert run_gpu(env, "run", "--my-club")[0] == 0
    with closing(db.connect(env["data"] / "facegen.db")) as conn:
        settings = load_settings(conn, env["config"])
        career_id = db.active_career_id(conn)
        if "locked" in holds:
            image_id = conn.execute(
                "SELECT id FROM images WHERE unique_id=1001 AND is_current"
            ).fetchone()[0]
            manual.new_picture(conn, career_id, 1001, settings)
            manual.lock_portrait(conn, career_id, 1001, image_id, settings)
        if "studio" in holds:
            manager_portrait.draw_drafts(
                conn, career_id, 4321, StudioSettings("woman"), 2, settings
            )

    code, text = run_gpu(env, "run", "--my-club", *flags)
    assert code == 0, text
    assert f"Done        {len(holds)} pictures, 0 sent to review" in text
    assert ("Results were kept in History because the portrait is locked." in text) == (
        "locked" in holds
    )
    assert ("Studio drafts were saved. Choose one on the My manager page." in text) == (
        "studio" in holds
    )
    assert "--no-publish" not in text


def test_run_stops_while_fm27_runs(env: dict[str, Path]) -> None:
    run(env, "sync")
    code, text = run_gpu(env, "run", fm=True)
    assert code == 5 and "FM27 is running" in text and "Done        0 pictures" in text
    code, text = run_gpu(env, "run", "--no-publish", "--now", fm=True)
    assert code == 0 and "Done        2 pictures" in text and "Not published" in text
    assert not (env["games"].parent / "graphics").exists()


def test_batch_progress_counts_jobs_requeued_at_companion_startup(
    env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from kitshot.platform.locking import file_lock
    from kitshot.runtime.companion_rpc import RemoteCompanion

    run(env, "sync")
    with closing(db.connect(env["data"] / "facegen.db")) as conn:
        conn.execute("UPDATE jobs SET status = 'running'")

    # Hold startup recovery until the batch requests its first companion poll.
    poll = RemoteCompanion.poll
    with ExitStack() as startup:
        startup.enter_context(file_lock(env["data"] / "worker-companion.lock"))

        def allow_startup(remote: RemoteCompanion) -> dict:
            startup.close()
            return poll(remote)

        monkeypatch.setattr(RemoteCompanion, "poll", allow_startup)
        code, text = run_gpu(env, "run", "--no-publish")
    assert code == 0, text
    assert "[1/2] Old Hand" in text and "[2/2] Young Star" in text


def test_batch_reconciles_once_after_all_publication_intents_commit(
    env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from kitshot.runtime.companion_rpc import Requests

    run(env, "sync")
    with closing(db.connect(env["data"] / "facegen.db")) as conn:
        generations = []
        request = Requests.request

        def observe(remote: Requests, method: str, **args):
            if method == "retry_publish":
                generations.append(publication.worker_generation(conn, args["career_id"]))
                count = conn.execute("SELECT count(*) FROM images WHERE is_current").fetchone()[0]
                assert count == 2
                assert not list((env["games"].parent / "graphics").rglob("*.png"))
            return request(remote, method, **args)

        monkeypatch.setattr(Requests, "request", observe)
        code, text = run_gpu(env, "run")
        assert code == 0, text
        assert generations == [2]
        assert "Published   2 pictures (0 already in place)" in text
        assert conn.execute("SELECT count(*) FROM worker_pack_due").fetchone()[0] == 0


def test_batch_interrupt_during_final_drain_still_publishes(
    env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from kitshot.runtime.companion_rpc import Requests

    run(env, "sync")
    request = Requests.request

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    def interrupt_drain(remote: Requests, method: str, **args):
        reply = request(remote, method, **args)
        if method == "drain":
            monkeypatch.setattr(reply, "result", interrupt)
        return reply

    monkeypatch.setattr(Requests, "request", interrupt_drain)
    with pytest.raises(KeyboardInterrupt):
        run_gpu(env, "run", "--limit", "1", "--my-club")

    graphics = env["games"].parent / "graphics" / "kitshot"
    assert len(list(graphics.glob("*/1001.png"))) == 1
    with closing(db.connect(env["data"] / "facegen.db")) as conn:
        assert conn.execute("SELECT count(*) FROM jobs WHERE status='done'").fetchone()[0] == 1
        assert conn.execute("SELECT count(*) FROM worker_pack_due").fetchone()[0] == 0


def test_batch_uses_configured_data_directory_for_a_symlinked_db(
    env: dict[str, Path], tmp_path: Path
) -> None:
    physical_db = tmp_path / "storage" / "physical.db"
    physical_db.parent.mkdir()
    env["data"].mkdir()
    try:
        (env["data"] / "facegen.db").symlink_to(physical_db)
    except OSError as exc:
        pytest.skip(f"cannot create symlink: {exc}")
    run(env, "sync")
    code, text = run_gpu(env, "run", "--limit", "1", "--no-publish")
    assert code == 0 and "Done        1 pictures" in text, text
    assert (env["data"] / "worker-slots").is_dir()
    assert not (physical_db.parent / "worker-slots").exists()
    with closing(db.connect(physical_db)) as conn:
        assert conn.execute("SELECT count(*) FROM worker_pack_due").fetchone()[0] == 0


def test_run_forwards_companion_log_to_the_caller(env: dict[str, Path]) -> None:
    run(env, "sync")
    graphics = env["games"].parent / "graphics"
    graphics.mkdir(exist_ok=True)
    (graphics / "kitshot").write_text("blocks directory creation", encoding="utf-8")
    code, text = run_gpu(env, "run", "--limit", "1")
    assert code == 3, text
    assert "ERROR: Publishing failed:" in text


def test_serve_starts_the_ui_and_the_worker_and_stops_cleanly(env: dict[str, Path]) -> None:
    from fakes import FakeRenderer, FakeTagger
    from fastapi.testclient import TestClient

    from kitshot.cli import Gpu

    run(env, "sync")
    seen: dict[str, object] = {}

    def fake_server(app, host: str, port: int) -> None:  # type: ignore[no-untyped-def]
        seen.update(host=host, port=port)
        with TestClient(app, base_url=f"http://{host}:{port}") as client:
            seen["page"] = client.get("/").text
            seen["settings"] = client.get("/settings/advanced").text  # About this run (Phase 12)

    out = io.StringIO()
    gpu = Gpu(renderer=FakeRenderer, tagger=FakeTagger, fm_check=lambda: True)
    code = main(
        ["--config", str(env["config"]), "serve", "--port", "8799", "--paused"],
        source_factory=lambda: FakeSource(world()),
        gpu=gpu,
        out=out,
        run_server=fake_server,
    )
    assert code == 0
    assert (seen["host"], seen["port"]) == ("127.0.0.1", 8799)
    assert "Old Hand" in str(seen["page"])
    assert "watching the saves folder" in str(seen["settings"])
    assert "http://127.0.0.1:8799/" in out.getvalue()
    assert f"Watching {env['games']}" in out.getvalue()
    assert "Stopping the worker" in out.getvalue()


def test_serve_without_the_save_watcher(env: dict[str, Path]) -> None:
    from fastapi.testclient import TestClient

    seen: dict[str, str] = {}

    def fake_server(app, host: str, port: int) -> None:  # type: ignore[no-untyped-def]
        with TestClient(app, base_url=f"http://{host}:{port}") as client:
            seen["page"] = client.get("/settings/advanced").text  # About this run (Phase 12)

    out = io.StringIO()
    code = main(
        ["--config", str(env["config"]), "serve", "--no-worker", "--no-watch"],
        source_factory=lambda: FakeSource(world()),
        out=out,
        run_server=fake_server,
    )
    assert code == 0 and "Watching" not in out.getvalue()
    assert "off (<code>--no-watch</code>)" in seen["page"]


def test_sync_records_that_the_command_started_it(env: dict[str, Path]) -> None:
    import sqlite3

    run(env, "sync")
    conn = sqlite3.connect(env["data"] / "facegen.db")
    try:
        assert conn.execute("SELECT trigger FROM sync_runs").fetchone()[0] == "command"
    finally:
        conn.close()


def test_sync_of_another_careers_newer_save_switches_the_pack(
    env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    run(env, "sync")
    code, text = run_gpu(env, "run", "--group", "a", "--my-club")
    assert code == 0, text
    first = next((env["games"].parent / "graphics" / "kitshot").iterdir())
    assert 'from="1001"' in (first / "config.xml").read_text()

    other = env["games"] / "Other.fm"
    other.write_bytes(b"another career")
    os.utime(other, (1_800_000_000, 1_800_000_000))
    code, text = run(
        env, "sync", source=FakeSource(snapshot([player(5001)], career="two", file_name="Other.fm"))
    )
    assert code == 0, text
    assert f"packs now map nothing: {first.name}" in text and "Published" not in text
    assert 'from="1001"' not in (first / "config.xml").read_text()
    assert (first / "1001.png").is_file()

    # An explicit publish can repair the older pack using just its stored masters.
    (first / "1001.png").unlink()
    monkeypatch.setattr("kitshot.datasource.kits.KITS_PATH", env["data"] / "missing-kits.toml")
    code, text = run(env, "publish", "--career", first.name)
    assert code == 0 and f"1 pictures to {first}, not mapped" in text
    assert (first / "1001.png").is_file()
    assert 'from="1001"' not in (first / "config.xml").read_text()


def test_serve_refuses_to_listen_beyond_this_pc(env: dict[str, Path]) -> None:
    config = env["config"]
    text = config.read_text(encoding="utf-8")  # the defaults hold Korean text
    config.write_text(text.replace('host = "127.0.0.1"', 'host = "0.0.0.0"'), encoding="utf-8")
    code, text = run(env, "serve")
    assert code == 2 and "this PC only" in text


# --- Phase 10: the model files and the graphics card ------------------------------------------


def test_run_without_the_models_says_how_to_get_them(
    env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from fakes import FakeRenderer, FakeTagger

    from kitshot.cli import Gpu

    run(env, "sync")
    out = io.StringIO()
    renderer = FakeRenderer()
    calls: list[str] = []
    monkeypatch.setattr("kitshot.render.gpu.prepare_environment", lambda: calls.append("prepare"))

    def missing(model: str) -> bool:
        calls.append(model)
        return False

    gpu = Gpu(
        renderer=lambda _model: renderer,
        tagger=FakeTagger,
        fm_check=lambda: False,
        models_ready=missing,
    )
    code = main(["--config", str(env["config"]), "run"], gpu=gpu, out=out)
    assert code == 2 and "kitshot models --download" in out.getvalue()
    assert calls == ["prepare", "animagine"] and "about 11.6 GB" in out.getvalue()
    assert renderer.calls == []
    # A dry run needs no models.
    calls.clear()
    out = io.StringIO()
    code = main(["--config", str(env["config"]), "run", "--dry-run"], gpu=gpu, out=out)
    assert code == 0 and "DRY RUN" in out.getvalue()
    assert calls == []


def test_status_and_real_preflight_include_missing_model_of_disabled_role(
    env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from support.hub import put

    from kitshot.persistence.settings import set_override
    from kitshot.setup import hardware, models

    run(env, "sync")
    conn = db.connect(env["data"] / "facegen.db")
    try:
        set_override(conn, "style.staff_model", "realvis", env["config"])
        set_override(conn, "staff.enabled", False, env["config"])
    finally:
        conn.close()
    cache = env["data"] / "test hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    monkeypatch.setattr("kitshot.render.gpu.prepare_environment", lambda: None)
    monkeypatch.setattr(hardware, "detect", lambda: hardware.Hardware("Fake 10 GB", 10 * 2**30))
    for f in models.files_for("animagine"):
        put(cache, f)

    out = io.StringIO()
    params = ["--config", str(env["config"])]
    assert main([*params, "status"], out=out) == 0
    assert "animagine, realvis: 18 of 42 files missing (6.9 GB)" in out.getvalue()
    out = io.StringIO()
    assert main([*params, "run"], out=out) == 2
    assert "The realvis model is not downloaded yet" in out.getvalue()
    assert "about 6.9 GB" in out.getvalue()


def test_only_the_real_renderer_checks_the_card_and_model_files() -> None:
    from fakes import FakeRenderer

    from kitshot.cli import Gpu
    from kitshot.setup import hardware, models

    check = Gpu().models_check()
    assert isinstance(check, functools.partial) and check.func is models.ready_now
    assert Gpu(renderer=FakeRenderer).models_check() is None  # the tests' fakes need none
    check = lambda model: True
    assert Gpu(renderer=FakeRenderer, models_ready=check).models_check() is check
    assert Gpu().card_check() is hardware.detect
    assert Gpu(renderer=FakeRenderer).card_check() is None
    assert Gpu(renderer=FakeRenderer, detect_card=hardware.detect).card_check() is hardware.detect


@pytest.mark.parametrize("problem", ["unsupported_card", "small_card", None, "vc_runtime"])
def test_run_stops_only_for_a_blocked_card(env: dict[str, Path], problem: str | None) -> None:
    from fakes import FakeRenderer, FakeTagger

    from kitshot.setup.hardware import Hardware

    run(env, "sync")
    blocked = problem in ("unsupported_card", "small_card")
    card = Hardware("Test card" if blocked else None, reason="Probe detail", problem=problem)
    renderer = FakeRenderer()
    gpu = Gpu(
        renderer=lambda _model: renderer,
        tagger=FakeTagger,
        fm_check=lambda: False,
        detect_card=lambda: card,
    )
    out = io.StringIO()
    code = main(["--config", str(env["config"]), "run", "--limit", "1"], gpu=gpu, out=out)
    if blocked:
        assert code == 2 and card.reason in out.getvalue() and not renderer.calls
    else:
        assert code == 0 and renderer.calls


@pytest.mark.parametrize("upstream", [True, False])
def test_serve_with_the_real_worker_offers_the_model_download(
    env: dict[str, Path], monkeypatch: pytest.MonkeyPatch, upstream: bool
) -> None:
    from fakes import FakeRenderer, FakeTagger
    from fastapi.testclient import TestClient

    from kitshot.cli import Gpu
    from kitshot.setup import models

    cache = env["data"] / "test hub"
    cache.mkdir(parents=True)
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    if upstream:
        # Preserve the original all-upstream offer alongside real fresh-cache selection.
        monkeypatch.setattr(models, "selected_files", lambda key, cache: models.files_for(key))
    run(env, "sync")
    seen: dict[str, str] = {}

    def fake_server(app, host: str, port: int) -> None:  # type: ignore[no-untyped-def]
        with TestClient(app, base_url=f"http://{host}:{port}") as client:
            seen["page"] = client.get("/").text

    gpu = Gpu(
        renderer=FakeRenderer, tagger=FakeTagger, fm_check=lambda: True,
        models_ready=lambda model: False,
    )  # fmt: skip
    code = main(
        ["--config", str(env["config"]), "serve", "--paused", "--no-watch"],
        source_factory=lambda: FakeSource(world()),
        gpu=gpu,
        out=io.StringIO(),
        run_server=fake_server,
    )
    assert code == 0
    assert "<strong>Picture models</strong>" in seen["page"]
    if upstream:
        assert "Download 11.6 GB" in seen["page"]
    else:
        assert "Download 9.4 GB" in seen["page"]
        assert "pre-quantized files" in seen["page"]


def test_models_and_hardware_need_no_database(env: dict[str, Path], monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from kitshot import cli
    from kitshot.setup import hardware

    monkeypatch.setattr(cli, "cmd_models", lambda args, out: 7)
    assert main(["--config", str(env["config"]), "models"], out=io.StringIO()) == 7
    card = hardware.Hardware("Fake 8 GB", 8 * 2**30)
    monkeypatch.setattr(hardware, "detect", lambda: card)
    out = io.StringIO()
    assert main(["--config", str(env["config"]), "hardware", "--json"], out=out) == 0
    assert hardware.Hardware.from_json(__import__("json").loads(out.getvalue())) == card
    assert not env["data"].exists()  # neither touched the database
    out = io.StringIO()
    assert main(["--config", str(env["config"]), "hardware"], out=out) == 0
    assert "would change groups.a.candidates: 3 -> 2" in out.getvalue()


@pytest.mark.parametrize("model", MODEL_CHOICES)
def test_cli_model_inspection_failure(env, monkeypatch, model):
    from kitshot.setup import models

    def denied(*args):
        raise PermissionError("synthetic model cache denied")

    monkeypatch.setattr(models.HubCache, "snapshot", denied)
    out = io.StringIO()
    assert main(["--config", str(env["config"]), "models", "--model", model], out=out) == 2
    assert "synthetic model cache denied" in out.getvalue()
    assert "download" not in out.getvalue().lower()


@pytest.mark.parametrize("model", MODEL_CHOICES)
def test_cli_run_stops_before_loading_an_unreadable_cache(env, monkeypatch, model):
    from kitshot.persistence.settings import set_override
    from kitshot.setup import hardware, models

    run(env, "sync")
    with closing(db.connect(env["data"] / "facegen.db")) as conn:
        set_override(conn, "style.model", model, env["config"])
    monkeypatch.setenv("HF_HUB_CACHE", str(env["data"] / "synthetic cache"))
    monkeypatch.setattr("kitshot.render.gpu.prepare_environment", lambda: None)
    monkeypatch.setattr(hardware, "detect", lambda: hardware.Hardware("Fake GPU", 12 * 2**30))

    def denied(*args):
        raise PermissionError("synthetic cache denied")

    monkeypatch.setattr(models.HubCache, "snapshot", denied)
    out = io.StringIO()
    assert main(["--config", str(env["config"]), "run"], out=out) == 2
    assert "synthetic cache denied" in out.getvalue()
    assert "download" not in out.getvalue().lower()
    with closing(db.connect(env["data"] / "facegen.db")) as conn:
        assert conn.execute("SELECT COUNT(*) FROM jobs WHERE status != 'queued'").fetchone()[0] == 0


@pytest.mark.parametrize("model", MODEL_CHOICES)
def test_cli_configured_new_folder_and_unavailable_drive(env, monkeypatch, model):
    from kitshot.setup import models
    from kitshot.setup.folder_setup import write_local_path

    drive = env["config"].parent / "synthetic-drive"
    folder = drive / "new-models"
    drive.mkdir()
    write_local_path(env["config"].with_name("local.toml"), "model_cache_dir", str(folder))
    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    monkeypatch.setattr(
        models, "_drive_root", lambda path, kind: drive if path.is_relative_to(drive) else None
    )
    args = ["--config", str(env["config"]), "models", "--model", model]
    out = io.StringIO()
    assert main(args, out=out) == 1
    assert "To download" in out.getvalue()
    assert str(folder / "hub") in out.getvalue()
    assert not folder.exists()

    drive.rename(drive.with_name("detached-drive"))
    out = io.StringIO()
    assert main(args, out=out) == 2
    assert "drive is unavailable" in out.getvalue()
    assert "To download" not in out.getvalue()
    assert not folder.exists()


@pytest.mark.parametrize("fail", [False, True])
def test_run_dry_run_reconciliation_rolls_back_and_matches_draw(env, monkeypatch, fail):
    from fakes import FakeRenderer, FakeTagger

    from kitshot import cli
    from kitshot.core.records import HUMAN_MANAGER_JOB
    from kitshot.persistence.settings import load_paths, set_overrides
    from kitshot.pipeline import reclassification

    assert run(env, "sync")[0] == 0
    path = load_paths(env["config"]).db_path
    with closing(db.connect(path)) as conn:
        conn.execute(
            "UPDATE players SET is_staff=1, staff_job=? WHERE unique_id=1001",
            (HUMAN_MANAGER_JOB,),
        )
        conn.execute("DELETE FROM jobs WHERE unique_id=1001")
        set_overrides(conn, {"staff.include_human_manager": True}, env["config"])
        publication.mark_pending(conn)
        baseline = list(conn.iterdump())

    manager = reclassification.reconcile_human_managers
    packs = reclassification.reconcile_facepacks
    calls = []
    settings_reads = []
    load = cli.load_settings

    def read_settings(conn=None, defaults_path=None):
        settings = load(conn, defaults_path)
        if conn is not None and conn.in_transaction:
            settings_reads.append((conn, settings))
        return settings

    monkeypatch.setattr(cli, "load_settings", read_settings)

    def managers(conn, settings):
        assert conn.in_transaction and settings.staff.include_human_manager
        if not calls:
            assert settings_reads[-1][0] is conn and settings_reads[-1][1] is settings
        calls.append(("manager", conn, settings))
        manager(conn, settings)

    def facepacks(conn, settings):
        assert conn.in_transaction and calls[-1][0] == "manager"
        assert calls[-1][1] is conn and calls[-1][2] is settings
        calls.append("packs")
        assert (
            conn.execute("SELECT status FROM jobs WHERE unique_id=1001").fetchone()[0] == "queued"
        )
        packs(conn, settings)
        if fail:
            raise RuntimeError("injected reconciliation failure")

    monkeypatch.setattr(reclassification, "reconcile_human_managers", managers)
    monkeypatch.setattr(reclassification, "reconcile_facepacks", facepacks)
    renderer = FakeRenderer()
    gpu = Gpu(renderer=lambda _: renderer, tagger=FakeTagger, fm_check=lambda: False)
    if fail:
        with pytest.raises(RuntimeError, match="injected reconciliation failure"):
            run_gpu(env, "run", "--my-club", "--dry-run", gpu=gpu)
    else:
        code, text = run_gpu(env, "run", "--my-club", "--dry-run", gpu=gpu)
        assert code == 0 and "DRY RUN: 1 jobs would run" in text
    assert calls[0][0] == "manager" and calls[1:] == ["packs"]
    assert renderer.calls == []
    with closing(db.connect(path, busy_timeout_ms=100)) as conn:
        assert list(conn.iterdump()) == baseline
        with db.transaction(conn):
            assert publication.pending(conn)
    if not fail:
        code, drawn = run_gpu(env, "run", "--my-club", "--no-publish", gpu=gpu)
        assert code == 0, drawn
        assert renderer.prompts
        assert renderer.prompts[0].positive == next(
            line.strip()[2:] for line in text.splitlines() if line.strip().startswith("+ ")
        )
        assert renderer.prompts[0].negative == next(
            line.strip()[2:] for line in text.splitlines() if line.strip().startswith("- ")
        )


@pytest.mark.parametrize(
    "command", ["sync", "run", "publish", "serve", "models", "hardware", "app", "tray"]
)
@pytest.mark.parametrize("version", [17, 39, 44])
def test_database_cli_commands_refuse_before_runtime_setup(env, monkeypatch, command, version):
    import sqlite3

    from kitshot.desktop import shell
    from kitshot.setup import models

    path = env["data"] / "facegen.db"
    path.parent.mkdir()
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE fictional (id INTEGER PRIMARY KEY)")
        conn.execute("INSERT INTO fictional VALUES (1)")
        conn.execute(f"PRAGMA user_version={version}")
        conn.commit()
    original = {file.name: file.read_bytes() for file in path.parent.iterdir()}

    def unexpected(*args, **kwargs):
        pytest.fail("runtime setup ran before schema refusal")

    monkeypatch.setattr(shell, "run", unexpected)
    monkeypatch.setattr(shell, "has_console", lambda: True)
    monkeypatch.setattr(models, "status_for_style", unexpected)
    out = io.StringIO()
    assert (
        main(
            ["--config", str(env["config"]), command],
            source_factory=unexpected,
            run_server=unexpected,
            out=out,
        )
        == 2
    )
    assert original == {file.name: file.read_bytes() for file in path.parent.iterdir()}
    assert ("recovery-backup --standard" in out.getvalue()) == (version == 39)
    # Redirected Windows output can use the Korean system code page.
    assert out.getvalue().encode("cp949")
