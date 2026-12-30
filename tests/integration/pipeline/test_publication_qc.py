"""Generated FM portraits need the QC result for the actual selected picture."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import xml.etree.ElementTree as ET
from contextlib import closing
from pathlib import Path

import pytest
from factories import player, snapshot
from fakes import FakeRenderer, FakeTagger
from fixtures.db.supported import finish_fixture, install_supported
from PIL import Image

from kitshot.core.job_records import JobFilter
from kitshot.datasource.kits import load_kits
from kitshot.persistence import db, publication
from kitshot.persistence.jobs import load_career
from kitshot.persistence.settings import Settings, load_settings
from kitshot.pipeline import manual
from kitshot.pipeline.custom_portraits import clear_portrait, normalize_picture, set_portrait
from kitshot.pipeline.publish import (
    CUSTOM_PACK,
    config_xml,
    publication_needs_reconciliation,
    publish_active,
    unpublish,
)
from kitshot.pipeline.reclassification import reconcile_facepacks
from kitshot.pipeline.sync import run_sync
from kitshot.pipeline.worker import Worker


def _mappings(folder: Path) -> set[tuple[str, str]]:
    return {
        (r.attrib["from"], r.attrib["to"])
        for r in ET.parse(folder / "config.xml").findall("./list/record")
    }


def _aliases(uid: int, stem: str) -> set[tuple[str, str]]:
    return {(stem, f"graphics/pictures/person/{alias}/portrait") for alias in (uid, f"r-{uid}")}


@pytest.mark.parametrize("post_migration_publish", [False, True])
def test_migrated_qc_evidence_reconciles_already_published_and_unwritten_rows(
    config_file: Path, tmp_path: Path, post_migration_publish: bool
) -> None:
    s = load_settings(defaults_path=config_file)
    folder = tmp_path / "fm" / "graphics" / "kitshot" / "k"
    folder.mkdir(parents=True)
    evidence = [
        '{"passed":true}',
        None,
        "{}",
        '{"passed":null}',
        '{"passed":false}',
        '{"passed":"false"}',
        '{"passed":"true"}',
        '{"passed":1}',
        '{"passed":1.0}',
        '{"passed":[true]}',
        "[]",
        "null",
        "{",
    ]
    uids = range(1, 1 + len(evidence))
    path = tmp_path / "old.sqlite"
    with closing(sqlite3.connect(path, isolation_level=None)) as old:
        install_supported(old)
        old.execute(
            "INSERT INTO careers (id,key,display_name,fingerprint,created_at,updated_at)"
            " VALUES (1, 'k', 'Career', '[]', '', '')"
        )
        # Without a published path, the files sit in the pack with no marker in SQLite.
        # With one, an earlier publisher mapped all these rows and this installation already
        # applied the one-time QC policy revision: normal startup must still detect them.
        old.executescript(
            "CREATE TABLE portrait_policy_revisions (career_id INTEGER, revision INTEGER,"
            " PRIMARY KEY (career_id,revision));"
            "INSERT INTO portrait_policy_revisions VALUES (1,1);"
        )
        if post_migration_publish:
            old.execute("INSERT INTO portrait_policy_revisions VALUES (1,2)")
        for uid, result in enumerate(evidence, start=1):
            master = s.paths.data_dir / "masters" / "k" / str(uid) / "v001.png"
            master.parent.mkdir(parents=True)
            Image.new("RGB", (12, 16), "blue").save(master)
            dest = folder / f"{uid}.png"
            dest.write_bytes(master.read_bytes())
            old.execute(
                "INSERT INTO images (career_id,unique_id,version,reason,group_name,model,prompt,"
                " negative_prompt,seed,master_path,published_path,check_result,is_current,created_at)"
                " VALUES (1, ?, 1, 'initial', 'b', 'm', 'p', 'n', 1, ?, ?, ?, 1, '')",
                (
                    uid,
                    master.relative_to(s.paths.data_dir).as_posix(),
                    str(dest) if post_migration_publish else None,
                    result,
                ),
            )
        finish_fixture(old)
    (folder / "config.xml").write_text(config_xml(uids), encoding="utf-8")

    with closing(db.connect(path)) as conn:
        assert db.schema_version(conn) == db.LATEST_VERSION
        assert [
            r[0] for r in conn.execute("SELECT check_result FROM images ORDER BY unique_id")
        ] == evidence
        assert conn.execute("SELECT COUNT(published_path) FROM images").fetchone()[0] == (
            len(evidence) if post_migration_publish else 0
        )
        with db.transaction(conn):
            assert reconcile_facepacks(conn, s)
        assert publication.pending(conn)

        if post_migration_publish:
            # Removing another UID can rebuild the XML before the pending full publish runs.
            unpublish(conn, 1, "k", 100, s.paths.fm_user_dir)
            assert _mappings(folder) == _aliases(1, "1")

        report = publish_active(conn, s)
        assert report and (report.written, report.mapped, report.withdrawn) == (
            0 if post_migration_publish else 1,
            1,
            len(evidence) - 1,
        )
        assert _mappings(folder) == _aliases(1, "1")
        assert {p.name for p in folder.glob("*.png")} == {"1.png"}
        assert not publication.pending(conn)
        assert not publication_needs_reconciliation(
            conn, 1, False, selected=uids, data_dir=s.paths.data_dir
        )
        assert [
            tuple(r)
            for r in conn.execute(
                "SELECT unique_id,is_current,published_path FROM images ORDER BY unique_id"
            )
        ] == [(uid, 1, str(folder / "1.png") if uid == 1 else None) for uid in uids]
        assert len(list((s.paths.data_dir / "masters" / "k").glob("*/v001.png"))) == len(uids)
        with db.transaction(conn):
            assert not reconcile_facepacks(conn, s)
        # Rebuilding the entire pack from retained masters cannot bring a withdrawn file back.
        (folder / "1.png").unlink()
        report = publish_active(conn, s)
        assert report and (report.written, report.mapped, report.withdrawn) == (1, 1, 0)
        assert {p.name for p in folder.glob("*.png")} == {"1.png"}


UID = 42


@pytest.fixture
def drawn(conn: sqlite3.Connection, config_file: Path) -> tuple[Settings, sqlite3.Row]:
    """A current master, scored candidates and a checked detail pass from the real worker."""
    s = load_settings(defaults_path=config_file)
    run_sync(conn, snapshot([player(UID, age=29)]), s, save_file="career.fm")
    career = load_career(conn)
    assert career is not None
    worker = Worker(
        conn,
        s,
        load_kits(),
        career,
        renderer_factory=FakeRenderer,
        tagger_factory=lambda: FakeTagger(["good", "pass", "sensitive", "good"]),
        fm_check=lambda: False,
        log=lambda *_: None,
    )
    worker.run(JobFilter(groups=frozenset({"a"}), my_club_only=True), limit=1)
    row = conn.execute(
        "SELECT i.*, c.key FROM images i JOIN careers c ON c.id = i.career_id WHERE unique_id=?",
        (UID,),
    ).fetchone()
    assert row is not None and row["published_path"]
    check = json.loads(row["check_result"])
    assert check["chosen"]["index"] == 0
    assert [c["passed"] for c in check["candidates"]] == [True, True, False]
    assert json.loads(row["render"])["detail"]["used"] is True
    return s, row


def _save_check(conn: sqlite3.Connection, row: sqlite3.Row, check: dict) -> None:
    conn.execute("UPDATE images SET check_result=? WHERE id=?", (json.dumps(check), row["id"]))


def _pick(conn: sqlite3.Connection, s: Settings, row: sqlite3.Row, index: int) -> None:
    manual.pick_candidate(conn, row["career_id"], row["key"], UID, 0, index, s)


@pytest.mark.parametrize("damage", ["numeric_pass", "other_candidate", "cached_pick"])
def test_manual_pick_checks_the_target_candidate_even_if_a_pick_file_exists(
    conn: sqlite3.Connection, drawn: tuple[Settings, sqlite3.Row], damage: str
) -> None:
    s, row = drawn
    check = json.loads(row["check_result"])
    candidate, rejected = check["candidates"][1:]
    if damage == "numeric_pass":
        candidate["passed"] = 1
    else:
        candidate["path"] = rejected["path"]
        if damage == "cached_pick":
            cached = Path(row["master_path"]).with_name("v001-pick-a0c1.png")
            (s.paths.data_dir / cached).write_bytes(
                (s.paths.data_dir / row["master_path"]).read_bytes()
            )
    _save_check(conn, row, check)
    published = Path(row["published_path"])
    before = published.read_bytes()
    with pytest.raises(manual.ManualError):
        _pick(conn, s, row, 1)
    assert (
        conn.execute("SELECT master_path FROM images WHERE id=?", (row["id"],)).fetchone()[0]
        == row["master_path"]
    )
    assert published.read_bytes() == before


@pytest.mark.parametrize(
    "source_removed", [False, True], ids=["replace-stale-png", "retain-valid-png"]
)
def test_reselecting_a_candidate_uses_its_checked_pixels(
    conn: sqlite3.Connection, drawn: tuple[Settings, sqlite3.Row], source_removed: bool
) -> None:
    s, row = drawn
    candidate = json.loads(row["check_result"])["candidates"][1]
    source = s.paths.data_dir / candidate["path"]
    with Image.open(source) as picture:
        expected = picture.convert("RGB")
    _pick(conn, s, row, 1)
    cached = (s.paths.data_dir / row["master_path"]).with_name("v001-pick-a0c1.png")
    _pick(conn, s, row, 0)
    if source_removed:
        source.unlink()  # The pick's own provenanced PNG is the last copy.
    else:
        # A valid PNG for the automatic winner (different seed and detail pass) in the cache.
        cached.write_bytes((s.paths.data_dir / row["master_path"]).read_bytes())
        with Image.open(cached) as stale:
            assert json.loads(stale.info["facegen"])["seed"] != candidate["seed"]
            assert stale.convert("RGB").tobytes() != expected.tobytes()

    _pick(conn, s, row, 1)
    with Image.open(cached) as selected:
        metadata = json.loads(selected.info["facegen"])
        assert (metadata["seed"], metadata["picked"]) == (
            candidate["seed"],
            {"attempt": 0, "index": 1},
        )
        assert (
            selected.size == expected.size
            and selected.convert("RGB").tobytes() == expected.tobytes()
        )
    selected_path = conn.execute(
        "SELECT master_path FROM images WHERE id=?", (row["id"],)
    ).fetchone()[0]
    assert s.paths.data_dir / selected_path == cached


@pytest.mark.parametrize("wrong_path", ["v002.png", "v001-rejected.png", "overwritten-original"])
def test_returning_to_the_automatic_pick_checks_its_master(
    conn: sqlite3.Connection, drawn: tuple[Settings, sqlite3.Row], wrong_path: str
) -> None:
    s, row = drawn
    _pick(conn, s, row, 1)
    picked = conn.execute("SELECT * FROM images WHERE id=?", (row["id"],)).fetchone()
    check = json.loads(picked["check_result"])
    original = s.paths.data_dir / row["master_path"]
    if wrong_path == "overwritten-original":
        original.write_bytes((s.paths.data_dir / picked["master_path"]).read_bytes())
    else:
        wrong = Path(row["master_path"]).with_name(wrong_path)
        (s.paths.data_dir / wrong).write_bytes(original.read_bytes())
        check["auto"]["master"] = wrong.as_posix()
        _save_check(conn, row, check)
    with pytest.raises(manual.ManualError):
        _pick(conn, s, row, 0)
    assert (
        conn.execute("SELECT master_path FROM images WHERE id=?", (row["id"],)).fetchone()[0]
        == picked["master_path"]
    )


@pytest.mark.parametrize("damage", ["candidate-result", "wrong-png"])
def test_republication_retry_and_restore_recheck_the_selected_hand_picked_candidate(
    conn: sqlite3.Connection, drawn: tuple[Settings, sqlite3.Row], damage: str
) -> None:
    s, row = drawn
    _pick(conn, s, row, 1)
    picked = conn.execute("SELECT * FROM images WHERE id=?", (row["id"],)).fetchone()
    if damage == "candidate-result":
        check = json.loads(picked["check_result"])
        check["candidates"][1]["passed"] = "false"
        _save_check(conn, row, check)
    else:
        # Both database records and the filename still describe the selection. Its actual
        # master belongs to the other seed and contains the automatic detail pass.
        target = s.paths.data_dir / picked["master_path"]
        target.write_bytes((s.paths.data_dir / row["master_path"]).read_bytes())
    expected = Path(row["published_path"])
    assert publication_needs_reconciliation(
        conn, row["career_id"], False, data_dir=s.paths.data_dir
    )
    report = publish_active(conn, s)
    assert report and report.withdrawn == 1 and not expected.exists()
    assert _mappings(report.folder) == set()
    with pytest.raises(manual.ManualError) as retry:
        _pick(conn, s, row, 1)
    assert retry.value.code == "candidate_failed"
    assert not expected.exists() and _mappings(report.folder) == set()

    conn.execute("UPDATE images SET is_current=0 WHERE id=?", (row["id"],))
    with pytest.raises(manual.ManualError, match="failed the quality check"):
        manual.restore_picture(conn, row["career_id"], row["key"], UID, row["id"], s)
    assert conn.execute("SELECT is_current FROM images WHERE id=?", (row["id"],)).fetchone()[0] == 0


@pytest.mark.parametrize("used", [True, False])
def test_only_a_used_detail_pass_needs_its_own_passing_check(
    conn: sqlite3.Connection, drawn: tuple[Settings, sqlite3.Row], used: bool
) -> None:
    s, row = drawn
    render = json.loads(row["render"])
    render["detail"]["used"] = used
    render["detail"]["check"]["passed"] = False
    conn.execute("UPDATE images SET render=? WHERE id=?", (json.dumps(render), row["id"]))
    report = publish_active(conn, s)
    assert report and (report.mapped, report.withdrawn) == ((0, 1) if used else (1, 0))
    assert _mappings(report.folder) == (set() if used else _aliases(UID, str(UID)))


@pytest.mark.parametrize("damage_before_pick", [True, False], ids=["new-pick", "current-pick"])
def test_a_hand_pick_keeps_the_passing_base_candidate_when_the_auto_detail_check_is_bad(
    conn: sqlite3.Connection, drawn: tuple[Settings, sqlite3.Row], damage_before_pick: bool
) -> None:
    s, row = drawn
    if not damage_before_pick:
        _pick(conn, s, row, 1)
    render = json.loads(row["render"])
    render["detail"]["check"]["passed"] = "false"
    conn.execute("UPDATE images SET render=? WHERE id=?", (json.dumps(render), row["id"]))
    if damage_before_pick:
        _pick(conn, s, row, 1)
    report = publish_active(conn, s)
    assert report and (report.mapped, report.unchanged, report.withdrawn) == (1, 1, 0)
    assert _mappings(report.folder) == _aliases(UID, str(UID))
    with pytest.raises(manual.ManualError):
        _pick(conn, s, row, 0)


def test_custom_upload_stays_publishable_when_the_generated_history_fails_qc(
    conn: sqlite3.Connection, drawn: tuple[Settings, sqlite3.Row]
) -> None:
    s, row = drawn
    _save_check(conn, row, {"passed": False})
    png = normalize_picture(Path(row["published_path"]).read_bytes())
    set_portrait(conn, s, row["career_id"], UID, png)
    generated = Path(row["published_path"]).parent
    custom = generated.parent / CUSTOM_PACK
    name = f"{UID}-{hashlib.sha256(png).hexdigest()}"
    assert _mappings(generated) == set() and not (generated / f"{UID}.png").exists()
    assert _mappings(custom) == _aliases(UID, name)
    assert (custom / f"{name}.png").read_bytes() == png

    clear_portrait(conn, s, row["career_id"], UID)
    assert _mappings(generated) == _mappings(custom) == set()
    assert not list(custom.glob("*.png")) and not list(generated.glob("*.png"))
