# AGENT INVARIANT: Do not weaken or bypass these assertions to make implementation changes pass without explicit user approval.
"""Refactoring guards (Wave 0): FM's config.xml aliases, the provenance stored with every
master (PNG metadata and the images row agree), and the quality check's boundaries."""

from __future__ import annotations

import json
import sqlite3
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import pytest
from factories import MANUAL, manual_cutoffs, player, snapshot
from fakes import FakeRenderer, FakeTagger
from PIL import Image

from kitshot.core.job_records import JobFilter
from kitshot.datasource.kits import load_kits
from kitshot.persistence.jobs import load_career
from kitshot.persistence.settings import Paths, Settings, set_overrides
from kitshot.pipeline.publish import config_xml
from kitshot.pipeline.sync import run_sync
from kitshot.pipeline.worker import MAX_ATTEMPTS, Worker
from kitshot.render import quality_checks as qc

UID = 1001  # at my club

PERSON = "graphics/pictures/person/{}/portrait"


def _pairs(text: str) -> list[tuple[str, str]]:
    root = ET.fromstring(text)
    assert root.tag == "record"
    flags = {(b.get("id"), b.get("value")) for b in root.findall("boolean")}
    assert flags == {("preload", "false"), ("amap", "false")}
    (maps,) = root.findall("list")
    assert maps.get("id") == "maps"
    return [(r.attrib["from"], r.attrib["to"]) for r in maps.findall("record")]


def test_config_xml_maps_each_stem_to_both_person_aliases() -> None:
    ids = [2002069100, 29141735, 5, 29141735]  # a newgen, a database player, staff, a repeat
    assert _pairs(config_xml(ids)) == [
        (str(i), PERSON.format(alias)) for i in (5, 29141735, 2002069100) for alias in (i, f"r-{i}")
    ]
    custom = {7: f"7-{'a' * 64}", 42: f"42-{'0f' * 32}"}
    assert _pairs(config_xml(custom, custom_names=custom)) == [
        (custom[i], PERSON.format(alias)) for i in (7, 42) for alias in (i, f"r-{i}")
    ]
    assert _pairs(config_xml([])) == []


@pytest.fixture
def worker_env(
    conn: sqlite3.Connection, settings: Settings, tmp_path: Path
) -> tuple[sqlite3.Connection, Settings]:
    set_overrides(conn, MANUAL)
    s = replace(
        manual_cutoffs(settings),  # type: ignore[type-var]
        paths=Paths(
            fm_user_dir=tmp_path / "fm",
            data_dir=tmp_path / "data",
            fm_install_dir=tmp_path / "fm-install",
        ),
    )
    run_sync(conn, snapshot([player(UID, name="Old Hand", age=29)]), s, save_file="career.fm")
    return conn, s


def _run(conn: sqlite3.Connection, s: Settings, tagger: FakeTagger) -> sqlite3.Row:
    career = load_career(conn)
    assert career is not None
    renderer = FakeRenderer()
    w = Worker(
        conn,
        s,
        load_kits(),
        career,
        renderer_factory=lambda _model: renderer,
        tagger_factory=lambda: tagger,
        fm_check=lambda: False,
        log=lambda *_: None,
    )
    w.run(JobFilter(groups=frozenset({"a"}), my_club_only=True), limit=1, publish=False)
    row = conn.execute(
        "SELECT * FROM images WHERE unique_id = ? ORDER BY id DESC LIMIT 1", (UID,)
    ).fetchone()
    assert row is not None
    return row


RENDER_KEYS = {
    # The renderer's settings and the drawn size
    "width", "height", "steps", "cfg", "sampler", "vae_tiling", "unet_cpu_offload",
    "sdxl_late_cfg_skip", "tagger_keep_on_gpu",
    # The picture's setup (worker context) and timing
    "wording", "framing", "pose", "kit", "kit_known", "kit_source", "kit_signature", "backdrop", "shoot",
    "goalkeeper", "staff", "media", "outfit", "my_club", "sheet_version", "man_sheet",
    "reference", "aspect", "seconds", "qc_content_enforced", "face_realism",
    # Assigned identity, target-specific projection, and the resolved composition
    "gender", "role", "requested", "capabilities", "appearance", "effective", "shot", "substitutions",
    # Whether the chosen picture was flipped left to right (FEAT-016)
    "mirrored",
}  # fmt: skip


def _provenance(row: sqlite3.Row, data: Path) -> dict[str, object]:
    with Image.open(data / row["master_path"]) as im:
        assert im.format == "PNG"
        meta = json.loads(im.info["facegen"])
    assert (meta["model"], meta["prompt"], meta["negative"], meta["seed"]) == (
        row["model"],
        row["prompt"],
        row["negative_prompt"],
        row["seed"],
    )
    assert row["prompt"] and row["model"] == FakeRenderer().model
    return meta


@pytest.mark.parametrize("mode", ["realistic", "standard"])
def test_a_passing_master_keeps_its_prompt_seed_and_model(
    worker_env: tuple[sqlite3.Connection, Settings], mode: str
) -> None:
    conn, s = worker_env
    s = replace(s, style=replace(s.style, face_realism=mode))
    row = _run(conn, s, FakeTagger())
    assert row["is_current"] == 1
    meta = _provenance(row, s.paths.data_dir)
    render = json.loads(row["render"])
    assert set(render) - {"detail"} == RENDER_KEYS | {"selected_appearance"}
    assert render["face_realism"] == render["requested"]["face_realism"] == mode
    assert render["selected_appearance"] == {
        "selection_revision": row["apply_seq"],
        "master_path": row["master_path"],
        "seed": row["seed"],
        "background": None,
    }
    assert render["qc_content_enforced"] is True
    assert set(meta) == {
        "model", "prompt", "negative", "seed", "tagger_keep_on_gpu", *FakeRenderer().settings(),
    }  # fmt: skip
    for key in ("sdxl_late_cfg_skip", "tagger_keep_on_gpu"):
        assert meta[key] is render[key] is True
    check = json.loads(row["check_result"])
    assert check["passed"] is True and check["tagger"] == "fake/tagger"
    assert set(check) == {"passed", "attempts", "chosen", "result", "candidates", "tagger"}
    assert check["chosen"]["seed"] == row["seed"]


@pytest.mark.parametrize("mode", ["realistic", "standard"])
def test_a_rejected_master_is_kept_but_never_current(
    worker_env: tuple[sqlite3.Connection, Settings], mode: str
) -> None:
    conn, s = worker_env
    s = replace(s, style=replace(s.style, face_realism=mode))
    row = _run(conn, s, FakeTagger(default="sensitive"))
    assert row["is_current"] == 0 and row["master_path"].endswith("-rejected.png")
    _provenance(row, s.paths.data_dir)
    render = json.loads(row["render"])
    assert set(render) == RENDER_KEYS
    assert render["face_realism"] == render["requested"]["face_realism"] == mode
    check = json.loads(row["check_result"])
    assert check["passed"] is False and check["attempts"] == MAX_ATTEMPTS
    assert not conn.execute(
        "SELECT 1 FROM images WHERE unique_id = ? AND is_current = 1", (UID,)
    ).fetchone()


GIRL = {"solo": 0.99, "1girl": 0.99}
GENERAL = {"general": 0.9, "sensitive": 0.05}


def _check(tags: dict[str, float], head_top: float | None = 0.1) -> qc.CheckResult:
    return qc.check(qc.TagResult(GENERAL, tags), qc.Expectation(rank={}), head_top)


def test_a_content_tag_at_the_threshold_fails_and_just_below_passes() -> None:
    assert qc.TAG_THRESHOLD == 0.35
    assert not _check({**GIRL, "cleavage": 0.35}).passed
    assert _check({**GIRL, "cleavage": 0.3499}).passed
    assert not _check({"solo": 0.99, "1girl": 0.3499}).passed  # a required tag below it


def test_the_head_may_start_at_the_limit_but_not_below_it() -> None:
    assert _check(GIRL, qc.HEAD_TOP_MAX).passed
    assert not _check(GIRL, qc.HEAD_TOP_MAX + 0.001).passed
    assert not _check(GIRL, None).passed


def test_the_best_candidate_passes_and_ties_go_to_the_first() -> None:
    passed, failed = _check(GIRL), _check({**GIRL, "nude": 0.9})
    assert qc.best([failed, passed, passed]) == 1
    assert qc.best([failed, failed]) is None
