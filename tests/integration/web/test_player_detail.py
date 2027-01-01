"""Stored character sheets and render records as shown on a player's page."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from contextlib import closing
from dataclasses import replace
from html import unescape
from pathlib import Path

import pytest
from factories import PLAIN_PERSONALITY, player, snapshot, staff_member
from fakes import FakeRenderer, FakeTagger
from support.web import KOREAN_WINDOWS, MINE, WorkerWebEnv, client_for, fake_worker, synced

from kitshot.core import shoot
from kitshot.core.job_records import JobFilter
from kitshot.core.man_traits import sample_man_sheet
from kitshot.core.traits import sample_sheet
from kitshot.datasource.kits import load_kits
from kitshot.i18n import Translator
from kitshot.persistence import db
from kitshot.persistence.jobs import load_career
from kitshot.persistence.settings import load_settings, set_overrides
from kitshot.pipeline import manual
from kitshot.pipeline.sync import run_sync
from kitshot.pipeline.worker import Worker
from kitshot.web import live
from kitshot.web.queries.players import SHOT_FIELDS
from kitshot.web.queries.review import review_items


def sheet_section(html: str) -> str:
    return html.split('<section class="card sheet">', 1)[1].split("</section>", 1)[0]


def assert_no_sheet_metadata(text: str) -> None:
    """Schema and sampling inputs must stay out of public cards, captions and events."""
    assert "legacy_" not in text
    for key in (
        "appearance_schema",
        "palette_mode",
        "palette_revision",
        "source_hair_code",
        "source_skin_code",
        "hair_origin",
        "skin_origin",
        "swatch_id",
        "skin_step",
        "companion_inputs",
        "legacy_eye_shape",
        "legacy_expression",
        "legacy_fringe",
    ):
        assert key not in text and key.replace("_", " ") not in text


@pytest.fixture
def portrait(config_file: Path) -> Iterator[WorkerWebEnv]:
    person = player(MINE, personality=replace(PLAIN_PERSONALITY, controversy=18))
    db_path = synced(config_file, [person])
    worker = fake_worker(config_file, db_path)
    with client_for(config_file, db_path, worker, token_path=None) as client:
        env = WorkerWebEnv(client, db_path, worker)
        env.drain()
        assert env.one("SELECT COUNT(*) FROM images WHERE is_current") == 1
        yield env


def save_sheet(
    env: WorkerWebEnv, *, v2: bool, man: bool, **fields: str | bool
) -> dict[str, object]:
    """Replace the worker's sheet with concrete saved values for this detail-page case."""
    mode = "stylized" if v2 else None
    sheet = sample_sheet("detail", MINE, 1, palette_mode=mode, fm_hair_colour=10, fm_skin_tone=13)
    companion = (
        sample_man_sheet("detail", MINE, 1, palette_mode=mode, fm_hair_colour=10, fm_skin_tone=13)
        if man
        else None
    )
    subject = json.loads((companion or sheet).to_json())
    subject.update(fields)
    with closing(env.conn()) as conn:
        conn.execute(
            "UPDATE traits SET sheet=?, man_sheet=?, base_seed=? WHERE unique_id=? AND version=1",
            (
                sheet.to_json() if man else json.dumps(subject),
                json.dumps(subject) if man else None,
                sheet.base_seed,
                MINE,
            ),
        )
        conn.execute(
            "UPDATE images SET gender=? WHERE unique_id=? AND is_current",
            ("man" if man else "woman", MINE),
        )
    return subject


def page(env: WorkerWebEnv, lang: str = "en") -> str:
    response = env.client.get(f"/players/{MINE}", headers=KOREAN_WINDOWS if lang == "ko" else {})
    assert response.status_code == 200
    return unescape(response.text)


@pytest.mark.parametrize("man", [False, True], ids=["woman", "man"])
@pytest.mark.parametrize("v2", [False, True], ids=["legacy", "v2"])
def test_sheet_shows_assigned_traits_prompt_words_and_expression_lean(
    portrait: WorkerWebEnv, v2: bool, man: bool
) -> None:
    primary = "wry smile" if v2 else "confident"
    # The secondary v2 choice still carries the high-controversy annotation.
    expression = "smirk" if v2 else primary
    fields = {
        "eye_primary": "aqua",
        "eye_secondary": "amber",
        "iris_effect": "heterochromia",
        "swatch_id": "stylized.10.7",
        "hair_family": "brown",
    }
    saved = save_sheet(portrait, v2=v2, man=man, expression=expression, **(fields if v2 else {}))
    for lang in ("en", "ko"):
        tr = Translator(lang)
        html = page(portrait, lang)
        sheet = sheet_section(html)
        traits, technical = sheet.split('<details class="tech">', 1)
        reason = tr("player.lean_high", attribute=tr("personality_attr.controversy").lower())
        lean = tr("player.lean", reason=reason, expression=tr(f"expression.{primary}"))
        assert f'<span class="lean">{lean}</span>' in html
        assert tr("player.expression_lean", reasons=reason) in traits
        assert f"<dd>{tr(f'expression.{expression}')}</dd>" in traits
        assert f"<dt>{tr('trait.look' if man else 'trait.build')}</dt>" in traits
        if v2:
            for key in ("base_cut", "texture", "eye_primary", "eye_secondary", "iris_effect"):
                assert f"<dt>{tr(f'trait.{key}')}</dt><dd>{saved[key]}</dd>" in traits
            assert "<code>brown hair, streaked hair, honey highlights</code>" in technical
            assert "stylized.10.7" not in html
        else:
            assert f"<dt>{tr('trait.hair_style')}</dt><dd>{saved['hair_style']}</dd>" in traits
        prompt_axis = "base_cut" if v2 else "hair_style"
        assert re.search(
            rf"<th>{re.escape(tr(f'trait.{prompt_axis}'))}</th>\s*<td><code>[^<]+</code>", technical
        )
        assert tr("player.base_seed") in technical and tr("player.version") in technical
        assert_no_sheet_metadata(html)


@pytest.mark.parametrize(
    ("shape", "v2", "man", "at_my_club", "rounded"),
    [
        ("tsurime", True, False, True, True),
        ("jitome", True, False, True, False),
        ("half-closed", True, False, True, False),
        ("tsurime", True, False, False, False),
        ("tsurime", True, True, True, True),
        ("sharp", False, False, True, True),
        (None, False, True, True, False),
    ],
)
def test_round_eyes_on_the_displayed_sheet(
    portrait: WorkerWebEnv,
    config_file: Path,
    shape: str | None,
    v2: bool,
    man: bool,
    at_my_club: bool,
    rounded: bool,
) -> None:
    fields: dict[str, str | bool] = {"eye_shape": shape} if shape is not None else {}
    if v2:
        fields["sanpaku"] = True
    save_sheet(portrait, v2=v2, man=man, **fields)
    with closing(portrait.conn()) as conn:
        set_overrides(conn, {"my_club.round_eyes": 1.0}, config_file)
        conn.execute("UPDATE players SET at_my_club=? WHERE unique_id=?", (at_my_club, MINE))
    sheet = sheet_section(page(portrait))
    traits, technical = sheet.split('<details class="tech">', 1)
    tr = Translator("en")
    eye_shape = tr("trait.eye_shape")
    if shape is None:
        assert f"<dt>{eye_shape}</dt>" not in traits and f"<th>{eye_shape}</th>" not in technical
    else:
        assert f"<dt>{eye_shape}</dt><dd>{'round' if rounded else shape}</dd>" in traits
    assert (tr("player.sheet_tip", percent=100) in traits) == (at_my_club and (not man or v2))
    assert (tr("player.eyes_round") in traits) == rounded
    if v2:
        assert (f"<dt>{tr('trait.sanpaku')}</dt>" in traits) == (not rounded)
    if rounded:
        assert "<code>tsurime</code>" not in technical and "<code>sanpaku</code>" not in technical
        if v2:
            assert "<code>round eyes</code>" in technical


@pytest.mark.parametrize(("v2", "current"), [(False, True), (True, False)])
def test_missing_male_sheet_keeps_parent_leans_without_showing_or_allocating_traits(
    portrait: WorkerWebEnv, config_file: Path, v2: bool, current: bool
) -> None:
    save_sheet(portrait, v2=v2, man=False, eye_shape="tsurime" if v2 else "sharp")
    with closing(portrait.conn()) as conn:
        set_overrides(conn, {"style.player_gender": "male", "my_club.round_eyes": 1.0}, config_file)
        conn.execute("UPDATE images SET gender='man', is_current=? WHERE is_current", (current,))
    html = page(portrait)
    section = sheet_section(html)
    tr = Translator("en")
    assert tr("player.sheet_unavailable") in section
    assert '<dl class="traits">' not in section and tr("player.eyes_round") not in section
    expected = "wry smile" if v2 else "confident"
    assert f'<span class="lean">high controversy → {expected}</span>' in html
    assert portrait.one("SELECT COUNT(*) FROM traits WHERE man_sheet IS NOT NULL") == 0


def test_shot_fields_match_the_axes_used_in_prompts() -> None:
    assert {axis: set(values) for axis, values in SHOT_FIELDS.items()} == {
        "crop": shoot._CROP_WORDS.keys(),
        "gaze": shoot._GAZE_WORDS.keys(),
        "orientation": shoot._ORIENTATION_WORDS.keys(),
        "elevation": shoot._ELEVATION_WORDS.keys(),
    }


def test_generation_details_read_old_current_and_sparse_metadata(portrait: WorkerWebEnv) -> None:
    recorded = json.loads(portrait.one("SELECT render FROM images WHERE is_current"))
    legacy = {
        "kit": "blue home shirt",
        "pose": "folded arms",
        "backdrop": "green wall",
        "shoot": {"style": "training", "season": "spring"},
    }
    varied = {**recorded, **legacy}
    varied["shot"].update(crop="waist", gaze="side", orientation="three_quarter", elevation="above")
    composition = shoot.ResolvedShot(
        crop="upper",
        gaze="side",
        orientation="three_quarter",
        elevation="above",
        gesture="raised_fist",
    )
    resolved = {**varied, "shot": composition.context(), "pose": composition.to_pose().describe()}
    for metadata, shot in (
        (legacy, {}),
        (
            varied,
            {
                "Framing": "Waist up",
                "Gaze": "To the side",
                "Body orientation": "Three-quarter view",
                "Camera height": "Above eye level",
            },
        ),
        (
            resolved,
            {
                "Framing": "Upper body",
                "Gaze": "To the side",
                "Body orientation": "Three-quarter view",
                "Camera height": "Above eye level",
            },
        ),
        (
            {"shot": {"crop": "unknown-crop-code", "extra_key": "extra-value"}, "shoot": {}},
            {"Framing": "unknown"},
        ),
        ({}, {}),
    ):
        with closing(portrait.conn()) as conn:
            conn.execute("UPDATE images SET render=? WHERE is_current", (json.dumps(metadata),))
        html = page(portrait)
        generation = html.split('<details class="gen">', 1)[1].split("</details>", 1)[0]
        assert "seed " in generation and "unknown-crop-code" not in generation
        assert "extra-value" not in generation and "appearance_schema" not in generation
        assert dict(re.findall(r"<dt>([^<]+)</dt>\s*<dd>([^<]+)</dd>", generation)) == shot
        if metadata.get("pose"):
            pose = "raised fist, three quarter" if metadata is resolved else "folded arms"
            for value in (f"pose: {pose}", "backdrop: green wall", "style: training", "spring"):
                assert value in generation


def test_v2_gallery_review_and_live_manager_present_public_portrait_data(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rejected redraw leaves the current manager on the wall and its candidates in Review."""
    manager = staff_member(3401, human=True, name="Studio Manager")
    path = load_settings(defaults_path=config_file).paths.db_path
    with closing(db.connect(path)) as conn:
        settings = set_overrides(
            conn,
            {
                "staff.include_human_manager": True,
                "style.palette_mode": "free",
                "groups.a.candidates": 1,
                "groups.a.detail_size": "off",
            },
            config_file,
        )
        run_sync(conn, snapshot(staff=[manager]), settings, save_file="career.fm")
        career = load_career(conn)
        assert career is not None
        revision = live.manager_revision(conn, career.id)
        tagger = FakeTagger()
        worker = Worker(
            conn,
            settings,
            load_kits(),
            career,
            renderer_factory=FakeRenderer,
            tagger_factory=lambda: tagger,
            fm_check=lambda: False,
        )
        worker.run(JobFilter(my_club_only=True))
        manual.new_picture(conn, career.id, manager.unique_id, settings)
        tagger.default = "sensitive"
        worker.run(JobFilter(my_club_only=True))
        current, rejected = conn.execute(
            "SELECT id, is_current, render FROM images WHERE unique_id=? ORDER BY version",
            (manager.unique_id,),
        ).fetchall()
        assert current["is_current"] and not rejected["is_current"]
        for image in (current, rejected):
            record = json.loads(image["render"])
            assert record["appearance"]["appearance_schema"] == 2
            assert record["appearance"]["palette_mode"] == "free"
            assert record["shot"]["crop"] in {"bust", "upper", "waist"}
        [item] = review_items(conn, career.id)
        assert item["current_id"] == current["id"] and item["image"]["id"] == rejected["id"]
        assert item["image"]["check"]["candidates"]
        assert_no_sheet_metadata(json.dumps(item))
        manager_rev = live.manager_revision(conn, career.id)
        assert manager_rev != revision

    monkeypatch.setattr(live, "STREAM_SECONDS", 0.2)
    monkeypatch.setattr(live, "TICK_SECONDS", 0.05)
    with client_for(config_file, path, token_path=None) as client:
        for route in ("/gallery", "/gallery/part"):
            gallery = client.get(route)
            assert gallery.status_code == 200
            assert f'href="/pictures/{current["id"]}"' in gallery.text
            assert 'data-caption="Studio Manager · v1"' in gallery.text
            assert_no_sheet_metadata(gallery.text)
        review = client.get("/review")
        assert review.status_code == 200
        assert 'data-caption="Studio Manager · Candidate 1"' in review.text
        assert f'data-src="/pictures/{current["id"]}"' in review.text
        assert_no_sheet_metadata(review.text)
        events = client.get("/events")
        assert events.status_code == 200
        assert f"event: manager\ndata: {json.dumps({'rev': manager_rev})}" in events.text
        assert_no_sheet_metadata(events.text)
        studio = client.get("/manager")
        assert studio.status_code == 200
        assert f'data-topic="manager" data-rev="{manager_rev}"' in studio.text
        assert "data-appearance-defaults=" in studio.text
        assert_no_sheet_metadata(studio.text)
