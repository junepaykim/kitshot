"""Synthetic GPU cases and resource lifetimes. Model construction stays lazy."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kitshot.core.job_records import JobFilter
from kitshot.core.kit_values import Kit
from kitshot.core.man_traits import sample_man_sheet
from kitshot.core.settings_values import PictureSettings, StyleSettings
from kitshot.core.shoot import shoot_for
from kitshot.core.style import portrait_prompt, shoot_hair
from kitshot.core.traits import sample_sheet
from kitshot.persistence.settings import Paths, Settings

if TYPE_CHECKING:
    from kitshot.pipeline.worker import RunSummary, Worker

MODELS = ("animagine", "realvis", "zimage_turbo")
UID = 1001  # a player of my club: group A
MINE = JobFilter(groups=frozenset({"a"}), my_club_only=True)


def man_case(model: str, age: int, unique_id: int = 1) -> tuple[Any, Any, Any]:
    """Preserve the realistic models' distinct seeded kits and shot selection."""
    zimage = model == "zimage_turbo"
    career = "gpu-test-zimage" if zimage else "gpu-test-realvis"
    sheet = sample_sheet(career, unique_id, 1)
    man = sample_man_sheet(career, unique_id, 1, nation=38 if zimage else 776)
    kit = (
        Kit(shirt=("orange",), trim="black", shorts="black")
        if zimage
        else Kit(shirt=("claret", "sky"), pattern="sleeves", shorts="white")
    )
    shoot = shoot_for(
        kit,
        shoot_hair(sheet, man, age),
        sheet.base_seed,
        1,
        age=age,
        framing="face" if zimage else None,
        model=model if zimage else None,
    )
    prompt = portrait_prompt(
        model,
        "man",
        sheet=sheet,
        man=man,
        wording="W07",
        age=age,
        wear=shoot.wear,
        pose=shoot.pose,
        backdrop=shoot.backdrop,
        shot=shoot.shot,
    )
    assert prompt is not None
    return man, shoot.wear, prompt


def men_check(tagger: Any, image: Any, age: int, case: tuple[Any, Any, Any]) -> Any:
    from kitshot.render import quality_checks as qc

    man, wear, _ = case
    tags = tagger([image])[0]
    result = qc.check(tags, qc.man_expectation(man, age, wear), qc.head_top(image))
    one_man = {
        "rating": tags.rating,
        **{t: round(tags.p(t), 3) for t in ("1boy", "solo", "1girl", "realistic")},
    }
    print("  check:", result.to_json(tags) | {"tags": None}, one_man)
    return result


def difference(a: Any, b: Any) -> float:
    from PIL import ImageChops, ImageStat

    return max(ImageStat.Stat(ImageChops.difference(a.convert("RGB"), b.convert("RGB"))).mean)


def model_pair(factory: Callable[[], Any]) -> Iterator[tuple[Any, Any]]:
    from kitshot.render.tagger import Eva02Tagger

    renderer = factory()
    tagger = None
    try:
        tagger = Eva02Tagger()
        yield renderer, tagger
        print("memory:", renderer.memory())
    finally:
        try:
            renderer.close()
        finally:
            if tagger is not None:
                tagger.close()


def tagger_resource() -> Iterator[Any]:
    from kitshot.render.tagger import Eva02Tagger

    tagger = Eva02Tagger()
    try:
        yield tagger
    finally:
        tagger.close()


def loaded_model(model: str) -> Iterator[tuple[str, Any]]:
    from kitshot.platform.memory import release_free_memory
    from kitshot.runtime.dependencies import default_renderer

    renderer = default_renderer(model)
    try:
        yield model, renderer
        print(f"\n{model} memory:", renderer.memory())
    finally:
        try:
            renderer.close()
        finally:
            release_free_memory()


def job_settings(
    conn: sqlite3.Connection,
    settings: Settings,
    tmp_path: Path,
    model: str,
    gender: str,
    aspect: str,
) -> Settings:
    from factories import player, snapshot

    from kitshot.pipeline.sync import run_sync

    s = replace(
        settings,
        paths=Paths(
            fm_user_dir=tmp_path / "fm",
            data_dir=tmp_path / "data",
            fm_install_dir=tmp_path / "fm-install",
        ),
        style=StyleSettings(model=model, player_gender="male" if gender == "man" else "female"),
        picture=PictureSettings(aspect=aspect),
    )
    run_sync(conn, snapshot([player(UID, name="Test Player", age=27)]), s, save_file="career.fm")
    return s


def worker(
    conn: sqlite3.Connection, settings: Settings, model: str, renderer: Any, tagger: Any
) -> Worker:
    from kitshot.datasource.kits import load_kits
    from kitshot.persistence.jobs import load_career
    from kitshot.pipeline.worker import Worker

    def built(key: str) -> Any:
        assert key == model
        return renderer

    career = load_career(conn)
    assert career is not None
    return Worker(
        conn,
        settings,
        load_kits(),
        career,
        renderer_factory=built,
        tagger_factory=lambda: tagger,
        fm_check=lambda: False,
        log=print,
    )


def run_one(w: Worker) -> tuple[RunSummary, sqlite3.Row]:
    summary = w.run(MINE)
    assert not summary.failed, [o.message for o in summary.failed]
    assert [o.job.unique_id for o in summary.done] == [UID]
    image = w.conn.execute(
        "SELECT * FROM images WHERE unique_id = ? AND is_current = 1", (UID,)
    ).fetchone()
    assert image is not None
    return summary, image
