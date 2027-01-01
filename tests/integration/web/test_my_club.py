"""Installed kit packs affect the Old kit query without queuing redraws."""

import json
from pathlib import Path

from factories import MY_CLUB, player, snapshot
from PIL import Image, ImageDraw
from support import game_db
from support.portrait_fixtures import insert_portrait

from kitshot.core.kit_values import estimated_kits
from kitshot.datasource import custom_kits, kits
from kitshot.i18n import Translator
from kitshot.persistence import club_queries
from kitshot.persistence.jobs import load_career
from kitshot.persistence.settings import load_settings
from kitshot.pipeline.sync import run_sync
from kitshot.web.queries import kits as kits_reads


def test_pack_old_kit_lifecycle_and_labels(conn, config_file: Path):
    settings = load_settings(defaults_path=config_file)
    paths = settings.paths
    assert paths.graphics_dir is not None and paths.fm_install_dir is not None
    game_db.install(
        paths.fm_install_dir,
        [
            game_db.Club(MY_CLUB, kits=(game_db.Entry(("FFFFFF", "FFFFFF", "FFFFFF")),)),
        ],
    )
    run_sync(conn, snapshot([player(1001), player(1002)]), settings, save_file="synthetic.fm")
    career = load_career(conn)
    assert career is not None
    conn.execute("UPDATE players SET is_goalkeeper=1 WHERE unique_id=1002")
    base = kits.load_kits(data_dir=paths.data_dir, install_dir=paths.fm_install_dir)

    def store(uid, kit, source):
        conn.execute("UPDATE images SET is_current=0 WHERE unique_id=?", (uid,))
        version = conn.execute(
            "SELECT COALESCE(MAX(version),0)+1 FROM images WHERE unique_id=?", (uid,)
        ).fetchone()[0]
        image_id = insert_portrait(
            conn,
            paths.data_dir,
            {
                "career_id": career.id,
                "unique_id": uid,
                "version": version,
                "master_path": f"test-{uid}-{version}.png",
                "is_current": 1,
            },
            Image.new("RGB", (8, 8)),
        )
        conn.execute(
            "UPDATE images SET render=? WHERE id=?",
            (
                json.dumps(
                    {
                        "kit_source": source,
                        "kit_signature": kit.signature(),
                    }
                ),
                image_id,
            ),
        )

    for uid, keeper in [(1001, False), (1002, True)]:
        store(uid, *base.kit_for(MY_CLUB, keeper))
    conn.execute("DELETE FROM jobs")

    def old():
        ranks = kits_reads.old_kit_ranks(conn, career.id, settings, my_club=True)
        return club_queries.old_kit_uids(conn, career.id, ranks)

    assert old() == []
    graphics = paths.graphics_dir
    graphics.mkdir(parents=True, exist_ok=True)
    (graphics / "config.xml").write_text(
        f'<list><record from="home" to="graphics/pictures/team/{MY_CLUB}/kits/home"/></list>'
    )
    png = graphics / "home.png"

    def make_shirt(colour):
        image = Image.new("RGBA", (128, 128))
        draw = ImageDraw.Draw(image)
        draw.polygon(
            [
                (45, 0),
                (83, 0),
                (110, 12),
                (127, 47),
                (105, 60),
                (99, 47),
                (99, 127),
                (29, 127),
                (29, 47),
                (22, 60),
                (0, 47),
                (17, 12),
            ],
            fill=colour,
        )
        draw.ellipse((48, -13, 80, 18), fill=(0, 0, 0, 0))
        image.save(png)

    make_shirt("red")
    assert old() == [1001]
    strip = kits_reads.managed_club_kit(MY_CLUB, settings)
    assert strip["source"] == "pack"
    assert Translator("en")("club.kit_source.pack") == "2D Kit Pack"
    assert Translator("ko")("club.kit_source.pack") == "2D 유니폼 팩"
    resolved, source = kits_reads.club_kits_with_source(MY_CLUB, settings)
    store(1001, resolved.home, source)
    assert old() == []
    make_shirt("blue")
    assert old() == [1001]
    resolved, source = kits_reads.club_kits_with_source(MY_CLUB, settings)
    store(1001, resolved.home, source)
    assert old() == []
    png.unlink()
    assert old() == [1001]
    make_shirt("blue")
    assert old() == []
    custom = estimated_kits("yellow", None)
    assert custom is not None
    custom_kits.save_custom_kit(paths.data_dir, MY_CLUB, custom)
    assert 1001 in old()
    assert conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 0
