"""Offline integration of installed 2D shirts with portrait kit sources."""

from pathlib import Path
from unittest.mock import Mock

from fakes import FakeRenderer, FakeTagger
from PIL import Image, ImageDraw
from support import game_db

from kitshot.core.kit_values import estimated_kits
from kitshot.core.settings_values import Paths
from kitshot.core.shoot import DEFAULT_BACKDROP
from kitshot.core.style import portrait_prompt
from kitshot.core.traits import sample_sheet
from kitshot.core.zimage_kit import directional_kit, shirt_sentence
from kitshot.datasource import custom_kits, kit_pack_reader, kits
from kitshot.pipeline.cards import card_spec
from kitshot.runtime.worker_service import WorkerService


def _synthetic_shirt(path: Path, *, body: str = "#c02030") -> None:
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
        fill=body,
    )
    draw.line((31, 22, 96, 124), fill="#173b9e", width=14)
    draw.polygon([(48, 0), (80, 0), (64, 22)], fill=(0, 0, 0, 0))
    image.save(path)


def test_pack_precedence_cache_prompt_and_corrupt_fallback(tmp_path, monkeypatch, caplog):
    club, other = 987654321, 987654322
    graphics = tmp_path / "fm" / "graphics"
    graphics.mkdir(parents=True)
    data, install = tmp_path / "data", tmp_path / "install"
    game_db.install(
        install,
        [
            game_db.Club(club, kits=(game_db.Entry(("FFFFFF", "FFFFFF", "FFFFFF")),)),
        ],
    )
    (graphics / "config.xml").write_text(
        f'<list><record from="home" to="graphics/pictures/team/{club}/kits/home"/>'
        f'<record from="other" to="graphics/pictures/team/{other}/kits/home"/></list>'
    )
    home = graphics / "home.png"
    _synthetic_shirt(home)
    _synthetic_shirt(graphics / "other.png")
    arguments = {"data_dir": data, "install_dir": install, "graphics_dir": graphics}
    base = kits.load_kits(data_dir=data, install_dir=install)
    extract = Mock(wraps=kit_pack_reader.extract_pack_shirt)
    monkeypatch.setattr(kit_pack_reader, "extract_pack_shirt", extract)
    resolved, source = kits.load_club_kit(club, **arguments)
    assert source == "pack" and resolved.home.pattern == "sash"
    assert directional_kit(resolved.home)
    assert "diagonal sash" in shirt_sentence(resolved.home)
    sheet = sample_sheet("synthetic", 771, 1, palette_mode="faithful")
    for model in ("zimage_turbo", "realvis", "animagine"):
        prompt = portrait_prompt(
            model,
            "woman",
            sheet=sheet,
            man=None,
            wording="W07",
            age=27,
            wear=resolved.home,
            pose="",
            backdrop=DEFAULT_BACKDROP,
        )
        assert prompt is not None and "diagonal sash" in prompt.positive
        if model == "zimage_turbo":
            assert not prompt.negative and "fully clothed" in prompt.positive
    assert resolved.goalkeeper == base.kit_for(club, True)[0]
    assert extract.call_count == 1
    assert kits.load_club_kit(club, **arguments) == (resolved, source)
    assert extract.call_count == 1
    table = kits.load_kits(**arguments)
    assert table.kit_for(club, False) == (resolved.home, "pack")
    assert table.kit_for(club, True) == base.kit_for(club, True)
    assert extract.call_count == 2
    assert card_spec("Player", club, table) == card_spec("Player", club, base)
    assert kits.club_kit_ranks({club, other}, **arguments) == {club: 2, other: 2}

    custom = estimated_kits("green", "white")
    assert custom is not None
    custom_kits.save_custom_kit(data, club, custom)
    assert kits.load_club_kit(club, **arguments) == (custom, "custom")
    custom_kits.remove_custom_kit(data, club)
    home.write_bytes(b"corrupt PNG")
    assert kits.load_club_kit(club, **arguments)[1] == "game"
    assert "Unrecognized external kit PNG" in caplog.text
    assert kits.current_kits(data, install, graphics).kit_for(club, False) == base.kit_for(
        club, False
    )

    # The configured home shirt is also below the pack, while its keeper remains intact.
    table_path = tmp_path / "kits.toml"
    table_path.write_text(
        "[fallback.home]\nshirt=['white']\nshorts='black'\n"
        "[fallback.goalkeeper]\nshirt=['green']\n"
        f"[clubs.{club}.home]\nshirt=['yellow']\nshorts='black'\n"
        f"[clubs.{club}.goalkeeper]\nshirt=['purple']\n"
    )
    monkeypatch.setattr(kits, "KITS_PATH", table_path)
    _synthetic_shirt(home)
    resolved, source = kits.load_club_kit(club, **arguments)
    assert source == "pack"
    assert resolved.goalkeeper.shirt == ("purple",)
    assert kits.load_kits(**arguments).kit_for(club, True)[1] == "table"
    home.unlink()
    assert kits.load_club_kit(club, **arguments)[1] == "table"


def test_worker_refreshes_pack_on_interval_without_per_image_scan(tmp_path, monkeypatch):
    paths = Paths(tmp_path / "fm", tmp_path / "data", None)
    graphics = paths.graphics_dir
    assert graphics is not None
    graphics.mkdir(parents=True)
    club = 987654321
    (graphics / "config.xml").write_text(
        f'<list><record from="home" to="graphics/pictures/team/{club}/kits/home"/></list>'
    )
    home = graphics / "home.png"
    _synthetic_shirt(home)
    clock = Mock(return_value=0.0)
    service = WorkerService(
        paths.db_path,
        renderer_factory=FakeRenderer,
        tagger_factory=FakeTagger,
        clock=clock,
    )
    scan = Mock(wraps=kits.load_pack_kits)
    monkeypatch.setattr(kits, "load_pack_kits", scan)
    original = service._kits_for(paths)
    assert original.kit_for(club, False)[1] == "pack"
    _synthetic_shirt(home, body="#008a40")
    assert service._kits_for(paths) is original
    assert scan.call_count == 1
    clock.return_value = 31.0
    updated = service._kits_for(paths)
    assert updated.kit_for(club, False)[1] == "pack"
    assert original.signature_for(club, False) != updated.signature_for(club, False)
    assert original.kit_for(club, True) == updated.kit_for(club, True)
    assert scan.call_count == 2
    home.unlink()
    clock.return_value = 62.0
    assert service._kits_for(paths).kit_for(club, False)[1] == "fallback"
    assert scan.call_count == 3


def test_pack_two_tone_geometry_survives_cache_and_updates(tmp_path):
    club = 987654321
    graphics = tmp_path / "fm" / "graphics"
    graphics.mkdir(parents=True)
    data = tmp_path / "data"
    (graphics / "config.xml").write_text(
        f'<list><record from="home" to="graphics/pictures/team/{club}/kits/home"/></list>'
    )
    home = graphics / "home.png"
    _synthetic_shirt(home)
    with Image.open(home) as image:
        alpha = image.getchannel("A")
    arguments = {"data_dir": data, "install_dir": None, "graphics_dir": graphics}

    def write_shirt(panel):
        image = Image.new("RGBA", alpha.size, "#c02030")
        ImageDraw.Draw(image).rectangle(panel, fill="#173b9e")
        image.putalpha(alpha)
        image.save(home)

    write_shirt((0, 77, 127, 127))
    horizontal, source = kits.load_club_kit(club, **arguments)
    assert source == "pack"
    assert horizontal.home.pack_shirt.two_tone_region == "top"
    assert "split horizontally" in shirt_sentence(horizontal.home)
    assert not directional_kit(horizontal.home)
    assert kits.load_club_kit(club, **arguments) == (horizontal, source)

    write_shirt((67, 0, 127, 127))
    vertical, source = kits.load_club_kit(club, **arguments)
    assert source == "pack"
    assert vertical.home.pack_shirt.two_tone_region == "left"
    assert "split vertically" in shirt_sentence(vertical.home)
    assert directional_kit(vertical.home)
    assert horizontal.home.signature() != vertical.home.signature()
    assert horizontal.goalkeeper == vertical.goalkeeper
