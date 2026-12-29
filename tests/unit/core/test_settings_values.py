"""Portrait model capabilities and defaults used by policy code."""

from pathlib import Path

import pytest

from kitshot.core.presets import QUALITY, quality_values
from kitshot.core.settings_values import (
    FACE_REALISM_MODES,
    IMAGE_MODELS,
    MODEL_CHOICES,
    PALETTE_MODES,
    PROMPT_DIALECTS,
    ROLE_MODEL_CHOICES,
    ImageModel,
    MediaSettings,
    Paths,
    StyleSettings,
)


def test_registered_model_capabilities() -> None:
    assert {
        key: (model.dialect, model.photo, model.reference, model.negative)
        for key, model in IMAGE_MODELS.items()
    } == {
        "realvis": ("sentences", True, True, True),
        "zimage_turbo": ("sentences", True, False, False),
        "animagine": ("tags", False, True, True),
    }
    assert {model.dialect for model in IMAGE_MODELS.values()} == set(PROMPT_DIALECTS)


def test_an_illustration_model_can_take_sentences() -> None:
    imagine = ImageModel(
        "Imagine XL",
        "fixture/imagine-xl",
        dialect="sentences",
        photo=False,
        reference=True,
        negative=True,
    )
    assert imagine.dialect == "sentences" and not imagine.photo


def test_image_model_rejects_an_unknown_dialect() -> None:
    with pytest.raises(ValueError, match="unknown prompt dialect 'tokens'"):
        ImageModel(
            "Test", "fixture/test", photo=False, reference=True, negative=True, dialect="tokens"
        )


def test_image_model_requires_a_dialect() -> None:
    with pytest.raises(TypeError, match="keyword-only argument: 'dialect'"):
        ImageModel("Test", "fixture/test", photo=False, reference=True, negative=True)


def test_default_style_uses_faithful_appearance() -> None:
    assert StyleSettings("realvis").palette_mode == "faithful"
    assert PALETTE_MODES == ("faithful", "stylized", "free")


def test_agent_default_and_non_club_media_model() -> None:
    assert MediaSettings(True, True).agents is True
    assert MediaSettings(True, True, agents=False).agents is False
    style = StyleSettings("animagine", staff_model="realvis", journalist_model="zimage_turbo")
    for role in ("agent", "intermediary"):
        assert style.model_for(staff=False, media_role=role) == "zimage_turbo"


def test_default_style_uses_realistic_facial_diversity() -> None:
    assert StyleSettings("realvis").face_realism == "realistic"
    assert FACE_REALISM_MODES == ("realistic", "standard")


@pytest.mark.parametrize("name", ("high", "medium", "low", "low_6gb"))
def test_quality_values_require_exclusive_zimage_selection(name: str) -> None:
    expected = QUALITY[name] | ({"groups.a.detail_size": "smaller"} if name == "high" else {})
    assert quality_values(name, models=("zimage_turbo",)) == expected
    for models in ((), ("realvis",), ("animagine",), ("zimage_turbo", "realvis")):
        assert quality_values(name, models=models) == QUALITY[name]
    assert QUALITY["high"]["groups.a.detail_size"] == "x1.5"


def test_initial_zimage_speed_matches_three_candidates_and_one_detail_pass() -> None:
    seconds = 3 * (10.27 + 16.125) / 2 + (9.68 + 15.266) / 2
    assert IMAGE_MODELS["zimage_turbo"].speed == round(seconds / 24, 1)
    assert IMAGE_MODELS["animagine"].speed == 1.0
    assert IMAGE_MODELS["realvis"].speed == 1.1


def test_model_selector_order_keeps_persisted_keys() -> None:
    assert tuple(IMAGE_MODELS) == MODEL_CHOICES == ("zimage_turbo", "realvis", "animagine")
    assert ROLE_MODEL_CHOICES == ("same", *MODEL_CHOICES)


def test_searched_save_dirs_tracks_existing_cloud_folders(tmp_path: Path) -> None:
    local = tmp_path / "fm"
    cloud = tmp_path / "cloud"
    paths = Paths(local, tmp_path / "data", None, fm_cloud_dir=cloud)
    assert paths.searched_save_dirs == (local / "games",)
    steam = cloud / "cloud" / "games"
    epic = cloud / "epic_cloud" / "games"
    epic.mkdir(parents=True)
    steam.parent.mkdir(parents=True)
    steam.touch()
    assert paths.searched_save_dirs == (local / "games", epic)
    steam.unlink()
    steam.mkdir()
    assert paths.searched_save_dirs == (local / "games", steam, epic)
    assert Paths(None, tmp_path / "data", None, fm_cloud_dir=cloud).searched_save_dirs == ()
    assert Paths(local, tmp_path / "data", None).searched_save_dirs == (local / "games",)
