"""Portrait model capabilities and defaults used by policy code."""

import pytest

from kitshot.core.settings_values import (
    FACE_REALISM_MODES,
    IMAGE_MODELS,
    PALETTE_MODES,
    PROMPT_DIALECTS,
    ImageModel,
    MediaSettings,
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
