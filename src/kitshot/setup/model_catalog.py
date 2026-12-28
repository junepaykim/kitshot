"""Static model file and revision catalog for Kitshot image, tagger and cutout models.

MODELS lists every file each image model needs, including the tagger and, when supported,
IP-Adapter. Configured role models can share dependencies.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

from kitshot.core.settings_values import CUTOUT_MODEL, IMAGE_MODELS

REVISION = "main"
"""Downloads must populate `refs/main`, which the offline renderer and tagger load."""


@dataclass(frozen=True, slots=True)
class ModelFile:
    repo: str
    filename: str
    size: int
    """Bytes at the commit noted beside the list (Hub API), for consent, free-space checks and
    progress; a later revision may differ a little."""

    revision: str = REVISION
    sha256: str | None = None

    @property
    def label(self) -> str:
        return f"{self.repo}/{self.filename}"


ANIMAGINE = IMAGE_MODELS["animagine"].repo
REALVIS = IMAGE_MODELS["realvis"].repo
ZIMAGE_TURBO = IMAGE_MODELS["zimage_turbo"].repo
ANIMAGINE_COMPACT = "junpyungk/Animagine-XL-4.0-INT8"
ZIMAGE_TURBO_COMPACT = "junpyungk/Z-Image-Turbo-NF4-INT8"
IP_ADAPTER = "h94/IP-Adapter"
TAGGER = "SmilingWolf/wd-eva02-large-tagger-v3"

CUTOUT_FILE = ModelFile(
    "ZhengPeng7/BiRefNet_lite-matting",
    "model.safetensors",
    88_965_896,
    revision="99c33412e3f58e1f33187abdc8c435c645243690",
    sha256="ce8bcfc045e336322c0424a5863dcfb7e9ce8fed0a5fd4d1b2b20adf12d97243",
)
"""Optional MIT-licensed portrait matte, pinned to the architecture in render/_birefnet.py."""

REPOS = {
    ANIMAGINE: "Animagine XL 4.0, the image model",
    ANIMAGINE_COMPACT: "Animagine XL 4.0, compact INT8 model component",
    REALVIS: "RealVisXL V5.0, the image model",
    ZIMAGE_TURBO: "Z-Image-Turbo, the image model",
    ZIMAGE_TURBO_COMPACT: "Z-Image-Turbo, compact NF4 and INT8 model components",
    IP_ADAPTER: "IP-Adapter plus-face, for re-draws that keep the face",
    TAGGER: "WD EVA02 tagger, for the quality check",
    CUTOUT_FILE.repo: "BiRefNet Lite Matting, optional transparent portrait backgrounds",
}
"""Every repository a model can need, in the order they are listed."""


def _files(repo: str, sizes: Mapping[str, int]) -> tuple[ModelFile, ...]:
    return tuple(ModelFile(repo, name, size) for name, size in sizes.items())


ANIMAGINE_FILES = _files(  # main at 2b7c1b39
    ANIMAGINE,
    {
        "model_index.json": 671,
        "scheduler/scheduler_config.json": 613,
        "text_encoder/config.json": 560,
        "text_encoder/model.safetensors": 246_144_152,
        "text_encoder_2/config.json": 570,
        "text_encoder_2/model.safetensors": 1_389_382_176,
        "tokenizer/merges.txt": 524_619,
        "tokenizer/special_tokens_map.json": 472,
        "tokenizer/tokenizer_config.json": 704,
        "tokenizer/vocab.json": 1_059_962,
        "tokenizer_2/merges.txt": 524_619,
        "tokenizer_2/special_tokens_map.json": 460,
        "tokenizer_2/tokenizer_config.json": 855,
        "tokenizer_2/vocab.json": 1_059_962,
        "unet/config.json": 1_772,
        "unet/diffusion_pytorch_model.safetensors": 5_135_149_760,
        "vae/config.json": 782,
        "vae/diffusion_pytorch_model.safetensors": 167_335_342,
    },
)
REALVIS_FILES = _files(  # main at ac93e0dd; the fp16 variant, its own VAE
    REALVIS,
    {
        "model_index.json": 708,
        "scheduler/scheduler_config.json": 526,
        "text_encoder/config.json": 584,
        "text_encoder/model.fp16.safetensors": 246_144_152,
        "text_encoder_2/config.json": 594,
        "text_encoder_2/model.fp16.safetensors": 1_389_382_176,
        "tokenizer/merges.txt": 573_514,
        "tokenizer/special_tokens_map.json": 496,
        "tokenizer/tokenizer_config.json": 734,
        "tokenizer/vocab.json": 1_109_372,
        "tokenizer_2/merges.txt": 573_514,
        "tokenizer_2/special_tokens_map.json": 484,
        "tokenizer_2/tokenizer_config.json": 893,
        "tokenizer_2/vocab.json": 1_109_372,
        "unet/config.json": 1_850,
        "unet/diffusion_pytorch_model.fp16.safetensors": 5_135_149_760,
        "vae/config.json": 807,
        "vae/diffusion_pytorch_model.fp16.safetensors": 167_335_342,
    },
)
ZIMAGE_TURBO_FILES = _files(  # main at f332072a; everything from this one repository
    ZIMAGE_TURBO,
    {
        "model_index.json": 467,
        "scheduler/scheduler_config.json": 173,
        "text_encoder/config.json": 726,
        "text_encoder/model-00001-of-00003.safetensors": 3_957_900_840,
        "text_encoder/model-00002-of-00003.safetensors": 3_987_450_520,
        "text_encoder/model-00003-of-00003.safetensors": 99_630_640,
        "text_encoder/model.safetensors.index.json": 32_819,
        "tokenizer/merges.txt": 1_671_853,
        "tokenizer/tokenizer.json": 11_422_654,
        "tokenizer/tokenizer_config.json": 9_732,
        "tokenizer/vocab.json": 2_776_833,
        "transformer/config.json": 473,
        "transformer/diffusion_pytorch_model-00001-of-00003.safetensors": 9_973_693_184,
        "transformer/diffusion_pytorch_model-00002-of-00003.safetensors": 9_973_714_824,
        "transformer/diffusion_pytorch_model-00003-of-00003.safetensors": 4_672_282_880,
        "transformer/diffusion_pytorch_model.safetensors.index.json": 48_969,
        "vae/config.json": 805,
        "vae/diffusion_pytorch_model.safetensors": 167_666_902,
    },
)
IP_ADAPTER_FILES = _files(  # main at 018e4027
    IP_ADAPTER,
    {
        "sdxl_models/ip-adapter-plus-face_sdxl_vit-h.safetensors": 847_517_512,
        "models/image_encoder/config.json": 560,
        "models/image_encoder/model.safetensors": 2_528_373_448,
    },
)
TAGGER_FILES = _files(  # main at b25b82a0
    TAGGER,
    {
        "config.json": 634,
        "model.safetensors": 1_260_796_004,
        "selected_tags.csv": 308_468,
    },
)

DEFAULT_MODEL = "realvis"
MODELS: dict[str, tuple[ModelFile, ...]] = {
    "zimage_turbo": (*ZIMAGE_TURBO_FILES, *TAGGER_FILES),
    "realvis": (*REALVIS_FILES, *IP_ADAPTER_FILES, *TAGGER_FILES),
    "animagine": (*ANIMAGINE_FILES, *IP_ADAPTER_FILES, *TAGGER_FILES),
}
"""The files each `style.model` loads (sizes from the Hub API, 2026-11-20). Z-Image-Turbo takes
no reference picture, so it needs no IP-Adapter."""


COMPACT_PINS: dict[str, tuple[ModelFile, ...]] = {
    "animagine": (
        ModelFile(
            ANIMAGINE_COMPACT,
            "unet/config.json",
            1_772,
            revision="02dc9506184a300268bff52cbcfddcf131b6e1a2",
            sha256="bc592d0b27ebb7eae3891d714a63b4866e25d18a9086197a0be0db7b2b095ebf",
        ),
        ModelFile(
            ANIMAGINE_COMPACT,
            "unet/manifest.json",
            553_089,
            revision="02dc9506184a300268bff52cbcfddcf131b6e1a2",
            sha256="5dfdc801eefc055ca4c0f84b95069b0c1bd212aa09b613be807c52deb68a1907",
        ),
        ModelFile(
            ANIMAGINE_COMPACT,
            "unet/weights.safetensors",
            2_954_092_840,
            revision="02dc9506184a300268bff52cbcfddcf131b6e1a2",
            sha256="b7e3810b32379e2d5a0cc3d3004fc2d02966ad48c0290dd19107415cb4ec8ecf",
        ),
    ),
    "zimage_turbo": (
        ModelFile(
            ZIMAGE_TURBO_COMPACT,
            "text_encoder/config.json",
            726,
            revision="dec1ea0b368c340a302c0642ef6c585a4adf35f6",
            sha256="8ba006f74fecfaaeb392872a60f4a480e7ec9860153d2e1b769ec81f9a147f8a",
        ),
        ModelFile(
            ZIMAGE_TURBO_COMPACT,
            "text_encoder/manifest.json",
            136_655,
            revision="dec1ea0b368c340a302c0642ef6c585a4adf35f6",
            sha256="c276f975f7f185b1ec89be3d304e98404a1f4c68b0b2304708cc5f9b84c57bce",
        ),
        ModelFile(
            ZIMAGE_TURBO_COMPACT,
            "text_encoder/weights.safetensors",
            4_413_904_760,
            revision="dec1ea0b368c340a302c0642ef6c585a4adf35f6",
            sha256="d0c2b018003d083e6eef3730da10574f172d2b78945acffc0ac3b75eadbeff64",
        ),
        ModelFile(
            ZIMAGE_TURBO_COMPACT,
            "transformer/config.json",
            473,
            revision="dec1ea0b368c340a302c0642ef6c585a4adf35f6",
            sha256="06d49d1ae533f825c4704cc616fc8bc7826e9d449dde292cc7a95163c69af24a",
        ),
        ModelFile(
            ZIMAGE_TURBO_COMPACT,
            "transformer/manifest.json",
            156_280,
            revision="dec1ea0b368c340a302c0642ef6c585a4adf35f6",
            sha256="3630e12ee49d6d7ee95b0bb0d4d468c667727557bb0fcd7460ccf3ab35c90164",
        ),
        ModelFile(
            ZIMAGE_TURBO_COMPACT,
            "transformer/weights.safetensors",
            3_473_599_240,
            revision="dec1ea0b368c340a302c0642ef6c585a4adf35f6",
            sha256="1ab1127c128322ec091af66b977f27dbdc572b9cf51602ecbd4421371ced9ce8",
        ),
    ),
}
COMPACT_COMPONENTS = {
    "zimage_turbo": ("transformer", "text_encoder"),
    "animagine": ("unet",),
}
COMPACT_SOURCE_REVISIONS = {
    "zimage_turbo": "f332072aa78be7aecdf3ee76d5c247082da564a6",
    "animagine": "2b7c1b397761bf5bd3cc42e5b39ec99314a75a96",
}


def compact_files(model: str) -> tuple[ModelFile, ...]:
    """Complete compact variant with the original unmodified dependencies."""
    pins = COMPACT_PINS.get(model)
    if pins is None:
        return ()
    components = COMPACT_COMPONENTS[model]
    expected = {
        f"{component}/{name}"
        for component in components
        for name in ("config.json", "manifest.json", "weights.safetensors")
    }
    legacy = files_for(model)
    if (
        len(pins) != len(expected)
        or {f.filename for f in pins} != expected
        or len({(f.repo, f.revision) for f in pins}) != 1
        or any(
            f.repo in {item.repo for files in MODELS.values() for item in files}
            or f.repo == CUTOUT_FILE.repo
            or f.repo not in REPOS
            or not re.fullmatch(r"[\w.-]+/[\w.-]+", f.repo)
            or not re.fullmatch(r"[0-9a-f]{40}", f.revision)
            or f.size <= 0
            or not re.fullmatch(r"[0-9a-f]{64}", f.sha256 or "")
            for f in pins
        )
    ):
        raise ValueError(f"Invalid compact catalog for {model}")
    return (
        *pins,
        *(
            f
            for f in legacy
            if f.repo != legacy[0].repo or f.filename.split("/")[0] not in components
        ),
    )


def variant_files(model: str) -> tuple[ModelFile, ...]:
    """All possible files, for conservative protection of configured caches."""
    return unique_files((*files_for(model), *compact_files(model)))


def files_for(model: str) -> tuple[ModelFile, ...]:
    """The files the image model `model` (a `style.model` key) needs."""
    if model == CUTOUT_MODEL:
        return (CUTOUT_FILE,)
    try:
        return MODELS[model]
    except KeyError:
        raise ValueError(f"no image model called {model!r}") from None


def unique_files(files: Iterable[ModelFile]) -> tuple[ModelFile, ...]:
    """One descriptor per repository, revision and filename, in first occurrence order."""
    distinct = {}
    for f in files:
        identity = (f.repo, f.revision, f.filename)
        if distinct.setdefault(identity, f) != f:
            raise ValueError(f"conflicting descriptors for {f.label} at {f.revision}")
    return tuple(distinct.values())


def files_for_models(model_keys: Iterable[str]) -> tuple[ModelFile, ...]:
    """The ordered union of the files needed by the named models."""
    return unique_files(f for model in model_keys for f in files_for(model))


def total_size(files: Iterable[ModelFile]) -> int:
    return sum(f.size for f in files)


def missing(files: Iterable[ModelFile], has: Callable[[ModelFile], bool]) -> list[ModelFile]:
    """The files `has` does not find, in the order given. Pure."""
    return [f for f in files if not has(f)]


def gigabytes(n: int) -> str:
    """Bytes for people: "11.6 GB" (decimal, as disks are sold), "640 MB" below one."""
    if n >= 10**9:
        return f"{n / 10**9:.1f} GB"
    return f"{max(n, 0) / 10**6:.0f} MB"
