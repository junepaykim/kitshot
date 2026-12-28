"""GPU rendering and its small CPU-testable interfaces; models load only on use."""

from __future__ import annotations

import contextlib
import gc
import re
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from string import punctuation
from typing import TYPE_CHECKING, Any, Protocol

from kitshot.core.prompt import Prompt
from kitshot.core.settings_values import IMAGE_MODELS
from kitshot.platform.memory import release_free_memory
from kitshot.render import gpu
from kitshot.render import quality_checks as qc
from kitshot.render.gpu import DenoiserOffload, is_fatal, on_gpu
from kitshot.render.prompt_cache import EmbeddingCache
from kitshot.render.prompt_cache import prepare as prepare_texts
from kitshot.render.rocm_diagnostics import applied

if TYPE_CHECKING:
    from pathlib import Path

    from PIL.Image import Image

    from kitshot.render.sdxl_attention import SdxlRocmAttention

MODEL_REPO = IMAGE_MODELS["animagine"].repo
WIDTH, HEIGHT = 896, 1152
"""The 3:4 render size: Animagine's portrait size nearest 3:4 (its model card lists 896x1152),
about SDXL's native million pixels. The master is cropped to exactly 3:4 (864x1152). A square
picture renders at 1024x1024 (`picture.aspect`, settings_values.RENDER_SIZES; Phase 16g)."""
STEPS = 28
CFG = 5.5
SAMPLER = "euler_a"

DETAIL_STRENGTH = 0.35

REALVIS_REPO = IMAGE_MODELS["realvis"].repo


@dataclass(frozen=True, slots=True)
class SdxlModel:
    """One SDXL checkpoint and how it is sampled. Every model draws at WIDTH x HEIGHT in fp16,
    with the fp16-fix VAE (its own copy), INT8 UNet blocks and 75-token prompt chunks."""

    repo: str
    steps: int
    cfg: float
    sampler: str
    """A key of `_SCHEDULERS`, recorded with each picture."""
    variant: str | None = None
    """"fp16": the repository's `*.fp16.safetensors` files, for one that also has fp32 ones."""
    vae_upcast_off: bool = False
    """The repository's VAE holds the fp16-fix weights but its config asks diffusers to decode
    in fp32 (`force_upcast`), which more than doubles the decode's memory."""
    vae_tile: int | None = None
    """The VAE's tile size in pixels when tiling is on; None: the repository's `sample_size`.
    A config saying 1024 decodes a 896x1152 picture in tiles barely smaller than itself."""
    detail_strength: float = DETAIL_STRENGTH


ANIMAGINE = SdxlModel(MODEL_REPO, STEPS, CFG, SAMPLER)
REALVIS = SdxlModel(
    REALVIS_REPO,
    steps=30,
    cfg=5.0,
    sampler="dpmpp_2m_sde_karras",
    variant="fp16",
    vae_upcast_off=True,
    vae_tile=512,
)
"""RealVisXL V5.0, benchmarked in the `realistic` bake-off:
docs/research/graphics-and-models.md#bake-off-realistic-2026-11-19.
Its card recommends DPM++ SDE Karras at 30+ steps, which needs torchsde;
DPM++ 2M SDE Karras is the nearest built-in sampler.
Its VAE is byte-identical to Animagine's fp16-fix VAE, so it decodes in fp16 too, and in tiles
Animagine's size, 512 pixels (Phase 15i: its config's 1024 left the low preset 0.9 GiB above
Animagine's)."""

_SCHEDULERS: dict[str, tuple[str, dict[str, Any]]] = {
    "euler_a": ("EulerAncestralDiscreteScheduler", {}),
    "dpmpp_2m_sde_karras": (
        "DPMSolverMultistepScheduler",
        {"use_karras_sigmas": True, "algorithm_type": "sde-dpmsolver++"},
    ),
}


def _scheduler(sampler: str, config: Any) -> Any:
    """A new scheduler for `sampler`, from the repository's scheduler config."""
    import diffusers

    name, options = _SCHEDULERS[sampler]
    return getattr(diffusers, name).from_config(config, **options)


IPA_REPO = "h94/IP-Adapter"
IPA_SUBFOLDER = "sdxl_models"
IPA_WEIGHT = "ip-adapter-plus-face_sdxl_vit-h.safetensors"
IPA_ENCODER = "models/image_encoder"


@dataclass(frozen=True, slots=True)
class Reference:
    """The player's existing picture, as a reference for a re-draw that keeps the sheet."""

    key: str
    """Names the picture and crop, so the renderer embeds it once per job."""
    image: Image
    """The crop of the existing picture's face."""
    scale: float
    """The adapter's strength (`reference.scale`)."""


class Renderer(Protocol):
    model: str

    def render(
        self,
        prompt: Prompt,
        seed: int,
        reference: Reference | None = None,
        *,
        size: tuple[int, int] = (WIDTH, HEIGHT),
    ) -> Image:
        """A picture `size` (width, height) pixels: 896x1152 for 3:4, 1024x1024 for 1:1."""
        ...

    def detail(
        self,
        image: Image,
        prompt: Prompt,
        seed: int,
        reference: Reference | None = None,
        *,
        size: tuple[int, int],
    ) -> Image:
        """The picture upscaled to `size` (width, height) and re-drawn lightly."""
        ...

    def settings(self) -> dict[str, Any]: ...


class Tagger(Protocol):
    name: str

    def __call__(self, images: Sequence[Image]) -> list[qc.TagResult]: ...


_PUNCTUATION = re.compile(r"[,.]")
_SENTENCE_END = re.compile(r"""[!?]*["'”’)\]}]*(?:\s|$)""")
_ABBREVIATION = re.compile(r"(?i)\b(?:(?:[a-z]\.)+[a-z]|mr|mrs|ms|mx|dr|prof|sr|jr|st|vs)$")


def _content_ids(tokenizer: Any, text: str) -> list[int]:
    # The tokenizer's "longer than 77 tokens" warning is expected here.
    return tokenizer(text, add_special_tokens=False, verbose=False).input_ids


def _token_names(tokenizer: Any, ids: list[int]) -> list[str] | None:
    convert = getattr(tokenizer, "convert_ids_to_tokens", None)
    if convert is None:
        return None
    # Slow CLIP's second tokenizer treats the "!" pad token specially in the
    # content. It can move the end-of-word marker to the preceding punctuation
    # without changing the fragments or positions that the two encoders see.
    names = []
    for name in convert(ids):
        fragment = name.removesuffix("</w>")
        names.append(fragment if not fragment.strip(punctuation) else name)
    return names


def _separator_cuts(
    tokenizer: Any, text: str, ids: list[int], names: list[str] | None
) -> tuple[set[int], set[int]]:
    """Token cuts before and after commas and sentence-ending periods."""
    marks = list(_PUNCTUATION.finditer(text))
    separators = [
        mark.group() == ","
        or (
            _SENTENCE_END.match(text, mark.end()) is not None
            and _ABBREVIATION.search(text, 0, mark.start()) is None
        )
        for mark in marks
    ]
    if not any(separators):
        return set(), set()

    if names is not None:
        # CLIP's byte encoding leaves ASCII punctuation intact. There can be several
        # marks in one token or a punctuation run can straddle several tokens. Match
        # the marks from the source since CLIP drops the whitespace after a period.
        token_marks = [
            (char, index) for index, name in enumerate(names) for char in name if char in ",."
        ]
        if [char for char, _ in token_marks] == [mark.group() for mark in marks]:
            tokens = {index for (_, index), usable in zip(token_marks, separators) if usable}
            return tokens, {index + 1 for index in tokens}

    # Normalization may have changed the punctuation or the tokenizer may omit token
    # names. Only accept source cuts whose two sides reconstruct the original IDs.
    before, after = set(), set()
    for mark, usable in zip(marks, separators):
        if usable:
            for offset, cuts in ((mark.start(), before), (mark.end(), after)):
                prefix = _content_ids(tokenizer, text[:offset])
                if ids[: len(prefix)] == prefix and ids[len(prefix) :] == _content_ids(
                    tokenizer, text[offset:]
                ):
                    cuts.add(len(prefix))
    return before, after


def _chunk_ends(tokenizer: Any, text: str, ids: list[int], names: list[str] | None) -> list[int]:
    capacity = tokenizer.model_max_length - 2
    if capacity < 1:
        raise RuntimeError("the SDXL tokenizer has no capacity for content in its chunks")
    size = len(ids)
    if size <= capacity:
        return [size]

    before, after = _separator_cuts(tokenizer, text, ids, names)
    remaining = (size - 1) // capacity
    ends = []
    start = 0
    while remaining:
        end = start + capacity
        if end not in before and end not in after:
            # Leave just enough room for the remaining content without adding a chunk.
            earliest = max(start + 1, size - remaining * capacity)
            end = max((cut for cut in after if earliest <= cut <= end), default=end)
        ends.append(end)
        start = end
        remaining -= 1
    return [*ends, size]


def _slice_chunks(ids: list[int], ends: list[int]) -> list[list[int]]:
    return [ids[start:end] for start, end in zip([0, *ends[:-1]], ends, strict=True)]


def _token_chunks(tokenizer: Any, text: str) -> list[list[int]]:
    ids = _content_ids(tokenizer, text)
    return _slice_chunks(ids, _chunk_ends(tokenizer, text, ids, _token_names(tokenizer, ids)))


def _aligned_token_chunks(pipe: Any, text: str) -> tuple[list[list[int]], list[list[int]]]:
    first, second = pipe.tokenizer, pipe.tokenizer_2
    ids_1, ids_2 = _content_ids(first, text), _content_ids(second, text)
    names_1, names_2 = _token_names(first, ids_1), _token_names(second, ids_2)
    layout_1, layout_2 = (
        (ids_1, ids_2) if names_1 is None or names_2 is None else (names_1, names_2)
    )
    if first.model_max_length != second.model_max_length or layout_1 != layout_2:
        raise RuntimeError(
            "the SDXL tokenizers have incompatible layouts for aligned prompt chunks"
        )
    ends = _chunk_ends(first, text, ids_1, names_1)
    return _slice_chunks(ids_1, ends), _slice_chunks(ids_2, ends)


@dataclass(frozen=True, slots=True)
class TextEmbedding:
    """One prompt text through both text encoders, kept in system memory (fp16)."""

    hidden: Any
    """[1, 77 * chunks, 2048]: each chunk's penultimate layer, both encoders side by side."""
    pooled: Any
    """[1, 1280]: the second encoder's pooled output of the first chunk."""
    chunks: int


def _encode_text(pipe: Any, text: str) -> TextEmbedding:
    """SDXL prompt embedding without the 77-token cut-off, copied to system memory.

    Encode aligned chunks of up to 75 content tokens through both encoders. Embeddings
    do not depend on the paired text. `pair_embeddings` pads the shorter prompt
    with empty-text chunks afterwards.
    """
    import torch

    first, second = _aligned_token_chunks(pipe, text)
    per_encoder = []
    pooled = None
    for tok, enc, chunks in (
        (pipe.tokenizer, pipe.text_encoder, first),
        (pipe.tokenizer_2, pipe.text_encoder_2, second),
    ):
        hidden = []
        for k, chunk in enumerate(chunks):
            row = [tok.bos_token_id, *chunk, tok.eos_token_id]
            row += [tok.pad_token_id] * (tok.model_max_length - len(row))
            out = enc(torch.tensor([row], device=enc.device), output_hidden_states=True)
            hidden.append(out.hidden_states[-2])
            if enc is pipe.text_encoder_2 and k == 0:
                pooled = out[0]
        per_encoder.append(torch.cat(hidden, dim=1))
    return TextEmbedding(torch.cat(per_encoder, dim=-1).cpu(), pooled.cpu(), len(first))


def pair_embeddings(
    positive: TextEmbedding, negative: TextEmbedding, empty: TextEmbedding
) -> tuple[Any, Any, Any, Any, int]:
    """A positive and a negative prompt as the pipeline takes them, with their chunk count.

    Pad both to the same chunk count using `empty` (start, end and padding tokens).
    This is bit-identical to encoding each text with the pair's chunk count.
    """
    import torch

    n = max(positive.chunks, negative.chunks)

    def padded(text: TextEmbedding) -> Any:
        return torch.cat([text.hidden, *[empty.hidden] * (n - text.chunks)], dim=1)

    return padded(positive), positive.pooled, padded(negative), negative.pooled, n


def collect_freed(torch: Any, *, after_oom: str | None = None) -> None:
    """Return unused GPU and heap memory. During OOM backoff, propagate a fatal fault
    before retrying. During final cleanup, preserve the original exception."""
    for release in (gc.collect, lambda: torch.cuda.empty_cache(), release_free_memory):
        try:
            release()
        except Exception as exc:
            if after_oom is not None and is_fatal(exc):
                exc.add_note(f"Original batch OOM: {after_oom}")
                raise


INT8_SCOPE = "transformer_blocks"
"""The UNet's Linear layers stored as INT8: the 700 in its transformer blocks (attention and
feed-forward), 4.1 of its 4.8 GiB in fp16."""

TEXT_CACHE_SIZE = 128
"""Prompt texts whose embeddings the renderer keeps in system memory (`prompt_cache`). One
75-token chunk is 77 x 2048 fp16 values, 0.3 MiB; with the usual two or three chunks per text
the full cache holds 80 to 120 MiB."""


def load_animagine_unet_int8(directory: Path, device: str = "cuda") -> tuple[Any, int]:
    """Load a compact Animagine UNet directly from its local component directory."""
    gpu.prepare_environment()
    from accelerate import init_empty_weights
    from diffusers import UNet2DConditionModel

    from kitshot.render.quantise import Int8Linear
    from kitshot.render.quantized_weights import ANIMAGINE_UNET, load_component, read_json

    with init_empty_weights():
        model = UNet2DConditionModel.from_config(read_json(directory / "config.json"))
    model = load_component(model, ANIMAGINE_UNET, directory, device=device)
    # PyTorch linear dispatch can depend on parameter flags even during inference.
    # Match legacy UNet parameters while keeping quantized Linear layers frozen.
    for module in model.modules():
        if not isinstance(module, Int8Linear):
            for parameter in module.parameters(recurse=False):
                parameter.requires_grad_(True)
    return model, ANIMAGINE_UNET.layer_count


class SdxlRenderer:
    """An SDXL model (`SdxlModel`) in fp16 with the fp16-fix VAE; no compile warm-up.

    Optional fp16 accumulation and INT8 transformer weights change pictures slightly;
    disabling both gives the fp16 baseline. INT8 weights are rebuilt per layer. Where the
    text encoders are between encoding sessions does not change output.

    `prepare` batches upcoming prompts into one GPU visit. Up to TEXT_CACHE_SIZE texts
    stay cached in CPU memory; unprepared prompts are encoded on first use. Cached and
    uncached paths supply identical embeddings to the pipeline.

    With `release_text_encoders` (the default), the text encoders are not kept at all: each
    trip loads them from disk straight onto the card and lets go of them afterwards, so only
    the embeddings stay in system memory while pictures are drawn (user, 2026-11-24). Off,
    they wait in system memory (`offload_text_encoders`) or on the card.
    """

    def __init__(
        self,
        spec: SdxlModel,
        *,
        detail_strength: float | None = None,
        fp16_accumulation: bool = True,
        int8_weights: bool = True,
        offload_text_encoders: bool = True,
        release_text_encoders: bool = True,
        compact_components: dict[str, Path] | None = None,
    ) -> None:
        gpu.prepare_environment()
        import torch
        from diffusers import StableDiffusionXLImg2ImgPipeline, StableDiffusionXLPipeline

        from kitshot.render.rocm_attention import current_policy

        self._torch = torch
        self.spec = spec
        self.model = spec.repo
        self.fp16_accumulation = fp16_accumulation
        variant = {"variant": spec.variant} if spec.variant else {}
        self._load_options: dict[str, Any] = {
            "dtype": torch.float16,
            "use_safetensors": True,
            "local_files_only": True,
            **variant,
        }
        """How the checkpoint's parts are read, the same for a trip's text encoders."""
        self.release_text_encoders = release_text_encoders and offload_text_encoders
        if compact_components is None and spec == ANIMAGINE and int8_weights:
            from kitshot.setup.models import compact_components as selected_components

            compact_components = selected_components("animagine")
        compact_parts = {}
        self.int8_layers = 0
        if compact_components:
            if spec != ANIMAGINE or not int8_weights or set(compact_components) != {"unet"}:
                raise ValueError("Incompatible compact SDXL components")
            unet, self.int8_layers = load_animagine_unet_int8(compact_components["unet"])
            compact_parts["unet"] = unet
        released = {"text_encoder": None, "text_encoder_2": None}
        pipe = StableDiffusionXLPipeline.from_pretrained(
            spec.repo,
            **self._load_options,
            **compact_parts,
            **(released if self.release_text_encoders else {}),
        )
        if spec.vae_upcast_off:
            pipe.vae.register_to_config(force_upcast=False)
        if spec.vae_tile is not None:
            pipe.vae.tile_sample_min_size = spec.vae_tile
            pipe.vae.tile_latent_min_size = spec.vae_tile // 8
        if int8_weights and not compact_parts:
            from kitshot.render.quantise import quantise_linears

            # Layer by layer straight onto the GPU, before the rest of the model follows.
            self.int8_layers = quantise_linears(pipe.unet, INT8_SCOPE, "cuda")
        base_scheduler = pipe.scheduler.config
        pipe.scheduler = _scheduler(spec.sampler, base_scheduler)
        self.offload_text_encoders = offload_text_encoders
        if offload_text_encoders:
            # The text encoders stay in system memory. diffusers 0.42 reports a split
            # pipeline's device as that of its GPU components, so it still runs on the GPU.
            pipe.unet.to("cuda")
            pipe.vae.to("cuda")
        else:
            pipe.to("cuda")
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe
        self._rocm_attention: SdxlRocmAttention | None = None
        policy = current_policy()
        if policy is not None:
            from kitshot.render.sdxl_attention import SdxlRocmAttention

            self._rocm_attention = SdxlRocmAttention(pipe, policy)
        # diffusers 0.42's from_pipe casts the shared UNet to float32 without an explicit
        # dtype, doubling its weights and spilling into system RAM. Reuse fp16 components,
        # with a scheduler of its own: a multistep scheduler keeps state between steps.
        self.img2img = StableDiffusionXLImg2ImgPipeline(
            **{**pipe.components, "scheduler": _scheduler(spec.sampler, base_scheduler)}
        )
        self.img2img.set_progress_bar_config(disable=True)
        if pipe.unet.dtype != torch.float16 or pipe.vae.dtype != torch.float16:
            raise RuntimeError(f"model not in float16: unet {pipe.unet.dtype}")
        self.detail_strength = spec.detail_strength if detail_strength is None else detail_strength
        self.vae_tiling = False
        self._detail_vae_tiling = gpu.windows_rocm()
        self.unet_cpu_offload = False
        self._denoiser_offload = DenoiserOffload()
        self.sdxl_late_cfg_skip = True
        self._texts: EmbeddingCache[TextEmbedding] = EmbeddingCache(TEXT_CACHE_SIZE)
        # The current job's prompt on the GPU, so its renders do not copy it again.
        self._embeds: dict[tuple[str, str], tuple[Any, ...]] = {}
        # The IP-Adapter, loaded at the first reference: (its attention processors, its image
        # projection), the UNet's own processors, and whether the adapter is switched in.
        self._adapter: tuple[dict[str, Any], Any] | None = None
        self._plain_processors: dict[str, Any] = {}
        self._adapter_on = False
        self._reference_embeds: dict[str, Any] = {}

    @staticmethod
    def _texts_of(prompts: Iterable[Prompt]) -> list[str]:
        # The empty text pads the shorter prompt of a pair (pair_embeddings).
        return ["", *(t for p in prompts for t in (p.positive, p.negative))]

    @contextmanager
    def _encoders_on_gpu(self) -> Iterator[None]:
        """The text encoders on the card for one trip, as `pipe.text_encoder` and
        `pipe.text_encoder_2`. Released ones are read from disk for it and let go of after."""
        pipe = self.pipe
        with (
            self._torch.no_grad(),
            self._denoiser_offload.on_cpu(pipe.unet, enabled=self.unet_cpu_offload),
        ):
            if not self.release_text_encoders:
                with on_gpu(
                    pipe.text_encoder, pipe.text_encoder_2, enabled=self.offload_text_encoders
                ):
                    yield
                return
            try:
                pipe.text_encoder, pipe.text_encoder_2 = self._load_text_encoders()
                yield
            finally:
                pipe.text_encoder = pipe.text_encoder_2 = None
                collect_freed(self._torch)

    def _load_text_encoders(self) -> tuple[Any, Any]:
        """Both text encoders read from disk as the whole checkpoint is read, so they are the
        same to the bit, and moved onto the card. Only they load: the pipeline's other parts
        are passed in or left out."""
        from diffusers import StableDiffusionXLPipeline

        pipe = self.pipe
        part = StableDiffusionXLPipeline.from_pretrained(
            self.spec.repo,
            unet=None,
            vae=None,
            tokenizer=pipe.tokenizer,
            tokenizer_2=pipe.tokenizer_2,
            scheduler=pipe.scheduler,
            **self._load_options,
        )
        return part.text_encoder.to("cuda"), part.text_encoder_2.to("cuda")

    def prepare(self, prompts: Iterable[Prompt]) -> int:
        """Encode every text of these prompts not cached yet, in one trip of the text encoders.

        The first stage of drawing (`prompt_cache`): the worker passes the next jobs' prompts,
        so their renders and detail passes need no trip of their own. Returns how many texts
        were encoded; with 0 the encoders did not move.
        """
        count = prepare_texts(
            self._texts,
            self._texts_of(prompts),
            lambda text: _encode_text(self.pipe, text),
            self._encoders_on_gpu,
        )
        self._denoiser_offload.restore()
        return count

    def encoded(self, prompt: Prompt) -> bool:
        """Whether the prompt is cached, so drawing it moves no text encoder."""
        return not self._texts.missing(self._texts_of([prompt]))

    def _embeddings(self, prompt: Prompt) -> tuple[Any, ...]:
        """The prompt's embeddings on the GPU, from the cache; encoded first if not there."""
        key = (prompt.positive, prompt.negative)
        if key not in self._embeds:
            self.prepare([prompt])
            positive, negative, empty = (self._texts.get(t) for t in (*key, ""))
            *tensors, n = pair_embeddings(positive, negative, empty)
            on_card = tuple(t.to("cuda") for t in tensors)
            self._embeds = {key: (*on_card, n)}
        return self._embeds[key]

    def prompt_chunks(self, prompt: Prompt) -> int:
        """How many aligned chunks the prompt is encoded in; needs no encoder."""
        return max(
            len(_aligned_token_chunks(self.pipe, text)[0])
            for text in (prompt.positive, prompt.negative)
        )

    def _load_adapter(self) -> None:
        """Load IP-Adapter into the shared UNet; the detail pipeline shares it too.

        The image encoder (ViT-H, 1.3 GB) is needed once per job, to embed the reference, so
        it waits in system memory in between: with it on the card, a detail pass reached
        12.9 GiB of the 16 GB that Windows also uses. The offloading comparison is in
        docs/research/graphics-and-models.md#faster-inference--offloading-inference-2026-11-11.
        """
        unet = self.pipe.unet
        plain_processors = dict(unet.attn_processors)
        projection = unet.encoder_hid_proj
        projection_type = unet.config.encoder_hid_dim_type
        image_encoder = self.pipe.image_encoder
        feature_extractor = self.pipe.feature_extractor
        try:
            if self._rocm_attention is not None:
                self._rocm_attention.prepare_adapter_load(unet)
            self.pipe.load_ip_adapter(
                IPA_REPO,
                subfolder=IPA_SUBFOLDER,
                weight_name=IPA_WEIGHT,
                image_encoder_folder=IPA_ENCODER,
                local_files_only=True,
            )
            self.pipe.image_encoder.to("cpu")
            if self._rocm_attention is not None:
                self._rocm_attention.install_adapter(unet, plain_processors)
            adapter = (dict(unet.attn_processors), unet.encoder_hid_proj)
        except Exception:
            # The projection contributes its own processors. Restore it first so the
            # processor names match, and drop any encoder registered by the failed load.
            unet.encoder_hid_proj = projection
            unet.config.encoder_hid_dim_type = projection_type
            unet.set_attn_processor(plain_processors)
            self.pipe.image_encoder = image_encoder
            self.pipe.feature_extractor = feature_extractor
            raise
        self._adapter = adapter
        self._plain_processors = plain_processors
        self._adapter_on = True

    def _switch_adapter(self, on: bool) -> None:
        """Switch the loaded adapter in or out of the UNet without reloading it.

        Out, the UNet is exactly the plain model again, so pictures drawn without a
        reference are the same as before the adapter was loaded. This is what diffusers'
        `unload_ip_adapter` does, minus dropping the weights.
        """
        if self._adapter is None or on == self._adapter_on:
            return
        unet = self.pipe.unet
        processors, projection = self._adapter
        # The plus adapter's image projection has attention layers of its own, counted among
        # the UNet's: attach or detach it before the processors are swapped. And
        # set_attn_processor takes the processors out of the dict it is given: pass a copy.
        unet.encoder_hid_proj = projection if on else None
        unet.config.encoder_hid_dim_type = "ip_image_proj" if on else None
        unet.set_attn_processor(dict(processors if on else self._plain_processors))
        self._adapter_on = on

    def _conditioning(self, reference: Reference | None) -> dict[str, Any]:
        """Extra pipeline arguments for a reference picture; switches the adapter in or out."""
        if reference is None:
            self._switch_adapter(False)
            return {}
        if self._adapter is None:
            self._load_adapter()
        self._switch_adapter(True)
        self.pipe.set_ip_adapter_scale(reference.scale)
        if reference.key not in self._reference_embeds:
            with self._torch.no_grad(), on_gpu(self.pipe.image_encoder):
                embeds = self.pipe.prepare_ip_adapter_image_embeds(
                    ip_adapter_image=reference.image.convert("RGB"),
                    ip_adapter_image_embeds=None,
                    device=self._torch.device("cuda"),
                    num_images_per_prompt=1,
                    do_classifier_free_guidance=True,
                )
            self._reference_embeds = {reference.key: embeds}
        return {"ip_adapter_image_embeds": self._reference_embeds[reference.key]}

    def set_unet_cpu_offload(self, on: bool) -> None:
        """Move the shared UNet to CPU only while encoding previously unseen prompt text."""
        self.unet_cpu_offload = on

    def set_sdxl_late_cfg_skip(self, on: bool) -> None:
        self.sdxl_late_cfg_skip = on

    def set_vae_tiling(self, on: bool) -> None:
        """Encode and decode in tiles and one picture at a time (`render.vae_tiling`): less
        graphics memory on a small card, a little slower. The worker sets it before each job
        from the settings, so a change applies to the next picture."""
        self._set_vae_tiling(on)
        if self._rocm_attention is not None:
            applied(
                renderer="SDXL",
                slicing=self._rocm_attention.slicing,
                base_tiling=self.vae_tiling,
                detail_tiling=self._effective_detail_vae_tiling(),
            )

    def _set_vae_tiling(self, on: bool) -> None:
        if on == self.vae_tiling:
            return
        vae = self.pipe.vae
        if on:
            vae.enable_tiling()
            vae.enable_slicing()
        else:
            vae.disable_tiling()
            vae.disable_slicing()
        self.vae_tiling = on

    def _effective_detail_vae_tiling(self) -> bool:
        return self.vae_tiling or self._detail_vae_tiling

    @contextmanager
    def _detail_tiling(self) -> Iterator[None]:
        """Bound VAE encode and decode memory during the Windows ROCm detail pass."""
        before = self.vae_tiling
        self._set_vae_tiling(self._effective_detail_vae_tiling())
        try:
            yield
        finally:
            self._set_vae_tiling(before)

    @contextmanager
    def _fp16_accumulation(self) -> Iterator[None]:
        """Let fp16 matmuls accumulate in fp16 while the pipeline runs.

        GeForce cards run fp16 tensor cores at half rate when they accumulate in fp32,
        PyTorch's default: one UNet call goes from 184 to 145 ms, and the noise prediction
        moves less than bf16 would move it (run `inference`, scripts/spikes/inference_test.py and
        docs/research/graphics-and-models.md#faster-inference--offloading-inference-2026-11-11).
        The flag is process-wide, so it is set only around the pipeline: the text encoders, the
        IP-Adapter image encoder and the tagger keep fp32 accumulation. With
        `fp16_accumulation` off or on a HIP build, keep the backend's default.
        """
        if not self.fp16_accumulation or getattr(self._torch.version, "hip", None):
            yield
            return
        matmul = self._torch.backends.cuda.matmul
        before = matmul.allow_fp16_accumulation
        matmul.allow_fp16_accumulation = True
        try:
            yield
        finally:
            matmul.allow_fp16_accumulation = before

    @contextmanager
    def _cfg_schedule(self, reference: Reference | None) -> Iterator[dict[str, Any]]:
        """Use positive conditioning alone for the last floor(N/4) UNet evaluations.

        Diffusers sets num_timesteps after shortening the detail schedule for strength.
        Its step-end callback changes the *next* evaluation.
        """
        if not self.sdxl_late_cfg_skip:
            yield {}
            return

        def positive_reference(_projection: Any, args: tuple[Any, ...]) -> tuple[list[Any]]:
            # The SDXL callbacks expose text conditioning only. The UNet passes the
            # prepared [negative, positive] image batches to the IP-Adapter projection
            # on every step. Slice its input without changing the saved reference.
            return ([emb.chunk(2)[1] for emb in args[0]],)

        with contextlib.ExitStack() as cleanup:

            def on_step_end(
                pipe: Any, step: int, _timestep: Any, tensors: dict[str, Any]
            ) -> dict[str, Any]:
                tail = pipe.num_timesteps // 4
                if (
                    tail
                    and step + 1 == pipe.num_timesteps - tail
                    and pipe.do_classifier_free_guidance
                ):
                    cleanup.callback(setattr, pipe, "_guidance_scale", pipe.guidance_scale)
                    pipe._guidance_scale = 1.0
                    if reference is not None:
                        projection = pipe.unet.encoder_hid_proj
                        cleanup.enter_context(
                            projection.register_forward_pre_hook(positive_reference)
                        )
                    return {name: value.chunk(2)[1] for name, value in tensors.items()}
                return tensors

            yield {
                "callback_on_step_end": on_step_end,
                "callback_on_step_end_tensor_inputs": [
                    "prompt_embeds",
                    "add_text_embeds",
                    "add_time_ids",
                ],
            }

    def _draw(
        self,
        pipe: Any,
        prompt: Prompt,
        seed: int,
        reference: Reference | None,
        **kwargs: Any,
    ) -> Image:
        pe, pp, ne, npool, _ = self._embeddings(prompt)
        extra = self._conditioning(reference)
        generator = self._torch.Generator("cuda").manual_seed(seed)
        with self._torch.no_grad(), self._fp16_accumulation(), self._cfg_schedule(reference) as cfg:
            return pipe(
                prompt_embeds=pe,
                pooled_prompt_embeds=pp,
                negative_prompt_embeds=ne,
                negative_pooled_prompt_embeds=npool,
                num_inference_steps=self.spec.steps,
                guidance_scale=self.spec.cfg,
                generator=generator,
                **extra,
                **cfg,
                **kwargs,
            ).images[0]

    def render(
        self,
        prompt: Prompt,
        seed: int,
        reference: Reference | None = None,
        *,
        size: tuple[int, int] = (WIDTH, HEIGHT),
    ) -> Image:
        return self._draw(self.pipe, prompt, seed, reference, width=size[0], height=size[1])

    def detail(
        self,
        image: Image,
        prompt: Prompt,
        seed: int,
        reference: Reference | None = None,
        *,
        size: tuple[int, int],
    ) -> Image:
        """Upscale to `size` (width, height; multiples of 64) and re-draw lightly, with the
        same prompt, seed and reference."""
        from PIL import Image as PILImage

        width, height = size
        if width % 64 or height % 64:
            raise ValueError(f"the detail size must be multiples of 64, got {width}x{height}")
        big = image.resize((width, height), PILImage.Resampling.LANCZOS)
        with self._detail_tiling():
            return self._draw(
                self.img2img, prompt, seed, reference, image=big, strength=self.detail_strength
            )

    def settings(self) -> dict[str, Any]:
        spec = self.spec
        return {
            "width": WIDTH,
            "height": HEIGHT,
            "steps": spec.steps,
            "cfg": spec.cfg,
            "sdxl_late_cfg_skip": self.sdxl_late_cfg_skip,
            "sampler": spec.sampler,
            "dtype": "float16",
            "matmul_accumulation": "float16" if self.fp16_accumulation else "float32",
            "unet_weights": (
                f"int8 per output channel in {self.int8_layers} {INT8_SCOPE} Linear layers,"
                " rebuilt in float16 per call"
                if self.int8_layers
                else "float16"
            ),
            "vae": (
                f"{spec.repo}/vae (fp16-fix{', force_upcast off' if spec.vae_upcast_off else ''}"
                f"{f', {spec.vae_tile}-pixel tiles' if spec.vae_tile else ''})"
            ),
            "vae_tiling": self.vae_tiling,
            "unet_cpu_offload": self.unet_cpu_offload,
            "prompt_encoding": "75-token chunks",
        }

    def detail_settings(self) -> dict[str, Any]:
        return {
            "strength": self.detail_strength,
            "steps": self.spec.steps,
            "vae_tiling": self._effective_detail_vae_tiling(),
        }

    def reference_settings(self) -> dict[str, Any]:
        return {
            "adapter": f"{IPA_REPO}/{IPA_SUBFOLDER}/{IPA_WEIGHT}",
            "image_encoder": f"{IPA_REPO}/{IPA_ENCODER}",
        }

    def close(self) -> None:
        """Free the GPU memory the model holds. Never raises: after a CUDA fault even
        `empty_cache` fails, and the references are dropped all the same."""
        self.pipe = self.img2img = self._denoiser_offload = None
        self._texts.clear()
        self._embeds = {}
        self._adapter = self._rocm_attention = None
        self._plain_processors = {}
        self._reference_embeds = {}
        gc.collect()
        with contextlib.suppress(Exception):
            self._torch.cuda.empty_cache()

    def memory(self) -> dict[str, float]:
        cuda = self._torch.cuda
        return {
            "peak_allocated_gib": round(cuda.max_memory_allocated() / 2**30, 2),
            "peak_reserved_gib": round(cuda.max_memory_reserved() / 2**30, 2),
        }


class AnimagineRenderer(SdxlRenderer):
    """Animagine XL 4.0 Opt with its fp16-fix VAE: the anime model."""

    def __init__(
        self,
        detail_strength: float = DETAIL_STRENGTH,
        *,
        fp16_accumulation: bool = True,
        int8_weights: bool = True,
        offload_text_encoders: bool = True,
        release_text_encoders: bool = True,
        compact_components: dict[str, Path] | None = None,
    ) -> None:
        super().__init__(
            ANIMAGINE,
            detail_strength=detail_strength,
            fp16_accumulation=fp16_accumulation,
            int8_weights=int8_weights,
            offload_text_encoders=offload_text_encoders,
            release_text_encoders=release_text_encoders,
            compact_components=compact_components,
        )
