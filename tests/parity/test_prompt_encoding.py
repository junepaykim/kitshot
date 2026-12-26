# AGENT INVARIANT: Do not weaken or bypass these assertions to make implementation changes pass without explicit user approval.
"""The renderer's cached prompt encoding against the encoding from before the cache, on the
CPU with two tiny randomly initialised CLIP text encoders. Skipped without torch.

Each text is encoded on its own and cached; a pair is padded with the empty text's chunk
afterwards (renderer.pair_embeddings). That must give the very bits that encoding the pair
together gave, or pictures would change.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from encoding_reference import encode_pair_before_cache

from kitshot.core.man_traits import sample_man_sheet
from kitshot.core.prompt import Prompt
from kitshot.core.settings_values import IMAGE_MODELS
from kitshot.core.shoot import DEFAULT_BACKDROP, MEDIA_ROLE
from kitshot.core.style import portrait_prompt
from kitshot.core.traits import sample_sheet
from kitshot.core.wardrobe import dress, staff_shot_for
from kitshot.render.renderer import (
    _aligned_token_chunks,
    _content_ids,
    _encode_text,
    pair_embeddings,
)

BOS, EOS = 997, 998


class Tokenizer:
    """A word-level stand-in for the CLIP tokenizers: one token per word."""

    model_max_length = 77
    bos_token_id = BOS
    eos_token_id = EOS

    def __init__(self, pad: int) -> None:
        self.pad_token_id = pad

    def __call__(self, text: str, add_special_tokens: bool, verbose: bool) -> Any:
        assert not add_special_tokens
        ids = [1 + sum(map(ord, w)) % 990 for w in text.replace(",", " ").split()]
        return SimpleNamespace(input_ids=ids)


def _pipe() -> Any:
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection

    torch.manual_seed(0)
    config = {
        "vocab_size": 1000,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "max_position_embeddings": 77,
        "bos_token_id": BOS,
        "eos_token_id": EOS,
        "pad_token_id": EOS,
    }
    return SimpleNamespace(
        # The SDXL pair: the first pads with its end token, the second with "!" (token 0).
        tokenizer=Tokenizer(pad=EOS),
        text_encoder=CLIPTextModel(CLIPTextConfig(**config)).eval(),
        tokenizer_2=Tokenizer(pad=0),
        text_encoder_2=CLIPTextModelWithProjection(
            CLIPTextConfig(**config, projection_dim=16)
        ).eval(),
    )


def _words(prefix: str, n: int) -> str:
    return ", ".join(f"{prefix}{i}" for i in range(n))


@pytest.mark.parametrize(
    "positive_words,negative_words,chunks",
    [
        (200, 80, 3),  # the positive longer, as usual: the negative is padded
        (60, 160, 3),  # the negative longer: the positive is padded
        (75, 76, 2),  # both at the 75-token edge
        (10, 0, 1),  # an empty negative prompt
    ],
)
def test_cached_texts_give_the_pair_encoding_bit_for_bit(
    positive_words: int, negative_words: int, chunks: int
) -> None:
    pipe = _pipe()
    positive, negative = _words("p", positive_words), _words("n", negative_words)
    with torch.no_grad():
        expected = encode_pair_before_cache(pipe, positive, negative)
        # Encoded separately and in another order, as the cache would hold them.
        empty = _encode_text(pipe, "")
        neg = _encode_text(pipe, negative)
        pos = _encode_text(pipe, positive)
        got = pair_embeddings(pos, neg, empty)
    assert got[4] == expected[4] == chunks
    for name, a, b in zip(("positive", "pooled", "negative", "negative pooled"), got, expected):
        assert a.dtype == b.dtype and a.shape == b.shape, name
        assert torch.equal(a, b), name
    assert got[0].shape == (1, 77 * chunks, 64)  # both encoders' features side by side


def test_a_text_is_kept_with_its_own_chunk_count_in_system_memory() -> None:
    pipe = _pipe()
    with torch.no_grad():
        encoded = _encode_text(pipe, _words("p", 100))
    assert encoded.chunks == 2
    assert encoded.hidden.shape == (1, 154, 64)
    assert encoded.pooled.shape == (1, 16)
    assert encoded.hidden.device.type == encoded.pooled.device.type == "cpu"


def test_tokenizers_that_disagree_on_chunks_are_refused() -> None:
    class Short(Tokenizer):
        model_max_length = 40

    pipe = _pipe()
    pipe.tokenizer_2 = Short(pad=0)  # 38-token chunks against the first one's 75
    with torch.no_grad(), pytest.raises(RuntimeError, match="chunks"):
        _encode_text(pipe, _words("p", 100))


def _embed_expected_parts(pipe: Any, parts: tuple[str, ...]) -> tuple[Any, Any]:
    """Build the known token rows independently of the production splitter."""
    hidden = []
    for tokenizer, encoder in (
        (pipe.tokenizer, pipe.text_encoder),
        (pipe.tokenizer_2, pipe.text_encoder_2),
    ):
        outputs = []
        for part in (*parts, *[""] * (2 - len(parts))):
            ids = tokenizer(part, add_special_tokens=False, verbose=False).input_ids
            row = [BOS, *ids, EOS, *[tokenizer.pad_token_id] * (75 - len(ids))]
            outputs.append(encoder(torch.tensor([row]), output_hidden_states=True))
        hidden.append(torch.cat([out.hidden_states[-2] for out in outputs], dim=1))
    return torch.cat(hidden, dim=-1), outputs[0][0]


@pytest.mark.parametrize(
    "separator,long_first",
    [(",", True), (".", False), ("", True)],
)
def test_paired_encoding_uses_the_planned_rows_and_pools_only_the_first_chunk(
    separator: str, long_first: bool
) -> None:
    class PunctuationTokenizer(Tokenizer):
        def __call__(self, text: str, add_special_tokens: bool, verbose: bool) -> Any:
            text = text.replace(",", " COMMA ").replace(".", " PERIOD ")
            return super().__call__(text, add_special_tokens, verbose)

    pipe = _pipe()
    pipe.tokenizer = PunctuationTokenizer(pad=EOS)
    pipe.tokenizer_2 = PunctuationTokenizer(pad=0)
    first = " ".join(["subject"] * (69 if separator else 75)) + separator
    second = "wearing a light blue soccer uniform in subtle portrait lighting"
    parts = [(first, second), ("cropped torso",)]
    if not long_first:
        parts.reverse()

    texts = [" ".join(prompt_parts) for prompt_parts in parts]
    with torch.no_grad():
        expected_positive, expected_positive_pool = _embed_expected_parts(pipe, parts[0])
        expected_negative, expected_negative_pool = _embed_expected_parts(pipe, parts[1])
        encoded = [_encode_text(pipe, text) for text in texts]
        empty = _encode_text(pipe, "")
        positive, positive_pool, negative, negative_pool, count = pair_embeddings(*encoded, empty)

    assert [text.chunks for text in encoded] == [len(prompt_parts) for prompt_parts in parts]
    assert positive.shape == negative.shape == (1, 154, 64)
    assert count == 2
    assert torch.equal(positive, expected_positive)
    assert torch.equal(negative, expected_negative)
    assert torch.equal(positive_pool, expected_positive_pool)
    assert torch.equal(negative_pool, expected_negative_pool)


def _agent_prompt(
    model: str, gender: str, framing: str, prop: str = "portfolio", face_realism: str = "standard"
) -> Prompt:
    sheet = sample_sheet("agent encoding", 25, 1, fm_skin_tone=16)
    man = sample_man_sheet("agent encoding", 25, 1, fm_skin_tone=16) if gender == "man" else None
    outfit = dress(None, "agent", "double-breasted suit", prop, tone="charcoal")
    shot = staff_shot_for(outfit, sheet.base_seed, 1, framing=framing, role=MEDIA_ROLE, model=model)
    prompt = portrait_prompt(
        model,
        gender,
        sheet=sheet,
        man=man,
        wording="W10",
        age=55,
        wear=outfit,
        pose=shot,
        backdrop=DEFAULT_BACKDROP,
        framing=framing,
        face_realism=face_realism,
    )
    assert prompt is not None
    return prompt


@pytest.mark.parametrize("model", ["realvis", "animagine"])
@pytest.mark.parametrize("gender", ["man", "woman"])
@pytest.mark.parametrize("framing", ["face", "varied"])
def test_agent_prompt_encoding_gives_the_pair_bit_for_bit(
    model: str, gender: str, framing: str
) -> None:
    pipe = _pipe()
    prompt = _agent_prompt(model, gender, framing)
    with torch.no_grad():
        expected = encode_pair_before_cache(pipe, prompt.positive, prompt.negative)
        pos, neg, empty = (
            _encode_text(pipe, text) for text in (prompt.positive, prompt.negative, "")
        )
        actual = pair_embeddings(pos, neg, empty)
    for got, ref in zip(actual, expected, strict=True):
        if isinstance(ref, int):
            assert got == ref
        else:
            assert torch.equal(got, ref)


@pytest.mark.parametrize(
    ("model", "face_realism"),
    [("realvis", "standard"), ("realvis", "realistic"), ("animagine", "standard")],
)
def test_agent_sdxl_first_chunk_with_cached_clip(model: str, face_realism: str) -> None:
    hub = pytest.importorskip("huggingface_hub")
    repo = IMAGE_MODELS[model].repo
    tokenizers = []
    for folder in ("tokenizer", "tokenizer_2"):
        config = hub.try_to_load_from_cache(repo, f"{folder}/tokenizer_config.json")
        if not isinstance(config, str):
            pytest.skip(f"{model} {folder} is unavailable in the local Hugging Face cache")
        tokenizers.append(
            transformers.CLIPTokenizer.from_pretrained(
                str(Path(config).parent), local_files_only=True
            )
        )
    pipe = SimpleNamespace(tokenizer=tokenizers[0], tokenizer_2=tokenizers[1])
    for gender in ("man", "woman"):
        for framing in ("face", "varied"):
            for prop in ("smartphone", "wristwatch", "portfolio"):
                prompt = _agent_prompt(model, gender, framing, prop, face_realism)
                negative_chunks = _aligned_token_chunks(pipe, prompt.negative)
                positive_chunks = _aligned_token_chunks(pipe, prompt.positive)
                if model == "realvis":
                    safety_marker = "sportswear"
                    if framing == "face":
                        positive_marker = "fully clothed"
                    elif prop == "portfolio":
                        positive_marker = (
                            "portfolio case against his chest."
                            if gender == "man"
                            else "portfolio case against her chest."
                        )
                    elif prop == "smartphone":
                        positive_marker = "smartphone at chest height."
                    else:
                        positive_marker = "wristwatch is clearly visible at chest height."
                else:
                    safety_marker = "nude"
                    positive_marker = (
                        "sports talent agent"
                        if framing == "face"
                        else {
                            "smartphone": "smartphone",
                            "wristwatch": "wristwatch",
                            "portfolio": "leather portfolio",
                        }[prop]
                    )
                safety_prefix, marker, _ = prompt.negative.partition(safety_marker)
                assert marker
                safety_prefix += marker
                positive_prefix, marker, _ = prompt.positive.partition(positive_marker)
                assert marker
                positive_prefix += marker
                for tokenizer, negative, positive in zip(
                    tokenizers, negative_chunks, positive_chunks, strict=True
                ):
                    required = _content_ids(tokenizer, safety_prefix)
                    assert negative[0][: len(required)] == required, (
                        model,
                        gender,
                        framing,
                        safety_prefix,
                    )
                    assert len(negative) <= 2
                    required = _content_ids(tokenizer, positive_prefix)
                    assert positive[0][: len(required)] == required, (
                        model,
                        gender,
                        framing,
                        positive_prefix,
                    )
                    assert all(len(chunk) <= 75 for chunk in (*negative, *positive))


def test_realism_photo_clothing_stays_in_actual_first_clip_chunk() -> None:
    from huggingface_hub import try_to_load_from_cache

    from kitshot.core.face_structure import resolve_face_realism
    from kitshot.core.kit_values import PATTERNS, Kit
    from kitshot.core.man_traits import sample_man_sheet
    from kitshot.core.settings_values import IMAGE_MODELS, MyClubSettings
    from kitshot.core.shoot import DEFAULT_BACKDROP, LOOKS, KitLook, ResolvedShot
    from kitshot.core.style import portrait_prompt
    from kitshot.core.traits import BANNABLE, sample_sheet
    from kitshot.core.wardrobe import ROLES, dress
    from kitshot.render.renderer import _aligned_token_chunks, _content_ids

    tokenizers = []
    for folder in ("tokenizer", "tokenizer_2"):
        config = try_to_load_from_cache(
            IMAGE_MODELS["realvis"].repo, f"{folder}/tokenizer_config.json"
        )
        if not isinstance(config, str):
            pytest.skip(f"RealVisXL {folder} is unavailable in the local Hugging Face cache")
        tokenizers.append(
            transformers.CLIPTokenizer.from_pretrained(
                str(Path(config).parent), local_files_only=True
            )
        )
    pipe = SimpleNamespace(tokenizer=tokenizers[0], tokenizer_2=tokenizers[1])
    seed = next(
        seed
        for seed in range(100)
        if resolve_face_realism(seed, mode="realistic", appearance_schema=2, photo=True).archetype
        == "round face"
    )
    sheet = replace(
        sample_sheet("realism", 1, 1, fm_skin_tone=17, palette_mode="faithful"), base_seed=seed
    )
    man = replace(
        sample_man_sheet("realism", 1, 1, fm_skin_tone=17, palette_mode="faithful"),
        base_seed=seed,
        look="afro-latin",
    )

    kits = [
        Kit(("claret", "navy", "sky")[:colours], pattern, trim="navy", shorts="navy")
        for pattern, (_, colours) in PATTERNS.items()
    ]
    # Three two-word shirt colours, a collar, keeper gloves, shorts and an extra
    # exhaust the clothing vocabulary faster than only the plain match kit.
    patterned = kits[1]
    keeper = replace(patterned, goalkeeper=True, gloves="navy")
    wears = [
        *kits,
        *(KitLook(kit, look, "armband") for kit, look in product((patterned, keeper), LOOKS)),
        *(KitLook(kit, "open jacket", "armband") for kit in kits),
        *(
            KitLook(replace(kit, goalkeeper=True, gloves="navy"), "open jacket", "armband")
            for kit in kits
        ),
        *(
            dress(patterned, role, look, prop, press_pass=role == "journalist")
            for role, bank in ROLES.items()
            for look, prop in product(bank.looks, bank.props)
        ),
    ]
    over = []
    for gender, crop, wear in product(("man", "woman"), ("face", "upper", "waist"), wears):
        shot = ResolvedShot(crop)
        prompt = portrait_prompt(
            "realvis",
            gender,
            sheet=sheet,
            man=man,
            wording="W02",
            age=17,
            wear=wear,
            pose="",
            backdrop=DEFAULT_BACKDROP,
            shot=shot,
            face_realism="realistic",
            my_club=MyClubSettings(frozenset(BANNABLE)),
        )
        assert prompt is not None
        prefix, end, _ = prompt.positive.partition("fully clothed. ")
        assert end
        cloth = prefix + end.rstrip()
        chunks = _aligned_token_chunks(pipe, prompt.positive)
        for tok, encoded in zip(tokenizers, chunks, strict=True):
            expected = _content_ids(tok, cloth)
            if len(expected) > 75 or encoded[0][: len(expected)] != expected:
                over.append((gender, crop, wear, len(expected), len(encoded[0]), cloth))
    assert not over, over[:5]
