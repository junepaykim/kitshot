"""SDXL chunk boundaries and lossless token alignment without model weights."""

from __future__ import annotations

import json
import re
from itertools import chain
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from kitshot.core import man_prompt, woman_photo
from kitshot.core.kit_values import Kit
from kitshot.core.man_traits import sample_man_sheet
from kitshot.core.prompt import Prompt
from kitshot.core.shoot import Backdrop, Pose
from kitshot.core.traits import sample_sheet
from kitshot.render.renderer import _aligned_token_chunks, _token_chunks


class _WordTokenizer:
    model_max_length = 77

    def __init__(self, id_offset: int = 0) -> None:
        self._names = {}
        self._ids = {}
        self._id_offset = id_offset

    def __call__(self, text: str, *, add_special_tokens: bool, verbose: bool) -> Any:
        assert not add_special_tokens and not verbose
        parts = re.findall(r"\w+|[^\w\s]", text)
        for part in parts:
            if part not in self._ids:
                token_id = self._id_offset + len(self._ids)
                self._ids[part] = token_id
                self._names[token_id] = part
        return SimpleNamespace(input_ids=[self._ids[part] for part in parts])

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return [self._names[i] for i in ids]


def _words(size: int) -> str:
    return " ".join(["word"] * size)


def _ids(tokenizer: Any, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False, verbose=False).input_ids


def _assert_layout(tokenizer: Any, text: str, chunks: list[list[int]], lengths: list[int]) -> None:
    ids = _ids(tokenizer, text)
    assert list(chain.from_iterable(chunks)) == ids
    assert [len(chunk) for chunk in chunks] == lengths
    capacity = tokenizer.model_max_length - 2
    assert len(chunks) == max(1, (len(ids) + capacity - 1) // capacity)
    assert all(len(chunk) <= capacity for chunk in chunks)


@pytest.mark.parametrize(
    "length",
    [0, 1, 74, 75, 76, 149, 150, 151, 226],
)
def test_separator_free_inputs_keep_legacy_cuts(length: int) -> None:
    tokenizer = _WordTokenizer()
    text = _words(length)
    ids = _ids(tokenizer, text)
    chunks = _token_chunks(tokenizer, text)
    legacy = [ids[i : i + 75] for i in range(0, length, 75)] or [[]]
    assert chunks == legacy
    _assert_layout(tokenizer, text, chunks, [len(chunk) for chunk in legacy])


@pytest.mark.parametrize("separator", [",", "."])
@pytest.mark.parametrize(
    "length,separator_at,chunks",
    [
        (74, 70, [74]),
        (75, 70, [75]),
        (76, 70, [70, 6]),
        (149, 74, [74, 75]),
        (150, 74, [75, 75]),
        (151, 74, [74, 75, 2]),
        (149, 147, [75, 74]),
        (150, 147, [75, 75]),
        (151, 147, [75, 72, 4]),
        (151, 150, [75, 75, 1]),
        (152, 151, [75, 75, 2]),
    ],
)
def test_punctuation_at_chunk_count_thresholds(
    separator: str, length: int, separator_at: int, chunks: list[int]
) -> None:
    tokenizer = _WordTokenizer()
    text = f"{_words(separator_at - 1)}{separator} {_words(length - separator_at)}"
    assert len(_ids(tokenizer, text)) == length
    _assert_layout(tokenizer, text, _token_chunks(tokenizer, text), chunks)


@pytest.mark.parametrize("separator", [",", "."])
@pytest.mark.parametrize("prefix_length", [74, 75])
def test_keeps_existing_cut_immediately_before_or_after_separator(
    separator: str, prefix_length: int
) -> None:
    tokenizer = _WordTokenizer()
    text = f"{_words(prefix_length)}{separator} soccer uniform"
    _assert_layout(tokenizer, text, _token_chunks(tokenizer, text), [75, prefix_length - 72])


@pytest.mark.parametrize("separator", [",", "."])
def test_uses_last_feasible_separator_and_keeps_it(separator: str) -> None:
    tokenizer = _WordTokenizer()
    prefix = f"{_words(49)}, {_words(19)}{separator}"
    next_phrase = "wearing a soccer uniform in a training ground"
    text = f"{prefix} {next_phrase}, portrait lighting"
    chunks = _token_chunks(tokenizer, text)
    assert chunks == [_ids(tokenizer, prefix), _ids(tokenizer, f"{next_phrase}, portrait lighting")]
    _assert_layout(tokenizer, text, chunks, [70, 11])


def test_treats_a_period_as_a_separator_only_at_the_end_of_a_sentence() -> None:
    tokenizer = _WordTokenizer()
    # A cut next to the second decimal period would otherwise be preserved. The earlier
    # sentence end is followed by a closing quote.
    prefix = f'{_words(65)}."'
    suffix = f"About 1.25 vs. 3.50 in the U.S. {_words(3)}"
    text = f"{prefix} {suffix}"
    chunks = _token_chunks(tokenizer, text)
    assert chunks == [_ids(tokenizer, f"{_words(65)}."), _ids(tokenizer, f'" {suffix}')]
    _assert_layout(tokenizer, text, chunks, [66, 19])


def test_a_separator_cannot_add_a_chunk_to_hold_an_oversized_span() -> None:
    tokenizer = _WordTokenizer()
    text = f"{_words(40)}, {_words(109)}"
    _assert_layout(tokenizer, text, _token_chunks(tokenizer, text), [75, 75])


def test_searches_all_later_windows_for_feasible_sentence_boundaries() -> None:
    tokenizer = _WordTokenizer()
    sentences = [f"{_words(69)}.", f"{_words(67)}.", f"{_words(65)}.", f"{_words(30)}."]
    text = " ".join(sentences)
    chunks = _token_chunks(tokenizer, text)
    assert chunks == [_ids(tokenizer, sentence) for sentence in sentences]
    _assert_layout(tokenizer, text, chunks, [70, 68, 66, 31])


def _assert_clothing_and_next_phrase(
    prompt: Prompt, clothing: str, next_phrase: str, lengths: list[int]
) -> None:
    tokenizer = _WordTokenizer()
    before, clothes, after = prompt.positive.partition(clothing)
    assert before.endswith(". ")
    assert clothes == clothing
    assert after.startswith(" Pose: crossed arms.")

    chunks = _token_chunks(tokenizer, prompt.positive)
    _assert_layout(tokenizer, prompt.positive, chunks, lengths)
    through_clothing = _ids(tokenizer, before + clothes)
    assert chunks[0][: len(through_clothing)] == through_clothing

    phrase_ids = _ids(tokenizer, next_phrase)
    # The old 75-token cut ran through this phrase.
    assert lengths[0] < 75 < lengths[0] + len(phrase_ids)
    assert chunks[1][: len(phrase_ids)] == phrase_ids


def test_realvis_varied_mans_pinstriped_kit_and_lighting_phrase_stay_intact() -> None:
    prompt = man_prompt.photo_prompt(
        sample_man_sheet("realvis-chunks", 1001, 1),
        26,
        Kit(("blue", "white"), pattern="pinstripes"),
        framing="varied",
        pose=Pose("crossed"),
        backdrop=Backdrop("plain", ("grey",)),
    )
    _assert_clothing_and_next_phrase(
        prompt,
        "He wears a blue short-sleeved sports shirt with vertical white pinstripes, fully clothed.",
        "soft even lighting,",
        [74, 23],
    )


def test_realvis_varied_womans_hooped_kit_and_background_phrase_stay_intact() -> None:
    prompt = woman_photo.photo_prompt(
        sample_sheet("realvis-chunks", 1002, 1),
        26,
        Kit(("green", "white"), pattern="hoops"),
        framing="varied",
        pose=Pose("crossed"),
        backdrop=Backdrop("plain", ("grey",)),
    )
    _assert_clothing_and_next_phrase(
        prompt,
        "She wears a short-sleeved sports shirt with green and white horizontal stripes, fully clothed.",
        "A plain grey studio background,",
        [73, 29],
    )


def test_aligns_corresponding_tokens_even_with_different_vocabulary_ids() -> None:
    first, second = _WordTokenizer(), _WordTokenizer(id_offset=1000)
    text = f"{_words(69)}, soccer uniform {_words(8)}"
    chunks_1, chunks_2 = _aligned_token_chunks(
        SimpleNamespace(tokenizer=first, tokenizer_2=second), text
    )
    _assert_layout(first, text, chunks_1, [70, 10])
    _assert_layout(second, text, chunks_2, [70, 10])
    assert [first.convert_ids_to_tokens(chunk) for chunk in chunks_1] == [
        second.convert_ids_to_tokens(chunk) for chunk in chunks_2
    ]


def test_aligns_slow_clip_punctuation_with_different_word_end_markers() -> None:
    class ClipPunctuation(_WordTokenizer):
        def __init__(self, word_end: str, id_offset: int) -> None:
            super().__init__(id_offset)
            self._word_end = word_end

        def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
            return [
                f"{name}</w>" if name == self._word_end else name
                for name in super().convert_ids_to_tokens(ids)
            ]

    # In slow CLIP, the pad token "!" can make the comma end a tokenization word.
    first, second = ClipPunctuation("!", 0), ClipPunctuation(",", 1000)
    text = f"{_words(70)},! soccer uniform {_words(10)}"
    pipe = SimpleNamespace(tokenizer=first, tokenizer_2=second)
    chunks_1, chunks_2 = _aligned_token_chunks(pipe, text)
    _assert_layout(first, text, chunks_1, [71, 13])
    _assert_layout(second, text, chunks_2, [71, 13])


def test_refuses_same_length_tokenizers_with_different_layouts() -> None:
    class OtherTokenizer(_WordTokenizer):
        def __call__(self, text: str, **kwargs: Any) -> Any:
            # Equal overall lengths and numeric IDs, but different content segmentation.
            return super().__call__(text.replace("goal keeper", "go alkeeper"), **kwargs)

    pipe = SimpleNamespace(tokenizer=_WordTokenizer(), tokenizer_2=OtherTokenizer())
    with pytest.raises(RuntimeError, match="incompatible layouts"):
        _aligned_token_chunks(pipe, f"{_words(67)}, goal keeper")


@pytest.fixture
def clip_tokenizer(tmp_path: Path) -> Any:
    """A local CLIP BPE tokenizer with only the byte alphabet and one punctuation merge."""
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    alphabet = sorted(tokenizers.pre_tokenizers.ByteLevel.alphabet())
    names = [
        *alphabet,
        *(f"{char}</w>" for char in alphabet),
        ",!</w>",
        "<|startoftext|>",
        "<|endoftext|>",
    ]
    vocab = {name: index for index, name in enumerate(names)}
    (tmp_path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (tmp_path / "merges.txt").write_text("#version: 0.2\n, !</w>\n", encoding="utf-8")
    return transformers.CLIPTokenizer.from_pretrained(
        str(tmp_path), model_max_length=77, local_files_only=True
    )


def test_clip_bpe_does_not_cut_a_subword_after_merged_punctuation(clip_tokenizer: Any) -> None:
    prefix = f"{'a ' * 66}soccer,!"
    suffix = "uniform café 서울 🙂 on a neutral backdrop"
    text = f"{prefix} {suffix}"
    assert clip_tokenizer.convert_ids_to_tokens(_ids(clip_tokenizer, prefix))[-1] == ",!</w>"
    # The legacy cut in "uniform" occurs between two of that word's subword tokens.
    assert not clip_tokenizer.convert_ids_to_tokens(_ids(clip_tokenizer, text))[74].endswith("</w>")
    chunks = _token_chunks(clip_tokenizer, text)
    assert chunks == [_ids(clip_tokenizer, prefix), _ids(clip_tokenizer, suffix)]
    _assert_layout(clip_tokenizer, text, chunks, [73, len(_ids(clip_tokenizer, suffix))])


def test_clip_bpe_preserves_an_existing_cut_beside_consecutive_marks(clip_tokenizer: Any) -> None:
    text = f"{'a ' * 74},? uniform"
    ids = _ids(clip_tokenizer, text)
    assert clip_tokenizer.convert_ids_to_tokens(ids[74:76]) == [",", "?</w>"]
    chunks = _token_chunks(clip_tokenizer, text)
    assert chunks == [ids[:75], ids[75:]]
    _assert_layout(clip_tokenizer, text, chunks, [75, 8])
