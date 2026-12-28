---
license: apache-2.0
base_model: Tongyi-MAI/Z-Image-Turbo
---

# Z-Image-Turbo NF4 / INT8

Original model by Tongyi-MAI. Source: Tongyi-MAI/Z-Image-Turbo at
`f332072aa78be7aecdf3ee76d5c247082da564a6`. Compact derivative by junpyungk.

junpyungk converted 238 transformer Linear weights to NF4 in groups of 64 after casting to BF16, retaining the other weights in BF16.

junpyungk converted 252 Qwen3 decoder Linear weights to per-output-channel INT8 for storage, retaining the other weights in BF16.

The conversion preserves biases, uses Kitshot's low-nibble-first NF4 packing and rounds
scales to the runtime dtype before quantization. No retraining was performed.
The original scheduler, tokenizer and VAE are required from the pinned upstream
snapshot. See LICENSE and any accompanying NOTICE for upstream attribution and terms.

Format version: 1

These component files require a compatible Kitshot compact loader.
Compatibility: {{ tested Kitshot revision and dependency versions }}.

## Conversion

Use the pinned local upstream snapshot and Kitshot's conversion code at
{{ exporter revision }}. Reproduce the export with
{{ exact offline export command and software environment }}.
See manifest.json for the recorded tensor inventory, parameters, sizes and digests.

## Loading example

{{ tested offline compact loader example and required component paths }}

{{ measured parity and limitations }}
