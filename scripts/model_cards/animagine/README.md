---
license: openrail++
base_model: cagliostrolab/animagine-xl-4.0
---

# Animagine XL 4.0 INT8

Original model by cagliostrolab. Source: cagliostrolab/animagine-xl-4.0 at
`2b7c1b397761bf5bd3cc42e5b39ec99314a75a96`. Compact derivative by junpyungk.

junpyungk converted 700 UNet transformer-block Linear weights from FP16 to per-output-channel INT8 for storage, kept the other UNet weights in FP16 and did no retraining.

The conversion preserves biases and rounds per-channel scales to FP16 before
quantization. The original scheduler, tokenizers, text encoders and VAE are
required from the pinned upstream snapshot. Reference redraws also require the
unchanged IP-Adapter dependencies.

Use of this model is subject to the CreativeML Open RAIL++-M license, including the use restrictions in Attachment A. By using or distributing the model you agree to these terms. You must notify downstream users of these restrictions and include them as enforceable provisions in any agreement governing distribution or use of the model or its derivatives.

Read the full LICENSE and TERMS.md before use or redistribution.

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
