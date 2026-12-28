# Compact model publication templates

Create a fresh staging directory for each model containing its rendered README.md,
the complete pinned upstream LICENSE, any applicable upstream NOTICE, the export
component directories (each containing only config.json, manifest.json and weights.safetensors):

| Model | Component files | Additional file |
| --- | --- | --- |
| zimage_turbo | transformer/, text_encoder/ | |
| animagine | unet/ | TERMS.md |

Use the string dictionary returned by
`scripts.check_model_package.file_metadata(model, filename)` as required
fields in the single kitshot JSON metadata value when exporting each modified file. Preserve other
required exporter metadata. Resolve the README template fields using the actual
exporter and production loader, and test the example offline before staging.

Copy exact upstream legal texts from the specified immutable source revision into
a separate reviewed legal directory, normalizing the filename to LICENSE where
necessary. Preserve the content verbatim, including Attachment A for Animagine.
Review upstream attribution, copyright and other notices and consolidate any
applicable notices in NOTICE before staging. The checker compares these reviewed
documents byte for byte. Animagine distribution must also incorporate the license's
use restrictions into enforceable terms before distribution.

Run from the repository root:

```bash
python scripts/check_model_package.py zimage_turbo STAGE REVIEWED_UPSTREAM_LEGAL
python scripts/check_model_package.py animagine STAGE REVIEWED_UPSTREAM_LEGAL
```

The checker validates the staging allowlist and required disclosures. Tensor
inventory, manifest digests, successful loading and full license provenance require
the separate export, parity and publication review. The template files must never
be published as the actual license.
