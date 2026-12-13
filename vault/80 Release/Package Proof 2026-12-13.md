---
title: Package Proof 2026-12-13
tags: [release, package, proof, 2026-12-13]
status: done
updated: 2026-12-13
summary: The 14-file weight package reproduces the hand upload exactly and refuses a missing file or changed licence.
path: scripts/package_weight_release.py
---

# Package Proof 2026-12-13

`scripts/package_weight_release.py` assembles the 14 base-and-document files that were uploaded by hand to `MrBubbaJ/Bubba1.7b`: ten base model files and four documents. The four documents are `LICENSE` from the base, `NOTICE.md`, `release/DERIVATIVE_STATEMENT.md` and `release/HF_MODEL_CARD.md`, which the script copies to `README.md`.

## The 14 files

```text
DERIVATIVE_STATEMENT.md
LICENSE
NOTICE.md
README.md
chat_template.jinja
config.json
configuration_lfm3.py
generation_config.json
lfm3_conv.py
model.safetensors
modeling_lfm3.py
special_tokens_map.json
tokenizer.json
tokenizer_config.json
```

The Hugging Face API now lists 20 entries: the 14 package files, five separate GGUF weight uploads and `.gitattributes`. The five GGUFs are weight files, not part of the 14-file base-and-document package. The script does not create `.gitattributes`; that file is made by Hugging Face.

## The exact result

The package was written to `E:/BubbaAIv2-tmp/package-hand-14` from `F:/bubba-cache/lfm3` and the current 5,480-byte hand model card. All 14 names match. The four document bytes match. The ten base files match by size and by Git blob or SHA-256; `model.safetensors` and `tokenizer.json` match by SHA-256. The five GGUF uploads are separate and are not part of the 14. The result is **PACKAGE COMPARE: PASS**.

The repo's README-linked card is `MODEL_CARD.md`; the package uses the hand-uploaded Hugging Face card `release/HF_MODEL_CARD.md` so the 14-file hand upload is reproduced. The two cards serve those two places and say the same base and untrained state.

## The refusals

- Missing model card: `PACKAGE: FAIL`, `missing: release/HF_MODEL_CARD.md (document)`, exit 1.
- Changed licence: `PACKAGE: FAIL`, `base licence mismatch`, with expected `10,574` bytes / `4d28ca14dedc0b3d0fcc2b3339f0e79931faa33874f3d24f522183a8fc70068c` and the changed hash; exit 1.

The script also refuses a missing base file or an output folder that is not empty.
