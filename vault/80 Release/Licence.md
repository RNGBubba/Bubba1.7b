---
title: Licence
tags: [release, licence, legal]
status: done
updated: 2026-12-12
path: LICENSE
---

The code is MIT licensed. The LFM Open License v1.0 permits distribution of the base and derivative works, subject to its conditions, with a revenue cap and not open source.

## The code licence

- MIT, in `LICENSE`, for this repository's code.
- It does not cover the model weights. They follow the base licence.
- Apache-2.0 is a one-line change if the patent grant is wanted instead.

## The base

- The base is LFM3-1.7B, under the LFM Open License v1.0. The base licence is now at `F:/bubba-cache/lfm3/LICENSE`: 10,574 bytes, Git blob `25e731c697c4fe4c52ee654cedf7106a827748d2`, SHA-256 `4d28ca14dedc0b3d0fcc2b3339f0e79931faa33874f3d24f522183a8fc70068c`. It matches the base tree; no other base file changed.
- Section 2 grants the right to reproduce, prepare Derivative Works of, publicly display, publicly perform, sublicense, and distribute the Work and such Derivative Works. Any distribution must meet Section 4.
- The revenue cap is 10 million US dollars a year. The licence does not settle the exact boundary at $10M: Section 5(a) conditions commercial use on not exceeding the Threshold, while Section 5(b) excludes a Legal Entity that exceeds it. The safest reading is to stay below $10 million.
- A merged model is a derivative work. The licence does not name adapters; treat an adapter alone as a derivative work too.
- Any published weights must carry a copy of the LFM Open License v1.0, the base notices, modified-file notices and any NOTICE attribution. The licence does not prescribe an exact attribution sentence; a safe wording is: "Bubba 1.7B is a derivative of LFM3-1.7B by Liquid AI, Inc., used under the LFM Open License v1.0."
- The repository carries no weight files. They go to Hugging Face when they are ready; a Git repository is the wrong place for multi-gigabyte files.
- A weight release carries the base `LICENSE`, `NOTICE.md`, `MODEL_CARD.md` and `release/DERIVATIVE_STATEMENT.md`; `scripts/package_weight_release.py` refuses missing files or a changed base licence.

## The public repository

`origin` is https://github.com/RNGBubba/Bubba1.7b. The branch is `main`, with the rewritten history. The old public repo was deleted; the new repo's first commit is a placeholder that this history replaces.

## What may appear

- The drives, the card and the run commands may appear. The plan's README rules ask for them.
- The account name, the home folder, a token and a permission note never appear.

## Rules

- Do not add weights or a trained model.
- Do not push a branch that contains a home path or a secret.
