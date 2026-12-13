# Bubba 1.7B — model card

Status: **not released**. See **Where the weights go**.

## The licence, in one block

The upstream base model is **LFM3-1.7B**, used under the **LFM Open License v1.0**. Our published base is **Bubba1.7b**, an unmodified copy. The licence grants the right to reproduce, prepare Derivative Works of, publicly display, publicly perform, sublicense, and distribute the Work and such Derivative Works in Source or Object form (Section 2). Its revenue cap is **10 million US dollars a year**. The licence does not settle the exact boundary at $10M: Section 5(a) conditions commercial use on not exceeding the Threshold, while Section 5(b) excludes a Legal Entity that exceeds it. The safest reading is to stay below $10 million and seek a separate licence at or above it. It is **not open source**. The base stays as it is: it is frozen and unmodified, and its terms apply to the base and to any model made from it; the code is MIT. A public repository does not change those terms.

The code in this repository is MIT licensed (see `LICENSE`); the weights are not covered by that licence.

**If we publish weights:** a merged model is a derivative work. The licence does not name an adapter; the safe reading is to treat an adapter alone as a derivative work too. Any published weights must include a copy of the LFM Open License v1.0, keep the base's copyright, patent, trademark and attribution notices, mark changed files, and include any NOTICE attribution. The licence does not prescribe a specific attribution sentence; a safe wording is: "Bubba 1.7B is a derivative of LFM3-1.7B by Liquid AI, Inc., used under the LFM Open License v1.0."

The release notice is `NOTICE.md`; the derivative statement is `release/DERIVATIVE_STATEMENT.md`.

## What this is

Bubba is the frozen Bubba1.7b base, an unmodified copy of LFM3-1.7B by Liquid AI, a LoRA adapter that sits beside it, and a local wrapper that adds memory, a graph and a website. The adapter is not trained for release yet, so no merged model exists. The serving path runs the base as a GGUF through llama.cpp.

## The base and its training

The base weights are our published **Bubba1.7b** starting point. They are an untrained base until our training finishes. Liquid AI's LFM3-1.7B card says its pre-training totals 22T tokens: 15T tokens of web and synthetic data, 3T of code, math and science, 3T of mid-training, a 500B-token 128K extension and a 50B-token 256K extension. Post-training adds 1.75T tokens of SFT and RL. The source is [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) (2026-12-13).

Our own training has not started. Nothing here is trained by us. What we add is the code, the setup, the memory and the site. No capability or benchmark claim is made here.

## Where the weights go

The code and the site are here. Weights and GGUFs publish to Hugging Face when they are ready. This repository never carries them because a Git repository is the wrong place for multi-gigabyte files. No adapter is trained for release yet. Estimate, not measured: F16 weights about 3.5 GB; Q5_K_M about 1.2 GB; Q6_K about 1.4 GB; the LoRA adapter under 0.2 GB.

## Limits

- No vision.
- No production adapter is trained yet; the model is the base.
- The repository carries no weight files, datasets, checkpoints, model exports or the live memory store.
- The memory store is built per machine; this repository explains how, and ships no store.

## Where the numbers come from

The 22T and 1.75T figures are Liquid AI's statements on its LFM3-1.7B model card, dated 2026-12-13. The expected sizes in **Where the weights go** are estimates for release planning, not measurements. The commands, the source note and the release notes are in `vault/`.
