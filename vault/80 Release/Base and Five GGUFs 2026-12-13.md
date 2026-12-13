---
title: Base and Five GGUFs 2026-12-13
tags: [release, base, gguf, hub, 2026-12-13]
status: active
updated: 2026-12-13
summary: The public Bubba1.7b base, the five Hub GGUFs and the measured Q4_K_M serve.
path: configs/paths.json
---

# Base and Five GGUFs 2026-12-13

Our base is `MrBubbaJ/Bubba1.7b` on Hugging Face. It is public and untrained until our training finishes. It is an unmodified copy of LFM3-1.7B by Liquid AI. The full non-GGUF set measured **3,475,635,817 bytes**, about **3.5 GB**, on the Hub.

The Hub has **five** uploaded GGUFs. The measured Hub sizes are:

- F16: **3.5 GB**.
- Q8_0: **1.8 GB**.
- Q6_K: **1.4 GB**.
- Q5_K_M: **1.3 GB**.
- Q4_K_M: **1.1 GB**.

The local copies have the same measured sizes. Q3_K_M is not built and not uploaded; its size is not invented. The Setup table labels every row as a measured file or a measured Hub file.

## The measured serve

The chosen file was **Q4_K_M at 8,192**. The site started it on the NVIDIA GeForce RTX 3060.

- Loaded file: `F:/bubba-cache/gguf-speed/LFM3-1.7B-Q4_K_M.gguf`.
- `/health` said `max_model_len: 8192`.
- Load: **4.243 s** as the server reported it; **6.75 s** wall until `/health` was ok.
- GPU at load: **1,943 MiB used of 12,288 MiB**, 10,168 MiB free. Idle before: 659 MiB used.
- Prompt `Reply with exactly this word: ready`; answer `ready`; 2 completion tokens.
- Server timing: **80.147 tokens/s** generation; prompt 1,220.8 tokens/s.
- Stop: port 8090 refused and no `llama-server` stayed. GPU fell to **656 MiB used, 11,455 MiB free**.

## What was rejected and why

- **Q3_K_M** was rejected from the table until a file exists. No size is claimed.
- **A fabricated size for a missing quant** was rejected. Every table row says measured file or measured Hub.
- **A fixed file for the serve test** was rejected. The page followed the saved config; the chosen Q4_K_M file was loaded.
- **F16, Q8_0, Q6_K and Q5_K_M for this serve run** were not chosen. The record does not claim they fail; Q4_K_M was the saved choice and it fit at 8,192.

## Sources

- [[Base Model 2026-12-13]]: the public base, its source and our untrained state.
- [[2026-12-13 One-Stop Setup]]: the full-model row, the five Hub GGUF sizes and the table labels.
- [[2026-12-13 Serve and Dataset Proof]]: the measured Q4_K_M serve, load, GPU and stop figures.
