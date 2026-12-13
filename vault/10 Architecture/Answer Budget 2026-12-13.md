---
title: Answer Budget 2026-12-13
tags: [serving, context, evaluation, 2026-12-13]
status: adopted
updated: 2026-12-13
summary: The 16,384-token answer budget, the context ceiling and what the measured runs bought.
path: configs/serving-llamacpp.json
---

# Answer Budget 2026-12-13

On 2026-12-13 the shipped answer budget became `max_new_tokens` **16,384** in `configs/serving-llamacpp.json`. The context remains the ceiling: default **32,768**, up to **262,144**. The prompt and the answer share the window, so the answer cannot take the whole context. The memory block and path did not change: 5 records / 3,000 characters, `vector_first`, thinking off.

## What it bought

The frozen 100-question check ran at 4,096 and 16,384. On the hinted 40, both caps scored **12/40**, with **17 sourced**, **24 content** and **6 refusals**. The larger cap did not add a gate answer.

It did remove the length stops. On the hinted 40, `length` fell **1 → 0**; on all 100 it fell **6 → 1**. The cost was memory: peak **3,801 MiB** at 16,384 against **2,150 MiB** at 4,096 on the same run.

The one answer above the 512 cap was `real-same-20` (+1 correct). No correct answer was lost. `real-diff-62` still refused at 553 tokens with the gold record in the block, so the cap was not the cause. Thinking on at 16,384 spent **10,385 of 11,585** completion tokens on reasoning (89.6%) in four questions; thinking stays off.

## What was rejected and why

- **512** as the default was rejected: it scored **11/40** and hit `length` **13** times on the hinted 40, against 12/40 and 1 length at 4,096.
- **The idea that a larger answer cap fixes the gate** was rejected: 4,096 and 16,384 tied at 12/40. The larger value buys answer headroom, not a new correct answer.
- **The whole context as the answer** was rejected: the prompt shares the window; the context is the ceiling, not an answer allowance.

## Sources

- [[2026-12-12 Reasoning-Loop Memory Harness]]: the 100-question cap runs, the length and refusal tables, and the thinking probe.
- `configs/serving-llamacpp.json`: `context` 32,768, `max_context` 262,144, `max_new_tokens` 16,384.
- `data/eval/memory/packed_cap_4096_2026-12-13.json` and `packed_cap_16384_2026-12-13.json`: the raw cap results.
- `data/eval/memory/thinking_share_2026-12-13.json`: the thinking share.
