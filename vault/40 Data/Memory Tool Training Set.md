---
title: Memory Tool Training Set
tags: [data, memory, tools, dataset]
status: built 2026-12-13; 24,000 rows; validator green; no training run yet
updated: 2026-12-13
summary: A seeded 24,000-row set that teaches memory as a tool inside the loop, with its mix, invented facts, validator and licence.
path: scripts/build_memory_tool_rows.py
---

# Memory Tool Training Set

The set exists to teach one pattern that the measurement showed was missing: call `search_memory`, read what it returns, answer from it, and name the record. The build writes the rows from a seed; no row is hand-written.

## The problem it answers

- On 2026-12-12, 20 frozen questions on the shipped Q4_K_M file scored **7/20** when memory was packed into the prompt at a 512-token cap.
- The same questions on the tool path scored **0/20 at 256**, **0/20 at 512** and **2/20 at 768**. The arm called a tool in **20/20** runs, produced **6** visible answers at 768, and cost **92,414** prompt tokens against **15,965** (5.8x).
- The loop was fixed and rerun; the gap stayed. This set is data for the missing pattern, not a proof that it works.

The measurement is in `data/eval/memory/reasoning_memory_caps_2026-12-12.json` and `data/eval/memory/packed_grid_2026-12-13.json`; the design is in [[S12 Reasoning-Loop Memory 2026-12-12]].

## The mix

| Family | Rows | Share | Mean tokens | What it teaches |
|---|---|---|---|---|
| `single_search` | 7,200 | 30% | 583 | Finish after a result and cite it |
| `second_search` | 2,880 | 12% | 559 | Rewrite a query after a miss |
| `two_records` | 2,880 | 12% | 726 | Compose two records into one answer |
| `honest_refusal` | 2,400 | 10% | 579 | Say "I do not know"; invent no id |
| `record_conflict` | 2,400 | 10% | 783 | File wins; the record is out of date |
| `no_memory` | 3,840 | 16% | 248 | Do not call a tool for nothing |
| `multi_turn` | 2,400 | 10% | 562 | Use a record from an earlier turn |

The sizes follow the measured failure. Answering and citing is the main gap, so `single_search` is the largest. The model called a tool 20/20 times even when memory was on, so `no_memory` is the second largest. The miss case is 12% because 20 questions produced 68 tool calls and 12 exhausted loops.

## The facts

- **1,728 invented facts**: 12 fictional sites, 12 machines, 12 attributes (torque, service interval, pressure, temperature, flow, stock, bin, lead time, minimum order, price, part number, certificate expiry).
- Each fact has an id and `"source": "invented"` in `facts.jsonl`. Records use `rec_syn_` ids. No store, mix, run or note was read, and no public text is used in v1.
- The card says all of this on the Hub: `release/dataset-card-memory-tool.md`.

## The build

`scripts/build_memory_tool_rows.py`, seed **20261213**, CPU only. It reads the template named by `configs/serving-llamacpp.json` and the tokenizer in `base_model`; it writes to `E:/Datasets/bubba-memory-tool/v1/`, outside git. The interpreter is `trainer_python`, which has transformers and tokenizers; no torch import and no network.

The rows are in the LFM3-1.7B template the server passes with `--chat-template-file`, not the older `<|tool_call|>` template in `bubba/tool_calls.py`. Tool definitions are imported from `bubba/serving/tool_loop.py` and `scripts/measure_reasoning_memory.py`. Search results come from the shipped `ToolBox`, so the `<evidence>` text and `no memory records found` are the real ones.

## The numbers, 2026-12-13

- **24,000 rows**, **13,470,489 tokens** (mean 561, median 577, max 871).
- `rows.jsonl` 114,207,523 bytes; sha256 `28b62e9d71aabf7dd80a816c4aed88a5339b5d80163aa709044698f188df41cf`.
- `facts.jsonl` 855,673 bytes; sha256 `4f68abfa67b653d23b81805eed42498da0363bcf92958c00901d0f73e9081a0e`.
- A second build of the same seed wrote the same hash for both files.

## The validator

`scripts/check_memory_tool_rows.py` reads the finished file and fails on: a row with no answer, text that is not the template's render, tokens that do not round-trip, a call that does not parse or match its schema, a cited id no tool returned, a citation the source does not support, a missing manifest count, and private data. It also proves each rule with `--selftest`, which plants one defect at a time.

## Licence

CC-BY-4.0 with attribution, because the facts are authored. CC-BY-SA stays out of the mix; licensing this set under it would raise the same share-alike question for every downstream mix.

## Open

- No training run has used the set. The tool path is not proven fixed.
- Scores inside tool results are chosen by the builder; retrieval quality is not simulated.
- A live `llama-server` render is not part of the build.
- Release 2: public-domain fact slice, record-against-record conflict, a schema refusal then a corrected call, longer answers, a dev slice, a thinking-on variant.
