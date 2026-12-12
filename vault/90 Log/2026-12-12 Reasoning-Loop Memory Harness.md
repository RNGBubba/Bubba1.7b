---
title: 2026-12-12 Reasoning-Loop Memory Harness
tags: [log, memory, serving, evaluation]
status: done
updated: 2026-12-12
path: scripts/measure_reasoning_memory.py
---

# 2026-12-12 Reasoning-Loop Memory Harness

The brief: compare memory packed into the prompt with memory as a tool inside the reasoning loop, on the same model, store and questions. One model on the card at a time, the shipped Q4_K_M file and the shipped serve command. The tool arm runs twice, `enable_thinking` off and on. Every answer must name the record it used; a right hint with no source fails. The card is not taken in this pass because Chat 3's live project proof goes first.

## What is ready

- `scripts/measure_reasoning_memory.py` has the three arms, the subset selection, the source/content/refusal scoring, the per-answer recorder and the report shape. `--shape`, `--select` and `--stub` are CPU modes; `--run` is the only mode that starts a model.
- The subset is **20** frozen questions: **10 same-words**, **10 different-words**, chosen as the first 10 in each split whose gold id is in the top 20. The frozen store is the 6,103-record `real-store`, sha256 `b887be6d…`, frozen `2026-12-12`; the source and the store hash did not change.
- The packed control uses the shipped relevance gate (5 records, 3,000 characters). The tool arms use only `search_memory` and `read_record`, and the answer is scored on a **used gold id**, not only on a matching hint.
- The CPU stub proof is `reports/reasoning_memory_stub_2026-12-12.json`: packed **19/20**, tool arms **20/20** with **40** calls each. The one packed miss is `real-diff-25`, whose gold is at rank 7 and outside the 5-record control; that is the harness showing the shipped limit, not a model result. No model and no card ran.
- `tests/test_reasoning_memory_harness.py`: **7 passed**. They cover the source gate, the report shape, the frozen pin, the read tool, the search→read→citation loop, the packed gate and the embedder config on the working copy.
- The report shape is `data/eval/memory/reasoning_memory_report_shape.json`. It has a `row_shape` for every answer field, a `summary_shape` for every arm summary field, and names every number and unit: tool calls, prompt and output tokens, wall time, peak GPU MiB, gold citation, accuracy and the cost ratios.
- The summary also names the tool-use winner (accuracy, then source rate, then tool calls, then wall time), and the report records the git HEAD, dirty paths and serving/loop/harness hashes in `code`.

## What is not done

- No model and no card this pass. The real run waits for Chat 3's proof to finish and free the card.
- The optional C arm (a short retrieval trace kept as procedural memory) is not built.
- The shipped serve command and the default config path are unchanged. The real run builds one config per arm with only `memory_root` and `enable_thinking` changed, stops each model before the next, and records the health number and GPU figure after the stop.

See [[S12 Reasoning-Loop Memory 2026-12-12]] for the design, the 20 question ids, the 31 candidates and the exact commands.
