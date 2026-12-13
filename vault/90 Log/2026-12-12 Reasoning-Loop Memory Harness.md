---
title: 2026-12-12 Reasoning-Loop Memory Harness
tags: [log, memory, serving, evaluation]
status: done; real run measured; loop fixed; tool path not viable; packed 3/1,500 measured
updated: 2026-12-12
path: scripts/measure_reasoning_memory.py
---

# 2026-12-12 Reasoning-Loop Memory Harness

The brief: compare memory packed into the prompt with memory as a tool inside the reasoning loop, on the same model, store and questions. One model on the card at a time, the shipped Q4_K_M file and the shipped serve command. The tool arm runs twice, `enable_thinking` off and on. Every answer must name the record it used; a right hint with no source fails. The next pass fixed the loop error path, retested the thinking-on arm at 256, 512 and 768, and measured two smaller packed blocks against the unchanged 5/3,000 control.

## What is ready

- `scripts/measure_reasoning_memory.py` has the three arms, the subset selection, the source/content/refusal scoring, the per-answer recorder and the report shape. `--shape`, `--select` and `--stub` are CPU modes; `--run` is the only mode that starts a model.
- `ToolLoopError` / `ToolLoopExhausted` now carry a `partial` record: steps, finish reasons, timings, usage, memory, rounds, `cap_reached`, `cap_before_tool` and `rounds_with_usage`. The harness writes the calls and usage from that record when an answer raises.
- The subset is **20** frozen questions: **10 same-words**, **10 different-words**, chosen as the first 10 in each split whose gold id is in the top 20. The frozen store is the 6,103-record `real-store`, sha256 `b887be6d…`; the source and the store hash did not change.
- The packed control uses the shipped relevance gate (5 records, 3,000 characters). The tool arms use only `search_memory` and `read_record`; the answer is scored on a **used gold id**, not only on a matching hint.
- An explicit `memory:false` now has `memory_off_meta()` in `bubba/serving/memory.py` and `_annotate_unsourced` in `bubba/serving/llamacpp.py`: the result is `used: []`, `sourced: false`, `unsourced: true`, and it is in `bubba_memory` and `X-Bubba-Memory`. The route cannot read as memory-grounded.
- `tests/test_reasoning_memory_harness.py` + the two memory-off route tests: **13 passed**. They cover the source gate, the report shape, the frozen pin, the read tool, the search→read→citation loop, the packed gate, the embedder config on the working copy, a cap after a tool call, a cap before a tool call, a server-error partial, a truncated-stream partial, and the unsourced marker.
- The report shape is `data/eval/memory/reasoning_memory_report_shape.json`. It has a `row_shape` for every answer field, a `summary_shape` for every arm summary field, and names every number and unit.

## The first real run

The committed harness ran unchanged from `5df0ba1` (sha256 `bdef7139b1c84c06…`), on the shipped Q4_K_M file, context 8192, under the S1 interpreter. The worktree HEAD was `662a0ce`; later unrelated files moved HEAD, not the harness. The three arms ran one at a time and wrote the final report at **2026-12-12T23:17:00Z**. The raw report is `reports/reasoning_memory_2026-12-12.json`; the result file is `data/eval/memory/reasoning_memory_result_2026-12-12.json`.

| Arm | Thinking | Correct / sourced | Used gold | Errors | Tool calls | Visible chars (mean) | Prompt tokens | Completion tokens | Wall mean | Peak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `packed` | off | **3/20** | 6/20 | 0 | 0 | 889 | 15,965 | **4,763** | 2.683 s | 1,752 MiB |
| `tool_thinking_off` | off | **1/20** | 4/20 | 10 | 14 recorded (10 answers) | 273 | 19,725 (10 rows; 10 missing) | 1,844 (10 rows; 10 missing) | 2.392 s | 1,751 MiB |
| `tool_thinking_on` | on | **0/20** | 0/20 | 20 | 0 recorded (3 exhausted called tools) | 0 | 0 (20 missing) | 0 (20 missing) | 4.335 s | 1,765 MiB |

- **Packed is the better answer arm on the hard gate:** 3 correct against 1 and 0, with no errors. The 3 correct are all **quotes** of the gold record (`real-same-04`, `real-diff-22`, `real-diff-30`).
- **Tool-off has the better single answer:** `real-diff-34` is **composed in its own words**, cites five record ids including the gold `rec_real_0dfdf351cd6a3648`, and passes. It is the only composed, correct answer. The arm still failed 10 of 20 runs.
- **Tool-on did not run as a usable tool path at 256:** 20/20 errors. The report's 0 calls and 0 tokens were the error path, not the cost: the 3 exhausted rows did call tools, and all 20 token counts are missing.

## The second pass: loop fix, caps and packed blocks

### The loop error fix

The 256 cap reran with the fixed harness. It records the calls the old report lost:

- **20/20 called a tool**, **30 calls**, **16/20** gold records in a tool output, **0 visible answers**, **20 errors**, **17 cap finishes**, **3 exhausted**, and **0 caps before a tool**.
- **39,146 prompt tokens**, **7,607 completion tokens**, wall mean **2.925 s**, peak **1,748 MiB**.
- A stream cut inside a chunk now keeps the calls and usage it had read and records the call it was still emitting as a refused step. The old 256 said **0 calls and 0 tokens**; the corrected row is the 256 row in the cap table. The tool-off error rows are fixed in the harness but that arm was not rerun; its calls and tokens remain floors.

### The thinking-on cap table

Same 20 questions, Q4 file, tool system and hard gate. The packed control is the unchanged 5/3,000 arm. **1024 was not run**: 768 produced 6 visible answers and 2 correct, so no higher cap was needed.

| `max_tokens` | Visible | Called tool | Gold in tool output | Source | Content | **Correct** | Cap reached | **Cap before tool** | Calls | Prompt | Completion | Wall | Peak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **256** | **0** | **20** | **16** | 0 | 0 | **0** | 17 | **0** | 30 | 39,146 | 7,607 | 2.925 s | 1,748 MiB |
| **512** | **3** | **20** | **17** | 2 | 1 | **0** | 9 | **0** | 54 | 70,627 | 17,794 | 8.710 s | 1,806 MiB |
| **768** | **6** | **20** | **17** | 5 | 3 | **2** | 2 | **0** | 68 | 92,414 | 22,618 | 10.585 s | 1,839 MiB |
| 1024 | not run | — | — | — | — | — | — | — | — | — | — | — | — |
| **packed 5/3,000** | **20** | 0 | 6 (answers) | 6 | 12 | **3** | 14 | 0 | 0 | 15,965 | 4,763 | 2.683 s | 1,752 MiB |

The packed control is a **prior-shape arm**: its rows predate `rounds`, `cap_reached`, `cap_before_tool` and `used_gold`, so its cap counts are read from `finish_reasons`.

- **The cap never lands before a tool call.** The model always calls a tool first; the cap lands on the next round, after the tool result. The 256 arm put the gold in 16 tool outputs and still had no visible answer.
- **The loop needs 768 to answer enough to score:** 256 0 visible; 512 3 visible, 2 source, 1 content, 0 correct; 768 6 visible, 5 source, 3 content, 2 correct.
- **The tool path is not viable at 1.7B.** 2/20 against the packed 3/20, with 5.8x the prompt (92,414 vs 15,965), 3.9x the wall (10.585 vs 2.683 s) and 4.7x the completion (22,618 vs 4,763). The routing rule is not shipped; packed stays the default.

### The packed block table

The shipped block hit `length` on 14/20 answers. The same 20 questions, Q4 file and `max_tokens=256` were run with 3/1,500 and 2/1,000; the 5/3,000 control is unchanged.

| Block | **Correct** | Source | Content | `length` | Refusals | Visible | Prompt | Completion | Wall | Peak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **5 records / 3,000 (shipped, control)** | **3/20** | 6 | 12 | **14** | 0 | 20 | 15,965 | 4,763 | 2.683 s | 1,752 MiB |
| **3 records / 1,500** | **5/20** | 7 | 10 | **9** | 1 | 20 | 7,559 | 3,952 | 2.334 s | 1,762 MiB |
| **2 records / 1,000** | **0/20** | 3 | 4 | **4** | 8 | 20 | 5,108 | 3,014 | 1.896 s | 2,041 MiB |

- **Yes, the shipped block is too long for the answer budget.** 5/3,000: 14/20 `length`. 3/1,500: **9/20 `length`**, **5/20 correct**, 7 source, 10 content, at **half** the prompt tokens and a shorter wall.
- **2/1,000 is too small:** 3 source, 4 content, 8 refusals, **0/20** correct. The two records often miss the gold, and the model refuses instead of inventing.
- **The numbers point to 3 records / 1,500 characters.** The default is unchanged; the 5/3,000 block remains shipped until the next pass adopts the measured block.

### Thinking on with memory off

Not one of the arms. The same 20 questions, Q4 file and 256-token cap, thinking on, **no memory block and no tools**. All **20/20** returned 200 with **0 visible answer characters** and **256 completion tokens** in `reasoning_content`: **5,120** tokens, all reasoning, **0** sourced, **0** correct. Mean wall **2.366 s**, peak **1,759 MiB**. The diagnostic is `reports/reasoning_memory_off_probe_2026-12-12.json`. The model never reached a final answer inside the cap.

The route rule is now in code. `memory_off_meta()` returns `used: []`, `sourced: false`, `unsourced: true` and the reason that memory is off; `_annotate_unsourced` puts it in `bubba_memory` and `X-Bubba-Memory`. The test asserts the marker and the annotation. A thinking-on, memory-off answer is a **diagnostic**, never a memory-grounded route.

## The routing

The proposed rule — **thinking on uses the tool path, thinking off uses the packed path** — is not supported:

- **Thinking on + tool:** 0/20 at 256, 0/20 at 512, **2/20 at 768**. The 768 cap works mechanically but is worse than the packed 3/20 at 5.8x the prompt and 3.9x the wall. Do not route it.
- **Thinking off + packed:** 3/20 with the shipped block, **5/20** with the measured 3/1,500 block. This is the only defensible path today; the default is unchanged until the next pass adopts the block.
- **Thinking on + memory off:** only reasoning, no answer; the answer must be labelled **unsourced**, and it now is.

## The card

The first run's last card block: `released: true`, `health_after_http: 0`, `gpu_after_mb: 476`, `llama_server_running: false`; peak **1,765 MiB**. The next pass's peaks: 256 **1,748**, 512 **1,806**, 768 **1,839**, 3/1,500 **1,762**, 2/1,000 **2,041**; overall **2,041 MiB**. The last app (the 2/1,000 block) released at **488 MiB**, health **0**, no server, `card_busy: false`, `released: true`; the 768 cap and the 3/1,500 block each released at 473 MiB. The final independent check: `/health` **0** (connection refused), GPU **488 MiB**, `LlamaServer.current()` **null**, no `llama-server` process, `card_busy: false`. The card is free for Chat 4 on the CPU. The source store hash is `b887be6d…` before and after; the working copy hash is unchanged; the copy is removed.

## What is open

- The **3/1,500 block** is the measured better packed block (5/20 against 3/20; 9 `length` against 14); the shipped 5/3,000 stays the default in this pass.
- The **thinking-on tool path** is measured and not routed: 2/20 at 768 against the packed 3/20, with 5.8x the prompt and 3.9x the wall. The 1024 cap was not run because 768 was enough to show the cost and the score.
- The **tool-off error rows** are fixed in the harness but the arm was not rerun; its first-run calls and tokens remain floors.
- The **2/1,000 block** is too small (0/20, 8 refusals, 4 `length`).
- The optional C arm is not built.
- No default config, serve command or prompt was changed.

See [[S12 Reasoning-Loop Memory 2026-12-12]] for the design, the 20 question ids, the 31 candidates, the exact commands, the quote/compose method and the full evidence list. The next-pass result is `data/eval/memory/reasoning_memory_caps_2026-12-12.json`; the raw report is local.
