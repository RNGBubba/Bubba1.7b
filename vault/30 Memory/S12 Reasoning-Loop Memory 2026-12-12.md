---
title: S12 Reasoning-Loop Memory 2026-12-12
tags: [memory, serving, evaluation, reasoning]
status: measured; loop fixed; tool path 2/20 at 768; packed 3/20, 5/20 at 3/1,500; default unchanged
updated: 2026-12-12
path: scripts/measure_reasoning_memory.py
---

# S12 Reasoning-Loop Memory 2026-12-12

The question is whether the model answers better when memory is **inside the reasoning loop** (a search tool and a read-one-record tool, chosen by the model) than when memory is **packed into the prompt** by today's relevance gate. This note records the design, the harness, the first 20-question run and the next pass: the loop error fix, the thinking-on caps at 256, 512 and 768, and the packed block sizes 3/1,500 and 2/1,000 against the unchanged 5/3,000 control. **The default path did not change.** The packed 5/3,000 arm answered **3/20** with a used gold record; the tool-off arm **1/20**; the thinking-on arm **0/20 at 256**, then **0/20 at 512** and **2/20 at 768** after the fix. The packed **3/1,500** block answered **5/20** with **9/20 `length`** (the shipped 5/3,000 had 14); the **2/1,000** block answered **0/20** with **4/20 `length`**.

## The frozen subset

The questions and gold ids are the frozen real set, not new ones:

- File: `data/eval/memory/real_questions_frozen_2026-12-12.json`, frozen `2026-12-12`.
- Source: `data/eval/memory/real_questions.json`, sha256 `7a077512…` (checked by the harness).
- Store: `E:/BubbaAIv2/real-store/store/memory.sqlite3`, sha256 `b887be6dfea09631ba3cb7b6efc2a17e312bc09068f619198502a22fe5387157`, **6,103 active records**, schema 4.
- Selection rule: the first **10 same-words** and first **10 different-words** in frozen file order whose gold id is in the **top 20** of the frozen store at selection time (`live_check=False`).
- Candidates: **31** (same **19/20**, different **12/20**); selected **20**, 10 + 10, shortfall 0.
- Same: `real-same-01`…`real-same-10`; different: `real-diff-22`, `24`, `25`, `26`, `30`, `32`, `33`, `34`, `37`, `38`.
- Gold ranks: 1–7; the rank is kept per question in the report.

Both passes ran on a temporary copy. The source hash was `b887be6d…` before and after both runs; the source was not written. Each working copy was unchanged and was removed after its run.

## The arms

| Arm | Memory path | Thinking |
| --- | --- | --- |
| `packed` | the proxy's relevance-gated block, the shipped path: 5 records, 3,000 characters | off (shipped) |
| `tool_thinking_off` | `search_memory` + `read_record` tools; the model decides and must cite | off |
| `tool_thinking_on` | the same two tools | on |

One model is on the card at a time. The shipped Q4_K_M file and the shipped serve command are used; only `memory_root`, `memory_limit`, `memory_chars` and the template's `enable_thinking` differ. The tool arms do not get the file tools. The optional C arm (a short retrieval trace kept as procedural memory) is not built or run.

## The first real run, 2026-12-12

The committed harness ran from `scripts/measure_reasoning_memory.py`, unchanged from commit `5df0ba1` (sha256 `bdef7139b1c84c06…`). The worktree HEAD at the run was `662a0ce`; later unrelated files moved HEAD, the harness file did not change. The model was `F:/bubba-cache/gguf-speed/LFM3-1.7B-Q4_K_M.gguf` through `llama-server` at `E:/BubbaAI/tools/llama-b13132-cuda12`, context 8192, under the S1 interpreter (`E:/BubbaAIv2-s1-venv/Scripts/python.exe`). The three arms started and stopped one at a time; the final report was written at **2026-12-12T23:17:00Z**. The raw report is `reports/reasoning_memory_2026-12-12.json` (local, gitignored); the committed result file is `data/eval/memory/reasoning_memory_result_2026-12-12.json`.

The source store hash `b887be6d…` was unchanged after the run. The working copy hash was unchanged before and after and the copy was removed. The report records HEAD `662a0ce`, the five serving/loop/harness file hashes, and the other dirty paths it did not change.

### The first-run numbers

| Arm | Thinking | Hard gate (correct / sourced) | Used gold id | Content | Errors | Recorded tool calls | Visible answer (chars, mean) | Prompt tokens | Completion tokens | Wall mean (s) | Peak GPU (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `packed` | off | **3/20** | 6/20 | 12/20 | 0 | 0 | **889** (20 answers) | 15,965 | **4,763** | 2.683 | 1,752 |
| `tool_thinking_off` | off | **1/20** | 4/20 | 4/20 | 10 | 14 (10 answers; error calls not counted) | **273** (10 answers) | 19,725 (10 rows; 10 missing) | 1,844 (10 rows; 10 missing) | 2.392 | 1,751 |
| `tool_thinking_on` | on | **0/20** | 0/20 | 0/20 | 20 | 0 recorded (3 exhausted rows called tools; not recorded) | **0** | 0 (20 missing) | 0 (20 missing) | 4.335 | 1,765 |

- The hard gate is a **used gold record id** plus at least 0.5 of the answer-hint words and no refusal. A right hint without a source fails.
- The visible answer is the text **after** any ` thinking` block; the completion-token total is the full generated count, including reasoning. The packed answers are 131.8 words on average; the tool-off answers 38.9 words on average.
- The packed arm had **14 `length` finishes and 6 `stop`**; the 3 correct packed answers are `real-same-04` (`length`), `real-diff-22` (`length`) and `real-diff-30` (`stop`).
- The packed 3 are **quotes** from the gold record. The tool-off's one correct answer (`real-diff-34`) is **composed in its own words**, cites five record ids and is the only composed, correct answer in the whole run.
- The tool-on 0 calls and 0 tokens are the **old error path**, not the cost: the 3 exhausted rows did call tools. The next pass fixed the path and reran the 256 cap.

## The loop error fix

`ToolLoopError` now carries a `partial` record: the steps, finish reasons, timings, usage, memory and rounds spent before the loop stopped. `ToolLoopExhausted` takes the same record. The harness writes the calls and usage from that record even when the answer raises. The 256 rerun proves it:

- **20/20 answers called a tool**, **30 calls**, **16/20** gold records in a tool output, **0 visible answers**, **20 errors**, **17 cap finishes**, **3 exhausted**, and **0 caps before a tool**.
- **39,146 prompt tokens**, **7,607 completion tokens**, wall mean **2.925 s**, peak **1,748 MiB**.
- The old 256 report said **0 calls and 0 tokens**. That was a broken measurement. The new row keeps the calls and usage; nothing else changed.

A stream cut in the middle of a chunk also carries its state: the calls and usage already read are kept, and the call it was still emitting is recorded as a refused step ("the stream was cut before the tool call completed"). The 500 path carries the prior state too: the request that fails has no usage of its own, but the steps and earlier rounds are kept. The tool-off error rows are fixed in the harness but the tool-off arm was not rerun; its first-run calls and tokens remain floors, not the corrected total. The four new focused tests cover a cap after a tool call, a cap before any tool call, a server error and a truncated stream chunk, including the partial row; the harness has **11 passed**; with the two memory-off route tests the focused set is **13 passed**.

## The thinking-on cap table

Same 20 questions, same Q4 file, same tool system, same hard gate. The packed control is the unchanged 5/3,000 arm from the committed run. **1024 was not run**: the 768 arm produced 6 visible answers and 2 correct, so the loop no longer needed a higher cap, and a higher cap only adds cost.

| `max_tokens` | Visible answers | Answers that called a tool | Gold in a tool output | Source gate | Content gate | **Correct** | Cap reached | **Cap before a tool** | Tool calls | Prompt tokens | Completion tokens | Wall mean (s) | Peak (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **256** | **0** | **20** | **16** | 0 | 0 | **0** | 17 | **0** | 30 | 39,146 | 7,607 | 2.925 | 1,748 |
| **512** | **3** | **20** | **17** | 2 | 1 | **0** | 9 | **0** | 54 | 70,627 | 17,794 | 8.710 | 1,806 |
| **768** | **6** | **20** | **17** | 5 | 3 | **2** | 2 | **0** | 68 | 92,414 | 22,618 | 10.585 | 1,839 |
| 1024 | not run | — | — | — | — | — | — | — | — | — | — | — | — |
| **packed 5/3,000 (control)** | **20** | 0 | 6 (in answers) | 6 | 12 | **3** | 14 | 0 | 0 | 15,965 | 4,763 | 2.683 | 1,752 |

The packed control is a **prior-shape arm**: its rows predate `rounds`, `cap_reached`, `cap_before_tool` and `used_gold`, so its cap counts are read from `finish_reasons`, not from the new keys.

- **The cap never lands before a tool call.** At every cap the model calls a tool first; the cap lands on the **next round**, after the tool result. The earlier "cap before a tool" reading was the old error path's missing calls, not the model's behaviour. The 256 arm called tools in all 20 answers and put the gold record in 16 tool outputs; it still produced no visible answer.
- **The cap has to reach 768 before the model answers enough to score.** 256: 0 visible. 512: 3 visible, 2 source, 1 content, **0 correct**, 17 errors. 768: 6 visible, 5 source, 3 content, **2 correct**, 14 errors, 2 caps, 12 exhausted.
- **The tool path still loses to packed.** 2/20 against 3/20, with **92,414** prompt tokens against **15,965** (5.8x) and **10.585 s** against **2.683 s** (3.9x). The completion total is **22,618** against **4,763** (4.7x). It also made 68 tool calls against 0.
- **At 1.7B the tool path needs a 768-token round to answer at all**, and even then it scores **2/20** against the packed **3/20**. The bigger cap also buys a bigger **prompt** budget per turn, because the model has to carry the tool rounds: the mean prompt is **4,620.7** tokens against **798.2**. No routing rule is shipped; the packed path stays the default.
- The 512 and 768 answers are scored on the same gate. The 3 correct **5/3,000** answers all quote the gold record; the 768 tool answers are not a better route just because they cite a gold id in a tool output.

## The packed block sizes

The question was whether the shipped blocks are too long for the 256-token answer budget. The control is the committed 5/3,000 arm, unchanged; the two new runs use the same 20 questions, the shipped Q4 file and `max_tokens=256`. The shorter block keeps all 20 answers visible and cuts `length` from 14 to 9.

| Block | **Correct** | Source gate | Content gate | `length` | Refusals | Visible answers | Prompt tokens | Completion tokens | Wall mean (s) | Peak (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **5 records / 3,000 chars (shipped, control)** | **3/20** | 6 | 12 | **14** | 0 | 20 | 15,965 | 4,763 | 2.683 | 1,752 |
| **3 records / 1,500 chars** | **5/20** | 7 | 10 | **9** | 1 | 20 | 7,559 | 3,952 | 2.334 | 1,762 |
| **2 records / 1,000 chars** | **0/20** | 3 | 4 | **4** | 8 | 20 | 5,108 | 3,014 | 1.896 | 2,041 |

- **Yes, the shipped block is too long for the answer budget.** The 5/3,000 block hit `length` on **14/20** answers. The 3/1,500 block hit `length` on **9/20**, passed the source gate 7 times and the content gate 10 times, and scored **5/20** on the hard gate, two more than the shipped block. It does that while using **half** the prompt tokens (**7,559** against 15,965) and a shorter wall (**2.334 s** against 2.683 s).
- **The 2/1,000 block is too small.** It drops to 3 source, 4 content and **8 refusals**, with **0/20** correct and 4/20 `length`: the two records often do not include the gold, and the model refuses instead of inventing. It is cheaper but not a valid replacement.
- **The numbers point to 3 records / 1,500 characters.** It is the measured best of the three; it cuts `length` from 14 to 9 but does not remove it, and it keeps the answer budget in the model's range. The shipped default is **not changed**: the 5/3,000 block remains the default until the next pass adopts the measured block. The 2,041 MiB peak in the 2/1,000 run is the highest in the pass; the 5/3,000 and 3/1,500 peaks are 1,752 and 1,762 MiB.

## Thinking on with memory off is a diagnostic, not a route

The committed arms do not include thinking on with memory off. A separate diagnostic ran the same 20 questions, the same Q4 file and the same 256-token cap, with **no memory block and no tools**, thinking on. It is not a fourth arm. All **20/20** requests returned 200 with **0 visible answer characters** and **256 completion tokens** in `reasoning_content`: **5,120** completion tokens, all reasoning, **0** sourced, **0** correct. The mean wall was **2.366 s**; the peak was **1,759 MiB**. The model never reached a final answer inside the cap. The diagnostic is `reports/reasoning_memory_off_probe_2026-12-12.json` (local); its rows are in the result file.

That diagnostic cannot be routed. The rule is now in the code:

- `bubba/serving/memory.py` has `memory_off_meta()` and `MEMORY_OFF_REASON`: `used` empty, `sourced` false, **`unsourced` true**, with the reason "memory is off for this request; the answer is not memory-grounded". `prepare_chat` still returns no block for `memory:false`.
- `bubba/serving/llamacpp.py` detects `memory:false` before the memory path, keeps the body unchanged, adds the marker to a finished answer as `bubba_memory` and sends the same marker in `X-Bubba-Memory`. The answer cannot read as memory-grounded because the result object is present and empty.
- `tests/test_serving_memory.py` runs the marker and the annotation: `used == []`, `sourced is False`, `unsourced is True`, and `bubba_memory` equals the marker. The two route tests (`test_memory_false_skips_retrieval_and_the_panel` and `test_a_switch_off_turn_uses_a_fake_upstream_and_no_memory`) now expect the marker instead of no `bubba_memory`. The focused set is **13 passed**: 11 in the harness and 2 memory-off route tests.

The route says **unsourced**; it does not imply the model used memory. The diagnostic remains a measurement only.

## Better answer and routing

**The packed arm is the better answer arm on the hard gate in the first run:** 3 correct against 1 for tool-off and 0 for tool-on at 256. **The next pass keeps that result and adds the fixed caps:** the best tool cap, 768, gets **2/20** at **92,414** prompt tokens and **10.585 s** per answer; the packed control gets **3/20** at **15,965** and **2.683 s**. The packed **3/1,500** variant gets **5/20** at **7,559** and **2.334 s**. No tool route is shipped. The 3/1,500 block is the measured improvement, but the default is unchanged in this pass.

The proposed routing rule was: **thinking on uses the tool path, thinking off uses the packed path.** The run does not support it:

- **Thinking on + tool path:** 0/20 at 256, 0/20 at 512, **2/20 at 768**. The 768 cap works mechanically but is worse than the packed 3/20 and costs 5.8x the prompt and 3.9x the wall. It is not a route at 1.7B.
- **Thinking off + packed path:** 3/20 with the shipped block, **5/20** with the measured 3/1,500 block. This is the only defensible path today; the default remains unchanged until the next pass adopts the block.
- **Thinking on + memory off:** only reasoning, no answer, 5,120 tokens; no record id can be cited. The answer is labelled **unsourced** by the code; it is not memory-grounded.

## The card

The first run's peaks: packed **1,752 MiB**, tool-off **1,751 MiB**, tool-on **1,765 MiB**. The next pass's peaks: 256 **1,748**, 512 **1,806**, 768 **1,839**, 3/1,500 **1,762**, 2/1,000 **2,041**; the overall peak is **2,041 MiB**. The last app (the 2/1,000 block) released with `health_after_http: 0`, `gpu_after_mb: 488`, `llama_server_running: false`, `card_busy: false` and `released: true`; the 768 cap and the 3/1,500 block each released at 473 MiB. The final independent check after the script: **`/health` 0** (connection refused), GPU **488 MiB**, `LlamaServer.current()` **null**, no `llama-server` process and `card_busy: false`. The card is free for Chat 4 on the CPU. The source store hash is `b887be6d…` before and after; the working copy hash is unchanged; the working copy is removed.

## What is recorded

One row per answer:

- `correct`: a used **gold** record id in the answer, at least 0.5 of the answer-hint content words, and no refusal. A right hint with no source fails.
- `source_ok`, `grounded`, `gold_cited`, `content_ok`, `hint_overlap`, `refusal`, `cited_ids`, `ungrounded_ids`, `invented_ids`.
- the raw answer and the answer hint, for audit;
- every tool call (name, arguments, round) and every tool output;
- prompt and output tokens per round, summed over the loop;
- wall time per answer;
- the peak GPU figure in MiB, polled with `nvidia-smi` every 0.25 s;
- `rounds`, `cap_reached`, `cap_before_tool` and `used_gold` on every row.

The summary adds `answers_with_visible`, `used_gold`, `caps_reached` and `caps_before_tool` for the cap table. The report shape is `data/eval/memory/reasoning_memory_report_shape.json`; it has a `row_shape` for every answer key, a `summary_shape` for every arm summary key, the units, the scoring rules and the code block.

The shape file also records the `code` state: the git HEAD, every dirty path, and the sha256 of the serving, loop and harness files. The packed control reads the proxy's `bubba_memory` annotation, so the exact worktree that produced it is part of the evidence.

## The CPU stub proof

`reports/reasoning_memory_stub_2026-12-12.json` is a **stub**, not a model result. The scripted answerer knows each question's gold id, so it can exercise the packed gate and the two tools:

- packed: **19/20**; the one miss is `real-diff-25`, whose gold is at rank **7** and outside the shipped 5-record block, so the stub refused. That is the harness measuring the shipped limit, not a model answer.
- `tool_thinking_off`: **20/20**, **40** tool calls (search + read), all sourced.
- `tool_thinking_on`: **20/20**, 40 calls; the stub does not use the template, so thinking is recorded, not exercised.
- The saved stub's `tool_use` names `tool_thinking_off` on wall time only: both arms tie on accuracy, source and calls, and the wall numbers move with cache noise. That is a wiring check, not a thinking result; the card run decides.
- No model, no card, no GPU figure; the stub's token counts are estimates and the report says so.
- The source store is unchanged; the working copy is removed after the report.

The focused CPU tests are **11 passed** in `tests/test_reasoning_memory_harness.py`; with the two memory-off route tests in `tests/test_serving_memory.py` the set is **13 passed**: the source gate (including a gold id that was not used), the report shape, the frozen store pin, the read tool, the two tool calls with a citation, the packed gate, the BGE config on the working copy, the cap-after-tool partial, the cap-before-tool partial, the server-error partial and the truncated-stream partial.

## What remains

- The **packed block** is measured: 3/1,500 gets 5/20 with 9/20 `length` (down from 14); the shipped 5/3,000 stays the default in this pass. The next pass can adopt 3/1,500 after review.
- The **thinking-on tool path is measured and not routed**: 2/20 at 768 against the packed 3/20, with 5.8x the prompt and 3.9x the wall.
- The **tool-off arm** is fixed in the harness but was not rerun; its first-run calls and tokens remain floors. A rerun would settle the corrected count, not the default.
- The **2/1,000 block** is too small: 0/20 with 8 refusals.
- The optional C arm (a short retrieval trace kept as procedural memory) is not built or run.
- No default config, serve command or prompt was changed; the shipped 5/3,000 block remains the default.

The next-pass run command was:

```text
E:/BubbaAIv2-s1-venv/Scripts/python.exe scripts/measure_reasoning_memory_caps.py
```

The result is `data/eval/memory/reasoning_memory_caps_2026-12-12.json`; the raw report is `E:/BubbaAIv2-tmp/reasoning_memory_caps_raw.json` (local; it is the temp working folder, not `reports/`). The source store was not written; the working copy was unchanged and removed. The card is free.

Evidence: `data/eval/memory/reasoning_memory_result_2026-12-12.json`, `data/eval/memory/reasoning_memory_caps_2026-12-12.json`, `data/eval/memory/reasoning_memory_report_shape.json`, `reports/reasoning_memory_2026-12-12.json` (local), `reports/reasoning_memory_off_probe_2026-12-12.json` (local), `E:/BubbaAIv2-tmp/reasoning_memory_caps_raw.json` (local), `scripts/measure_reasoning_memory.py`, `scripts/measure_reasoning_memory_caps.py`, `bubba/serving/tool_loop.py`, `bubba/serving/memory.py`, `bubba/serving/llamacpp.py`, `tests/test_reasoning_memory_harness.py`, `tests/test_serving_memory.py`.
