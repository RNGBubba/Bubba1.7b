---
title: S12 Reasoning-Loop Memory 2026-12-12
tags: [memory, serving, evaluation, reasoning]
status: harness ready; no model or card yet
updated: 2026-12-12
path: scripts/measure_reasoning_memory.py
---

# S12 Reasoning-Loop Memory 2026-12-12

The question is whether the model answers better when memory is **inside the reasoning loop** (a search tool and a read-one-record tool, chosen by the model) than when memory is **packed into the prompt** by today's relevance gate. This note records the design and the harness. It records no model result: the card was not taken, because Chat 3's live project proof goes first.

## The frozen subset

The questions and gold ids are the frozen real set, not new ones:

- File: `data/eval/memory/real_questions_frozen_2026-12-12.json`, frozen `2026-12-12`.
- Source: `data/eval/memory/real_questions.json`, sha256 `c1aec135…` (checked by the harness).
- Store: `E:/BubbaAIv2/real-store/store/memory.sqlite3`, sha256 `b887be6dfea09631ba3cb7b6efc2a17e312bc09068f619198502a22fe5387157`, **6,103 active records**, schema 4.
- Selection rule: the first **10 same-words** and first **10 different-words** in frozen file order whose gold id is in the **top 20** of the frozen store at selection time (`live_check=False`).
- Candidates: **31** (same **19/20**, different **12/20**); selected **20**, 10 + 10, shortfall 0.
- Same: `real-same-01`…`real-same-10`; different: `real-diff-22`, `24`, `25`, `26`, `30`, `32`, `33`, `34`, `37`, `38`.
- Gold ranks: 1–7; the rank is kept per question in the report.

The selection ran on a temporary copy of the store. The source hash was `b887be6d…` before and after; the source was not written. The working copy was also unchanged at selection time.

## The arms

| Arm | Memory path | Thinking |
| --- | --- | --- |
| `packed` | the proxy's relevance-gated block, the shipped path: 5 records, 3,000 characters | off (shipped) |
| `tool_thinking_off` | `search_memory` + `read_record` tools; the model decides and must cite | off |
| `tool_thinking_on` | the same two tools | on |

One model is on the card at a time. The shipped Q4_K_M file and the shipped serve command are used; only `memory_root` and the template's `enable_thinking` differ. The tool arms do not get the file tools. The optional C arm (a short retrieval trace kept as procedural memory) is not built or run.

The real run starts one `LlamaCppApp` per arm, waits for `/health`, runs the 20 questions, stops the app, checks the health number and the GPU figure, and only then starts the next arm. The report keeps the command for each arm.

## What is recorded

One row per answer:

- `correct`: a used **gold** record id in the answer, at least 0.5 of the answer-hint content words, and no refusal. A right hint with no source fails.
- `source_ok`, `grounded`, `gold_cited`, `content_ok`, `hint_overlap`, `refusal`, `cited_ids`, `ungrounded_ids`, `invented_ids`.
- the raw answer and the answer hint, for audit;
- every tool call (name, arguments, round) and every tool output;
- prompt and output tokens per round, summed over the loop;
- wall time per answer;
- the peak GPU figure in MiB, polled with `nvidia-smi` every 0.25 s.

The summary gives per-arm accuracy, source rate, tool calls, token totals and means, wall time mean/median/total and peak GPU. It compares each tool arm with the packed control: wall ratio, prompt-token ratio, output-token ratio and accuracy delta. The `more_expensive` string names the arm that costs more and by how much. A `cost_ranking` sorts the arms by mean wall time. `tool_use` names the better tool arm — accuracy first, then source rate, then fewer tool calls, then wall time — and says which metric decided; a real tie is reported as a tie.

The report also records the `code` state: the git HEAD, every dirty path, and the sha256 of the serving, loop and harness files. The packed control reads the proxy's `bubba_memory` annotation, so the exact worktree that produced it is part of the evidence.

The report shape is `data/eval/memory/reasoning_memory_report_shape.json`; it has a `row_shape` for every answer key, a `summary_shape` for every arm summary key, the units, the scoring rules and the code block. The run fills them.

## The CPU stub proof

`reports/reasoning_memory_stub_2026-12-12.json` is a **stub**, not a model result. The scripted answerer knows each question's gold id, so it can exercise the packed gate and the two tools:

- packed: **19/20**; the one miss is `real-diff-25`, whose gold is at rank **7** and outside the shipped 5-record block, so the stub refused. That is the harness measuring the shipped limit, not a model answer.
- `tool_thinking_off`: **20/20**, **40** tool calls (search + read), all sourced.
- `tool_thinking_on`: **20/20**, 40 calls; the stub does not use the template, so thinking is recorded, not exercised.
- The saved stub's `tool_use` names `tool_thinking_off` on wall time only: both arms tie on accuracy, source and calls, and the wall numbers move with cache noise. That is a wiring check, not a thinking result; the card run decides.
- No model, no card, no GPU figure; the stub's token counts are estimates and the report says so.
- The source store is unchanged; the working copy is removed after the report.

The focused CPU tests are **7 passed** in `tests/test_reasoning_memory_harness.py`: the source gate (including a gold id that was not used), the report shape, the frozen store pin, the read tool, the two tool calls with a citation, the packed gate, and the BGE config on the working copy.

## The next step

After Chat 3's live project proof has the card and releases it:

```text
E:/BubbaAIv2-s1-venv/Scripts/python.exe scripts/measure_reasoning_memory.py --select
E:/BubbaAIv2-s1-venv/Scripts/python.exe scripts/measure_reasoning_memory.py --stub
E:/BubbaAIv2-s1-venv/Scripts/python.exe scripts/measure_reasoning_memory.py --run
```

`--run` is the only mode that starts a model. It uses the S1 interpreter because the BGE store needs `fastembed`. The shipped serve command and the default config path are unchanged. The result belongs to the memory owner before any default-path decision.

Evidence: `reports/reasoning_memory_stub_2026-12-12.json`, `data/eval/memory/reasoning_memory_report_shape.json`, `scripts/measure_reasoning_memory.py`, `tests/test_reasoning_memory_harness.py`.
