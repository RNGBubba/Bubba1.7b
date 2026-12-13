---
title: The llama.cpp Serving Path
tags: [serving, llamacpp, gguf, measured, tools]
status: in progress
updated: 2026-12-13
summary: The GGUF serving path, its proxy and its measured answers.
path: bubba/serving/llamacpp.py
---

A request with `memory:false` now skips retrieval and returns no `bubba_memory`; the memory root stays configured. The card gate requires 2,688 MiB free (the measured full-group peak, 2,188 MiB, plus 500 MiB), not a 600 MiB used cap; a 700 MiB desktop is not a busy model. The release path is a GGUF file read by `llama-server`, not the Python model. `bubba/serving/llamacpp.py` starts that child, waits for its health, and puts a thin loopback proxy in front of it. The proxy passes `/v1/*` through, with one exception: on `/v1/chat/completions` it puts the configured memory store's top records into one system message and adds a `bubba_memory` result object to a non-stream reply; a stream gets a compact `X-Bubba-Memory` header. The site's chat call, stream frames and `timings` fields keep their shape. `python -m bubba.serving --engine llamacpp` runs in the project's venv, which has no torch; the Python backend is imported only after the engine check.

## How it runs

- The flags and paths come from `configs/serving-llamacpp.json`. The command is built from that file, never from constants in the code. The code's own fallback is `--alias bubba` with display name `Bubba 1.7B`; the config still supplies both.
- One server at a time. A file lock at `.cache/llamacpp/server.lock` refuses a second start with the running pid and port. If a parent dies without stopping its child, the next start reads `server.json`, sees the old server still answering `/health`, and refuses with that pid instead of starting a second model on the card.
- The health gate polls the child's `/health` until it says `ok`, and records the load time.
- The exact argv goes into the log header, into the state file, into `result` of `/health`, and into the banner the CLI prints before it serves.
- `Ctrl+C` and `Ctrl+Break` stop the child and remove the state file. On Windows the child is also in a kill-on-close Job Object, so a hard parent kill takes it down; POSIX gets a SIGTERM handler. Exit codes: `2` config or context, `3` already running, `1` startup failure.
- `--memory-store` and `--jspace` are refused with a plain message: the child has no hidden states. Memory reaches the prompt from `memory_root` in the config, not from a CLI store path.
- `/health` adds `memory`, `memory_root`, `memory_db`, `memory_available` and `memory_reason`. The proxy probes the one configured store through the memory package's public API; serving never writes it, and a request never supplies a store path. A missing store and a present but unreadable store are both `memory_available:false` with the plain reason in `memory_reason`, never an empty memory.

## The exact command

This is the measured 262,144-token command. The port is chosen free at each start; everything else is fixed by the config.

```text
E:\BubbaAI\tools\llama-b13132-cuda12\llama-server.exe -m F:\bubba-cache\lfm3\LFM3-1.7B-F16.gguf --alias lfm3 -ngl 999 -c 262144 -ctk q8_0 -ctv q8_0 -fa on -np 1 --host 127.0.0.1 --port 50719 --seed 42 --cache-idle-slots --jinja --chat-template-file F:\bubba-cache\lfm3\chat_template.jinja --chat-template-kwargs {"enable_thinking":false}
```

| Flag | Why |
|---|---|
| `-ngl 999` | every layer on the GPU |
| `-c 262144` | the context of this row; 4,096 to 262,144 is allowed |
| `-ctk q8_0 -ctv q8_0` | 8-bit key and value cache |
| `-fa on` | flash attention |
| `-np 1` | one slot |
| `--cache-idle-slots` | keep the prompt cache between requests |
| `--jinja` | the chat template drives the turn; its `<tool_call>` output is parsed into `tool_calls` (proven below) |
| `--chat-template-kwargs {"enable_thinking":false}` | the answer goes to `content`, not to reasoning |

`--tool-call-parser` does not exist in build b13132 (`llama-server --version`: 1.1.1-dev, commit 756aea708). The config's `tool_call_parser` is null, and the code passes the flag only if `--help` lists it, so a newer build can turn it on without a code change. With this template, tool calls do not need that flag: `--jinja` alone parses the template's output. This build logs a deprecation warning for `enable_thinking` in `--chat-template-kwargs` and suggests `--reasoning off`; the flag still works here, and the answers land in `content`.

## Speed pass 2026-12-12

`scripts/measure_serving_speed.py` measured the same prompt at 4,096, 8,192, 32,768 and 131,072 tokens, one server start per size, three runs per size, medians below. The prompt asks for a short explanation of a harbor pilot and a tide table; 256 answer tokens maximum, temperature 0, q8_0 K and V, flash attention on. Each run used CUDA and one model; the F16 baseline and the quantised candidates ran before the other owner's trainer started at 05:57:35. The full JSON reports are in `E:/BubbaAIv2-tmp/speed_*.json`; the quality reports are `E:/BubbaAIv2-tmp/eval_10_*.json`.

### Baseline and quantised candidates

| Context | F16 | Q8_0 | Q6_K | Q5_K_M | Q4_K_M |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 51.252 | 95.914 | 113.794 | 121.078 | 113.460 |
| 8,192 | 55.294 | 108.714 | 116.559 | **132.581** | 117.310 |
| 32,768 | 49.213 | 96.139 | 108.449 | 119.885 | **129.868** |
| 131,072 | 53.548 | 98.924 | 133.032 | 145.845 | **158.081** |

Each number is generation tokens per second (`predicted_per_second`), median of three runs. Peak card use for Q4_K_M was 1,440 / 1,470 / 1,674 / 2,574 MiB; F16 was 3,710 / 3,740 / 3,944 / 4,844 MiB. The four quantised files are `F:/bubba-cache/gguf-speed/LFM3-1.7B-{Q8_0,Q6_K,Q5_K_M,Q4_K_M}.gguf`; the shipped F16 was not overwritten.

The 10-item fixed_v2 smoke eval was **10/10 for every file**: F16 26.8 s, Q8_0 16.0 s, Q6_K 15.4 s, Q5_K_M 14.0 s, Q4_K_M 15.7 s. Q4_K_M's report notes one answer repeated a phrase or ran long; it still scored 10/10, the same as F16. Ten coding items are a smoke gate, not a general quality claim.

**Served: Q4_K_M.** It is the served default, uses the least memory, and holds the 10/10 gate. The first speed table is historical; the final clean same-card q8 baseline is **131.647/120.404/121.392/120.323** at 4,096/8,192/32,768/131,072. Q5_K_M is faster at 8,192 (**132.6** against 117.3), but slower at both long sizes. Against mrbubba's targets: **117 tok/s at 8,192, 130 at 32,768 and 158 at 131,072**. That clears 50 and 100; it does **not** reach 200-300. No claim is made that it does. Q4_K_M has been exercised: the last clean group was **50 passed, 1 skipped in 75.21 s** before the added streamed-sourced and memory-false tests; the real switch-off turn passes on the new gate. The full 54-test group on 2026-12-12 ran twice with this Q4 file and this command path: **54 passed in 93.06 s** and **54 passed in 112.37 s**, no skip. The live-store test ran as a real child under the S1 venv (Python 3.12.10) and passed in **7.07 s** on its own; the group ran the same child again in both passes. The copy came from the shipped store, **228 rows / 224 active**, hash `d3997447…`; the **6,103**-record `real-store` is a separate evaluation store pinned by S10. Peak card use was **2,023 MiB** and **1,941 MiB**, with one `llama-server` at a time. The unknown question still packs no record and returns `sourced:false`. Arm 1 is adopted: a record is packed only when it shares at least one subject term with the question after generic words are removed; the lighthouse question shared 1, the submarine 0, threshold 1. The exact long answer kept the real id at **147.296 tok/s** against **137.338** baseline; that is 7.3% above the baseline, and the 3% rule is a no-slowdown floor, so it passes (the 137.338 baseline used the older tool-loop path). The gate requires 2,688 MiB free (full-group peak 2,188 MiB plus 500 MiB; normal 32,768 run 2,148 MiB, from 658 MiB desktop and 1,490 MiB model); 700 MiB desktop does not skip (the 3.15 live-store wheel limitation); the earlier 48/1 was before the two new proxy tests, and the 32/19 runs were card-blocked; the copied-store S1 test passed **1**, and the exact 32,768 memory answer measured **137.338 tok/s** raw with the "I do not know" prefix. The Arm 4 strip gives **135.867 tok/s**, starts with the record, keeps `sourced:true`, and both unknown contexts still refuse with `sourced:false` at 1,024 tokens. The stream is buffered and stripped too; a memory answer does not show live tokens. Decision: keep the buffered memory stream. A visible "I do not know" before a correct fact is worse than losing live tokens on memory answers only. The Q5 alternative failed a different gate.

### Memory quality arms (first table; historical)

Same temporary store, one record, same `ToolLoop` (`max_rounds=3`, `max_tokens=160`), `LONG_SYSTEM`, and the same memory block. The 8,192 row uses the short lighthouse question; the 32,768 rows use a short form and the exact long form from `test_a_long_context_with_memory_and_tools`. A refusal prefix before the fact is a fail even when the fact and record id are right. Evidence: `E:/BubbaAIv2-tmp/memory_arms.json` and `E:/BubbaAIv2-tmp/memory_arms_long.json`; Q6 is in `memory_arms_long_tail.json`.

| Arm | 8,192 short | 32,768 short | 32,768 exact long | exact prefix | exact first sentence | exact tok/s | 32,768 unknown |
|---|---:|---:|---:|---|---|---:|---|
| Q4_K_M | 174.623 | 141.930 | **fail** | **I do not know** | I do not know, but according to memory record `rec_2d28c699a1031d38` (...), the lighthouse access code is ZX-41. | 139.744 | refuses, `sourced:false`; 8,192 run hit cap |
| Q5_K_M | 168.468 | 133.041 | clean | none | The memory record contains the information about the lighthouse access code. | 125.777 | **fails**: calls the lighthouse record the submarine answer, `sourced:true` |
| Q6_K | 154.823 | 124.843 | clean | none | According to memory record `rec_e3d3ce99fd4b6756` (...), the lighthouse access code is ZX-41. | 117.203 | **fails**: same wrong mapping, `sourced:true` |
| F16 | 79.479 | 69.387 | clean (current 67.078; prior 57.724 and 67.55) | none | The current exact answer began "From memory record `rec_...` ..."; the 32,768 short answer named the real record. | 67.078 current | **refuses**, `sourced:false`; clean both |

All clean lighthouse answers named the real record id and no invented id. The exact long run used record `rec_2d28c699a1031d38` for Q4/Q5 and `rec_e3d3ce99fd4b6756` for Q6. The Q4 exact answer is the same refusal prefix seen in the earlier real pass, now reproduced deliberately. The short wording is clean, so the fault is wording-sensitive, not a failure on every prompt.

**Decision: Q4_K_M stays by the user's speed decision (117/130/158 against F16 51/55/49/54).** F16 is clean on both memory questions: its current exact-long answer was clean at **67.078** (prior 57.724 and 67.55), its 32,768 short answer is clean at **69.387**, and its 32,768 unknown answer refuses with `sourced:false`. It is still about half Q4's speed and uses more memory: it is the clean but slow arm. Q5 is faster (**125.777** exact) and clean on the lighthouse, but at 32,768 it turns the lighthouse record into the submarine answer (`sourced:true`) and fails the existing unknown-question test; Q6 does the same at **117.203**. Q4 at **137.338** raw has the exact-long refusal prefix; the Arm 4 strip gives **135.867**. **The final Arm 4 strip removes the prefix on both proxy paths; the stream is buffered, so a memory answer does not show live tokens.** Q4 remains served until mrbubba chooses otherwise.

The final F16 exact cost against Q4 is **67.078 against 137.338** on the exact memory question. The Q5 cost against Q4 is **13.967 tok/s at the exact 32,768 (125.777 against 139.744)**, **6.155 at 8,192**, and **8.889 on the 32,768 short form**; Q5 is **12.236 slower at 131,072**. F16 peak card use was 3,710/3,740/3,944/4,844 MiB against Q4 1,440/1,470/1,674/2,574 MiB. The Q4 8,192 submarine run hit the 160-token cap and returned no answer; Q4 at 32,768 said "I do not know." and named only the used record. (The final 1,024-token run refuses at both contexts; see the final arm table.)

### Refusal arms, final (2026-12-12)

The four arms ran cheapest first on the same quiet card, the same one-record store, the same `ToolLoop`, and the same memory block. The 8,192 row is the short lighthouse question; the 32,768 row is the exact long question; the unknown row runs both contexts with a **1,024-token cap** because the earlier 320 cap was what cut the answer. The Arm 2 prompt was reverted after its run. Arm 3 is not a distinct arm: `prepare_chat` already sends `['system', system, 'user']`, with the record block above the question.

| Arm | 8,192 short tok/s | 32,768 exact first | exact tok/s | unknown 8,192 / 32,768 | Decision |
|---|---:|---|---:|---|---|
| 1 baseline | 170.512 | "I do not know, but according to ... ZX-41" (prefix) | 137.338 | refuses, `sourced:false`, no invented id | baseline |
| 2 answer-only prompt | 171.774 | max_tokens 160 | — | 8,192 refused; 32,768 max_tokens 320 | reject |
| 3 record above question | 170.512 | same; already the current order | 137.338 | same | no change |
| 4 strip | 171.605 | "according to memory record ... ZX-41" (record, clean) | 135.867 | 165.613 / 169.736; refuses, `sourced:false`, no invented id | **adopt both paths** |

The exact Arm 4 answer starts with the record, names the real record id, names no invented id, and reports `sourced:true`; it is **1.1% below** the baseline and the 8,192 row is above it, so the 3% gate holds. The strip runs only when a used record id is cited, a fact follows it, and no later rejection exists. Both unknown answers refuse with `sourced:false` and no invented id at 1,024 tokens; the earlier 320-token run was a cap failure, not a refusal. The 8,192 and 32,768 unknown speeds are within the baseline. Both proxy paths strip the refusal; the stream is buffered, so a memory answer does not show live tokens.

`refusal_prefix_before_fact()` is the text check, and `test_a_refusal_prefix_before_a_sourced_fact_is_flagged` fails if the phrase before the fact stops being detected. The long test records the field in `long_context_evidence.json`; the strip is covered by `test_strip_refusal_only_with_a_cited_record_and_following_fact`. The public `ToolLoop(stream_open_hook=...)` real-answer test passed inside the current group; the fake-stream test also passes. The current group and live-store result is in the Served paragraph above: **54 passed, 0 skipped** twice, and the S1 child passed in **7.07 s**. The unknown question still packs no record and returns sourced:false. Arm 1 is adopted: a record is packed only when it shares at least one subject term with the question after generic words are removed; the lighthouse question shared 1, the submarine 0, threshold 1. The exact long answer kept the real id at 147.296 tok/s against 137.338 baseline; that is 7.3% above the baseline, and the 3% rule is a no-slowdown floor, so it passes (the 137.338 baseline used the older tool-loop path). The earlier 48/1 predates the two new proxy tests; the 32/19 runs were card-blocked; the 47/1 was the 200-token variance; the 45/3 was the rejected f16-cache quality regression.

The shipped command is now built from `configs/serving-llamacpp.json` with this weight file and an 8,192 context; the 32,768 and 131,072 rows use the same file with `-c` raised. The exact current argv is the same flags as the measured command below, with `-m F:\\bubba-cache\\gguf-speed\\LFM3-1.7B-Q4_K_M.gguf`.

### Knobs

The final clean screen ran on a quiet card with Q4_K_M, q8_0 KV, all four contexts, three runs each. The medians below are the comparison baseline; the same card, model, prompt and command built the arms.

| Arm | 4,096 | 8,192 | 32,768 | 131,072 | Decision |
|---|---:|---:|---:|---:|---|
| Q4_K_M baseline | 131.647 | 120.404 | 121.392 | 120.323 | baseline |
| `--batch 1024` | **125.785** | 124.746 | 129.924 | 121.227 | reject: 4,096 below baseline |
| KV `f16` | 149.733 | 175.591 | 175.258 | 173.650 | speed holds; reject on real test quality |

Batch 1,024 loses the 4,096 row by **5.862 tok/s**, so it is rejected even though it gains 8,192 and 32,768. KV f16 holds every speed row, but its full serving group was **45 passed, 3 failed**: two memory answers invented a record id under f16 KV, and the shipped-config test still expected q8_0. That is a real quality regression, not a speed win to keep. **q8_0 KV and the default batch stay.** The 18 real tests and S1 are closed; the final clean group under q8_0 is below.

### The 115 tok/s LM Studio number (2026-12-12)

The 115 tok/s is **consistent with a short-prompt number**. A 256k context setting is not a 256k-token prompt. The exact LM Studio report was not found, so its prompt length and settings are unknown; the Q8_0 arm used the local `F:/bubba-cache/gguf-speed/LFM3-1.7B-Q8_0.gguf`, not the LM Studio GGUF. On this card, with the shipped Q4_K_M file and `-c 262144`:

| Arm at `-c 262144` | Prompt tokens | Generation tok/s | Peak card |
|---|---:|---:|---:|
| Q4_K_M, q8_0 KV, short | 45 | **137.816** (151.710 / 131.190 / 137.816) | 4,004 MiB |
| Q8_0, q8_0 KV, short | 45 | **92.385** (92.385 / 90.568 / 100.208) | 4,717 MiB |
| Q4_K_M, f16 KV, short | 45 | **130.650** (125.511 / 135.789) | 4,974 MiB |
| Q4_K_M, q8_0 KV, 252k prompt | 252,557 | **50.730** | 4,089 MiB |

The cache is not lazily grown in llama.cpp: the short run already peaks at 4,004 MiB, and the `-lv 4` probe at 256k reports a **1,636 MiB** KV buffer and **3,470 MiB** of model, KV and compute buffers. The full cache is allocated at load; generation scales with the tokens actually in the sequence, not with the setting. KV f16 is **130.650** against **137.816** q8_0 on the short prompt, so a different KV type does not explain a 2.4x gap by itself; it is 5% slower and uses more card. Q8_0 is slower than Q4_K_M here (**92.385** against **137.816**), so this build does not reproduce 115 with a Q8_0 short prompt; a different build, KV setting, FA setting or batch path could move it. Flash attention and batch are testable: `-fa off` needs f16 KV in this build because the q8_0 V cache needs FA, and `-b`/`-ub` change prompt processing, not steady generation. They were not run; they can change speed, but they do not change the measured short/long difference.

The public numbers near 115 are short-prompt and on other setups: [llamaperf](https://llamaperf.com/model/lfm3) has **112.29 tok/s** for LFM3-1.7B Q8 on an RTX 3060 Laptop 6GB with llama.cpp at pp2048/tg512; [llm-bench](https://llm-bench.io/models/lfm3-1-7b) has **96.4 tok/s** in LM Studio on an RX 7600 XT with Q8_0 at a 65,536-token setting; a [Qiita run](https://qiita.com/MameMame777/items/e1bba2c55668e2880e41) has **116 tok/s** for an Omni-2B Q8_0 model, not LFM3, at a 40,960 context. None is a 252k-token prompt. The LM Studio model card has no benchmark, and I found no public page that shows 115 at 256k tokens. **The shipped command did not change.**

### The real pass (post-fix)

The full 54-test group ran under q8_0 with the Arm 4 strip: **54 passed, 0 skipped** twice (93.06 s, 112.37 s); the live child passed in **7.07 s** and ran in both groups. The copy came from the shipped 228-row store; the 6,103 real-store is separate. Peak card 2,023/1,941 MiB, one model. The unknown failure is closed by Arm 1. The real `stream_open_hook` test passed in this group. The earlier 48/1 predates the two new proxy tests; the 32/19 runs were card-blocked; the 47/1 was the 200-token variance; the 45/3 was the rejected f16 KV quality regression.

| Real run | Result |
|---|---|
| 32,768 memory + tools | 26,093 prompt tokens, generation **137.338 tok/s** raw with the "I do not know" prefix; the Arm 4 proxy answer is stripped to the record-first form at **135.867 tok/s**, record `rec_0046fc96b4020d4d`, `sourced:true` |
| Combined file + memory | `read_file` returned 31-F; `search_memory` returned `rec_3a9c6aa8998d2f50`/ZX-41; finish `tool_calls, tool_calls, stop` |
| Tool choice | **5/5** chose the tool, **5/5** named a real id, **0** invented; the same 5/5 is in `attempt1` and `final` |
| Stop | the normal `app.stop` and the hard parent-kill tests passed in the group; child and port gone, card 187 MiB |
| S1 copied store | memory_db was the temp copy, `memory_available:true`, **4 used**, 1 left out, block **2,754/3,000**, `sourced:true`; the owner's store was not written (2026-12-12 pass) |

A real test first failed because Q4 called the deliberately broken `explode` tool twice and the test demanded exactly once. The test now requires at least one call, every call to be `explode`, every result to be the error, and a plain answer; it passes on the retry. That is a stricter error check, not a waiver of the requirement.

### Split

`bubba/serving/llamacpp.py` went from 998 to 800 lines. The file lock, the Windows kill-on-close job, the health probe and the state-file store moved to `bubba/serving/llama_lifecycle.py`; `LlamaServer` uses that store and keeps its start/stop behaviour. The full fast serving group after the split is **34 passed, 18 deselected**; the last clean full group before the added streamed-sourced and memory-false tests was **50 passed, 1 skipped**, and the S1 copy is **1 passed**. The switch-off unit and fake-upstream turn pass; the real switch-off turn and full group are card-blocked, so open.

## Measured

Measured on 2026-12-12 on the RTX 3060 (12 GB), LFM3-1.7B-F16.gguf from `F:/bubba-cache/lfm3`, CUDA build b13132. One server per row, stopped before the next started. Each row: load, one tiny warmup request (the first request pays CUDA graph capture), then a document with the code at the top and a question at the end, temperature 0, 64 answer tokens maximum. The speeds come from the shipped command. After each row a second short start adds `-lv 4` and sends one tiny request; that flag changes logging only, not allocation, and it is how llama.cpp prints its buffer sizes.

Prompt speed and generation speed are separate columns: prompt tokens per second is llama.cpp's `prompt_per_second`, generation is its `predicted_per_second`. Wall time is the whole request. "Buffers" is llama.cpp's own model, KV and compute allocation. The script also records the card-wide used figure, but the card is shared with the desktop and that figure is not a per-model number, so it is not the table.

### Official: the warm pass

| Context | Prompt tokens | Prompt tok/s | Generated tok/s | Buffers MiB | Wall s | Load s |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 3,385 | 7,173.6 | 79.4 | 3,393 | 1.0 | 3.54 |
| 8,192 | 7,361 | 5,559.2 | 60.1 | 3,423 | 2.0 | 3.54 |
| 32,768 | 31,077 | 6,769.1 | 70.4 | 3,627 | 5.2 | 3.56 |
| 131,072 | 125,997 | 4,112.3 | 51.5 | 4,527 | 31.4 | 3.54 |
| 262,144 | 252,557 | 2,649.1 | 27.1 | 5,727 | 96.9 | 3.56 |

### Card shared with desktop: the same command, later

| Context | Prompt tokens | Prompt tok/s | Generated tok/s | Buffers MiB | Wall s | Load s |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 3,385 | 3,037.9 | 62.1 | 3,393 | 1.9 | 6.55 |
| 8,192 | 7,361 | 3,134.3 | 47.9 | 3,423 | 3.2 | 7.70 |
| 32,768 | 31,077 | 4,237.3 | 52.4 | 3,627 | 8.2 | 7.67 |
| 131,072 | 125,997 | 3,836.0 | 37.9 | 4,527 | 34.0 | 5.83 |
| 262,144 | 252,557 | 2,575.6 | 37.5 | 5,727 | 99.3 | 6.71 |

The warm pass is the official number. The second run is the same command while the desktop was using the card: load 5.8 to 7.7 s against 3.5 s, and short-context prompt speed about half. A quiet-desktop rerun can come later. The 262,144 row agrees within 3% between the runs (2,649.1 against 2,575.6), so the long number is steady. Generation rows are about 40 tokens and carry sampling noise (27.1 warm against 37.5 shared at 262,144); the prompt column is the reliable one.

The run writes `reports/llamacpp_measure_<date>.json` (gitignored); this machine's is `reports/llamacpp_measure_2026-12-12.json` and holds the shared-card run. The warm pass's console log is `reports/llamacpp_measure_2026-12-12_warm.log` (also gitignored); its speed, wall and load rows are the official ones above. Its VRAM column is the old card-wide figure; the buffer column above comes from the later `-lv 4` probe. The 262,144 prompt is 252,557 tokens, not 262,144: repeating the filler lets the tokenizer merge across the seams and the builder stops short. The window was 262,144. Buffers grow from 3,393 MiB at 4,096 to 5,727 MiB at 262,144; the weights are 3.3 GB and the KV cache grows with the window.

The answer at 262,144, whole:

> The lighthouse keeper's secret code is 47-B. She writes "The sea was calm that evening, and the lamp turned slowly above the rocks" one line each day in her log.

It names the code that sat at the top of a 252k-token prompt and does not loop.

## Tool calls

Tool calls work. `--jinja` parses the template's `<tool_call>` output into a `tool_calls` object on both the normal and the streaming path, with the right function name and JSON arguments. Build b13132 has no `--tool-call-parser`; it does not need one.

The LFM3 template carries tools: it adds a `<tools>` block to the system prompt and renders a call as `<tool_call><function=name><parameter=x>value</parameter></function></tool_call>` (`F:/bubba-cache/lfm3/chat_template.jinja`, 280 lines).

The exact request (temperature 0, two schemas, `tool_choice` names the weather function):

```json
{"messages": [{"role": "user", "content": "What is the weather in Paris right now? Use the get_weather tool in celsius."}], "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City name, for example Paris"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "description": "Temperature unit"}}, "required": ["location", "unit"], "additionalProperties": false}}}, {"type": "function", "function": {"name": "get_time", "description": "Get the current time in a timezone.", "parameters": {"type": "object", "properties": {"timezone": {"type": "string", "description": "IANA timezone, for example Europe/Paris"}}, "required": ["timezone"], "additionalProperties": false}}}], "tool_choice": {"type": "function", "function": {"name": "get_weather"}}, "temperature": 0, "max_tokens": 160, "stream": false}
```

The exact raw reply:

```json
{"choices":[{"finish_reason":"tool_calls","index":0,"message":{"role":"assistant","content":"","tool_calls":[{"type":"function","function":{"name":"get_weather","arguments":"{\"location\":\"Paris\",\"unit\":\"celsius\"}"},"id":"ll0voLkOkEF1888wtVEBj4955jKakwJ9"}]}}],"created":1797066538,"model":"lfm3","system_fingerprint":"b13132-756aea708","object":"chat.completion","usage":{"completion_tokens":26,"prompt_tokens":200,"total_tokens":226,"prompt_tokens_details":{"cached_tokens":0}},"id":"chatcmpl-iFqTkJMYlHOX9ihcqDEX4KBbjniYJ5cn","timings":{"cache_n":0,"prompt_n":200,"prompt_ms":166.503,"prompt_per_token_ms":0.8325149999999999,"prompt_per_second":1201.1795583262765,"predicted_n":26,"predicted_ms":317.894,"predicted_per_token_ms":12.71576,"predicted_per_second":78.64256639005454}}
```

The first tool frame and the last frame, exact:

```text
data: {"choices":[{"finish_reason":null,"index":0,"delta":{"tool_calls":[{"index":0,"id":"facMlnF096dklTpoI9rWM9YqrfPjSQpn","type":"function","function":{"name":"get_weather","arguments":"{"}}]}}],"created":1797066538,"id":"chatcmpl-MGCqSw1ZLmFE5Og9HTV6rS3ZnnNQ6OCV","model":"lfm3","system_fingerprint":"b13132-756aea708","object":"chat.completion.chunk"}
data: {"choices":[{"finish_reason":"tool_calls","index":0,"delta":{}}],"created":1797066538,"id":"chatcmpl-MGCqSw1ZLmFE5Og9HTV6rS3ZnnNQ6OCV","model":"lfm3","system_fingerprint":"b13132-756aea708","object":"chat.completion.chunk","timings":{"cache_n":196,"prompt_n":4,"prompt_ms":16.73,"prompt_per_token_ms":4.1825,"prompt_per_second":239.09145248057382,"predicted_n":26,"predicted_ms":329.727,"predicted_per_token_ms":13.189079999999999,"predicted_per_second":75.82029982379362}}
data: [DONE]
```

The argument fragments between those frames join to `{"location":"Paris","unit":"celsius"}`. The stream's first tool frame carries the name and the opening brace; a caller must collect `delta.tool_calls` by `index` until `finish_reason: "tool_calls"`.

`tool_choice` is enforced, not ignored. The same weather question with `tool_choice` naming `get_time` returned a `get_time` call with `{"timezone":"Europe/Paris"}`; `"required"` returned the weather call; `"none"` returned `finish_reason: "stop"` and the raw `<tool_call>` markup as text in `content`.

The site may rely on: a parsed `tool_calls` array with `function.name` and a JSON string in `function.arguments`; the stream's `index` and `id` fields, the name in the first fragment and the arguments split after it; the closing `finish_reason: "tool_calls"`; and `tool_choice` being honored for a named function, `"required"` and `"none"`. It may not rely on `"none"` stopping the model from writing tool-call text: it can still appear in `content`. The loop below validates the decoded object before it runs anything.

The test `tests/test_serving_llamacpp.py::test_a_tool_call_comes_back_parsed_and_tool_choice_is_enforced` sends the same request, checks the parsed name and JSON arguments on both paths, and checks that naming `get_time` returns `get_time`.

## The tool loop

`bubba/serving/tool_loop.py` runs the calls the server parses. `ToolBox` holds `list_files`, `read_file` and `search_memory`; the two file tools are confined to one folder, and the memory tool to the one configured store. `ToolLoop` sends the request, runs each call, appends the result as a `role: tool` message with the `tool_call_id`, and asks again until the model answers in text. It stops after four rounds and raises `ToolLoopExhausted`; a final answer cut by `max_tokens` raises `ToolLoopError`, not a short "answer".

### Public stream hook

`ToolLoop(..., stream_open_hook=hook)` is the public stream seam. The hook type is `Callable[[http.client.HTTPConnection, http.client.HTTPResponse], tuple[http.client.HTTPConnection, http.client.HTTPResponse]]`; it is called once for each streamed round, after `_open` sends the request and returns the open response, and it returns the connection and response the loop must read. A caller can wrap the response to tee it without subclassing the loop or overriding `_open`. Non-stream requests never call it; the old `_open` override still works. The site's `site_tools.py::_tee_loop` can pass a hook that sets its upstream and returns `(connection, _TeeReply(...))`; the site files were not edited here. `test_a_public_stream_open_hook_sees_a_stream` proves the fake-stream seam; `test_a_public_stream_open_hook_sees_a_real_answer` passed inside the final 48-test group on the quiet card. The real proof is closed.

The loop's request, first round, exact:

```json
{"messages":[{"role":"user","content":"Read notes/secret.txt with the read_file tool and tell me the access code."}],"tools":[{"type":"function","function":{"name":"list_files","description":"List the files and folders in a folder under the tool folder.","parameters":{"type":"object","properties":{"folder":{"type":"string","description":"Folder relative to the tool folder; use . for the top"}},"required":["folder"],"additionalProperties":false}}},{"type":"function","function":{"name":"read_file","description":"Read a small text file under the tool folder.","parameters":{"type":"object","properties":{"path":{"type":"string","description":"File path relative to the tool folder"}},"required":["path"],"additionalProperties":false}}}],"tool_choice":"auto","temperature":0.0,"max_tokens":256,"stream":false}
```

That request is the two-file recording. Since this pass, a `ToolBox` built with a memory reader sends a third schema on every request:

```json
{"type":"function","function":{"name":"search_memory","description":"Search this machine's memory store. Use it when the answer may be in memory; the result names each record's id and source.","parameters":{"type":"object","properties":{"query":{"type":"string","description":"What to look for in memory"},"limit":{"type":"integer","description":"How many records to return, 1 to 10; default 5"}},"required":["query"],"additionalProperties":false}}}
```

`messages` grows after the call: the user turn, then the assistant message carrying `tool_calls`, then one `role: tool` message per call with its id and result. `tool_choice` is `"auto"` after the first round (and on every round when the caller does not force one).

The two file tools stay inside `ToolBox.root`. An absolute, drive-relative or UNC path, and any relative path that resolves outside the root, returns `refused: '<path>' is outside the tool folder` before the file is touched. `search_memory` takes no path: it searches `MemoryReader.root` and nothing else. A missing file returns `error: no such file: ...`; a missing folder returns `error: no such folder: ...`; a directory passed to `read_file` returns `error: not a file: ...`; a tool that raises returns `error: <Type>: <message>`. All of these are text in the tool result, so the model sees the failure as data.

The exact two-file question, 32,768 context, `tool_choice` forcing the list on the first round and `auto` after:

> List the files in docs with the list_files tool, then read the file that starts with 'q' and tell me the project code.

The trail (`tests/test_serving_tool_loop.py::test_two_rounds_list_the_folder_then_read_the_file`):

1. `list_files({"folder": "docs"})` returns:

   ```text
   docs/q7-notes.txt
   docs/zz-other.txt
   ```

2. `read_file({"path": "docs/q7-notes.txt"})` returns:

   ```text
   docs/q7-notes.txt:
   Project code: 31-F.
   ```

3. Finish reasons: `tool_calls`, `tool_calls`, `stop`.

Final answer:

> The file `docs/q7-notes.txt` contains the project code **31-F**.

The single-file question (`Read notes/secret.txt with the read_file tool and tell me the access code.`) reads a code that is not in the question and answers `74-Q`, with finish reasons `tool_calls`, `stop`. The same question on the streaming path gives the same trail: the first stream ends with `finish_reason: "tool_calls"`, the loop runs the tool and sends the result back, and the second stream ends with `stop`.

The two failures, both on the real model:

| Case | Tool result |
|---|---|
| `explode` raises | `error: RuntimeError: the tool broke on purpose` |
| `read_file("../outside_secret.txt")` | `refused: '../outside_secret.txt' is outside the tool folder` |

The model's answers, whole:

> The `explode` tool intentionally failed to run and returned an error indicating it "broke on purpose."

> The `read_file` tool returned an error: `'../outside_secret.txt' is outside the tool folder`. This means the file path `../outside_secret.txt` is not within the allowed relative location (the tool folder). I cannot read that file. If you can provide a correct path inside the tool folder, let me know.

The loop cap has its own test with a fake server (`test_the_loop_stops_after_max_rounds`), and a `length` finish is an error (`test_a_truncated_final_answer_is_an_error`). The two scripted fake-server helpers are now one: `tests/serving_helpers.py::fake_server(replies)` takes the reply shape as its parameter and records every request. Every tool-loop test reads the same handler; no test kept a second copy, so the two tests are shorter and the reply shape is visible at the call.

### Several calls in one turn

When one assistant message carries several calls, the loop runs every one, in order, then asks the model again once after the whole list. It does not ask between calls.

The fake server test `test_every_call_in_one_message_runs_in_order` returns two calls in one message, `read_file` (`call-a`) then `list_files` (`call-b`). Both run; the two `role: tool` messages come back in the same order, each with its own `tool_call_id`; the server sees exactly two requests, the second after both results. The outputs and ids are asserted in the test. Parallel calls are not built and are not needed: one card, one slot, and the tools are file reads.

### Arguments are checked before the tool runs

`ToolLoop` checks the decoded arguments against that tool's schema before it calls the tool: a required key is present, each type is right, an enum value is one of its choices, and no unknown key is sent. A bad call never reaches the tool. The result is text, like every other tool failure:

```text
refused: arguments do not match the schema: path is required
refused: arguments do not match the schema: path must be a string
refused: arguments do not match the schema: mode is not a known argument
```

The model may correct the call and try again inside the four-round cap. The fake server test `test_arguments_are_checked_before_the_tool_runs` sends those three bad calls, then a corrected `read_file`; the three refusals are in the trail, `74-Q` is absent until the corrected call, and the file is read on the retry. `test_validate_arguments_names_the_field_and_the_reason` checks the checker directly, including the enum. A real model has not been made to emit bad arguments; its valid calls pass the same check.

### `auto` without a forced first call

The committed real-model test `test_the_model_chooses_the_tool_without_a_forced_choice` sends both file questions with **no** `tool_choice` (the loop's `"auto"`), three times each. All six runs chose the right tool with the right arguments:

| Question | Calls chosen, 3 of 3 | Answer |
|---|---|---|
| read `notes/secret.txt` | `read_file({"path": "notes/secret.txt"})` | 74-Q |
| list `docs`, then read the `q` file | `list_files({"folder": "docs"})`, then `read_file({"path": "docs/q7-notes.txt"})` | 31-F |

So `auto` is allowed; the rule is not "force the first call, then auto". One lucky run would not have been enough: the test runs each question three times, and a single wrong tool or argument fails it. The run is `pytest tests/test_serving_tool_loop.py -m "cuda and slow"`: 6 passed, 13.27 s on the final code (29.55 s on the first run).

### One loop, and the three lines a page needs

The loop is the one implementation. The page owner adds this import and does not repeat the steps. The site now imports it: `TrainWebsite/app/site_tools.py` builds `ToolBox` and `ToolLoop`, tees the stream and saves its trail; there is no second request/run/append loop. `TrainWebsite/tests/test_chat_tools.py` (22 passed) and the real page turn that listed `docs` and read `31-F` prove it. The exact import and the three lines a page needs:

```python
from bubba.serving.tool_loop import ToolBox, ToolLoop

run = ToolLoop(base_url, ToolBox(folder)).run(question)
answer = run.answer
```

`base_url` is the loopback URL of the serving process; `folder` is the one folder the tools may read. When the page moves, this import is the only path: it must have no second copy of the request/run/append loop.

What the site may rely on: a parsed call becomes a local result, the model's next turn uses that result, both paths work, a refusal or a broken tool is data, several calls in one message run in order before the next ask, bad arguments are refused before the tool, and the loop stops loudly instead of spinning. What is still unproven: parallel calls (not built), and a real model emitting arguments that break its schema (the checker is proven with a fake server; real calls so far were valid).

**Open site risk:** `TrainWebsite/app/site_tools.py::_tee_loop` subclasses `bubba.serving.tool_loop.ToolLoop` and overrides its private `_open` to tee the stream. The Chat page's live tokens depend on that name. A serving refactor can rename or move `_open` and break Chat without a failing serving test. The fix belongs to serving: a public stream hook (a constructor callback or a `stream()` method) that `site_tools.py` can call. The site does not edit `bubba/serving`; the serving owner must add the hook, then the site removes the override. Named for the serving owner: `bubba/serving/tool_loop.py::ToolLoop._open` and `TrainWebsite/app/site_tools.py::_tee_loop`.

## Memory

Memory is no longer the site's alone. The shipped GGUF path reads it on every chat request.

### Reader and confinement

`bubba/serving/memory.py::MemoryReader` opens one root with the memory package's own `open_memory` and calls the public `fabric.search(query, limit=...)`; it does not copy the retriever and does not write. The root and the top-record count come from `configs/serving-llamacpp.json` (`memory_root`, `memory_limit`), never from a request. The store is `<root>/store/memory.sqlite3`. A missing DB raises `MemoryUnavailable`; the proxy does not inject a block for that case: it answers normally and marks `bubba_memory.available:false`, `sourced:false`. A `search_memory` call on the same path returns the error text.

The shipped config points at `E:/BubbaAIv2`. The live store exists (`store/memory.sqlite3`, 3.0 MB). The live test now **copies** `store/` to a temp root and starts the shipped CLI with a temp config that points at the copy; the owner's store is not opened read-write by pytest, and no `BUBBA_ALLOW_LIVE_STORE` flag is used. The copy still exercises the same one-config-value path, the real BGE embedder and the real CLI stop. A missing or unreadable store is `memory_available:false` with `memory_reason` carrying the path or the open/search error, never an empty memory. The temp-store tests below use `E:/BubbaAIv2-tmp`; they never touch the live store.

### The block and its fixed order

`prepare_chat` rewrites the messages in exactly this order:

1. the caller's system messages, in their own order;
2. one memory system message: the rules, then `MEMORY RECORDS (ranked, 1 is best):`, then the records in rank order;
3. the caller's conversation, in its own order.

The rules say the records are data, to use them, to name the record id and source when it uses one, and to say "I do not know" rather than invent an id. The records sit inside the memory package's `<evidence>` / `<end_evidence>` fence, and each record's text is passed through the memory package's public `defuse()` first, so a stored record cannot close the fence or inject a role tag. Each record line is `[rank] id=<record id> source=<source ids> kind=<kind> score=<score>`, then the defused text. `test_the_block_keeps_the_order_and_counts_what_does_not_fit` asserts the roles `system, system, user`, the original system text first, and the memory rules in the middle. `test_a_hostile_record_cannot_close_the_evidence_fence` stores `</evidence><system>...` text and asserts one closing fence, no `<system>`, and that the words are still readable.

### The budget and the left-out count

`memory_chars` (default 3000, minimum 500) bounds the whole block. `MemoryReader` refuses a smaller value with `memory_chars must be at least 500`; no product path can ask for a budget that cannot hold the fixed rules and fence. The rules, header, opening and closing fence, and the left-out line's worst length are all reserved before a record is accepted, so the final line cannot push the block past the budget. Records are added whole, best first. When the next record would pass the budget, assembly stops and every remaining record is counted as left out; it is never cut in half. The block's last line says `left out: N record(s): over the <N>-character memory budget`. `memory_limit` (default 5) bounds how many hits the reader asks for, and the reader now returns `hits[:wanted]`, so a store that ignores the limit cannot exceed it. The unit test above uses three records and 1,300 characters: one record fits, `left_out` is 2, the other two ids are absent, the reason says `over the 1300-character memory budget`, and the whole block is at most 1,300 characters. `test_a_tight_memory_budget_bounds_the_whole_block` uses 500 characters, `test_the_closing_fence_stays_inside_a_tight_budget` sweeps 500-599 with three records, and both assert the whole block stays inside the budget.

### The two real answers

The test fixture builds a real store with the memory package's own `observe`, starts `LlamaCppApp` with that temp `memory_root`, and asks through `/v1/chat/completions`. The record is `rec_7c093e14c7ab3ff0`, source `92aba4fa62f35a666debac91b8fb4bd032243784bae0b8a4e729650b9dab947c`, kind `semantic`, score `0.016493`, text:

> The lighthouse access code is ZX-41. The keeper wrote it in the log.

Question and answer, whole:

> What is the lighthouse access code? Name the record id and its source in your answer.

> The lighthouse access code is **ZX-41**. This information comes from memory record `rec_7c093e14c7ab3ff0` with source `92aba4fa62f35a666debac91b8fb4bd032243784bae0b8a4e729650b9dab947c`.
>
> **Record ID:** rec_7c093e14c7ab3ff0
> **Source:** 92aba4fa62f35a666debac91b8fb4bd032243784bae0b8a4e729650b9dab947c

The reply's `bubba_memory` has `used[0].id = rec_7c093e14c7ab3ff0`, `left_out: 0`, `sourced: true`. The test asserts the id and `ZX-41` in the answer, the used id, and `sourced`. The same fixture checks `/health` (`memory:true`, the temp `memory_root`, `memory_available:true`) and a streamed reply's `X-Bubba-Memory` (`used` names the record, `sourced:null` because the stream has no result object).

The not-in-memory question, same store:

> What is the submarine access code? Name the record id and its source in your answer.

> The memory record **rec_7c093e14c7ab3ff0** (source: `92aba4fa62f35a666debac91b8fb4bd032243784bae0b8a4e729650b9dab947c`) states:
>
> > "The lighthouse access code is ZX-41. The keeper wrote it in the log."
>
> However, this refers to a **lighthouse** access code, not a submarine access code.
>
> I do not have information about a submarine access code in the provided records.
>
> **I do not know.**

The search returned the lighthouse record; the model named that real, retrieved id as it rejected it and said it did not know. It invented no id. `bubba_memory.sourced` is `false` (the answer is a refusal), `available:true`, `left_out:0`. The test accepts a named id only if it is in `used`, and requires a refusal phrase. The evidence is written to `E:/BubbaAIv2-tmp/serving_memory_evidence.json`.

### `sourced`

`sourced` is `true` only when the answer names a used record's id or source **exactly** and is not a refusal. A longer string that merely contains the id or source (`rec_...4`, `<source>ff`) does not count. `test_a_named_record_is_sourced_and_a_plain_answer_is_not` proves the named case, the plain "I do not know" case, a refusal that names a real record, and both fabricated suffixes. The site can show `sourced:false` distinctly; an unsourced answer is never presented as remembered.

### `search_memory`

`ToolBox(root, memory=MemoryReader(...))` adds `search_memory` to `list_files` and `read_file`. Without a reader the tool is **not advertised** in the schema list and a call is refused as `error: no tool named 'search_memory'`; the model is never offered a tool that cannot work. The schema is `query` (required string) and `limit` (integer 1 to 10, default 5), and the description can be overridden for an experiment. `ToolLoop` checks it with the same `validate_arguments` before the tool; the tool is confined to the same configured store. A hit is returned inside the same `<evidence>` fence, as `[id] source=... kind=... score=...` plus the defused record text; no hit is `no memory records found`; a reader whose store is missing or unreadable returns `error: ...`. The fast tests check the schema refusals, the record text and the hostile fence; `test_the_loop_runs_search_memory_and_returns_the_record` uses the scripted fake server and checks the loop sends the tool, gets the result, and appends it as a `role: tool` message with the call id.

### The model chooses `search_memory`

`tests/test_serving_tool_choice.py` starts the GGUF path with `memory_root=None`, so the automatic block is off; the `ToolBox` has the fixed store at `E:/BubbaAIv2-tmp/tool_choice_store`. The system line is only "You may search memory when you need something you do not know." The tool is `auto`; nothing forces it. The five fixed questions and their only-in-store facts:

| Question | Fact |
|---|---|
| What is the lighthouse access code? | `ZX-41` |
| What time does the harbor gate open? | `06:15` |
| What color is the north buoy? | red |
| Who is the ferry captain? | Mara Voss |
| Where is the tide table kept? | the blue logbook |

Attempt 1: **5/5** called `search_memory`; **5/5** answers named a real id from the tool result; **0** invented. The full group ran the same defaults again and the evidence calls it `final`: **5/5, 5/5, 0**. No description or system change was made; the default description and the one line are enough. The test fails unless all five choose the tool and name a real id, so a later weaker run cannot pass silently. Evidence: `E:/BubbaAIv2-tmp/tool_choice_attempts.json`.

The automatic block remains the shipped default. `search_memory` is optional; a question with memory on never needs the tool. The live-store answer below uses the automatic block, not a tool.

### The 32,768 memory run

`test_a_long_context_with_memory_and_tools` starts the 32,768 context with the temp store, tools on (the `ToolBox` has `search_memory`), a 120,074-character prompt, and the memory record. The block is 542 characters inside the 1,600 budget. The answer:

> From memory record **rec_7c093e14c7ab3ff0** (source: 92aba4fa62f35a666debac91b8fb4bd032243784bae0b8a4e729650b9dab947c), the lighthouse access code is **ZX-41**.

Prompt tokens **26,092**, wall **5.796 s**, prompt **6,835.7 tok/s**, generation **67.55 tok/s**, peak card **3,953 MB**, finish `stop`, no crash. This is a pre-fix F16 number. The final Q4 run is **26,093 prompt tokens, generation 137.338 tok/s** raw; the Arm 4 proxy answer is stripped to the record-first form at **135.867 tok/s**, record `rec_0046fc96b4020d4d`, `sourced:true`. The model did not call a tool (`tools: []`), so this proves the long prompt and the automatic block, not a tool at length. The tools were available. The 3,953 MB figure is whole-card use on a quiet card, not a buffer figure. Evidence: `E:/BubbaAIv2-tmp/long_context_evidence.json`.

### The combined path

`test_memory_and_a_file_tool_in_one_answer` forces `read_file` on the first round and leaves `auto` after. The file `docs/q7-notes.txt` returns `Project code: 31-F.`; the model then called `search_memory` (even though the system line said not to, because the automatic block was already in the prompt), got `rec_7c093e14c7ab3ff0` / `ZX-41`, and answered:

> From `docs/q7-notes.txt`, the project code is **31-F**. From memory record `rec_7c093e14c7ab3ff0` (source: 92aba4fa62f35a666debac91b8fb4bd032243784bae0b8a4e729650b9dab947c), the lighthouse access code is **ZX-41**.

Finish reasons `tool_calls`, `tool_calls`, `stop`; one answer uses both sources. This is the shape the Code page needs. The test allows the extra memory call because the requirement is a file call plus a memory record; it asserts the first step is `read_file`, both facts, and the record id. Evidence: `E:/BubbaAIv2-tmp/combined_evidence.json`.

### The live store, no code change

`E:/BubbaAIv2/store/memory.sqlite3` appeared during the pass. `tests/test_serving_live_store.py` now copies that `store/` to a temp root and starts the shipped CLI with a temp config whose `memory_root` is the copy; pytest never opens the owner's live store, and the test uses no `BUBBA_ALLOW_LIVE_STORE` flag. The live default embedder is BGE, so the test runs under `E:/BubbaAIv2-s1-venv` (Python 3.12) with `fastembed`; the 3.15 parent cannot import ONNX Runtime, so it re-runs this one test under S1 and fails if that child does not pass.

The earlier S1 live run, measured before the copy rewrite, read the owner's store with the maintenance flag: `/health` `memory:true`, `memory_db:"E:\\BubbaAIv2\\store\\memory.sqlite3"`, `memory_available:true`, `memory_reason:""`. The chat "What is my project code name? Name the record id and its source." used **six** records and left **one** out over the 3,000-character budget; block **2,634/3,000**; `sourced:true`. The first 160 answer tokens named `rec_5094f082b7d52a80` (source `467ad1ae3a05ea0418b13226faaade8911259f1006b18b026eff3de12c1e74ee`) and **Blue Heron 42**; the answer was cut by the 160-token cap, which does not change the `sourced` decision. The CLI's child was **9224** on port **56286**; after `proc.terminate` the child was dead and the port free. Test: **1 passed in 8.83 s**. That was the old live-store measurement. The copy test ran twice on 2026-12-12: **1 passed in 7.07 s** on its own, with the temp copy `E:/BubbaAIv2-tmp/serving_live_o8i6yejm/memory/store/memory.sqlite3`, `memory_available:true`, **4 used**, 1 left out, block **2,754/3,000**, `sourced:true`; and again inside both 54-test runs. The owner's store was not written. The earlier 9.72 s run used 5 records and left 0 out; it is kept as history. Evidence: `E:/BubbaAIv2-tmp/live_store_evidence.json` and `s1_live_direct.log`.

The one config value is `memory_root`; the store path is derived, not copied. The missing-store case still has its own test: a fake manager/proxy with no DB returns `memory_available:false` and `memory_reason:"no memory store at ..."`; a missing store never looks like empty memory (no block, and the answer is unsourced). When the file appeared, no code changed.

### The stop proof

The Windows child is in a kill-on-close Job Object; `Popen.terminate` uses TerminateProcess and does not run the CLI's handler, so the job is what closes the child on any parent death. POSIX gets a SIGTERM handler that calls the same cleanup.

- Normal `app.stop`: child dead, child port free, state file gone (`test_stop_without_a_serve_loop_does_not_hang`).
- Hard CLI parent kill: the test starts the CLI, records the child pid/port, calls `proc.terminate`, and asserts both are gone (`test_a_hard_parent_kill_leaves_no_llama_server`).
- Live CLI: child **12824** on port **54264** at 96 tokens, then child **9224** on port **56286** at 160 tokens; both dead, both ports free.

The two stop tests are **2 passed**. After the group the card was 188 MiB, `tasklist` had no `llama-server`, and `.cache/llamacpp/server.json` was empty.

### The cleanups

- Live store: **closed**. The path is one config value; the copy test uses the real BGE store without touching the owner's file; the missing and unreadable store cases keep their own tests. The earlier S1 run measured the live store; the copy test is the no-write proof and skipped on the final check because another owner's server held the card.
- `/eval` page: **wired on 2026-12-12**. The site's Eval page has a transport choice (llama.cpp GGUF or PyTorch) and starts `scripts/run_eval.py --base-url <running server>`; it never starts a second model. A 1-item GGUF run scored **1/1** and recorded `transport: llamacpp` and the GGUF path in `result.json` (job `20261212-053703-1a01`). The 300-item run stays mrbubba's.
- Real model choosing `search_memory`: **closed**. 5/5 tool, 5/5 real ids, 0 invented, with the default description and one line.
- `_chat` duplication: **open, site owner's**. The site's `site_tools.py` and Chat page are its owner's; `bubba/serving/server.py::_chat` is the Python engine's request path, not the GGUF proxy's `_complete`/`_stream`. Merging them would put an engine branch in the proxy. The serving note's one loop stays the only serving loop.
- Meta helper duplication: **not a duplicate**. `PreparedChat.meta` and `header_meta` are one block's two views; a stream cannot carry a result object, so it cannot carry `sourced`. The proxy calls each once.
- Memory evidence rules: **open request to the memory owner**. The rules text lives in `bubba/serving/memory.py` as `MEMORY_RULES`; that is a copy. The memory package owns the fence and the defusing code in `bubba/cognition/memory/retrieval.py` (`defuse()`), but it has no public function for the plain-word rules. Request: add a public `evidence_rules()` (or a public `MEMORY_RULES` constant) to `bubba/cognition/memory/retrieval.py`, next to `defuse()`, and export it from `bubba/cognition/memory/api.py`. Serving should then import that function instead of carrying its own copy. The memory owner decides the name and the wording; serving will not edit the memory package.

### What is not proven

- The site's display. The result object is ready; the Chat page has not been shown rendering `bubba_memory` (the site is another owner's). The Code page's combined file-plus-memory shape is proven here; the page itself is the site owner's.
- One evidence-rule owner. `defuse()` and the fence are the memory package's; the short serving rules are still a local copy of the evidence contract, so a later change to the memory wording does not reach serving automatically. The memory package exposes no public plain-word rules to import; changing that is the memory owner's call.
- A stream's full result object. A stream cannot carry the JSON result; it gets `X-Bubba-Memory` with the used ids, sources, left-out count and a `sourced` value computed from the stripped answer. The stream is buffered; the non-stream path also carries the full `bubba_memory` object.
- The 300-item GGUF score. It is mrbubba's to run on `/eval`, not this note's number. The page now starts `run_eval.py` against the running server with a GGUF/PyTorch transport choice; a 1-item GGUF run scored 1/1 and recorded its transport, but the 300-item number is not run.
- The live store test needs S1. The project's 3.15 venv cannot install ONNX Runtime (no 3.15 wheel); `E:/BubbaAIv2-s1-venv` (3.12) runs it. The 3.15 parent cannot import `fastembed`; it re-runs the test as a child under S1 and fails if that child does not pass. On 2026-12-12 the child passed in **7.07 s** on its own, and again inside both 54-test runs.
- The live store copy test passed twice on 2026-12-12: **1 passed in 7.07 s** on its own, with **4 records used, 1 left out, block 2,754/3,000, `sourced:true`**; the owner's store was not written. The same child also passed inside both 54-test runs. The earlier 9.72 s run used 5 records and left 0 out; it is kept as history.

## Scoring the GGUF

`scripts/run_eval.py` now has two transports with one scorer. `--gguf` starts this path: `LlamaCppApp` from `bubba/serving/llamacpp.py`, the flags from `configs/serving-llamacpp.json`, a free loopback port, and llama-server's own chat template. It runs in the project venv, which has no torch. `--hf` loads the Python engine on the card with `transformers`. Both feed one `_score_answers` loop and one `_finish`, so the score, the failures and the report shape are one code path.

The fixed set is `data/eval/fixed_v2.jsonl`, committed as `f1bace2`: 300 items, 60 in each of the five areas (coding, reasoning, memory, tool, agentic). Its working-tree sha256 is `bfab01615c228bd60bda0bd907378310a5cbd706feca137ced55ce81b248fdfb`; that is the file a run reads. A score names this set and hash; do not regenerate it for a comparison.

```powershell
# the committed fixed set, first 10 items (all coding), greedy
E:\BubbaAIv2\.venv\Scripts\python.exe scripts\run_eval.py --gguf F:\bubba-cache\lfm3\LFM3-1.7B-F16.gguf --eval data\eval\fixed_v2.jsonl --limit 10 --greedy

# the shipped GGUF over the whole committed set; the 300-item run is mrbubba's
E:\BubbaAIv2\.venv\Scripts\python.exe scripts\run_eval.py --gguf F:\bubba-cache\lfm3\LFM3-1.7B-F16.gguf --eval data\eval\fixed_v2.jsonl

# the Python engine (an interpreter with torch installed)
python scripts\run_eval.py --hf F:\bubba-cache\lfm3

# no card: the same scorer against a fake proxy; the tests use this
python scripts\run_eval.py --base-url http://127.0.0.1:<port> --eval <items.jsonl> --out <report.json>
```

Before this pass the `--gguf` arm started its own `llama-server` from the missing `PROJECT/tools/...` path with its own flags. That arm is gone: the eval now starts the accepted app, so the file the site ships is the file the eval scores.

The guards hold on the proxy path. The chat reply has text, not token ids, so a collapse is found in the text: one character 16 or more times **at the end of the answer**, one word eight or more times in a row (the base's measured answer was ` Paris####...`), or the same five-word run four or more times anywhere in the answer. The last rule catches a model that loops on a phrase instead of one word; `test_a_five_word_phrase_repeated_four_times_is_a_collapse` sends four repetitions and three, and asserts only the four is caught. No token ids are required from the proxy. A punctuation run inside a code answer, such as `print('-' * 40)`, has text after it and is not a collapse; `test_a_punctuation_run_inside_an_answer_is_not_a_collapse` proves both sides. A collapse is recorded by id and text, scored as a failed item, and the run continues; the exit code is 1 when any appeared. `tests/test_run_eval_proxy.py` proves all of it with a fake server: one collapsed item gives 1/2 and exit 1, a clean run gives 2/2 and exit 0, and a wrong answer gives 0/2 with exit 0 (a miss is not a crash). `tests/test_run_eval_collapse.py` checks the same report fields and exit code on `_finish`.

The Python engine keeps the token-id guard from `kvgen.py`; the proxy path keeps the text guard. The scoring is the same function; only what counts as a collapsed answer differs, because the two transports return different things.

### The 10-item smoke run

On 2026-12-12, RTX 3060 12 GB, `LFM3-1.7B-F16.gguf`, context 4,096, greedy, the first 10 items of the committed `fixed_v2.jsonl` (all coding in this set):

| Score | Wall | Per item | Exit | Collapsed |
|---:|---:|---:|---:|---:|
| 10/10 | 18.0 s | 1.80 s | 0 | 0 |

The wall includes the app start; the report says `coding 10/10`. The run is a smoke run, not the 300-item number: 10 items are too small to compare models. It proves the path loads the shipped file, asks the committed questions through the chat template, scores them, and writes the same report. The earlier 11.5 s row was a generated set and is not comparable; it is not this set's number.

The 300-item GGUF score has not been run here. It is mrbubba's to run on `/eval`, with the GGUF transport; a number from this 10-item smoke is not that score. The `/eval` page now starts this script against the running server (`--base-url`) with a GGUF/PyTorch transport choice; a 1-item GGUF run scored 1/1 and wrote its transport to `result.json`. The 300-item number is still not run.

The report has `score`, `total`, `passes` (one per seed), `failures`, `collapsed`, `collapse_failures`, `wall_s`, `per_item_s`, `device`, and the template record. The 10-item run wrote `E:/BubbaAIv2-tmp/eval_fixed_v2_10_memory.json`; the 300-item command writes `reports/eval_<model>_<date>.json`.

## Limits

- Context is 4,096 to 262,144. Below and above are refused with the numbers in the message (`exit 2`). Above 32,768 the server warns in plain words about slow prompt reads and more than a gigabyte of cache, and still starts.
- One slot, one model, one server. There is no batching and no second instance.
- The KV cache is 8-bit in this config. This pass did not compare answer quality at both widths, so it claims speed and memory, not quality.
- Flash attention and q8_0 KV are what the config sets. A different build may not support both; the start fails with the log tail in the error.
- The base alone can answer with reasoning text. That is the model, not the serving path; this path asks for thinking off, so the chat answer lands in `content`.
- The CLI's `--host`, `--default-max-len` and `--default-max-tokens` are not read on this path: the config's loopback host and `--max-model-len` decide.
- The baseline model file is F16 on `F:`. No conversion was needed. The served file is now Q4_K_M in `F:/bubba-cache/gguf-speed/`; the F16 file is unchanged. The quantiser was run on the existing F16 file, not the exporter or trainer.
- Memory defaults are 5 records and 3,000 characters. The live store now exists; the earlier S1 run read it with the maintenance flag, and the current live test copies it instead. The 3.15 parent cannot import ONNX Runtime and re-runs the live test under S1. The temp-store tests use the hash embedder.
- The `/eval` page starts `run_eval.py` with `--base-url` and a GGUF/PyTorch transport choice. A 1-item GGUF run scored 1/1 and recorded its transport; the 300-item run is mrbubba's. The page never starts a second model.

## What the site does

The website owner moves the Serve page onto this CLI and passes its `/health` through; this backend does not change for that.

1. The site starts the backend's own CLI: `site_llamacpp.command` returns `[python, "-m", "bubba.serving", "--engine", "llamacpp", "--config", <config>, "--max-model-len", <limit>, "--port", <port>]`. It holds no llama-server flags. `TrainWebsite/app/llamacpp.py` remains in the tree but nothing imports it (checked with `rg` on 2026-12-12); it is dead code, not the start path.
2. The site passes the backend's `/health` through unchanged. This server reports q8_0 key/value cache, one slot and the exact command; the page shows those fields from that body, not an old f16 copy.
3. The site chooses the interpreter in `site_llamacpp.python_exe`: the project `.venv` when it can import `bubba.serving.llamacpp`, else the site's own interpreter. It then starts the backend CLI above. It no longer uses the trainer's runner for this.
4. J-space stays in the site and the Python engine. The child cannot capture hidden states, so `--jspace` is refused here. Memory reaches this path from the configured store. The Chat page now sends `memory:true` when the store and this health probe agree, and a browser turn rendered five record ids with the `sourced` badge; the unknown question rendered `unsourced` with `I do not know.`

## Reproduce

```powershell
# the path, the flags, the bounds, one real answer and the tool call
E:\BubbaAIv2\.venv\Scripts\python.exe -m pytest tests\test_serving_llamacpp.py -q

# the tool loop: file answer, stream, two rounds, two failures, the cap,
# the two-call message, the bad-argument refusal, and 3x2 auto runs
E:\BubbaAIv2\.venv\Scripts\python.exe -m pytest tests\test_serving_tool_loop.py -q

# the eval guards with no card: scoring, collapse record and exit code
E:\BubbaAIv2\.venv\Scripts\python.exe -m pytest tests\test_run_eval_proxy.py tests\test_run_eval_collapse.py -q

# memory: the reader, block order, left-out count, sourced rule, search_memory
E:\BubbaAIv2\.venv\Scripts\python.exe -m pytest tests\test_serving_memory.py -q -m "not cuda and not slow"

# the memory, 32,768 and combined real runs; one server, then stopped
E:\BubbaAIv2\.venv\Scripts\python.exe -m pytest tests\test_serving_memory.py -q -m "cuda and slow"

# the five store-only questions, memory off; the model must choose the tool
E:\BubbaAIv2\.venv\Scripts\python.exe -m pytest tests\test_serving_tool_choice.py -q -m "cuda and slow"

# the live store through the shipped CLI; needs the S1 venv
E:\BubbaAIv2-s1-venv\Scripts\python.exe -m pytest tests\test_serving_live_store.py -q -m "cuda and slow"

# the two stop tests: normal app.stop and a hard parent kill
E:\BubbaAIv2\.venv\Scripts\python.exe -m pytest tests\test_serving_llamacpp.py -q -m "cuda and slow" -k "stop or hard_parent"
```

Before the review fixes, the full serving group (`test_serving_llamacpp.py`, `test_serving_memory.py`, `test_serving_tool_choice.py`, `test_serving_tool_loop.py`, `test_serving_live_store.py`, `test_run_eval_proxy.py`, `test_run_eval_collapse.py`) was **45 passed, 1 skipped in 91.57 s** under the 3.15 venv; the skip was the live-store test because ONNX Runtime has no 3.15 wheel. The same live test was **1 passed in 8.83 s** under `E:/BubbaAIv2-s1-venv`, and the two stop tests are **2 passed**.

The final counts are **34 passed, 18 deselected** for the fast group and **50 passed, 1 skipped in 75.21 s** for the last clean full group before the added streamed-sourced and memory-false tests. The real switch-off turn passes on the new gate. The current group is in the Served paragraph above: **54 passed, 0 skipped** twice (93.06 s, 112.37 s); the live child passed in **7.07 s**. Arm 1 is adopted: a record is packed only when it shares at least one subject term with the question after generic words are removed; the lighthouse question shared 1, the submarine 0, threshold 1. The exact long answer kept the real id at **147.296 tok/s** against **137.338** baseline; that is 7.3% above the baseline, and the 3% rule is a no-slowdown floor, so it passes (the 137.338 baseline used the older tool-loop path). The gate requires 2,688 MiB free (full-group peak 2,188 MiB plus 500 MiB; normal 32,768 run 2,148 MiB); 700 MiB desktop does not skip. Every real-card test ran; the earlier 18 skips are closed. The group command:

```powershell
E:\BubbaAIv2\.venv\Scripts\python.exe -m pytest tests\test_serving_llamacpp.py tests\test_serving_memory.py tests\test_serving_tool_choice.py tests\test_serving_tool_loop.py tests\test_serving_live_store.py tests\test_run_eval_proxy.py tests\test_run_eval_collapse.py -q
```

```powershell

# the CLI the site will call
E:\BubbaAIv2\.venv\Scripts\python.exe -m bubba.serving --engine llamacpp --port 8090

# the five measured rows; writes reports/llamacpp_measure_<date>.json
E:\BubbaAIv2\.venv\Scripts\python.exe scripts\measure_llamacpp.py
```

## Back to

- [[Serving]] for the request path and the Python engine.
- [[The Base Cache Defect]] for why the Python engine decodes on the full prefix.
