---
title: 2026-12-12 Serving Full Pass
tags: [serving, testing, live-store, speed, card]
status: done
updated: 2026-12-12
---

# Serving Full Pass

The serving group ran twice on the quiet card, and the live-store test ran as a real child under the S1 Python 3.12 venv. Both runs were clean: **54 passed, 0 skipped**. No assertion changed.

## Group counts

| Run | Result | Peak card | Models at once |
|---|---:|---:|---:|
| 1 | **54 passed in 93.06 s** | 2,023 MiB | 1 |
| 2 (repeat) | **54 passed in 112.37 s** | 1,941 MiB | 1 |

Command:

```powershell
E:\BubbaAIv2\.venv\Scripts\python.exe -m pytest tests\test_serving_llamacpp.py tests\test_serving_llama_lifecycle.py tests\test_serving_memory.py tests\test_serving_tool_loop.py tests\test_serving_tool_choice.py tests\test_serving_live_store.py -q -rs -p no:cacheprovider
```

The sampler read `nvidia-smi` and `tasklist` every 0.5 s. Run 1 had a model in 83 samples and run 2 in 71; the maximum `llama-server.exe` count was **1** in both. The card was 419-487 MiB before and after the groups, so the group had the card.

## The live-store child

- Direct S1 run: **1 passed in 7.07 s**.
- Run 2 child: pid **11296**, port **59280**, `memory_available:true`, **4 records used, 1 left out**, block **2,754/3,000**, `sourced:true`; the child and its port were gone after stop.
- The copy was `E:\BubbaAIv2-tmp\serving_live_6mvxfey2\memory\store\memory.sqlite3`; the owner's store was not opened.
- The shipped store at `E:/BubbaAIv2/store/memory.sqlite3` is **228 rows / 224 active** (3 superseded, 1 tombstone; 43 semantic, 184 episodic, 1 procedural), schema 4, hash `d39974472541a703f038b9942fcbc76636d236d5de88a97e3eb06e948a735bdf`, mtime 2026-12-12 14:45.
- The **6,103**-record store is `E:/BubbaAIv2/real-store/store/memory.sqlite3`, hash `b887be6dfea09631ba3cb7b6efc2a17e312bc09068f619198502a22fe5387157`, all 6,103 active semantic. It is the S7/S10 evaluation store, pinned by `tests/test_memory_paraphrase.py`. The serving config's `memory_root` is `E:/BubbaAIv2`, so the live test read the 228-row store.
- The live test did **not** fail on store size. No assertion was loosened and the test was not changed. A fixed hash assertion on a live writable store would fail after any chat turn; the static 6,103 store is the one with a hash pin.

## The 115 tok/s LM Studio number

The 115 tok/s is **consistent with a short-prompt number**. The 256k is a context setting, not 256k tokens in the prompt. On this card, with the shipped Q4_K_M file and `-c 262144`, the measured arms were **137.816** (Q4, 45 tokens), **92.385** (Q8_0, 45 tokens), **130.650** (Q4, f16 KV, 45 tokens) and **50.730** (Q4, 252,557 tokens). The full table is in [[The llama.cpp Serving Path]].

- The cache is not lazily grown in llama.cpp. The short run already peaks at 4,004 MiB; the `-lv 4` probe at 256k reports a KV buffer of **1,636 MiB** and **3,470 MiB** of model, KV and compute buffers. The full cache is allocated at load; generation scales with the tokens actually in the sequence, not the setting.
- KV type does not explain a 2.4x gap by itself: f16 KV is **130.650** against **137.816** q8_0 on the short prompt, 5% slower, and it uses more card.
- This build does not reproduce 115 with a Q8_0 short prompt: **92.385** against **137.816** Q4. A different build, KV setting, FA setting or batch path could move it.
- Flash attention and batch are testable: `-fa off` needs f16 KV in this build because the q8_0 V cache needs FA, and `-b`/`-ub` change prompt processing, not steady generation. They were not run; they can change speed, but they do not change the measured short/long difference.
- The public numbers near 115 are short-prompt and on other setups: [llamaperf](https://llamaperf.com/model/lfm3) has **112.29 tok/s** for LFM3-1.7B Q8 on an RTX 3060 Laptop 6GB with llama.cpp at pp2048/tg512; [llm-bench](https://llm-bench.io/models/lfm3-1-7b) has **96.4 tok/s** in LM Studio on an RX 7600 XT with Q8_0 at a 65,536-token setting; a [Qiita run](https://qiita.com/MameMame777/items/e1bba2c55668e2880e41) has **116 tok/s** for an Omni-2B Q8_0 model, not LFM3, at a 40,960 context. None is a 252k-token prompt. The LM Studio model card has no benchmark, and I found no public page that shows 115 at 256k tokens.
- **The shipped command did not change.**

## Card release

After the last arm, port 8090 had no listener and `curl http://127.0.0.1:8090/health` returned **000**; `nvidia-smi` showed **620-670 MiB** used of 12,288 MiB and `tasklist` had no `llama-server.exe`. `LM Studio.exe` (pid 10336) is open and its measured use moved during the checks; it was not closed. The serving model is released; the card has about 11.6 GiB free, above the 2,688 MiB gate, for Chat 3.

Evidence: `E:/BubbaAIv2-tmp/group_run1.log`, `group_run2.log`, `card_samples_run1.csv`, `card_samples.csv`, `s1_live_direct.log`, `live_store_evidence.json`, `speed_q4_short_256k.json`, `speed_q8_short_256k.json`, `speed_q4_f16kv_short_256k.json`, `measure_q4_long_256k.json`.
