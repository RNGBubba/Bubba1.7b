---
title: The Adapter Path
tags: [trainer, adapter, cache, result]
status: done
updated: 2026-12-13
summary: The adapter targets, geometry, cache defect and result file.
path: TrainWebsite/trainer/model_profile.py
---

The adapter reaches all three block types, the geometry comes from the model folder, and every run leaves a result file. This note gives the counts, the rules and the one defect that still shapes how the trainer generates.

Measured on the LFM3-1.7B base (now called Bubba1.7b) on 2026-12-12, on the copy at `F:/bubba-cache/scratch/lfm3-gate`. The report is `F:/bubba-cache/reports/lfm3_gate_2026-12-12.md`; the machine-readable counts are `artifacts.json` beside it.

## What the adapter reaches

| Layer type | Layers | Modules with an adapter | Modules on each layer |
|---|---:|---:|---|
| conv | 13 | 65 | `conv.in_proj`, `conv.out_proj`, `w1`, `w2`, `w3` |
| full attention | 6 | 48 | `q`, `k`, `v`, `o`, `gate`, `w1`, `w2`, `w3` |
| sliding attention | 5 | 40 | the same eight |
| **total** | **24** | **153** | 16,468,736 trainable weights at r=16, alpha=32 |

The part with no adapter is `conv.conv`: the depthwise `nn.Conv1d` kernel, 13 modules, 186,368 weights, 0.011% of the 1.7288B model. A low-rank update needs a linear map, and a depthwise convolution has none. Every `Lfm3RMSNorm` is unwrapped too; a norm has no projection to split.

So the plan line that said two thirds of the model would stay frozen was wrong, and it is corrected in place.

## The rule that keeps the counts honest

`model_profile.py` reads `layer_types` from the model's own `config.json`. No count lives in the code. After wrapping, it counts the adapted modules per layer index, joins that count to the config's type, and refuses to start when a type in the config got no adapter at all. The message names the type and its first layers, so a new base with a block this path cannot reach stops before the first step instead of training a partial adapter in silence.

The same module refuses an old base: a config with `olmoe`, `num_local_experts`, `moe_intermediate_size` or another old-base marker, or a `model_type` that is not `lfm3` (the architecture key; the release is Bubba1.7b), stops with a plain sentence. The message names the release: `this model is not the Bubba1.7b base (LFM3-1.7B)` and asks for the Bubba1.7b export.

## Per-type learning rates

Three optimiser groups, one rate each, set in the run config:

| Key | Falls back to | Group |
|---|---|---|
| `lr_conv` | `lr` | every conv block |
| `lr_attention` | `lr` | the full and sliding attention blocks |
| `lr_ffn` | `lr` | every feed-forward block |

A config with only `lr` behaves as it did before. A config with the three keys has them written into `result.json` under `learning_rates`, so the run can be repeated. A rate of zero is refused.

## The frozen-base hash

`baseguard.py` hashes every weight file in the model folder (`.safetensors`, `.bin`, `.pt`, `.pth`) before the load and again after the last checkpoint. A changed, added or missing file stops the run with the file names, and the run is marked failed. The combined hash is in `result.json` as `base_hash`, with each file's hash under `base_hash_files`.

A `.gguf` copy in the same folder is not hashed: it is another export, not the file this run loaded.

## The site seam

The rebuilt site keeps one job record and one run record in `TrainWebsite/runs/<run_id>/config.json`. The job record keys are `model_id`, `model_folder`, `dataset_id`, `context` and the job fields. The trainer reads `model_path`, `dataset_path` and `seq_len`, so the site writes both sets into that one file: `model_path` is the record's absolute `path` (not `folder`, which is only the name under a root), and `seq_len` equals `context`. Two measured runs found this: the first failed with `model folder is missing config.json: E:/BubbaAIv2/TrainWebsite/lfm3`.

The site starts `trainer/train.py` under the interpreter named by `trainer_python` in `configs/paths.json` (here `E:/BubbaAI/.venv/Scripts/python.exe`). It does not use its own Python, which has no torch.

When the process ends, the supervisor writes its own `result.json` (state, exit code, reason, status) and keeps the trainer's file under the `trainer` key. A finished run therefore has the loss curve, the base hash and the adapter path in the same file the page reads.

## The expert arm is gone

The expert LoRA branch, its kernel file, the four `expert_lora_*`/`expert_host_quantise` keys and the `legacy_moe_adapters` flag were cut on 2026-12-12: no accepted base can reach them, so they were dead code. The save, load and merge path stays and has no expert suffix or scaling left. A test asserts that no trainer file mentions the old names and that `train.py`, `lora.py`, `export.py` and `merge_stream.py` carry no branch for them.

## The result file

`result.json` is written once at the end of every run. [[Run Lifecycle]] lists the fields. The two that matter for a reviewer: `tokens_per_second` counts steps 2 to N only, so the first step's data wait is not in it, and `error` plus `log_tail` are filled for a failure, including a failure that happened before the loop started.

## The cache defect

**What happens.** With the Hugging Face cache on, `generate` writes the first token correctly and then repeats one token until it hits the limit: ` Paris###################`.

**Why.** Two faults, both inside the base's own code.

1. transformers 5.26 renamed the generation cache from `past_key_values` to `cache`. This base's `forward` still reads `past_key_values` and takes `**kwargs`, so the `cache` argument is swallowed and never read. Every decode step then runs on one token with no history.
2. When the cache is handed over under the old name by hand, the model produces a sentence but the cached answer still differs from the uncached answer at the fourth token, and the cache length does not grow after 19 decode steps. So a second fault remains in the cache path itself. The probe does not isolate which part of it; it proves the cached math is not the plain math.

Measurement: `cached_decode_is_safe` in `kvgen.py` compared the two arms on the prompt `The capital of France is`.

| Arm | First 8 tokens |
|---|---|
| cache off | a sentence, no repeat |
| cache on | ` Paris` then `#` repeated |

A one-name shim was tried and tested: it removed fault 1 and left fault 2, so it was not shipped. The cache stays off.

**What the trainer does.** `kvgen.py` is the only generation helper. It defaults to `use_cache=False`, and it refuses `use_cache=True` unless the caller passes `allow_unverified_cache=True`, which is a deliberate opt-in after a measurement. `collapse_reason` fails an answer that turns into one repeated token, and `assert_healthy` raises `RepeatLoop` with the text.

`tests/test_trainer_build.py::test_the_base_cache_still_loops_and_the_safe_path_does_not` runs the measurement on the real base. It passes today because the cached arm still loops. When the base or transformers fixes the cache, that test fails on purpose, so the default and this note change together.

## Limits at longer sequences

Measured 2026-12-12 on the copy with the trainer, batch 1, one adapter on the frozen 4-bit base. The 400-step row is the gate run; the rest used one 45,532-token text document, so every step really was that long. The raw rows are in `F:/bubba-cache/scratch/lfm3-gate/phase2-long/*/metrics.jsonl`.

| Sequence length | Peak card memory | Training speed | Note |
|---:|---:|---:|---|
| 2,048 | 3.854 GiB | 939 tokens/s | 400 steps, the gate run |
| 2,048 | 3.890 GiB | 1,027 tokens/s | 3 steps on the long document |
| 8,192 | 8.276 GiB | 954 tokens/s | 3 steps on the long document |
| 32,768 | 12,012 MiB used, 19.0 GB reserved | 86 tokens/s | one step in 380.8 s; stopped after step 1 |

The card holds 12,288 MiB, which is 12.0 GiB. At 32,768 the step used 12,012 MiB and PyTorch reserved 19.0 GB, so the run only continued by spilling into host memory: one step took 380.8 s (6.3 minutes) at 86.1 tokens/s, and a 400-step run at that length is not practical. **32,768 does not fit in video memory at batch 1.** It runs, slowly, and the numbers above are what that costs. From 2,048 to 8,192 the cost per token barely moves (939 to 954 tokens/s); at 32,768 it falls by 11 times, because the six full-attention layers and the card's limit take over.

One trap worth naming: with `packing: false` and rows shorter than `seq_len`, `seq_len` is only a cap. Measured: 4,467 tokens went through 3 steps at 2,048, at 8,192 and at 32,768 alike, so all three runs cost the same. The long numbers above only appear when the rows really are long.

The schema and the Train page accept up to 32,768, and the page warns above 8,192 with the numbers in the table. The same table is in the README under "Train your own".

## Tests

`tests/test_trainer_build.py` covers the geometry read, the old-base refusals, the adapter coverage refusal, the per-type rates, the hash guard, the result file on success and on failure, the repeat-loop guard, the rollback, and the answer check run end to end. The real-model tests need `BUBBA_LFM3_MODEL` (default `F:/bubba-cache/lfm3`) and a CUDA card, and skip without them.

The cache test generates 24 tokens, so it meets the "at least 20" rule, and it asserts the cached arm really loops. The trainer also refuses to start when any trainable tensor is not an adapter tensor, so a frozen base is checked at run time as well as in the tests. `test_save_load_and_merge_still_work` proves the kept path end to end, and `test_the_expert_arm_is_removed` proves the cut.
