# Plan: Bubba-Mix-v2

One dataset, one training pass, six skills at once, honest identity.
Research: `reports/bubba_mix_v2_research_2026-12-11.md`.
**Status: waiting for mrbubba's approval. Nothing is downloaded or built yet.**

---

## 0. The decision on the table

| Item | Value |
|---|---|
| Trainable tokens | **1,200,400,000** (1.7x `bubba-mix-v1`) |
| Held-out tokens | 12,000,000, never trained |
| Training window | `seq_len` **2048**, set by the batch-0 probe |
| Build disk on E: | ~105 GB peak, ~8 GB after cleanup |
| Build time | ~1-2 days, unattended, $0 |
| Training time at 211.9 tok/s (measured at 512 x 2) | **65 days; 65-100 until the 2048 probe** |
| Owner's target | 22T (0.0055% of it) |
| Honest cap for this model | ~1-3B specialty tokens |

Approving this plan approves **batch 0 and batch 1 only** unless he says
otherwise. Each later batch starts only after he sees its check output.

---

## 1. Preconditions (must be true before batch 1)

1. `configs/paths.json` → `datasets_root` = `E:/Datasets`. F: has 117 GB free and
   also holds snapshots and the token cache.
2. The interleaving fix is in (batch 0). A cached run must not read
   `01-code.npy` to `06-tools.npy` in order.
3. The step shape is measured: VRAM and tokens/s at `seq_len` 1024, 2048 and 4096,
   micro-batch 1, checkpointing on. Until then no build and no time promise.
4. A second eval path exists (batch 0). The trainer has one `dataset_path`.
5. No game or other CUDA work on the card during a run (the 62.9 vs 211.9 tok/s
   gap was a game).

---

## 2. Batch 0 — tooling and the step-shape probe (no mix bytes)

| Field | Value |
|---|---|
| Name | `v2-tooling` |
| Sources | none |
| Size | 0 bytes of mix data |
| Work | (a) new `scripts/build_mix_v2.py` — one builder, not 28 ad-hoc scripts; (b) new `scripts/build_cache_v2.py`, or a `--interleave` mode in `scripts/build_token_cache.py`, so one `.npy` holds every area; (c) `eval_dataset_path` in `RunConfig` and in `trainer/data.py`, read-only, with a test; (d) `configs/mix-v2.json` with the §4 weights; (e) the `seq_len` probe |

**Checks**

1. Build 200 rows from three sources. Count rows; confirm each parquet has only
   `text`/`messages`/`tools`; print 3 rows (one text, one chat, one with `tools`)
   and show the rendered chat template.
2. Build the cache on those 200 rows. Read cache file 1 and log the area of its
   first 50 rows from the `source` column. **Every file must show ≥3 areas.**
3. Probe: load the 7B export, step at `seq_len` 1024, 2048, 4096, micro-batch 1,
   checkpointing on, 20 steps each. Print peak VRAM and tokens/s. Pick the largest
   window that fits under 11 GB and that keeps ≥150 tokens/s.
4. Eval path: point `eval_dataset_path` at a 20k-token slice and show one eval
   loss in `metrics.jsonl`.
5. `ruff check` and the existing test suite pass.

**Exit:** checks 1-3 print real numbers. He sees the sample prompt and the
window decision. **The 65-100 day range becomes one number here.**

---

## 3. Batch 1 — replay + code (546M)

| Field | Value |
|---|---|
| Name | `v2-b1-replay-code` |
| Sources | v1 general 250M, v1 instruct 60M, `nvidia/OpenCodeInstruct` 90M, `nvidia/OpenCodeReasoning` split_1 50M, `ise-uiuc/Magicoder-OSS-Instruct-75K` 25M, `m-a-p/CodeFeedback-Filtered-Instruction` 20M, `bigcode/self-oss-instruct-sc2-exec-filter-50k` 20M, `nvidia/Nemotron-Pretraining-Code-v1` 31M |
| Download | ~17 GB (the v1 parts are on disk) |
| Converted | ~1.3 GB parquet |
| Filters | OpenCodeInstruct `average_test_score == 1` and `llm_judgement` 4-5; OpenCodeReasoning `split != test`; drop rows with no code block; cross-set de-dup before mixing; 10-gram decontaminate vs HumanEval/MBPP |

**Checks**

1. Row counts per source vs the card, printed `kept / seen` with the filter reason.
2. `tools` present on every OpenCodeInstruct row that ships tests.
3. Counted tokens on 4,000 sampled rows per source, scaled; each source's real
   total against its budget.
4. One full sample prompt per source.
5. Mean tokens/row and % cut at 2048.

**Exit:** every source is within ±20% of budget. If not, re-slice before batch 2.

---

## 4. Batch 2 — reasoning (221M)

| Field | Value |
|---|---|
| Name | `v2-b2-reasoning` |
| Sources | `open-r1/OpenThoughts-114k-math` 55M, `project-numina/NuminaMath-CoT` 70M, `open-r1/OpenR1-Math-220k` default 35M, `PrimeIntellect/SYNTHETIC-2-SFT-verified` 30M, `bespokelabs/Bespoke-Stratos-17k` 16M, `agentica-org/DeepScaleR-Preview-Dataset` 15M |
| Download | ~17 GB |
| Converted | ~0.7 GB |
| Filters | `correct == True` where the flag exists; 80% of rows ≤2048 tokens, the tail ≤4096; drop `amc_aime`/`olympiads` if AIME is a reported eval; drop the 100-row Machina test split |

**Checks**

1. Row counts and the length histogram (p50/p95/max) per source.
2. Counted tokens per source; % of rows cut at 2048.
3. Print 3 full samples: one short, one 2k, one 4k.
4. Confirm no row exceeds the chosen `seq_len` from batch 0.

**Exit:** reasoning is 221M ±10% and p95 length is under 2,048.

---

## 5. Batch 3 — tools + lookup (187M)

| Field | Value |
|---|---|
| Name | `v2-b3-tools` |
| Sources | `nvidia/Nemotron-SFT-Agentic-v4` `tool_calling` 55M, `Agent-Ark/Toucan-1.5M` `SFT` 45M, `Team-ACE/ToolACE` 30M, `Salesforce/xlam-function-calling-60k` 25M (gated; fallback `Salesforce/APIGen-MT-5k`), `nvidia/When2Call` `train_sft` 8M, lookup: `inclusionAI/ASearcher-train-data` 10M + WebDancer short-CoT 8M + `PeterJinGo/nq_hotpotqa_train` 6M |
| Download | ~20 GB |
| Converted | ~0.9 GB |
| Filters | normalise 4 tool encodings to one JSON `tools` column; drop rows with no schema; drop image rows; cap refusal/ask rows at 10% of the tool slice; never train on `When2Call` `test` |

**Checks**

1. Row counts and token counts per source.
2. One rendered prompt per encoding with the tool schema visible in the prompt.
3. Refusal/ask share of the whole tool slice (target 8-10%).
4. Count of parallel-call rows.
5. No row has an empty `tools` list.

**Exit:** the schema survives the chat template on all five encodings. This is the
check most likely to fail.

---

## 6. Batch 4 — memory (74M)

| Field | Value |
|---|---|
| Name | `v2-b4-memory` |
| Sources | `zai-org/LongCite-45k` rebuilt short 30M, Nemotron `knowledge_agent` 10M, `dgslibisey/MuSiQue` + `allenai/qasper` packs 18M, `RAGTruth` 6M, self-built store rows 10M |
| Download | ~6 GB |
| Converted | ~0.25 GB |
| Filters | prompt ≤ 4096; 2-6 chunks; keep cited sentences ±1 (SelfCite rule); HotpotQA stays out (CC-BY-SA) |

**Checks**

1. LongCite survival rate: kept / seen, and the token distribution of the kept rows.
2. Every citation id in every target string exists in the prompt legend (string
   match, not an LLM judge). Print the failure count.
3. Abstention share of the slice (target 20-30%).
4. Print 3 samples: answerable, unanswerable, contradictory.

**Exit:** 100% of citations resolve by string match, and the slice reaches 74M.

---

## 7. Batch 5 — agentic (172M)

| Field | Value |
|---|---|
| Name | `v2-b5-agentic` |
| Sources | `nvidia/Open-SWE-Traces` v2.0 `minisweagent` + `openhands` 60M, `SWE-bench/SWE-smith-trajectories` `tool` 40M, `nebius/SWE-rebench-openhands-trajectories` 32M, `nanoswe/nanoswe-trajs-261002` 25M, `openbmb/UltraData-SFT-Agent-2609` `Code-Agent` 15M |
| Download | ~29 GB |
| Converted | ~1.1 GB |
| Filters | `resolved == 1` first, then 10% unresolved for recovery; step-aligned segmentation at the batch-0 `seq_len` with observation masking; keep the last segment of every trajectory; loss mask on assistant tokens only; drop trajectories over 32 segments |

**Checks**

1. Trajectories in / rows out, and mean rows per trajectory.
2. Length histogram of the built rows; % at the window.
3. Assistant-token share per row (drop rows under 40%).
4. Print 2 full rows: a successful fix, and a failed call followed by recovery.
5. Repo-ID diff against the 12 SWE-bench repos; print any overlap.

**Exit:** no SWE-bench repo overlap and both printed rows end in a real action.

---

## 8. Batch 6 — identity (0.4M)

| Field | Value |
|---|---|
| Name | `v2-b6-identity` |
| Sources | self-written: 12 families x 40 prompts x 6 reps + 720 refresh rows = 3,600 rows |
| Download | none |
| Size | ~0.4M tokens |

**Checks**

1. Print one row from each of the 12 families.
2. Grep the rows and the whole mix for `OpenAI|Meta|Google|Anthropic|Alibaba|Inc|Labs`.
3. Count rows per family; confirm the 6 repetitions are shuffled, not adjacent.
4. Confirm provenance appears only in families 2, 8, 11 and 12.
5. Run the 22-question probe on the current model and record the baseline.

**Exit:** zero banned strings, 12 families present, baseline recorded.

---

## 9. Batch 7 — interleave, hold out, cache

| Field | Value |
|---|---|
| Name | `v2-b7-assemble` |
| Work | mix all areas by the §4 phase weights into 64 shards; shard 63 is the in-folder eval tail at `--eval-fraction 0.001`; write the 12M holdout as its own folder; build the interleaved cache |
| Size | 1,212.4M tokens total |

**Checks**

1. Each shard's area histogram within ±2% of the target weights.
2. Sum of shard tokens = 1,200,400,000 ±1%.
3. Rule check: for 1,000 random 10k-token windows, the area count is ≥5.
4. Holdout and training folders are disjoint (hash intersection = 0).
5. `iter_rows()` on the training folder: 20 consecutive rows show ≥4 areas.
6. Cache token total equals the parquet token count ±0.5%.
7. `--eval-fraction` produced a 1.2M-token tail, not 12M.

**Exit:** check 5 is the one that proves "all at once". If it fails, stop.

---

## 10. Batch 8 — pilot run (20M)

| Field | Value |
|---|---|
| Name | `v2-pilot-20m` |
| Data | the first 20M tokens of the assembled mix |
| Time | ~1.1 days at 211.9 tok/s |

**Checks**

1. Loss on the tool slice and the agentic slice falls at all.
2. A/B on packing, 2M tokens each, **both arms on the parquet path** (the cache
   path requires packing, so a cached "off" arm would measure the cache, not
   packing). Score the 100-prompt tool probe for call rate and exact-match.
3. Output length on the 20-prompt probe does not grow.
4. Held-out loss is finite and below the first-step loss.
5. Print one live answer to "who are you?" and one to "what are you based on?".

**Exit:** the packing answer is written down, and identity survives 20M tokens.

---

## 11. Batch 9 — the run (1.2B)

| Field | Value |
|---|---|
| Name | `v2-main` |
| Steps | 586,133 at 2,048 tokens/step (the batch-0 window) |
| Time | 65 days at 211.9 tok/s; the batch-0 probe replaces this number |
| Checkpoints | every 25k steps, keep the best held-out |

**Checks, weekly**

1. Held-out loss on `bubba-mix-v2-holdout`, through `eval_dataset_path` or
   `scripts/run_eval.py`.
2. Train token accuracy per area.
3. Tool call rate, refusal rate, citation resolution rate on the fixed probes.
4. Chat tone: 20 ordinary prompts, no "Bubba" leak.
5. General retention (MMLU subset, GSM8K) against the pre-run baseline.

**Stop rule:** held-out loss up on two consecutive evals, or token accuracy
pinned at 1.0, or the tool probe collapses to 0%/100%. Stop and keep the last
good checkpoint.

---

## 12. What I need from mrbubba to begin

1. **A yes to batch 0 and batch 1.**
2. **A yes to move `datasets_root` to `E:/Datasets`.** The ~100 GB build does not
   fit on F: with the snapshots.
3. **A yes to the honest target: 1.2B tokens, not 22T.** 22T is 3,290 years on
   this card and the model cannot absorb it. If he wants 22T in the counter, that
   is a separate, rented-hardware pretraining project, and it is not this mix.
4. **A ruling on licence grade R sources** (HotpotQA, Spider, WebLINX): keep them
   out of any build whose weights go public. Default: keep them out.
5. **A ruling on the run length.** If 65 days is too long, the honest options are
   a 400M-token mix (~22 days) or a rented 24 GB card.

No download starts until he answers.

---

## 13. Gap-filled slices (2026-12-11)

Added after the step-0 baseline. Evidence: `reports/mix_v2_gap_research_2026-12-11.md`.
Batches 0-9 above are unchanged; this section only re-cuts their contents.
**The total does not change: 1,200.4M trainable tokens.**

### 13.1 What changed

| Area | Was | Now | Change |
|---|---:|---:|---:|
| General replay | 310 | 310 | 0 |
| Code | 236 | 228 | **-8** |
| Agentic | 172 | 172 | 0 |
| Tools (incl. 24 lookup) | 187 | 187 | 0 |
| Memory | 74 | 74 | 0 |
| Reasoning | 221 | 229 | **+8** |
| Identity | 0.4 | 0.4 | 0 |
| **Total** | **1,200.4** | **1,200.4** | **0** |

Re-cut once more on 2026-12-11 from the measured checks (§13.10): the 12M
multi-needle slice is gone, **8M of it to reasoning and 4M to code rows that
carry tests**. Memory is back where it started, at 74M.

### 13.2 Reasoning: 229M, aimed at arithmetic not difficulty

| Slice | Was | Now |
|---|---:|---:|
| NuminaMath-CoT, `source != orca_math` | 70 | 67 |
| `microsoft/orca-math-word-problems-200k` (MIT) | 0 | 21 |
| OpenThoughts-114k-math | 55 | 55 |
| OpenR1-Math-220k | 35 | 25 |
| SYNTHETIC-2-SFT-verified | 30 | 30 |
| Bespoke-Stratos-17k | 16 | 10 |
| DeepScaleR-Preview | 15 | 8 |
| `TIGER-Lab/WebInstruct-CFT`, arithmetic-error rows | 0 | 10 |
| self-built binding-check rows | 0 | 3 |

NuminaMath already holds 153,334 `orca_math` rows. Filter them out before
adding Orca-Math, or the same questions are counted twice.

### 13.3 Code: 228M, +4M of rows that carry tests

| Slice | Was | Now |
|---|---:|---:|
| `nvidia/OpenCodeInstruct` | 90 | 122 |
| `nvidia/OpenCodeReasoning` `split_1` | 50 | 38 |
| Magicoder-OSS-Instruct-75K | 25 | 25 |
| CodeFeedback-Filtered-Instruction | 20 | 10 |
| self-oss-instruct-sc2-exec-filter-50k | 20 | 20 |
| `nvidia/Nemotron-Pretraining-Code-v1` | 31 | 0 |
| `BAAI/TACO`, non-empty `input_output` | 0 | 6 |
| `SWE-bench/SWE-smith-py`, short bug-fix | 0 | 4 |
| self-built return-contract asserts | 0 | 3 |

### 13.4 Tools: same 187M, real `tools` columns only

| Slice | Was | Now |
|---|---:|---:|
| Nemotron `tool_calling` | 55 | 55 |
| Toucan SFT, incl. 40k irrelevance | 45 | 56 |
| ToolACE, rebuilt with a `tools` column | 30 | 10 |
| xLAM-60k | 25 | 20 |
| When2Call `train_sft` | 8 | 10 |
| xlam-irrelevance-7.5k | 0 | 2 |
| Calc-X as native `run_calculation` calls | 0 | 10 |
| lookup | 24 | 24 |

### 13.5 Memory: 74M, and no multi-needle rows

LongCite 30, knowledge_agent 10, MuSiQue/Qasper 18, RAGTruth 6, store 10 = **74M**.
The 12M multi-needle slice is **cut to 0**. On a real 200-item set the model
scored **199/200 = 99.5% +/- 1.0** at about 1,000 tokens, at every depth and
with 1 or 3 needles, so there is no measured deficit for those rows to fix
(§13.10). The 12M went 8M to reasoning and 4M to code. Hold the needle rows
until a 4K-8K set shows a drop, then rebuild them from the FineWeb-edu slice
with the RULER generator (Apache-2.0 code, our own haystack).

### 13.6 Two corrections to the sections above

1. **`Salesforce/APIGen-MT-5k` is CC-BY-NC-4.0.** It is grade R, not a fallback
   for xLAM. Remove it from §5. If the xLAM gate blocks, use When2Call + Toucan.
2. **ToolACE is 11,300 rows, about 9-10M tokens.** The 30M in §5 was a 3x repeat
   of prose calls with no `tools` field. 10M is one epoch, and only after the
   rebuild.

### 13.7 Row shape rule (from `trainer/data.py`)

`data.py` keeps the head of a chat row (`ids[: seq_len + 1]`) and puts loss on
`ids[1:]`. So a row shaped "prompt -> solution -> asserts" loses the asserts at
2,048. For every code slice, **put the tests in the prompt** and the function
after it. The training row then has the same shape as the eval item.

The cache path chops the token stream on `seq_len + 1` boundaries, so a cached
run loses chat and tool boundaries. Tool and agentic rows must train on the
parquet path, or the cache must store row boundaries. Batch 0 must decide which.

### 13.8 The three checks, run on 2026-12-11

| Check | Result | What it changed |
|---|---|---|
| Greedy F16, 50 reasoning items | **37/50 = 74.0% +/- 12.2** | Nothing: the score is inside the band of the Q6_K 35-36/50, and the wrong products and the ball-bag misread are still there at greedy on unquantised weights. The 7/14 arithmetic miss is not sampling and not 4-bit. |
| 20 BFCL items, schema sent, `--jinja` | **0/20 native calls** | Batch 3 is blocked on the **chat template**, not the harness: the template has no `tools` block and no `tool_call` format, so the schema is dropped on the training side too. |
| 200-item needle set | **199/200 = 99.5% +/- 1.0** | The 12M multi-needle slice is cut to 0; 8M to reasoning, 4M to code. |

Details: `reports/batch0_probe_2026-12-11.md`.

### 13.9 New checks for the affected batches

- **Batch 2:** Orca-Math question-hash dedup against NuminaMath; print the kept
  count. WebInstruct-CFT: print the share of rows whose critique names an
  arithmetic error.
- **Batch 1:** count OpenCodeInstruct rows whose asserts fall past 2,048 tokens.
  If over 20%, rebuild as "tests in the prompt".
- **Batch 3:** every row must have a non-empty `tools` list; print the share of
  rows with a no-call target (target 8-10%).
- **Batch 4:** no needle rows this build. Before any come back, a 4K-8K
  needle set must show a drop; the 1K set is at 99.5%.
- **Batch 5:** no new tokens. Add a search-first filter and keep the first 3
  turns. Replace the order-recall item with a 40-item BFCL `multi_turn_base`
  slice.

### 13.10 What the batch-0 checks settled (2026-12-11)

1. **The needle slice is gone.** 199/200 is not a deficit to train against, so
   memory drops to 74M and the 12M moves: **8M to reasoning** (Orca-Math 15 ->
   21, Numina 65 -> 67, the same checked-arithmetic family) and **4M to code**
   (OpenCodeInstruct 118 -> 122, the only set whose rows carry tests in the
   prompt). Total stays 1,200.4M.
2. **The tool template is a bug outside this build.** `tokenizer_config.json`
   in `exports/bubba-7b-a1b-0125` has a 508-character chat template with no
   `tools` and no `tool_call`, so `apply_chat_template(tools=...)` has nothing
   to render the schema into, and BFCL is 0/20 even with the schema in the
   request. The tool slices are built as planned (187M, all with a real
   `tools` column), but **no native tool call is claimed until a template with
   a tools block and a tool-call format lands and BFCL is re-baselined on it.**
3. **The run length is about 32 days, not 65.** At `seq_len` 2048, batch 1,
   4-bit LoRA with checkpointing, the measured step is 432.9 tokens/s (median
   438.4), 4.4-5.1 s per step, 7.08 GB of VRAM allocated and 16.8 GB of peak
   RAM. 1,200.4M / 432.9 = 32.1 days. The card had a game on it during the
   measurement, so this is a floor.
4. **Batch 1 is built.** Replay 310.07M and code 219.00M, 764,833 rows, 387
   shards, 1.0 GB on E:, about 23 minutes. Code is 9.0M short: TACO ships a
   dataset script that `datasets` 5.x refuses (6M) and the self-built
   return-contract rows are not generated yet (3M). Details:
   `reports/batch1_2026-12-11.md`.
5. **Batch 2 is built.** Agentic 172.38M (83,738 segmented rows: whole
   trajectories were 12-20k tokens and the trainer keeps the head, so each is
   cut at message boundaries under 1,800) and reasoning 212.63M. Reasoning is
   16.4M short: OpenThoughts and DeepScaleR hold less than the report assumed
   once filtered, and the 3M binding rows have no generator yet. TACO stays out
   and its 6M came from sc2 plus 13,000 self-built return-contract rows. Mix
   standing: **923.1M of 1,200.4M (76.9%)**; tools 187M, memory 74M and identity
   0.4M are left. Details: `reports/batch2_2026-12-11.md`.
6. **Batch 3 is built, at 175.0M of 187M.** Every tool row carries a real
   `tools` schema and is rendered by the new template; the trainer now keeps
   `tool_calls` (it dropped them before). Rows are cut at call boundaries under
   1,800 tokens, and 32,257 oversize tool results were dropped rather than cut.
   The build counters add to 190.3M but a fresh encode of the stored rows gives
   **175,044,244**: unresolved, and the cache build re-measures every area.
   Mix standing: **1,098.2M of 1,200.4M (91.5%)**. Details:
   `reports/batch3_2026-12-11.md`.
7. **Batch 4 closed the last four gaps, and the mix is over target.** Memory
   74.0M (self-made long-horizon rows plus MuSiQue), the reasoning gap 16.4M,
   the tools gap 12.0M, identity 0.4M: 102.8M added. Every one of the eleven
   New slices re-measured to the token. Reading every shard back gives
   **1,306,969,006 = 108.9%**, because agentic (+83.5M) and code (+21.6M)
   measure higher on disk than their build counters. The mix was already
   100.3% before this batch. Agentic rows average 3,056 tokens and need
   re-segmenting under 1,800; trimming code's 24,488 extra rows would bring the
   mix to about 1,201M. Details: `reports/batch4_2026-12-12.md`.
8. **The export now records a hash.** `scripts/record_export_manifest.py`
   writes `bubba_export.json` with the sha256 of every file, including
   `model.safetensors.index.json`, and `scripts/export_hf.py` now records the
   index for a sharded folder. `TRAINWEBSITE_ALLOW_UNVERIFIED=1` stays for this
   build only and is no longer needed by a normal load.

## 14. Final state (2026-12-12, the mix is locked)

One number, read from disk, in `E:/Datasets/bubba-mix-v2/mix_manifest.json`:
`scripts/measure_mix.py` encodes every shard the way the trainer does.

| Area | Tokens | % of mix | Rows | Shards |
|---|---:|---:|---:|---:|
| general | 310,298,289 | 26.9% | 357,433 | 180 |
| reasoning | 229,682,864 | 19.9% | 378,058 | 195 |
| code | 228,192,113 | 19.8% | 408,923 | 221 |
| tools | 187,045,856 | 16.2% | 211,622 | 117 |
| agentic | 123,738,458 | 10.7% | 78,182 | 41 |
| memory | 73,997,994 | 6.4% | 73,750 | 40 |
| identity | 400,028 | 0.03% | 10,454 | 1 |
| **total** | **1,153,355,602** | **96.08%** | **1,518,422** | **795** |

1.7 GB on E:. Target 1,200,400,000. Short by 47,044,398.

1. **Agentic was cut again, to fit the window.** 83,738 rows were read back and
   cut at message boundaries under 1,800 tokens with the schema counted: a tool
   call always keeps its result, and the system and task turns repeat in every
   segment. 24,073 tool results too long for a whole row were shortened and
   marked `[truncated: the rest did not fit]`; 36,431 groups whose call alone
   filled a row were dropped, never split. 78,182 rows came out at 1,582 tokens
   on average, down from 3,056, so the whole area now fits what the trainer
   reads. The 44 old shards were deleted after the new ones measured equal.
2. **Agentic cannot hold 172M at 1,800 tokens a row.** 83,738 trajectories at
   1,800 tokens is a ceiling of 150.7M, and the real rows hold 123.7M. The
   planned 172M share is not reachable from this source without new data, so
   the mix stops at 96.08% instead of 100%.
3. **Code's extra rows were duplicates.** 41,483 rows on disk were exact copies
   of a row in an earlier shard, made when parallel builders took the same
   shard number; 9 shards were copies end to end. `scripts/dedupe_area.py`
   keeps the first copy, and the area now holds 408,923 rows at 228,192,113
   tokens, which is the 228M the plan asked for. 16,995 rows that a build
   counter had counted are not on disk at all: they were overwritten the same
   way. No distinct row was deleted.
4. **The two counters are replaced, not explained.** `mix_manifest.json` is the
   only set of numbers now; the old build counters for agentic and code are
   gone with the shards they counted. Every area above sums from its own shards.
5. **MuSiQue stays.** The authors' repository states "MuSiQue is distributed
   under a CC BY 4.0 License", its `LICENSE` file is the CC BY 4.0 text and
   GitHub reports `cc-by-4.0`; the TACL paper is CC BY 4.0 as well. CC BY 4.0
   allows commercial use, training and redistribution of the weights, with
   attribution to Trivedi et al., TACL 2022. The mirror `dgslibisey/MuSiQue` we
   read has no licence field, so it adds no permission of its own: credit the
   authors' release, and note that its seed passages come from SQuAD, Natural
   Questions, MLQA, T-REx and Zero-Shot RE, whose own terms were not read.
6. **The training command.** Import `E:/Datasets/bubba-mix-v2` on the Start
   page, choose it with `seq_len` 2048, and press Start. The site writes
   `runs/<run_id>/config.json` with `"dataset_path"` set to that folder, then
   runs, from `E:\BubbaAI`:

   ```
   set TRAINWEBSITE=1
   python -u TrainWebsite/trainer/train.py --config runs/<run_id>/config.json
   ```

   The run reads the parquet shards directly; no token cache is built for this
   mix, so the first epoch pays the encoding cost once.
