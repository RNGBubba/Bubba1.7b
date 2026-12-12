---
title: 2026-12-12 Night Plan Proof
tags: [trainer, overnight, throughput, mix, plan]
status: done
updated: 2026-12-12
path: scripts/night_plan_run.py
---

# Night Plan Proof, 2026-12-12

The overnight run is safe and predictable: a checkpoint can be resumed exactly, a kill leaves the last checkpoint whole, and the preflight refuses with numbers. This pass answers the next question, before mrbubba presses start: **how long, how many tokens, how many checkpoints, how much disk, and what will the loss look like**. Nothing here started his real run. The three throughput runs are 20 steps and the proof is 200 steps, on a 92M-token sample of real rows from the real mix.

## 1. Dataset truth

Read from disk, not from a document:

| Item | Measured | Kind |
|---|---:|---|
| Shards | 795 | Exact, parquet metadata |
| Rows | 1,518,422 | Exact, parquet metadata |
| Manifest rows / shards | 1,518,422 / 795 | Agree |
| Documented tokens | 1,153,355,602 | The old base's tokenizer, all rows |
| LFM3 tokens, sampled | 1,097,990,371 | 61 shards, 121,179 rows, 92,066,122 LFM3 tokens |
| Difference | -4.8% | Within the sample's spread |

The 61 sampled shards are spread over all seven areas (10 each where an area has them), and each area is scaled by its rows. Per-shard means vary widely (general 331 to 3,055 tokens per row; code 146 to 982), so the estimate carries roughly ±4%. The documented 1.153B is the old tokenizer's count and lies inside that band, but it is not an LFM3 measurement. `vault/40 Data/The Mix.md` now carries this table; the night plan uses **1.098B LFM3 tokens** and says it is an estimate.

The same pass wrote a packed cache: 92,066,122 LFM3 tokens in four `.npy` files (train 69,049,590, eval 23,016,532), documents shuffled across areas. Files: `F:/bubba-cache/scratch/mix-sample/{mix-truth.json,cache/}`.

## 2. Packed throughput on the GPU

Real path, CUDA, packed 4,096-token rows from that cache, batch 1, rank 16, one model at a time:

| Run | Steps | Wall | Tokens/s | Loss |
|---|---:|---:|---:|---|
| throughput-1 | 20 | 133.9 s | 854.9 | 2.62098 -> 1.81513 |
| throughput-2 | 20 | 115.1 s | 1019.4 | 2.62098 -> 1.81018 |
| throughput-3 | 20 | 114.9 s | 1052.2 | 2.62098 -> 1.80869 |
| **Median** | | | **1019.4** | |

Tokens per step: **4,096** (81,920 tokens / 20 steps). The wall includes the model load (~35 s); the rate is the trainer's own training seconds. Earlier 55.2 tokens/s was measured on 288 short chat rows, 28.2 tokens per step; it was never a packed rate.

## 3. The plan for the night

At the **fresh 200-step rate, 1,036.5 tokens/s** (current trainer, one packed run on the same rows, loss 2.62 -> 1.01, wall 818.3 s), with a checkpoint every 50 steps and keep-5:

| Window | Steps | Tokens | Passes over the 1.098B mix | Checkpoints made | Kept | Disk peak |
|---|---:|---:|---:|---:|---:|---:|
| 8 h | 7,287 | 29,847,552 | 0.027 | 146 | 5 | 1.19 GB |
| 12 h | 10,931 | 44,773,376 | 0.041 | 219 | 5 | 1.19 GB |

**What this means.** The mix is 1.098B LFM3 tokens; 8 hours covers **0.03 of one pass**, and a full pass at this rate would take **about 12.3 days**. This question is closed: section 14 of `plans/bubba-mix-v2.md` locks the mix. Per the coordinator's instruction, there is no more data work; the mix runs as it stands and is revisited only if the pilot is flat. The printed night plan and the run length do not change. The night run trains an adapter on a small, real slice (29.8M or 44.8M tokens), not over the whole mix. The 2026-12-12 campaign's three 16-step runs measured **1,064.3**, a short-run upper bound; the plan does not use it. The earlier 1,019.4 plan was 7,167 and 10,751 steps; the earlier 200-step measured 1,050.1; both are replaced here.

The loss line is an expectation, not arithmetic: the short run below went **2.62098 -> 1.01337** over 200 steps on the same base and data. An 8-hour run continues on fresh tokens from the 69M-token train cache, so it will not repeat those 200 batches; expect the same kind of fall, not the same numbers. The preflight repeats the latest completed run's first/last loss and says it is a similar line, not a promise.

## 4. Disk forecast

| Item | Measured |
|---|---:|
| One checkpoint | 197,934,498 bytes (197.9 MB) |
| Keep rule | 5 |
| Peak checkpoints on disk | 6 (5 kept + 1 being written) |
| 8 h / 12 h peak | 1,187,606,988 bytes (1.19 GB) |
| Free on F: at plan time | 51.7 GB |
| Free on E: at the site's real preflight | 1,555 GB |
| Fits? | Yes, about 43 times over on F:, over 1,000 times on E: |

The preflight computes the same `(kept + 1) * checkpoint_bytes + 0.5 GB` and refuses before the base loads when the free space is smaller, naming both numbers. A test drives it with 1.50 GB free against a 1.72 GB plan and asserts the refusal contains both.

## 5. The short run against the plan

200 steps on the real packed sample, seed 3407, same base and rank:

| | Plan | Measured | Difference |
|---|---:|---:|---:|
| Steps | 200 | 200 | 0 |
| Wall | 803.6 s (from 1019.4 tok/s) | 808.8 s | +0.6% |
| Rate | 1019.4 tok/s | 1050.1 tok/s | +3.0% |
| Loss | 2.62 -> 1.81 over 20 steps (earlier runs) | 2.62098 -> 1.01337 over 200 steps | Lower; longer curve |
| Checkpoints | 4 made, 4 kept, 0.79 GB peak | 4 on disk | Agree |

The old plan's rate and duration held within 3%; the loss fell further than the 20-step line suggested. `short_run.problems` is empty. Result: `F:/bubba-cache/scratch/night-plan-run/short-run/result.json`. At the fresh 1,036.5 rate the same 200 steps plan **790.4 s**; the fresh 200-step wall was **818.3 s**, 3.5% above that target. The older 808.8 s run at 1,050.1 is superseded by the current-trainer run.

## 6. The preflight's plan line

Printed before the base loads and stored in `status.json` under `preflight.plan_line` (this is the 8-hour plan at the measured rate):

> About 8 h: 7,287 steps, 29.8M tokens (0.03 of one pass over the mix); a checkpoint every 50 steps (146 made, 5 kept, 1.19 GB on disk); a full pass would take about 12.3 days; 50.9 GB free; earlier runs on this base went 2.62 -> 1.01 over 200 steps; expect a similar line, not a promise; mix count used: 1.098B tokens.

The site's real preflight, run on the locked mix with no packed run in `TrainWebsite/runs`, used the calibration rate (1,019.4), read 1,518,422 rows, 1,097,990,371 LFM3 tokens (the `configs/mix-lfm3.json` estimate), a **197,934,842-byte** checkpoint from the site's runs and **1,555 GB free on E:**. Its line was: "About 8 h: 7,167 steps, 29.4M tokens (0.03 of one pass over the mix); a checkpoint every 50 steps (144 made, 5 kept, 1.19 GB on disk); a full pass would take about 12.5 days; 1555.0 GB free; mix count used: 1.098B tokens."

With the 2026-12-12 calibration (1,036.5 tokens/s, the fresh 200-step rate) the same 8-hour line becomes **7,287 steps / 29.8M tokens / 146 made / 1.19 GB**, and 12 hours is **10,931 steps / 44.8M tokens / 219 made / 1.19 GB**. The site owner still owns the page line; the values are in `configs/night-calibration.json`.

The trainer logs the same line as `plan: ...`.

## 7. What else this pass changed

- **Converter pin.** `tools/llama.cpp/PIN.json` now carries the upstream URL, the commit `aa16847d`, the SHA-256 of `convert_hf_to_gguf.py` and the GGUF marker. `scripts/fetch_llama_cpp.py --check` verifies the local copy; `--source <checkout>` copies and verifies; the default clones the pinned commit. Tested: the real copy passes, an offline copy passes, one appended byte fails. The 211 MB copy stays out of git.
- **A dead run from its own state.** `recover.py --json` prints `dead`, `verdict`, `resume_command` and the missing-state list. A test builds a `running` status with a dead pid and a complete checkpoint and checks `dead: true`. The state is now **`interrupted`**: the process never reached a verdict, `failed` would report an error that did not happen, and the resume path and the page already accept `interrupted`. Both recovery tests pass.
- **Tests.** 74 passed: 34 trainer build, 4 chain seams, 19 overnight, 14 night plan, 1 backup, 2 site path guard. The 9 full-suite failures from the earlier pass are outside these files and still the other owners'.

## 8. Rate campaign, 2026-12-12

One knob at a time on the packed mix, three runs per arm, seeds 3407-3409, **65,536 tokens per run**, target the same for every arm; the baseline and every arm used the real loader and one model on the card. Rate is the trainer's tokens/s; the loss is the last step at the same token count (2% band against the baseline: 1.364-1.420).

| Arm | tok/s median | Step s | Peak VRAM GiB | Peak RSS GiB | Loss last | Verdict |
|---|---:|---:|---:|---:|---:|---|
| Baseline (4,096 / b1 / GA1 / rank 16) | 1,064.3 | 3.85 | 5.395 | 2.0 | 1.392 | **kept** (short run; plan uses 1,036.5) |
| Grad-accum 2 | 1,071.9 | 7.64 | 5.38 | 2.0 | 1.598 | rejected, loss +14.8% |
| Grad-accum 4 | 1,076.2 | 15.22 | 5.38 | 2.0 | 2.113 | rejected, loss +51.8% |
| Grad-accum 8 | 1,064.6 | 30.78 | 5.38 | 2.0 | 2.231 | rejected, loss +60.3% |
| Batch 2 | 1,051.8 | 7.79 | 9.12 | 1.99 | 1.598 | rejected, loss +14.8% |
| Batch 4 | 758.5 | 21.60 | 11.737 | 6.61-8.08 | 2.111 | rejected, loss +51.7%; fits (11.7 of 12.0 GiB, 268 MiB free), slower |
| Workers 0 | 977.1 | 4.19 | 5.378 | 2.0 | 1.392 | loss within 2%, slower |
| Workers 4 | 991.1 | 4.13 | 5.378 | 2.01 | 1.392 | loss within 2%, slower |
| Pinned memory off | 1,056.8 | 3.88 | 5.884 | 2.0 | 1.393 | loss within 2%, 0.7% slower |
| TF32 off | 1,052.4 | 3.89 | 5.907 | 2.0 | 1.392 | loss within 2%, 1.1% slower |
| `torch.compile` on | 1,055.9 | 3.88 | 5.728 | 2.0 | 1.393 | first-step compile 0.59 s; 0.8% slower |
| Checkpoint every 10 steps | 1,049.7 | 3.90 | 5.778 | 2.07 | 1.393 | two saves per run; 0.27 s median per save |
| Sequence 2,048, batch 2 | 1,103.1 | 3.71 | 6.593 | 1.99 | 1.425 | **rejected, loss +2.4%** (just outside the 2% band) |

Grad-accum 2/4/8 and batch 2/4 were up to 1.1% faster **on tokens**, never on the optimizer: they cut the number of optimizer updates at the same token count, and that is why their loss is far above the baseline. The 2% rule rejects them; the baseline stays the calibrated shape. Batch 4 fits at 11.737 GiB of the 12.0 GiB card (268 MiB free) but writes 6.6-8.1 GiB of host RSS and is 29% slower.

**Precision today:** 4-bit NF4 weights, bf16 compute, TF32 matmul and cuDNN on, gradient checkpointing on, `torch.compile` off. No precision flag was changed in this pass; TF32 off and `torch.compile` on are measured in the table above, and both are slower. The loader is the trainer's `prefetched()` thread prefetcher; `data_workers` and `pin_memory` are its controls, not a `torch.utils.data.DataLoader`.

The campaign stopped twice when the other owner's `llama-server` / `bubba.serving` held the card; the runner refused to stack and resumed when the card was free. All thirteen arms above are measured. No arm beat the baseline within the 2% loss gate; the calibrated shape stays. Sequence 2,048 at batch 2 was the fastest (1,103.1, +3.6%) but its loss 1.425 is 2.4% above 1.392, just outside the gate.

**Current 200-step (plan rate).** A fresh 200-step on the current trainer, seed 3407, save every 50, measured **1,036.5 tok/s**, loss **2.62098 -> 1.01351**, wall **818.3 s** (3.5% above the 790.4 s target), peak VRAM **5.722 GiB**, peak RSS **2.07 GiB**, saves **0.27 / 0.25 / 0.26 / 0.29 s**. The plan uses this rate, not the 1,064.3 short rate or the earlier 1,050.1. Result: `F:/bubba-cache/scratch/night-200-20261212/short-200/result.json`.

**Checkpoint cost.** Each baseline run's final save was **0.25 / 0.26 / 0.25 s** (median 0.25 s, one 197.9 MB checkpoint). The save-every-10 arm saved twice per run at a **0.27 s** median. At one save per 50 steps that is about 0.27 s per 195 s (0.14% of the wall); over 8 h, 146 saves cost about 38.7 s.

**Resume, rollback, site seam.** The baseline shape is the shape already proved by the overnight chain proof (its own note); the 2-step smoke with the new trainer fields passed (`peak_rss_gib` 2.0, `save_seconds` [0.26], `torch_compile` false). That smoke ran while the other owner's `llama-server` held 1,991 MiB, so it is a field check, not a one-model rate. The card was held for the first attempt; the 8-step kill/resume and rollback check ran when it freed. **A** (8 steps) ended at loss **1.6586**. **B** was hard-killed after its step-4 checkpoint; **C** resumed it and finished (exit 0, loss 1.7396, following B's own step 4). **D** rolled **A**'s step 8 back to A's step 4 and finished at loss **1.65921**, with a max per-step loss delta of **0.00061** against A. The adapter bytes are not bit-identical between separate processes: A and B already differ at step 2 (2.5707 vs 2.5719), so the mix run is not bit-reproducible from process to process; the rollback follows the loss curve, not a hash. The site's `RunConfig` (`app/schemas.py`) accepts `batch_size`, `grad_accum`, `data_workers`, `pin_memory`, `seq_len` and `allow_tf32`; `save` and a false `torch_compile` are not active site fields; the seam's ignored list is empty. Exposed: `F:/bubba-cache/scratch/adopt-20261212/adopt.json`. Bit-exact resume on the mix is still open; the chain proof was exact.

**Tests (current).** 33 trainer build tests passed (including the new `peak_rss_gib`, `save_seconds` and `torch_compile` result assertions); **43 passed** in the root overnight/night/continuation group (7 continuation, 19 overnight, 17 night plan), including the new shared-harness, proof-config and calibration tests. The earlier **34 of 36** line was before `recover.py` was fixed. All thirteen arms and the adopt check ran; the card was free for them. The script fixes from the audit (the missing `shutil`/`subprocess` imports and the site schema import) compile. The site recovery handoff is in: `TrainWebsite/app/site_api.py` scans and reconciles `interrupted`, the job state is terminal and resumable, and the two site tests use the real contract. This was a cross-owner change made on the review coordinator's instruction; no other site behavior changed. The site suite is **75 passed, 1 skipped** (2026-12-12). [[Recovery States]] is the one table.

**Harness.** `scripts/overnight_proof.py`, `scripts/night_plan_run.py`, `scripts/rate_arms.py` and `scripts/adopt_check.py` now share `scripts/proof_harness.py` for the base config, the card guard and the packed-token count; the proof keeps its stop watcher, the plan runner keeps its report, and the campaign scripts keep their own arms. One test asserts the shared identities; imports of all five scripts pass.

## 9. Continued training, 2026-12-12

mrbubba asked for the merged checkpoint to be a base the next run can train from, so learning is never thrown away. The code and CPU tests are in; the card proof is not, because Chat 3 held the card for its break pass.

- **What a continued run records.** `trainer/continuation.py` reads the model folder's `lineage.json`, and falls back to the CLI merge's `export.json` when there is no lineage. A merge writes `merged: true`, `run_id` and `continued_from` (the previous merged run); the next run writes `continued_from`, `continued_from_merged`, `base_step` and `base_tokens` into `config.json`, and the same plus `merged_from` and `rolled_back_to` into `result.json`. A CLI config that sets none of them is filled from the folder; a site value wins. The trainer logs the merged checkpoint and the step it starts from, and still hashes the frozen base before and after.
- **The loader.** A merged folder is a full export, so the existing `AutoModelForCausalLM` load and a fresh LoRA work unchanged; `manifest.json` is verified by `require_verified_export`, and the merged weights are not an adapter to resume. The new adapter is separate, and the next merge folds it in. A merge now writes `manifest.json` even when the base has no `bubba_export.json` (the real LFM3 folder); the minimal manifest names the merged weight hash.
- **The base hash check.** A merge writes `manifest.json` with the hash of the new weights. The preflight now accepts that manifest when the old `models.d` record still names the pre-merge weights (and reports `record_stale`), so a merged folder passes the trust gate without a manual re-record. When the record is stale too, a manifest whose hash does not match the weights refuses. This also covers a rollback to a merged snapshot, because the snapshot carries its own manifest.
- **The config, the site and the rollback.** `jobs._prepare_snapshot` carries `continued_from` and `continued_from_merged` from the model lineage. `snapshots.promote` records the previous merge as `continued_from`; `snapshots.rollback` restores the snapshot's lineage instead of writing `run_id: None`, so a rollback to a merged checkpoint is still a continuation. `trainer/rollback.py` adds the continuation facts to its evidence. Snapshot manifests now carry `run_id`, `continued_from`, `merged` and `steps_total`.
- **Tests.** 7 continuation tests (facts, config write, fresh base, site value wins, run-result fields, a CLI `export.json`-only merge with no `bubba_export.json`, manifest trust accept/refuse); 43 passed in the root overnight/night/continuation group; 22 passed, 2 skipped in `TrainWebsite/tests/test_snapshots.py` (new merged-run, promotion-chain and rollback-lineage cases); 32 passed in merge safety, model notes and the merge loop. No GPU run and no real merge were made in this piece.
- **What only the card can prove.** Loading a merged 4-bit folder and training a few steps on it; the full site chain merge -> next run from the merged folder -> second merge; and a real rollback to a merged snapshot followed by a resumed run. The CPU tests prove the records and the trust decision, not the model load.

## Open

- The full mix is not re-tokenised for LFM3; the 1.098B is a 61-shard estimate with about ±4%.
- The site's recovery scan now accepts `interrupted` and treats it as resumable, and the two tests use the real contract. This was a cross-owner change made on the review coordinator's instruction; [[Recovery States]] is the one table.
- The card proof is not run: Chat 3's `bubba.serving` held the card again at pid 8816 (port 8090, child `llama-server` pid 12880) on the last check. It freed briefly, but another serving started before the proofs began; no GPU work was stacked. `scripts/continued_card_proof.py` is ready for the three proofs: a merged 4-bit load and a few training steps; the full site chain merge -> next run -> second merge; and a real rollback to a merged snapshot followed by a resumed run.
- The 0.03-of-a-pass question is **settled**: section 14 of `plans/bubba-mix-v2.md` locks the mix. Per the coordinator's instruction, there is no more data work; the mix runs as it stands and is revisited only if the pilot is flat. The night plan stays as printed; the run length and the mix do not change.
- No network clone of the converter was run; the offline copy and the check are proven, and the clone path is the same verifier.
