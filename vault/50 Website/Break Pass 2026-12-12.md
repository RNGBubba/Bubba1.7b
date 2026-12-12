---
title: Break Pass 2026-12-12
tags: [website, break, tests, card]
status: partial
updated: 2026-12-12
path: TrainWebsite/tests/test_site_rebuild.py
---

# Break pass, 2026-12-12

The four breaks in the rebuild plan are not all closed. The two that need no model are done and proven in the browser. The site's kill/restart state machine is proven with the test stand-in, not the real trainer. The real trainer kill and the mid-run model pull still need the card. The earlier CPU attempt was refused by the old second-run guard; the two pids it named (7084 and 11092, run `tf32_off-3408`) are gone, and that guard had no lock or heartbeat proof. The guard is fixed and proven; see [[Second Run Guard 2026-12-12]]. This does not close the breaks.

| Break | State | Proof |
| --- | --- | --- |
| Broken dataset | **Done** | The Dataset tab shows `The data cannot be used: broken.jsonl: line 1 is not valid JSON: ...` inline; no run is created. |
| Low disk | **Done** | A real preflight on F: with **1.60 GB free** refused with its own text; the run list stayed at **0**; the scratch file was deleted and F: returned to 43 GB free. |
| Kill mid-run | **Site machine done** | The stand-in was killed at step 1; after a site restart the failed card says `the process is gone at step 1`, lists `step_000001`, and offers Resume. The real trainer was not killed; that needs the card. |
| Model file pulled mid-run | **Code and tests done; real proof open** | `trainer/train.py` checks the weight path before each step and writes `failed` with the file and step; `site_jobs._finish` uses that message. The real CPU run was refused before step 1 by the old second-run guard; that guard is fixed and proven, but the real pull still waits for the card. |

The serve breaks are **not run**. This pass is not closed until the real trainer kill, the real mid-run pull and the serve cases run with the card.

## Tests and the files they used

Case 1, kill/restart:

- `TrainWebsite/tests/test_site_rebuild.py::test_break_kill_mid_run_keeps_a_checkpoint_and_names_the_step` uses `TrainWebsite/app/site_standin.py` (writes `checkpoints/step_000001`), `TrainWebsite/app/site_jobs.py` (watcher and `_finish`), and `TrainWebsite/web/site/site.js` (`data-resume-run`). Fixture: `E:/BubbaAIv2-test-tmp/break-proof/data/good`.
- `TrainWebsite/tests/test_site_rebuild.py::test_a_trainer_failure_reason_reaches_the_job` uses `TrainWebsite/app/site_jobs.py` and a synthetic trainer `status.json`.

Case 2, broken dataset:

- `TrainWebsite/tests/test_site_rebuild.py::test_break_broken_dataset_names_the_file_and_the_parse_line` uses `TrainWebsite/app/site_datasets.py` (parse issue and no-rows message) and `TrainWebsite/web/site/site.js` (inline `#import-error`). Test file: `E:/BubbaAIv2-test-tmp/break-proof/data/bad/broken.jsonl`.

Case 3, low disk:

- `TrainWebsite/tests/test_site_rebuild.py::test_the_run_root_can_be_moved_for_a_small_disk_proof` uses `TrainWebsite/app/config.py` (`BUBBA_RUNS`).
- `TrainWebsite/tests/test_site_rebuild.py::test_the_free_space_label_names_the_run_drive` uses `TrainWebsite/app/site_api.py` (`free_drive`) and `TrainWebsite/web/site/site.js`.
- `TrainWebsite/tests/test_site_rebuild.py::test_train_preflight_shows_the_refusal_text_unchanged` uses `TrainWebsite/app/site_api.py` and the real `TrainWebsite/trainer/preflight_report.py` shape.
- The browser proof ran the real `preflight_report.py` through `POST /api/v2/train/preflight` with `BUBBA_RUNS=F:/bubba-cache/scratch/break-disk/runs`. The scratch file was `F:/bubba-cache/scratch/break-disk/fill.bin`, **44,010,487,296 bytes**. A VHD mount needed elevation, so the proof used one temporary file; it took F: to 1.60 GB free for the proof window and was deleted immediately. F: read **45.4 GB free** at deletion (`df` showed 43 GB); a later read was 41 GB after other activity. The fill file is gone.

Case 4, removed model file:

- `TrainWebsite/tests/test_trainer_signals.py::test_a_missing_weight_stops_the_run_with_a_failed_status` uses `TrainWebsite/trainer/train.py` (`missing_base_file`, `stop_if_base_missing`); it checks the `status.json` state, step and message and the failed `metrics.jsonl` row.
- `TrainWebsite/tests/test_trainer_signals.py::test_a_removed_weight_file_is_named_before_the_next_step` uses the same helper and covers the single `model.safetensors` file.
- `TrainWebsite/tests/test_trainer_signals.py::test_a_missing_shard_is_named` covers the `model.safetensors.index.json` path: a missing shard is named, not the index.
- `TrainWebsite/tests/test_site_rebuild.py::test_a_trainer_failure_reason_reaches_the_job` uses `TrainWebsite/app/site_jobs.py` and checks that the trainer's message is the job's terminal reason.

Focused pair run: `85 passed, 1 skipped in 17.45s` on 2026-12-12; the skip is D17, and `node --check web/site/site.js` passed.

The audit added two guards: `test_a_non_train_job_keeps_its_exit_code_reason` (a doctor job with a step field must keep its exit-code reason, not train wording; `app/site_jobs.py`) and `test_a_stand_in_checkpoint_is_hidden_from_a_real_job` (a `.stand-in` checkpoint is not listed on a real job; `app/site_api.py`, `app/site_standin.py`).

## Fail first

The new tests were copied into a clean `git worktree` at HEAD and run there before the fixes. **5 failed**:

1. Kill: the stand-in wrote no complete checkpoint (old stand-in wrote status only).
2. Job reason: the generic `the process exited with code 2...` replaced the trainer's message.
3. Broken dataset: the generic `The data has no text or messages field...` did not name the file or line.
4. Run root: `BUBBA_RUNS` was ignored and the default root was printed.
5. Weight check: `train.missing_base_file` did not exist (`AttributeError`).

The same five pass on the working tree. The later `stop_if_base_missing` test covers the step-loop stop path; it would have failed with `AttributeError` before the helper existed.

## Browser proofs

The three screenshots stay on this machine. They are not in git: they name the card and a local test path, and `.gitignore` keeps the folder out of the public tree.

- `TrainWebsite/artifacts/break-pass/01-kill-recovered-detail.png` — after the site restart: failed, reason at step 1, checkpoint `step_000001`, Resume button. The button was not clicked in the proof browser because its native confirm was not accepted; a new run with `resume_from` and `resume_step=1` was created through the same API. The stand-in ignores `resume_from`, so a resumed training step is not proven.
- `TrainWebsite/artifacts/break-pass/02-broken-dataset.png` — inline plain error naming `broken.jsonl` and data line 1; no dataset was imported.
- `TrainWebsite/artifacts/break-pass/03-disk-refused-text3.png` — F: at 1.8 GB, the trainer's refusal text, `The run has not started.`; the API reported **0** jobs.

## What the real run showed

The real CPU attempt created job `break-model-134200` with `load_in_4bit=false` and a hard-linked copy of `F:/bubba-cache/lfm3`. The old trainer guard refused before loading: `another training run is active, so this run did not start: pid 7084 ...; pid 11092 ...`. The job is `failed` with that reason. Both pids are gone now. The new guard requires a held run lock, a heartbeat no older than 30 s and the live owner pid for that run; it names the run and its start time. The browser proof refused a fake live run, then passed a run after that process died. The hard-linked live model was **not** touched; no real step ran. The real kill and the real pull still wait for the card.
