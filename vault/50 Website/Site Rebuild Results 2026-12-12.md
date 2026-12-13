---
title: Site Rebuild Results 2026-12-12
tags: [website, rebuild, tests, defects, break]
status: open
updated: 2026-12-12
path: TrainWebsite/tests/test_site_rebuild.py
---

# Site rebuild results, 2026-12-12

The rebuilt site is in `E:\BubbaAIv2`. It boots from that folder, not from the old one. This note is the measured result, including the parts that are not finished.

## Boot and pages

Measured with `TrainWebsite/start.ps1 -Port 8799` from `TrainWebsite/` (the script chose the trainer interpreter because the local `.venv` has no `fastapi`):

- `GET /api/v2/health` returned 200 with the card, RAM, zero datasets, zero active jobs and `legacy_runs: 13`. One model is listed from the new root, and the card is free before a start.
- `GET /` and `/train`, `/serve`, `/chat`, `/code`, `/memory`, `/eval`, `/settings` each returned 200 with the rebuilt shell and `site.js`.
- The browser showed Start with the RTX 3060 at 12.9 GB total, 34.3 GB RAM and 20.1 GB available.
- The browser showed Train with the no-model/no-dataset state. Typing 8,193 tokens showed the 12 GB warning and did not block the field.
- The server was stopped after the checks. No real training run was started.

## Test counts

`TEMP=E:/BubbaAIv2-test-tmp/temp python -m pytest TrainWebsite/tests/test_site_rebuild.py TrainWebsite/tests/test_chat_tools.py TrainWebsite/tests/test_chat_stop.py TrainWebsite/tests/test_eval_gguf.py -q`:

The earlier Chat/Eval/site-rebuild group was **90 passed, 4 skipped** (61 site-rebuild, 29 stop/tool/eval); `test_serve_llamacpp.py` alone was **6 passed**, including a real 40,960-token start; `test_contract.py` was **1 passed**. After the D05/D12/D18/D29 fixes, the Chat/site-rebuild pair reran **96 passed, 1 skipped** (67 site-rebuild, 29 stop/tool). The one remaining defect skip is D17 (no dashboard worker). None of the skips is counted as a pass.

The whole `TrainWebsite/tests` directory was **733 passed, 11 skipped, 1 failed** in 261.98 s before these fixes; it was not rerun in this pass. The one full-run failure is `tests/test_paths_guard.py` on four scripts from another owner (`scripts/adopt_check.py`, `scripts/measure_memory_arms.py`, `scripts/measure_refusal_arms.py`, `scripts/rate_arms.py`); the site's own files are clean. The 11 skips were the 4 open defects at that time and 7 carried skips (missing 1.785B export, no Plotly, no small export, no model folders, no small export, missing 154m export, and the 3.6 GB heavy snapshot). This pass closes D05, D12, D18 and D29, so D17 is the only defect skip left. No model was left running by the suite.

## Merged card chain, 2026-12-12

The three card-only proofs ran on an isolated copy of LFM3, with one 2-step run at a time. The report is `E:/BubbaAIv2-proof/continued-card-20261212/report.json`.

| Proof | Result |
| --- | --- |
| 1. Merged 4-bit load | Run `proof-run1-154939` merged; run `proof-run2-154939` loaded that merged folder in 4-bit and finished 2 steps. It names `continued_from: proof-run1-154939`, `merged_from: proof-run1-154939`; peak VRAM 2.354 GiB. |
| 2. Site chain | Merge 1 -> run 2 -> merge 2. The second merge records `continued_from: proof-run1-154939`, 4 steps and 168 tokens. The sidecar check says `sidecars closed as exported`. |
| 3. Rollback and resume | Snapshot `lfm3-20261212-215608` was taken after merge 2; run 3 and merge 3 changed the weights; rollback restored run 2. Run 4 finished with `continued_from: proof-run2-154939` and `rolled_back_to: lfm3-20261212-215608`. |

All four runs finished and no run was left going. The base-hash lines in the train logs say `(unchanged)`: `20c3da40...` before merge 1, `084b4958...` before merge 2, and `15b0e12a...` before and after merge 3/rollback. Total proof time **792.8 s**. The card ended with **0 active jobs**, **no card holder**, **port 8090 free** and **519 MiB** used.

The proof exposed five real gaps, now fixed: the site job record now uses the `atomicio` retry (a held `job.json` could kill the watch thread with `WinError 5`), and the watch thread logs a save failure and retries instead of exiting; `export.py` reads `BUBBA_RUNS` so a run outside `TrainWebsite/runs` can merge; the merged export copies the base's own `*.py` files and keeps its `auto_map` (LFM3 keeps `configuration_lfm3.py`), and a no-bus model passes the sidecar check when no sidecar is expected; and a merge inherits the run's `TRAINWEBSITE_ALLOW_UNVERIFIED` opt-in. The health mocks now carry `health.status: ok`, and a new case proves a `down` status still returns `503 model_down`.

Counts: `TrainWebsite/tests/test_site_rebuild.py` **90 passed, 1 skipped**; the touched group (site rebuild, atomic write, snapshots, merge, export) **149 passed, 3 skipped**. No skip is counted as a pass.

## This pass: real memory, resume, recovery and stop

Measured 2026-12-12, after the memory schema moved to v2. The store started the proof with **222 live records** and **444 vector rows**; after the browser turns it holds **223 live records** and **445 vector rows**. The graph is **41 nodes** and **36 edges**. `MemoryReader.check()` and `/api/v2/memory/status` returned `available:true` against `E:/BubbaAIv2/store/memory.sqlite3` under the S1 venv.

| Item | Result |
| --- | --- |
| Chat memory switch | The page sends `memory:true` only when the store exists **and** serving's `/health` says `memory_available:true`; otherwise `false` with the plain probe reason. The box is checked by default and a user can clear it. |
| Memory records on the answer | The browser turn returned `Blue Heron 42` with five records, ids `rec_1f0fed3a37550e5a`, `rec_a0337ef1ac207637`, `rec_5094f082b7d52a80`, `rec_d6a6a8df53f37078` and `rec_b67355c1dfafc838`, and the badge `sourced`. The unknown lighthouse-cat question returned `I do not know.`, two records and the badge `unsourced`. Screenshots: `proofs/chat-memory-sourced-20261212e.png`, `proofs/chat-memory-unknown-20261212.png`. |
| Memory graph | The reader uses `graph_node`/`graph_edge`; the browser showed `41 nodes`, `36 edges` and the 41-row table. Screenshot: `proofs/memory-graph-20261212b.png`. |
| Memory delete | Needs the exact id typed; one raw SQLite transaction tombstones the record and removes its lexical and vector rows. Wrong id deletes nothing. |
| Deleted line | `vault/50 Website/Pages/Memory.md` no longer says the graph is 503. |
| Train resume | A complete checkpoint passes `RunConfig.resume_from` and `resume_step` through `train_create`; the page names the checkpoint and start step. |
| Recovery on load | The page renders, then posts `/train/recover`; a run whose status still says running but whose pid is gone becomes `interrupted` with its reason, step and last good checkpoint, even when startup already closed the job. A live pid is never marked dead. [[Recovery States]] has the four states. |
| Site launcher | `site_llamacpp.python_exe()` chooses `E:/BubbaAIv2-s1-venv/Scripts/python.exe` because it has the backend and FastEmbed. A site-started serving therefore reports true memory, not a false green. |
| Reload while streaming + Stop | On the quiet card, the Chat page was reloaded while a reply streamed. The reloaded page showed `A reply is still generating on the server. Press Stop to keep its partial text.` and an enabled Stop. Stop saved the partial answer with `stopped:true` and `stop_reason: Stopped from the Chat page.` Screenshots: `proofs/chat-f5-reloaded-20261212b.png`, `proofs/chat-f5-stop-partial-20261212.png`. The browser tool exposes `location.reload()`, which is the browser's normal reload; it has no F5 key event. |
| Stopped tool turn keeps memory | Repeated after the marker fix with tools on: the first token was still streaming when Stop was pressed. The saved turn kept `stopped:true`, serving's two used records (`rec_444f094e087b8ae8`, `rec_b67355c1dfafc838`) and their sources, and the plain **unsourced** note. Screenshot: `proofs/chat-stop-memory-20261212b.png`. The route now carries a `memory` event before the first token and passes it on a disconnect. |
| Train plan before start | The Train page's **Check plan** posts the form to `POST /api/v2/train/preflight`, which runs the trainer's own `preflight_report.py` and returns its `preflight.plan_line`. The browser showed: `About 0.04 h: 40 steps, 0.2M tokens (19.39 passes over the mix); a checkpoint every 50 steps (1 made, 1 kept, 0.20 GB on disk); 1555.1 GB free; mix count used: 8,448 tokens.` A refused form shows the trainer's refusal text; the page invents no number. Start runs the same check when the form has no current plan and does not start on that click; changing the form clears the plan. The browser showed `The plan is checked. Press Start run again to begin.` Screenshot: `proofs/train-preflight-start-check-20261212c.png`. |
| Stalled no-tools Stop | `test_stop_returns_in_seconds_when_the_no_tools_stream_never_sends_a_token` measured **0.460 s** on the final run; an earlier run measured 0.134 s. The old ceiling was 15 s. |
| Eval page | `/eval` shows `fixed set: 300 items` and the GGUF transport. The 300-item run was not started; mrbubba presses it. |

The memory schema bug that blocked this proof was fixed in the memory package, not worked around: `schema.sql` no longer creates `idx_procedure_current` before migration 2 adds the columns to a v1 store. The real store migrated from version 1 to 2 without content loss.

## Project scope on site (2026-12-12)

The memory graph and both memory pages are project-aware. This pass ran no model and no training run; the card stays free for Chat 2.

| Item | Result |
| --- | --- |
| Memory graph route | `GET /api/v2/memory/graph` requires `project_id`, reads that project plus `shared`, and returns `per_project:true`, the project, the shared flag and `counts` (`nodes`, `edges`, `records`). No project is 400 with the exact error; both scopes is 400; `all_projects=true` alone is the labelled admin read; limit is 1-500; a snapshot error does not fall back. |
| Old graph route | `GET /api/chat/graph` now uses the same `TrainWebsite/app/site_graph.py` reader; the old `web/app.js` panel asks for `project_id=default`. |
| Memory page | The **Project scope** card shows the current project and a switch. The chosen project is `bubba.memoryProject` (default `default`), shared with Chat. The page shows `Project default + shared`, the own-project-plus-shared line, the scoped record count and the scoped empty state. The store card still says its counts are the whole store. |
| Chat page | The composer says `Next turn uses Project default + shared: this project plus shared, never another project's.` When memory is off it says no project records will be read and makes no project claim. The stream and tool requests carry `project_id`; the API's non-stream route forwards it; the server defaults a missing project to `default` and refuses an invalid one. It saves `project_id` on the assistant message, and the saved answer says `This turn ran as Project default + shared.` Old saved answers have no project field and say `Project: unknown, saved before projects.`; the page never invents a project. No new panel. |
| Live browser, no model | Default: 41 nodes, 36 edges, **227 records**, `50 shown of 227 live in default + shared`; shared: `Project shared only`, 0 records, `No nodes in shared.` Screenshots: `artifacts/project-scope/01-memory-default.png`, `02-memory-shared.png`. A stale `bubba.memoryProject=ghost` resolved to default and showed 227, not 0: `04-memory-stale-project.png`; Chat's header resolved to default: `05-chat-stale-project.png`. The saved-answer line `This turn ran as Project alpha + shared.` was rendered from a page fixture, not a model turn: `06-chat-turn-project.png`. |
| Tests | `TrainWebsite/tests/test_project_scope.py`: **8 passed**. It covers the two-scope refusal on both routes, exact missing-project error, old-route admin read and limit, A/B graph separation with a shared node, scoped counts, page source including the old-answer marker, `_chat_save` storing the turn project, `_chat_prepare` keeping the project, and a corrupt snapshot returning 503. The project/graph focused group was **33 passed**. A wider touched-file run had **190 passed, 1 skipped, 1 failed** before the final read-error code fix; the failure is the existing `test_train_resume_passes...` timing test, not this work. |
| Live proof tests | `TrainWebsite/tests/test_project_chat_proof.py`: **9 passed**. It checks the proof's saved project line, SSE parse, store-count row names, free check, lease refusal, `llama-server` refusal, `health=loading` refusal, GPU-layer config and a clean parent timeout failure without a model. |
| Live proof | `scripts/prove_project_chat.py` ran on 2026-12-12 on the card. The answer was `ALPHA-731` from `rec_1771c6bed6346417`; beta `BETA-942` was absent from the answer and from `used`. The saved line was `This turn ran as Project alpha + shared.` The server stopped, the session was deleted, and the store restored to **228 records, 449 vectors and 1 procedure**; **0 proof rows** remained. Result: `data/eval/memory/project_chat_proof.json`. |
| Counts and breaks | The live store is **228 rows, 224 active, 227 live, 1 current procedure**, 41 nodes and 36 edges. The break counts stay **2 exact, 1 limited, 1 open**; this pass did not re-prove or upgrade them. |

The live turn proves the project path. The old `web/app.js` console has no switch and uses `default`.

## Chat memory evidence (2026-12-12, no model)

The earlier **Memory records on the answer** row above is a historical browser proof of the old id/source/badge UI. This section is the current display contract.

| Item | Result |
| --- | --- |
| Evidence list | Each assistant answer gets a plain list under its body, one line per used record: id, project, day written, short first text line, match score, matched words, search channels and live-check state. A lexical-only record that shares a subject word is labelled as a word match only. A verified record says what it was checked against and when; an unchecked record says **not re-checked**, and an attempted check that failed says when it ran and why it did not verify. It is not a card and not a separate panel. |
| No records | One line says no memory records were used and says whether the model answered from its weights or refused. A saved answer with no memory object says no list was saved instead of claiming weights. A cited `rec_...` id that serving did not use is named and the real used records stay listed. |
| Serving data | `MemoryRecord` now carries project, created date, first line, score, channels, matched terms, the subject-only flag and `check_status`/`checked_at`/`check_reason`/`source_kind`. `PreparedChat.header_meta()` uses the same evidence shape with the full text omitted, and the finished non-stream proxy now sends the same `X-Bubba-Memory` marker as a stream. `answer_is_refusal()` supplies the weights/refusal flag; the page has a fallback for old saved answers. No answer text and no scoring rule changed. |
| Tests | `tests/test_serving_memory.py`: **29 passed**, including a real finished-reply proxy header; `TrainWebsite/tests/test_chat_tools.py`: **22 passed**; `TrainWebsite/tests/test_chat_memory_page.py`: **1 passed**. The page test covers two records, a failed live check, no records, the list under `.body` and outside `.card`/`.panel`. No model or card ran. |
| Browser pictures | A temporary saved Chat conversation was loaded in the real Chat page and captured at `TrainWebsite/artifacts/chat-evidence/01-all-three-answers.png`, `02-answer-with-records.png`, `03-answer-failed-check.png` and `04-answer-no-records.png` (local artifacts; `artifacts/` is ignored by git). The pictures show two records, a failed check and no records. The fixture was deleted after the pass; no model ran for these pictures. |

## First-run Setup page (2026-12-12, CPU only)

The first visit opens `/setup` until the flag is written. Nothing on this page loads a model or takes the card.

| Item | Result |
| --- | --- |
| Checks | Windows, Python 3.15.2, the active local Python environment, PyTorch 2.15.0+cu132 on the RTX 3060, base `F:/bubba-cache/lfm3`, config/tokenizer/weights, the chosen quant/context fit, project 1.5 TB free, model 70.2 GB free, store, port 8765. All 11 found on this machine. |
| Needs and actions | The page names Windows, one NVIDIA card, two drives with 20 GB each, the LFM3 folder, the store and the port. There is no fixed card size. A missing line gives its reason and a plain action; no blank failure. |
| Fit and chooser | The page reads Q4_K_M, Q5_K_M, Q6_K, Q8_0, F16 and planned Q3_K_M from disk. The live fit used the Q4 file, 8,192 tokens and 11.8 GB free. Q5_K_M at 32,768 saved and became the Train default (`context_source: setup`). Detail: [[Pages/Setup]]. |
| One button | `Set up what is missing` makes the safe local step (an empty store) in check order and stops at the first real blocker with `stopped_at` and `stopped_reason`. The venv is created by `Start-TrainWebsite.cmd`. `Finish setup` writes `TrainWebsite/data/site/setup.json` only after every check passes. The header **Setup** link returns. |
| Entry point | `Start-TrainWebsite.cmd` is the thin wrapper around the existing `setup.ps1` and `start.ps1`; `setup.ps1` now creates `.venv`, uses the CUDA index, and writes `.venv/.bubba-ready` only after a complete install. The wrapper requires that marker and a working import, so a partial venv is repaired instead of skipped. No second installer. |
| Tests | `TrainWebsite/tests/test_setup_check.py`: **11 passed** (ready machine, bare `.venv` refused, missing base, low disk, no CUDA, first-run flag, refused finish, stop at first failure, saved choice, small card at a smaller context, too-small card with shortfall). `TrainWebsite/tests/test_setup_page.py`: **4 passed** (failed check reason/action, header link, completed-venv marker/import gate, quant sizes/verdicts). Contract: **1 passed**. No model or card. |
| Browser | `/` redirected to `/setup`; 11 checks found, including the quant fit; Finish wrote the flag, opened Start and stayed there after reload; the header link returned. Screenshot: `TrainWebsite/artifacts/setup/02-quant-chooser.png` (local artifact). |
| Clean run on 8811 | A clone of `c11c076` in `E:\bubba-fresh-run` had no `.venv`, no `setup.json` and an empty store. `Start-TrainWebsite.cmd -Port 8811` created the venv and installed; the site answered in **3 min 55 s** (235 s, pip cache warm) and setup finished at **5 min 50 s**; the model files were already on `F:`, so the 3.5 GB download is extra. 9 found checks, store missing; the page button reached Finish (**30.5 s**), Finish wrote the flag and opened Start (**17.9 s**), reload stayed on Start (**2.8 s**) and the header returned (**8.5 s**). Stop took **3 s**; no listener or scratch Python remained; the copy was deleted. No click was missing. |
| Marker repair | After deleting `.venv/.bubba-ready` from the same clone, `Start-TrainWebsite.cmd -Port 8811` ran setup again, found the requirements satisfied, wrote the marker and answered in **62 s**. Stop took **3 s**; no listener or scratch Python remained; the copy was deleted. |
| Weights source | Public at `huggingface.co/LiquidAI/LFM3-1.7B`; direct config and licence requests returned **200** without a token. The LFM Open License v1.0 applies (free under $10M annual revenue; not open source). The page names the source and says no account is needed; it does not download the files. |
| Still missing for a stranger | The page does not download LFM3 weights, install the NVIDIA driver, free disk space or stop another program. It names the exact folder, drive or port and stops. A cold pip download was not measured; the clean run used the warm cache. |

## Snapshot page (2026-12-12)

The Train Snapshots page now uses the app paths that had a card proof. This pass ran no model and did not take the card.

| Item | Result |
| --- | --- |
| Rollback route | `POST /api/v2/train/snapshots/{id}/rollback` calls `snapshots.rollback` and requires `confirm`. The route test restores the snapshot's weights, returns the guard snapshot and keeps the chosen snapshot. |
| Delete route | `DELETE /api/v2/train/snapshots/{id}?confirm=true` calls `snapshots.delete`. The route test removes one snapshot and keeps the other; a missing confirmation is 400 `confirm_required`. |
| Lineage refusal | `snapshots.delete` now refuses a snapshot named by the current lineage's `base` or `rolled_back_to`. It raises `snapshot_in_use` with the dependent run id; the route test uses `run-1` and confirms the snapshot stays. |
| Page before a change | The list shows the source run. The rollback confirmation names the snapshot, model and run and says: `Runs made after this snapshot stay on disk and in Runs, but they stop being the current lineage.` The delete confirmation names the folder and says only that folder is removed. A current-base row says delete is refused and names the run. |
| Tests | `TrainWebsite/tests/test_site_rebuild.py`, `tests/test_snapshots.py` and `tests/test_snapshot_page.py`: **119 passed, 3 skipped**. The 6 new tests cover both routes, the named refusal, the app guard, the page source and a real browser click that reads both confirmation prompts. |

Open: the browser page test uses a stubbed `confirm` and a page fixture, not a live snapshot change on the running site. The routes were tested through FastAPI with a temporary model and snapshots; no live snapshot was changed.

## The 38 defects

**36 pass, 1 partial, 1 cannot be tested.** D02 was not a defect; D24 and D34 now have real tests.

| Defect | Result | Proof or reason |
| --- | :---: | --- |
| D01 | Pass | Project paths refused; reference delete forgets only; managed delete needs its own folder |
| D03 | Pass | Adopted after restart; dead completed job becomes finished and writes a result |
| D04 | Pass | Registry id is the chat and serve identity |
| D05 | Pass | The budget trims old turns to the running model's `context`; it never trims the newest turn, and the request limit still covers the newest prompt plus `max_tokens`. `test_d05_the_budget_trims_every_request_to_the_model_window` |
| D06 | Pass | Process list is registry-only; stop 999999 is 404 |
| D07 | Pass | Stale pid becomes failed/stale_pid; the live process is not killed. A dead trainer that wrote `interrupted` stays resumable. |
| D08 | Partial | Train/serve exclusion is tested; an eval consumer path is not built |
| D09 | Pass | Capture refuses while serve holds the card |
| D10 | Pass | The real llama.cpp backend started and stopped; the command came from the server's own state |
| D11 | Pass | A serving config whose exe or GGUF is missing is refused with its path and the reason; the page names the config |
| D12 | Pass | The export job leaves no temporary `llama-core-*` file behind; `test_d12_export_temp_file_cleanup` proves the cleanup |
| D13 | Pass | Corrupt store reports corrupt; graph returns `503 memory_corrupt` |
| D14 | Pass | Busy port is refused before a start |
| D15 | Pass | Registry id is used; no `non-moe` short name |
| D16 | Pass | Estimate uses model weight bytes and a real cache; no fixed 1.1 GB |
| D17 | Skip | Dashboard worker is not built |
| D18 | Pass | A finished run records an `export` job with the real `trainer/export.py` command; `test_d18_a_finished_run_starts_a_real_export_job` reads the job record and its command. The test mocks the process start; the worker is not run. |
| Export state text | Pass | Running, stopped, interrupted and failed runs return `409` with `error.reason` and a plain message; the page disables Export and names the step. A finished run still starts an export, and an existing merged export reports its path. |
| D19 | Pass | An unrelated trainer process is not ours |
| D20 | Pass | One unreadable model is a row with an issue, not a 500 |
| D21 | Pass | Download checks free space before writing |
| D22 | Pass | Training space failure is 507 with a plain code |
| D23 | Pass | Bad preview limit is 400 with a field |
| D24 | Pass | A real eval result row has correct/total and its transport; `test_d24_eval_rows_have_correct_and_total` |
| D25 | Pass | Eval default is the first servable registry model |
| D26 | Pass | Eval refuses with no matching server |
| D27 | Pass | Bad dataset is 400, not 502 |
| D28 | Pass | Models and eval read one registry |
| D29 | Pass | A missing quantizer finishes with BF16 and a warning; `test_d29_missing_quantizer_finishes_with_bf16_and_a_warning`. The contract text says "f16"; the worker truthfully writes BF16 and says so. |
| D30 | Pass | Settings, defaults, page and README say `finished_only` |
| D31 | Pass | Large file is read-only; save is 413 |
| D32 | Pass | Estimate names its own card and time |
| D33 | Pass | Session exists before a stream and survives a failed send |
| D34 | Pass | `/eval/jobs/{id}/stop` refuses a mismatched job with `404 unknown_eval`; `test_d34_eval_stop_refuses_a_mismatched_job` |
| D35 | Pass | fp8 and bf16 change the cache and total |
| D36 | Pass | Training default comes from one setting |
| D37 | Pass | Empty note names the real model roots |
| D38 | Pass | Legacy folders are counted, never rows |
| D39 | Pass | Model training runs value is present |

D05, D18 and D29 are this pass's fixes and have fail-first tests. D12 has a passing test, but the cleanup existed at HEAD; it is a regression guard, not a fail-first fix. D08 stays partial: train/serve exclusion is tested, but the eval consumer is another workstream's path and was not built here. D17 stays a skip: the dashboard worker belongs to the eval workstream. D10 is closed by a real start and stop; D24 and D34 are closed by real eval tests.

## The Serve page, real path

The page no longer starts `TrainWebsite/app/llamacpp.py` or a path under `tools/`. It starts the serving owner's backend (`bubba.serving`, `--engine llamacpp`) with `configs/serving-llamacpp.json`, and shows the command the server reports.

Measured 2026-12-12 on the RTX 3060, from the live site on port 8799:

| Step | Result |
| --- | --- |
| Start from the page | job `serve-20261212-033536-93a4`; `llama-server` pid 8248; model port 51722; site port 8090; context 8,192; key and value cache q8_0; loaded in 9.333 s |
| The server's `/health` | `{"status":"ok"}` passed through unchanged; the page showed the whole body |
| The exact command | shown as the server ran it, including `-m F:\bubba-cache\lfm3\LFM3-1.7B-F16.gguf --alias lfm3 -ngl 999 -c 8192 -ctk q8_0 -ctv q8_0 ...` |
| One chat turn | the answer named Paris through the same port; a later tool turn listed `docs` and read `q7-notes.txt` (31-F), with the steps on the page |
| Stop from the page | status returned empty; no `llama-server` process; model port 51722 closed; `serve.json` removed |
| Second start | site 409 naming the running pid and port; the backend alone exits 3 |
| Failed start | the backend's exit code and the plain last error are on the page |
| Long context | a real 40,960-token start; `/health` reports 40,960; the start carries the backend's "long context" warning; the page shows "This context is above … It is allowed." |
| Reload while running | the form reads `status.engine`, `status.context` and the server's model, so it cannot show a default that contradicts the running server |
| Context outside 4,096..262,144 | refused with both numbers in the message |
| No model | the test skips with the missing path in the reason |

`TrainWebsite/tests/test_serve_llamacpp.py` holds these checks. The page test holds no flag list: it looks for the fields the server reports and refuses a page that hard-codes `-ctk`, `--jinja`, `-ngl` or `llama-server.exe`.

## Chat tools: the real loop

Chat was changed from a plain answer to the serving owner's `ToolLoop`, imported by `TrainWebsite/app/site_tools.py`; there is no second loop. The page has one switch (default on for llama.cpp), the state note, and the one folder as an editable path. The stream sends live `token` events, one `tools` event with the trail, and `done` with the answer and steps; a plain answer sends no `tools` event and shows no panel.

Measured 2026-12-12 from the live page on port 8799, server pid 4832, context 8,192:

| Step | Result |
| --- | --- |
| The question | "List the files in the docs folder with the list_files tool, then read the file that starts with q and tell me the project code." |
| `list_files` | `{\"folder\": \"docs\"}` returned `docs/q7-notes.txt` and `docs/zz-other.txt` |
| `read_file` | `{\"path\": \"docs/q7-notes.txt\"}` returned `Project code: 31-F.` and the file's text |
| The answer | "The file `docs/q7-notes.txt` contains: **Project code: 31-F.**" |
| The page | showed both steps with their call ids, arguments and results under "Tool steps"; the switch, the folder and the same pid/context |
| The switch | turned off in the page, reloaded, stayed off; turned back on |
| The proof | `proofs/chat-tool-call-20261212b.png`; the failed start is `proofs/failed-start-20261212.png` |

The no-card tests are **17 passed** in `TrainWebsite/tests/test_chat_tools.py`: the default and persistence, the missing-folder and `C:` refusals (including a `C:` folder written through the settings route), the failed-record note, the PyTorch line, a plain answer with no steps, a tool turn saved with its steps, the stream order, a no-model stream refused before the stream, the page request shape, a Node render of the steps with escaping, and the three VRAM sources. The one real card run is the table above.

The failed start was loaded in the browser on port 8798 with the broken config; the last-error block read "The last start failed. llama-server exited with 1 before it was ready. Log tail:" and no server stayed. It is not a source-only claim.

## Chat stop, list refresh and the early-end guard

Measured 2026-12-12 from the live site on port 8798, running llama.cpp server on 8090 (pid 14220 in the Chat screenshots), context 8,192:

| Step | Result |
| --- | --- |
| List refresh | After a real reply, the conversation list showed the new conversation and `2 messages` without a manual reload; `proofs/chat-list-refresh-20261212.png` |
| Server-side stop | A long generation was left running; a fresh page at the same URL showed the live note and its Stop saved the partial text with `stopped:true`; `proofs/chat-reload-stop-20261212.png` |
| Generation ended | The llama.cpp log has `srv stop: cancel task, id_task = 46`, then `slot release: id 0 | task 46 | stop processing: n_tokens = 1703` |
| Next turn | The next question answered normally after the stop; `proofs/chat-after-stop-turn-20261212.png` |
| Early end | A real page turn through a local truncating proxy cut the SSE stream after one event; the page removed the pending reply and showed "Not done / The reply did not finish. Check the Serve page."; `proofs/chat-did-not-finish-20261212b.png` |

The Chat screenshots were taken before the final `stop_reason` punctuation fix; the current note has one period. The stop behavior is the same.

The stop test file is `TrainWebsite/tests/test_chat_stop.py`; it covers the registry, a stop from a fresh request (the reload path), the saved partial message, the next turn, a `404 unknown_stream`, the page source and a real upstream socket close.

## The Eval page, GGUF transport

The Eval page now has a transport choice and starts the fixed runner against the running server. Measured 2026-12-12:

| Step | Result |
| --- | --- |
| The form | `llama.cpp (GGUF)` selected; model `LFM3-1.7B-F16.gguf (llama.cpp) - ready`; `proofs/eval-gguf-transport-20261212.png` |
| The job | `20261212-053703-1a01`, state `finished`, suite `fixed`, score `1/1`, transport `llamacpp`; `proofs/eval-gguf-results-20261212.png` |
| The result file | `result.json` records `transport: llamacpp`, `score: 1`, `total: 1`, `gguf: F:/bubba-cache/lfm3/LFM3-1.7B-F16.gguf` |
| The tests | `TrainWebsite/tests/test_eval_gguf.py`: 5 passed with no card; the job view carries its config, and an exit-0 eval with a report becomes `finished` |

The failed pre-fix job `20261212-053541-6ec0` also scored 1/1 but was marked failed before the exit-0-with-report rule; it stays in the table as the pre-fix attempt. The 1-item run is a transport smoke, not the 300-item score.

## The break pass

The four breaks and the card split are in [[Break Pass 2026-12-12]]. Measured 2026-12-12:

| Break | Result |
| --- | --- |
| Kill a run mid-training | **Done on the real trainer.** Run `20261212-143423-5b89` was killed at step 2; after the site restart the page says `the process is gone at step 2; last status: training`, keeps `step_000002`, and offers Resume. Screenshot: `TrainWebsite/artifacts/break-final/01-kill-restart.png`. |
| Pull the model file mid-run | **Open as a literal move; path-removal behaviour proven.** Run `20261212-144253-c685` stopped `failed` at step 2 with `the model file F:\bubba-models\lfm3-break-file\model.safetensors is gone at step 2; the run stopped`; the weight entry was restored with the same inode and bytes, and run `20261212-144352-722a` finished one step. Windows refuses a literal rename of the open memory-mapped file; the proof removed and restored its hard link. Screenshots: `02-pull-failed.png`, `03-next-run-starts.png`. |
| Serve killed mid-answer | **Proven, with a timing limit.** The shipped Q4 server was killed during an open Chat answer, but no visible token had arrived yet. Chat showed the plain down error and Serve showed `The model server is down. Press Stop server, then Start server.` Stop and Start recovered (`server up`, pid 10656), and a short Chat answer returned `Ready.` Screenshots: `06-stream-killed.png`, `07-serve-down.png`, `08-serve-recovered.png`, `09-chat-recovered.png`. |
| Port already taken | **Done.** With 8090 held, the page showed `Port 8090 already has a listener. Nothing was started.`; after release, Start returned `server up` (pid 2372). Screenshots: `10-port-taken.png`, `11-port-recovered.png`. |
| Fill the disk | A real preflight on F: with **1.60 GB free** showed its own refusal text; the run list stayed at **0**. The 44,010,487,296-byte scratch file was deleted; F: read 45.4 GB free at deletion (`df` showed 43 GB). No VHD or admin mount was needed. |
| Feed a bad dataset | The Dataset tab shows `The data cannot be used: broken.jsonl: line 1 is not valid JSON: ...` inline; no run is created. |
| Every page answers | All eight daily pages and `/setup` return 200 from the real server and from the test client. |
| Old routes still used by carried tests | `/api` keeps the old shapes; `/api/v2` is separate. Targeted old tests pass. |

The real runs above did train: run `20261212-143423-5b89` wrote `step_000001` and `step_000002` before the kill, and run `20261212-144352-722a` wrote `step_000001` after the restore. The pass is reported with its real state: **2 exact proofs** (trainer kill, port taken), **1 limited proof** (serve kill while the request was open with no visible token), and **1 open** (literal model-file move). The model-path pull used the Windows-safe hard-link removal instead of a literal rename. No run or model server is left. The focused serve/chat suite was **63 passed in 23.17 s**. The full evidence and the exact limitation are in [[Break Pass 2026-12-12]].

## Review findings

Fixed after the review:

- 256k bypass: the chat budget now counts prompt plus `max_tokens`.
- A terminal state with exit 0 is not `finished` unless the exit is proven.
- A dead process with a completed status is recovered as `finished` and gets a result.
- Start shows `mem_total` in MB and the browsing page shows 12.9 GB.
- The learning-rate field accepts any decimal.
- The Stop button on Start picks the route for the job's kind.
- The chat max-tokens field is capped at 256,000.
- v2 query validation uses the 400 error envelope.
- Managed delete requires the entry's own `managed/<id>` folder.
- Seven page notes, this results note, the 51-row parity note and the README links exist.

Still open:

- Feature parity is **17 built, 21 partial, 12 open, 1 dropped**; [[Parity 2026-12-12]].
- D05, D18 and D29 are this pass's fixes. D12 has a regression guard for a cleanup that existed at HEAD. D08 is partial on the eval consumer (another workstream) and D17 has no dashboard worker to test; both are left in place and named here. D24 and D34 are closed by real eval tests.
- The doctor, the rest of the export chain, EvalScope, dashboard, J-Space, Graph RAG and code-agent workers are not built. The export route records a job and shows the output path when one exists; its live progress UI is open. The fixed eval runner is built with a GGUF/PyTorch transport.
- Tool calls are built: Chat runs the serving owner's one loop and shows each call, its arguments and its result. The switch is on by default for llama.cpp, the folder is editable, and the steps are saved. See the Chat tools section.
- The full carried suite was started for this pass and stopped at 37% when another workstream's tests hung; the site directory is measured here instead. No new full-suite count is claimed.
- The VRAM line is live and sourced: the server's `/health` first, then `nvidia-smi` with the read time, then "not reported". The page showed 1.7 GB at 10:22:48 and 5.4 GB at 10:23:04, both from `nvidia-smi`.
- The memory store is live at `E:\BubbaAIv2\store\memory.sqlite3`; `/memory/status` reports 223 live records after the browser turns (222 at the proof start) and `available:true`. Chat uses it when serving's probe agrees; RAG and capture stay open.

## What needs mrbubba

1. The serving note's stale lines are fixed in this pass: the site imports `ToolLoop`, and the "What the site does" items 1-3 now name the backend CLI, the `/health` passthrough and `site_llamacpp.python_exe`. The stream-tee risk is written there as an open serving item: `TrainWebsite/app/site_tools.py::_tee_loop` reads `bubba/serving/tool_loop.py::ToolLoop._open`; serving needs a public stream hook.
2. The path guard is **red on one test** in the full run: four scripts from the arm measurement name fixed `E:/` and `F:/` paths (`scripts/adopt_check.py`, `scripts/measure_memory_arms.py`, `scripts/measure_refusal_arms.py`, `scripts/rate_arms.py`). The site's own files are clean; this pass did not edit the other owner's scripts. See [[Path Guard Known Issues]].
3. D08's eval consumer and D17's dashboard belong to the eval workstream; this pass did not build or fake either path.
4. Chat memory is on and proved against the real store. The decision now is only the serving owner's public stream hook; `site_tools.py::_tee_loop` keeps the private coupling until that hook exists.
5. Confirm the old 133 run folders stay hidden in the old folder; this home hides its own 13.
6. The 40-step run `20261212-034121-4d40` is kept with `checkpoints/step_000040`; `STOP_NOTE.txt` says the site's stop at 09:43:10 (exit 15) came after the trainer finished at 09:43:05, not a crash.
7. Run the 300-item fixed eval on the GGUF transport; `/eval` shows the GGUF choice and `fixed set: 300 items`, and only mrbubba presses Start. The 1-item smoke only proved the transport and the result file.

## Links

- [[Parity 2026-12-12]]
- [[Pages and API]]
- [[Running the Site]]
- [[50 Website]]
