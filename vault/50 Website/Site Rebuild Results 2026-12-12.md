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

That Chat/Eval/site-rebuild group is **78 passed, 4 skipped**; `test_serve_llamacpp.py` alone was **6 passed**, including a real 40,960-token start; `test_contract.py` was **1 passed**. The four skips are D05, D12, D17 and D29. None of the skips is counted as a pass.

The whole `TrainWebsite/tests` directory was **718 passed, 14 skipped, 1 failed** in 203.73 s. The one failure is `tests/test_paths_guard.py`: two fixed drive paths in the untracked scripts `scripts/measure_mix_lfm3.py:15` and `scripts/measure_serving_speed.py:48`, which are another workstream's files. No file edited in this pass is an offender. The 14 skips are 3 real serve tests that skipped on a stale server state (they pass on a focused rerun, **6 passed**), the 4 open defects and 7 carried skips (missing 1.785B export, no Plotly, no small export, no model folders, no small export, missing 154m export, and the 3.6 GB heavy snapshot). The earlier guard failures were fixed by their owners; the two new rows are open on [[Path Guard Known Issues]], not hidden.

## The 38 defects

**32 pass, 2 partial, 4 cannot be tested.** D02 was not a defect; D24 and D34 now have real tests.

| Defect | Result | Proof or reason |
| --- | :---: | --- |
| D01 | Pass | Project paths refused; reference delete forgets only; managed delete needs its own folder |
| D03 | Pass | Adopted after restart; dead completed job becomes finished and writes a result |
| D04 | Pass | Registry id is the chat and serve identity |
| D05 | Skip | No live trimming path to test; the request budget is tested separately |
| D06 | Pass | Process list is registry-only; stop 999999 is 404 |
| D07 | Pass | Stale pid becomes failed/stale_pid; the live process is not killed |
| D08 | Partial | Train/serve exclusion is tested; an eval consumer path is not built |
| D09 | Pass | Capture refuses while serve holds the card |
| D10 | Pass | The real llama.cpp backend started and stopped; the command came from the server's own state |
| D11 | Pass | A serving config whose exe or GGUF is missing is refused with its path and the reason; the page names the config |
| D12 | Skip | Export worker is not built |
| D13 | Pass | Corrupt store reports corrupt; graph returns `503 memory_corrupt` |
| D14 | Pass | Busy port is refused before a start |
| D15 | Pass | Registry id is used; no `non-moe` short name |
| D16 | Pass | Estimate uses model weight bytes and a real cache; no fixed 1.1 GB |
| D17 | Skip | Dashboard worker is not built |
| D18 | Partial | A writable GGUF folder is accepted; export itself is not built |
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
| D29 | Skip | Export/quantizer fallback is not built |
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

D08 and D18 are open even though their tests pass: a passing narrower test is not the full contract. D05, D12, D17 and D29 have no working worker to test. D10 is closed by a real start and stop; D24 and D34 are closed by real eval tests.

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

| Break | Result |
| --- | --- |
| Kill a run mid-training | The stand-in process is killed; recovery marks it failed with a reason, not running. Test passes. |
| Remove a model file while the site points at it | The model becomes `incomplete`; serve start returns 409. Test passes. |
| Fill a small test disk | The free-space precondition is tested with a controlled low-space value. It returns 507/409 before writing. No physical small volume was filled. |
| Feed a bad dataset | Preview returns `400 dataset_format`; no run starts. Test passes. |
| Every page answers | All eight return 200 from the real server and from the test client. |
| Old routes still used by carried tests | `/api` keeps the old shapes; `/api/v2` is separate. Targeted old tests pass. |

Nothing in the break pass killed a real process, wrote weights or started a real training run. The test data is under `E:/BubbaAIv2-test-tmp`.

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

- Feature parity is **17 built, 20 partial, 13 open, 1 dropped**; [[Parity 2026-12-12]].
- D05, D08, D12, D17, D18 and D29 are not fully closed; D24 and D34 are closed by real eval tests.
- The doctor, export/merge, EvalScope, dashboard, J-Space, Graph RAG and code-agent workers are not built. The fixed eval runner is built with a GGUF/PyTorch transport.
- Tool calls are built: Chat runs the serving owner's one loop and shows each call, its arguments and its result. The switch is on by default for llama.cpp, the folder is editable, and the steps are saved. See the Chat tools section.
- The full carried suite was started for this pass and stopped at 37% when another workstream's tests hung; the site directory is measured here instead. No new full-suite count is claimed.
- The VRAM line is live and sourced: the server's `/health` first, then `nvidia-smi` with the read time, then "not reported". The page showed 1.7 GB at 10:22:48 and 5.4 GB at 10:23:04, both from `nvidia-smi`.
- The memory store is present at `E:\BubbaAIv2\store\memory.sqlite3`; `/memory/status` reports 222 memory records and `available:true`. The Chat page still sends `memory:false` and the switch stays off.

## What needs mrbubba

1. The serving note's stale lines are fixed in this pass: the site imports `ToolLoop`, and the "What the site does" items 1-3 now name the backend CLI, the `/health` passthrough and `site_llamacpp.python_exe`. The stream-tee risk is written there as an open serving item: `TrainWebsite/app/site_tools.py::_tee_loop` reads `bubba/serving/tool_loop.py::ToolLoop._open`; serving needs a public stream hook.
2. The path guard is **red** on the full run: two fixed drive paths in the untracked scripts `scripts/measure_mix_lfm3.py:15` and `scripts/measure_serving_speed.py:48`, both another workstream's. No file edited in this pass is an offender. Its earlier failures were fixed by their owners; the two new rows are open on [[Path Guard Known Issues]].
3. Decide whether the trainer workstream can supply the export/merge seam.
4. The memory store is present (222 records). Decide whether Chat should use it; the page currently sends `memory:false`.
5. Confirm the old 133 run folders stay hidden in the old folder; this home hides its own 13.
6. The 40-step run `20261212-034121-4d40` is kept with `checkpoints/step_000040`; `STOP_NOTE.txt` says the site's stop at 09:43:10 (exit 15) came after the trainer finished at 09:43:05, not a crash.
7. Run the 300-item fixed eval on the GGUF transport; the 1-item smoke only proves the transport and the result file.

## Links

- [[Parity 2026-12-12]]
- [[Pages and API]]
- [[Running the Site]]
- [[50 Website]]
