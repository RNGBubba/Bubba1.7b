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

`TEMP=E:/BubbaAIv2-test-tmp/temp python -m pytest TrainWebsite/tests/test_site_rebuild.py TrainWebsite/tests/test_serve_llamacpp.py TrainWebsite/tests/test_contract.py TrainWebsite/tests/test_chat_tools.py -q`:

**72 passed, 7 skipped, 0 failed** in the site files, including a real 40,960-token start and the 17 no-card Chat tool tests (`test_chat_tools.py`).

The six defects that need a model, a server, the export worker, the dashboard worker or the eval runner are D05, D12, D17, D24, D29 and D34. The seventh site-file skip is the real failed-start test: another workstream's `llama-server` was recorded during this run, so the test skipped instead of starting a second model. The browser proof of the failed start used a clean site. None of the skips is counted as a pass.

The whole `TrainWebsite/tests` directory was **707 passed, 16 skipped, 0 failed** in 214.30 s, after the 17 tool tests. The carried path guard passed (**2 passed**). The 16 skips are the six site defects, the real failed-start test (another workstream's `llama-server` was recorded) and nine carried skips. The earlier guard failures were all fixed by their owners: `scripts/reembed_live_bge.py:95`, `scripts/measure_memory_capacity.py`, `scripts/verify_memory_write.py`, the trainer's `recordbase.py` and the overnight proof. The sequence is recorded on [[Path Guard Known Issues]], not hidden. The last full carried run, before this serve pass, was **1,108 passed, 4 failed, 21 skipped** in 532 s; the four failures were two memory-eval tests, the serving guard's module-identity test, and the site's D03 adoption check. D03's exit-code read was fixed in this pass. A new full run was started and stopped at 37% when another workstream's tests hung.

## The 38 defects

**30 pass, 2 partial, 6 cannot be tested.** D02 was not a defect.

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
| D24 | Skip | Eval rows cannot exist before the eval runner |
| D25 | Pass | Eval default is the first servable registry model |
| D26 | Pass | Eval refuses with no matching server |
| D27 | Pass | Bad dataset is 400, not 502 |
| D28 | Pass | Models and eval read one registry |
| D29 | Skip | Export/quantizer fallback is not built |
| D30 | Pass | Settings, defaults, page and README say `finished_only` |
| D31 | Pass | Large file is read-only; save is 413 |
| D32 | Pass | Estimate names its own card and time |
| D33 | Pass | Session exists before a stream and survives a failed send |
| D34 | Skip | Eval stop jobs are not built, so the mismatch guard is untested |
| D35 | Pass | fp8 and bf16 change the cache and total |
| D36 | Pass | Training default comes from one setting |
| D37 | Pass | Empty note names the real model roots |
| D38 | Pass | Legacy folders are counted, never rows |
| D39 | Pass | Model training runs value is present |

D08 and D18 are open even though their tests pass: a passing narrower test is not the full contract. D05, D12, D17, D24, D29 and D34 have no working worker to test. D10 is closed by a real start and stop.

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
- D05, D08, D10, D12, D17, D18, D24, D29, D34 are not fully closed.
- The doctor, export/merge, eval runner, dashboard, J-Space, Graph RAG and code-agent workers are not built.
- Tool calls are built: Chat runs the serving owner's one loop and shows each call, its arguments and its result. The switch is on by default for llama.cpp, the folder is editable, and the steps are saved. See the Chat tools section.
- The full carried suite was started for this pass and stopped at 37% when another workstream's tests hung; the site directory is measured here instead. No new full-suite count is claimed.
- The VRAM line is live and sourced: the server's `/health` first, then `nvidia-smi` with the read time, then "not reported". The page showed 1.7 GB at 10:22:48 and 5.4 GB at 10:23:04, both from `nvidia-smi`.
- The memory store is missing; the page lists `E:\BubbaAIv2\store\memory.sqlite3`.

## What needs mrbubba

1. Route the serving note's stale lines: "The site does not import it yet: `TrainWebsite/app` still parses `tool_calls` itself and has no `ToolLoop`; this pass does not touch the site, so that migration is the site owner's." and "What the site does" items 1-3. The site now imports the loop; the note is the serving owner's and was not edited.
2. The path guard is green on the final run (**2 passed**). Its earlier failures were all fixed by their owners: `scripts/reembed_live_bge.py:95`, `scripts/measure_memory_capacity.py`, `scripts/verify_memory_write.py`, the trainer's `recordbase.py` and the overnight proof. The site's own files are clean. The record is [[Path Guard Known Issues]].
3. Decide whether the trainer workstream can supply the export/merge seam.
4. Decide whether the memory store is copied, rebuilt or left empty for the memory workstream.
5. Confirm the old 133 run folders stay hidden in the old folder; this home hides its own 13.
6. The 40-step run `20261212-034121-4d40` is kept with `checkpoints/step_000040`; `STOP_NOTE.txt` says the site's stop at 09:43:10 (exit 15) came after the trainer finished at 09:43:05, not a crash.

## Links

- [[Parity 2026-12-12]]
- [[Pages and API]]
- [[Running the Site]]
- [[50 Website]]
