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

`TEMP=E:/BubbaAIv2-test-tmp/temp python -m pytest TrainWebsite/tests/test_site_rebuild.py TrainWebsite/tests/test_serve_llamacpp.py TrainWebsite/tests/test_contract.py -q`:

**55 passed, 6 skipped, 0 failed** in the three site files, including a real 40,960-token start.

The skips are the six defects that need a model, a server, the export worker, the dashboard worker or the eval runner: D05, D12, D17, D24, D29, D34. They are not counted as passes.

The whole `TrainWebsite/tests` directory was **690 passed, 14 skipped, 1 failed** in 197 s. The failure is `test_paths_guard.py::test_no_fixed_drive_path_in_the_site`, which catches fixed drive paths in other workstreams' `scripts/chain_release.py` and `TrainWebsite/trainer/export.py`; it is listed open, not hidden. The last full carried run, before this serve pass, was **1,108 passed, 4 failed, 21 skipped** in 532 s; the four failures were two memory-eval tests, the serving guard's module-identity test, and the site's D03 adoption check. D03's exit-code read was fixed in this pass. A new full run was started and stopped at 37% when another workstream's tests hung.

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
| One chat turn | the answer named Paris through the same port |
| Stop from the page | status returned empty; no `llama-server` process; model port 51722 closed; `serve.json` removed |
| Second start | site 409 naming the running pid and port; the backend alone exits 3 |
| Failed start | the backend's exit code and the plain last error are on the page |
| Long context | a real 40,960-token start; `/health` reports 40,960; the start carries the backend's "long context" warning; the page shows "This context is above … It is allowed." |
| Reload while running | the form reads `status.engine`, `status.context` and the server's model, so it cannot show a default that contradicts the running server |
| Context outside 4,096..262,144 | refused with both numbers in the message |
| No model | the test skips with the missing path in the reason |

`TrainWebsite/tests/test_serve_llamacpp.py` holds these checks. The page test holds no flag list: it looks for the fields the server reports and refuses a page that hard-codes `-ctk`, `--jinja`, `-ngl` or `llama-server.exe`.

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

- Feature parity is **16 built, 20 partial, 13 open, 2 dropped**; [[Parity 2026-12-12]].
- D05, D08, D10, D12, D17, D18, D24, D29, D34 are not fully closed.
- The doctor, export/merge, eval runner, dashboard, J-Space, Graph RAG and code-agent workers are not built.
- Tool calls stay off until mrbubba says they are proved. The page shows no control for them. The serving owner's own commit now says the full tool loop is proved; the page still waits for mrbubba's word.
- The full carried suite was started for this pass and stopped at 37% when another workstream's tests hung; the site directory is measured here instead. No new full-suite count is claimed.
- The llama.cpp child has no VRAM figure on the page.
- The memory store is missing; the page lists `E:\BubbaAIv2\store\memory.sqlite3`.

## What needs mrbubba

1. Decide whether the llama.cpp server is the release default and whether PyTorch stays visible as a development choice.
2. Decide when tool calls are proved; until then the page keeps them off.
3. Decide when the trainer workstream can supply the export/merge seam.
4. Decide whether the memory store is copied, rebuilt or left empty for the memory workstream.
5. Confirm the old 133 run folders stay hidden in the old folder; this home hides its own 13.

## Links

- [[Parity 2026-12-12]]
- [[Pages and API]]
- [[Running the Site]]
- [[50 Website]]
