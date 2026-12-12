---
title: 2026-12-12 Site Rebuild
tags: [log, website, rebuild]
status: open
updated: 2026-12-12
path: TrainWebsite/web/site
---

# 2026-12-12: site rebuild

## What changed

- Replaced the old single-page surface with eight pages in `TrainWebsite/web/site`: Start, Train, Serve, Chat, Code, Memory, Eval and Settings.
- Added `/api/v2` in `site_api.py` (92 routes after the Chat tools routes). The old `/api` stays for the carried tests.
- Added one job state machine and recovery (`site_jobs.py`), one model registry (`site_models.py`), one dataset registry with the guarded delete (`site_datasets.py`), one settings/error store (`site_store.py`) and a test-only stand-in launcher (`site_standin.py`).
- Registered the new page routes before the old static mount, so `/eval` resolves to the rebuilt shell.
- Added `TrainWebsite/tests/test_site_rebuild.py` and the eight page notes, the parity table and the results table.

## Measured

- The site boots from `E:\BubbaAIv2` on 127.0.0.1. `/api/v2/health` returns 200; all eight pages return 200.
- The site files: **72 passed, 7 skipped, 0 failed**, including a real 40,960-token start and 17 no-card Chat tool tests. The whole site test directory is **707 passed, 16 skipped, 0 failed** in 214.30 s; the path guard passed. The 16 skips include the real failed-start test (another workstream's `llama-server` was recorded) and the six named defects. See [[Path Guard Known Issues]].
- Defects: D10 now passes on a real llama.cpp start and stop; D11 checks the serving config. See [[Site Rebuild Results 2026-12-12]].
- Features: **17 built, 20 partial, 13 open, 1 dropped**; feature 51, Chat tools, is built. See [[Parity 2026-12-12]].
- No real training run. The model is in the new root, and Serve answered through llama.cpp. The memory store is missing and the page lists its path.

## The Serve page, same day

- The page no longer starts `TrainWebsite/app/llamacpp.py` or a `tools/` path. It starts `bubba.serving --engine llamacpp` with `configs/serving-llamacpp.json`, and shows the exact command from the server's own state.
- Measured: `llama-server` pid 8248, model port 51722, site port 8090, context 8,192, q8_0 key and value cache, load 9.333 s, `/health` ok, one chat answer naming Paris, and a page stop with no process or model port left.
- A second start is refused with the running pid and port; a failed start shows the backend's plain last error; a context outside 4,096..262,144 is refused with both numbers. The later Chat tools pass turned the tool switch on: a real page turn listed `docs` and read `q7-notes.txt` (31-F), with the steps on the page. [[Pages/Serve|Serve]] has the detail.

## What broke or stayed open

- The old static page files remain on disk for carried tests; they are not served. Nothing was deleted.
- Feature 50 (the separate EvalScope form) is dropped by decision and stays open; feature 51 (Chat tools) is built with the serving owner's loop.
- The eval consumer half of D08 and the export half of D18 do not have a worker; both stay open.
- The carried full suite was 1088 passed, 20 skipped, 3 failed. One site-owned failure was the missing v2 route table in `CONTRACT.md`; it is fixed and the contract test passes. Two failures come from another workstream's tests and were not edited here.

## Chat memory evidence, later the same day

- The Chat answer now has a plain list under it, one line per used record: id, project, day, first text line, score, matched words, search channels and live-check state. A lexical-only subject-word record says it is a word match only; an unchecked or failed record says **not re-checked** with the reason. No records says whether the answer came from weights or refused. It is not a card or a panel, and the answer text is unchanged.
- Serving carries the evidence in `bubba_memory` and in `X-Bubba-Memory` for both streamed and finished replies. The finished non-stream proxy now sends the marker too. The evidence shape is shared; only the full record text is omitted from the header. No second scorer was added.
- Measured with no model or card: `tests/test_serving_memory.py` **29 passed**; `TrainWebsite/tests/test_chat_tools.py` **22 passed**; `TrainWebsite/tests/test_chat_memory_page.py` **1 passed**; the focused Chat/project group **65 passed**; `test_site_rebuild.py` was **94 passed, 1 skipped** after the page assertion was updated. The page test covers two records, a failed live check, no records, and the list under the body outside any card or panel. No new browser screenshot was taken; the old screenshots show the superseded id/source/badge UI.

## Links

- [[Site Rebuild Results 2026-12-12]]
- [[Parity 2026-12-12]]
- [[Page Audit 2026-12-12]]
