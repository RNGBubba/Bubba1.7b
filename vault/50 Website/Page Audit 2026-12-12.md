---
title: Page Audit 2026-12-12
tags: [website, audit, files]
status: done
updated: 2026-12-12
path: TrainWebsite
---

# Page audit, 2026-12-12

This is the file audit for the website pass. It records what was created, what was edited and what was deleted. It does not claim another workstream's files.

## Created

### Server and data

- `TrainWebsite/app/site_store.py`: settings, one error shape, atomic JSON, project guard.
- `TrainWebsite/app/site_models.py`: registry scan, model record, cache formula, incomplete/missing status.
- `TrainWebsite/app/site_datasets.py`: import, preview, format detection, download job, guarded delete, audit line.
- `TrainWebsite/app/site_jobs.py`: eight states, supervisor, heartbeat, fingerprint, recovery, GPU lease, process registry.
- `TrainWebsite/app/site_standin.py`: test-only child process; never a real trainer.
- `TrainWebsite/app/site_api.py`: the 90 `/api/v2` routes and their plain `not_built` responses.
- `TrainWebsite/app/site_llamacpp.py`: the site's link to the serving owner's backend: config facts, the CLI command, health passthrough, last error, leftover stop and the sourced VRAM reader.
- `TrainWebsite/app/site_tools.py`: the one link to `bubba.serving.tool_loop.ToolLoop`: the folder, the switch, the tee for live tokens and the trail events. No second loop.
- `TrainWebsite/tests/test_chat_tools.py`: 17 no-card tests for the switch, the folder refusals (including the settings-route `C:` bypass), the failed-record note, the PyTorch line, a plain answer, a tool turn, the stream, a no-model stream preflight, the page source, the Node steps render and the three VRAM sources.
- `toolbox/README.md`, `toolbox/docs/q7-notes.txt`, `toolbox/docs/zz-other.txt`: the one readable folder and the two sample files.
- `proofs/chat-tool-call-20261212.png`, `proofs/chat-tool-call-20261212b.png`, `proofs/failed-start-20261212.png`: the browser screenshots for the real tool turn and the failed start.
- `TrainWebsite/runs/20261212-034121-4d40/STOP_NOTE.txt`: the keep note for mrbubba's 40-step run; the stop came after the trainer finished.
- `vault/50 Website/Path Guard Known Issues.md`: the current two memory offenders and the five fixed files.
- `vault/90 Log/2026-12-12 Chat Tools and VRAM.md`: this pass's log.

### Pages

- `TrainWebsite/web/site/index.html`: the one shell.
- `TrainWebsite/web/site/site.css`: the page style.
- `TrainWebsite/web/site/site.js`: API client, Start, Train, run detail, navigation, error component.
- `TrainWebsite/web/site/pages.js`: Serve, Chat, Code, Memory, Eval and Settings.

### Tests and notes

- `TrainWebsite/tests/test_site_rebuild.py`: the rebuilt site tests.
- `TrainWebsite/tests/test_serve_llamacpp.py`: the real serve tests: start, stop, health passthrough, second start, last error, context range; skips with a reason without a model.
- `vault/50 Website/Pages/Start.md`, `Train.md`, `Serve.md`, `Chat.md`, `Code.md`, `Memory.md`, `Eval.md`, `Settings.md`.
- `vault/50 Website/Parity 2026-12-12.md`.
- `vault/50 Website/Site Rebuild Results 2026-12-12.md`.
- `vault/50 Website/Page Audit 2026-12-12.md` (this note).
- `vault/90 Log/2026-12-12 Site Rebuild.md`.

## Edited

- `TrainWebsite/app/main.py`: page routes, v2 router registration before the old mount, v2 validation error envelope.
- `TrainWebsite/tests/test_eval_page.py`: the `/eval` page assertion now expects the rebuilt shell.
- `TrainWebsite/CONTRACT.md`: added the generated `/api/v2` table so the carried route test covers the rebuilt routes, including `/serve/engines` and `/serve/health`; the old `/api` part is unchanged.
- `TrainWebsite/app/site_api.py`, `site_jobs.py`, `web/site/pages.js`, `site.js`, `start.ps1` and `tests/test_site_rebuild.py`: the Serve page now starts and stops the real llama.cpp backend, passes `/health` through, shows the server's command and last error, stops a job with Ctrl+Break then a force deadline, and `start.ps1` picks an interpreter that can import `fastapi`.
- `TrainWebsite/app/site_api.py`, `site_store.py`, `web/site/pages.js`, `CONTRACT.md` and `test_serve_llamacpp.py`: the Chat routes now use `site_tools`; `/chat/tools` GET and PUT were added; `chat.tools` defaults on and `chat.tool_folder` defaults to `toolbox`; the Serve and Chat page reports the tool state, the steps, the pid/context and the VRAM line; the Serve page's old tool checkbox is gone.
- `TrainWebsite/tests/test_models.py`: four `_HASH_CACHE` resets now use the site's renamed `_SHA_CACHE`; no assertion or product code changed. This fixed 10 carried test failures from another workstream's rename.
- `README.md`, the Serve/Chat page notes, the results, parity, pages/API, plan, running and page-audit notes, `vault/50 Website/50 Website.md`, `vault/90 Log/90 Log.md` and `vault/90 Log/2026-12-12 Site Rebuild.md`: the measured counts, the tool switch, the VRAM source and the current path-guard state.
- `README.md`: rebuilt-site section, relative links to the eight page notes, measured counts, open items.
- `vault/50 Website/50 Website.md`: the rebuilt index and honest open state.
- `vault/50 Website/Pages and API.md`: eight pages, measured route groups, v2 error/lease/context rules.
- `vault/50 Website/Running the Site.md`: the real boot check, the browser check, the 8765 default.
- `vault/50 Website/Site Rebuild Plan.md`: the build order and what the pass did not finish.
- `vault/00 Start Here/How to Run It.md`: the measured rebuilt site and the correct test count.
- `vault/90 Log/90 Log.md`: added the site rebuild entry, newest first.
- `vault/90 Log/2026-12-12 S0 Memory Baseline.md`: one stale sentence corrected. It said the eight README page links did not exist; the site pass created them. No S0 measurement or data changed.

## Deleted

**No source file was deleted.** The old page files and old `/api` stay for the carried tests. The old pages are retired by routing, not removed from disk. No model, run, dataset or vault note was deleted.

## Opened and checked

- Every new and edited note above was opened after writing.
- The server, page, model, dataset and job modules were opened and searched section by section; the full test file was read around every defect and break case.
- The Start and Train pages were opened in the running site. All eight page routes were fetched from the real server and the test client.
- The eight page notes were checked for the correct relative link back to [[50 Website]] and for no invented memory rows.
- The README's eight page links, the results link and the parity link resolve to files that exist.

## Not in this audit

`data/eval/`, the trainer core, `TrainWebsite/trainer/train.py`, the model-table modules and the S0 memory data are another workstream's work. They are visible in `git status` and were not edited or claimed here. The only touch outside the site notes and README is the one stale S0 link sentence named above.
