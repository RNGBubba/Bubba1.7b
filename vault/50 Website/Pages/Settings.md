---
title: Settings
tags: [website, page, settings]
status: live
updated: 2026-12-12
path: TrainWebsite/web/site/pages.js
route: /settings
api: /api/v2
---

# Settings

Settings holds the local configuration and the process registry. It is live at `/settings`.

## What the page shows

- Model roots, dataset root, snapshot root, GGUF root, converter root, EvalScope root and llama.cpp root. A page shows the label; it does not build a path.
- Theme, token goal, merge policy, code edit limit and API bind/port.
- Model rescan.
- The running processes this site started, with pid, kind, job id and state. Stop is allowed only for an owned process with a matching fingerprint.
- The legacy run count. Legacy folders are counted, not listed as current runs.
- API version and the loopback address.

## Calls

`GET /api/v2/settings`, `/processes`, `/models`, `/health`; `PATCH /settings`, `PUT /settings/folders/{key}`, `POST /models/rescan`, `POST /processes/{pid}/stop`.

## Tested and seen

- `/settings` returns 200 and renders.
- The process list is registry-only. A stray `trainer` process from another program is not listed and cannot be stopped. A stale fingerprint returns `409 stale_pid` without a signal.
- Settings writes are validated; a bad path leaves the old value and returns the refused path.
- The server is loopback only and has no login, by the owner's decision.

Back to [[50 Website]].

## Open

- The folder change UI applies the setting through the route; no restart is needed for the new pages.
- The process list shows only jobs this site started. A process started by the console is visible through the console, not invented here.
