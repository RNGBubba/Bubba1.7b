---
title: Code
tags: [website, page, code]
status: partial
updated: 2026-12-12
path: TrainWebsite/web/site/pages.js
route: /code
api: /api/v2
---

# Code

Code is the local file workbench. It is live at `/code`.

## What the page shows

- The project tree and a windowed file viewer.
- An editor and Save for an editable file. A file above the view limit is read-only and Save is refused with `413 too_large`.
- The change log, diff and revert. A stale save hash returns `409 conflict`; the page does not overwrite.
- The AI task card. The provider is the local BubbaAI server only. There is no cloud key field.

## Calls

`GET /api/v2/code/tree`, `/code/file`, `/code/changes`; `PUT /code/file`; `POST /code/revert`, `/code/tasks`.

## Tested and seen

- `/code` returns 200 and loads the local page.
- The path guard refuses a path outside the configured root and a protected folder. The file view and save routes are covered by the rebuilt suite.
- The AI task route returns `503 code_task_not_built`; it does not start a cloud call or invent an edit.

Back to [[50 Website]].

## Open

- The multi-step AI task with command approval and undo is not built in this pass.
- The local code worker is not built, so no proposal can be generated from the live model.
- The diff and revert surfaces are present but a completed AI change has not been exercised end to end.
