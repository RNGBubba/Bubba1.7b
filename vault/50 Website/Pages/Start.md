---
title: Start
tags: [website, page, start]
status: live
updated: 2026-12-13
path: TrainWebsite/web/site/site.js
route: /
api: /api/v2
---

# Start

Start is the first page. It shows the machine, the local state, and the next useful action. It is live at `/` from `E:\BubbaAIv2`.

## What the page shows

- The API health banner and the GPU card: name, used memory and total memory.
- RAM total, RAM available and the trainer's 60% cap.
- Models and datasets registered in this home. The count is honest; Bubba1.7b is listed from `F:/bubba-models/lfm3` (the folder keeps its `lfm3` name), the junction to the cache.
- The active job, its step and loss, its heartbeat, and a Stop button. Stop goes to the route for the job's kind, not always to Train.
- The newest snapshot and the 400 GB backup budget.
- Recent valid runs. A paragraph says how many legacy run folders are hidden, not deleted.
- The doctor card and the console launcher command.

## Calls

`GET /api/v2/health`, `/models`, `/datasets`, `/train/runs`, `/train/snapshots`, `/doctor`; `POST /train/runs/{id}/stop`, `/serve/stop`, `/eval/jobs/{id}/stop`, `/processes/{pid}/stop`.

## Tested and seen

- `GET /` returns 200 and loads `site.js` in the test suite and on the real server.
- The first browser check on 2026-12-12 showed the RTX 3060 at 12.9 GB total, 34.3 GB RAM and 20.1 GB available, with no model and no active job. The model was added later; the page reads the registry, not a fixed name.
- The page says 13 legacy run folders are hidden. The old folder's 133 are not copied, not listed and not touched.

Back to [[50 Website]].

## Open

- The doctor job is not built: `POST /doctor` returns `503 doctor_not_built`. The card says so.
- The newest snapshot can be an old-home snapshot because the configured snapshot root is `F:\Snapshots`; it is real, not invented.
- Bubba1.7b is present at `F:/bubba-models/lfm3` (the folder keeps its `lfm3` name) and Serve loads it; the first-run chat can answer, but it has no trained adapter.
