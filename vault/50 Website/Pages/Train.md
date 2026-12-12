---
title: Train
tags: [website, page, train]
status: partial
updated: 2026-12-12
path: TrainWebsite/web/site/site.js
route: /train
api: /api/v2
---

# Train

Train is the data and run workbench. It is live at `/train`.

## What the page shows

- Five tabs: New run, Models, Datasets, Runs and Snapshots.
- The New run form: model, dataset, context 4,096 to 32,768 (default 8,192), batch, gradient accumulation, max steps and learning rate.
- The warning above 8,192 tokens. The warning is shown; the value is not blocked up to 32,768.
- Dataset import by reference or managed copy, preview with format detection, and guarded delete.
- Run records only. A folder without a job record is not a run; legacy folders are counted and hidden.
- Stop, guarded delete, metrics and log readers.
- The merge policy `finished_only`.

## Calls

`GET /api/v2/train/defaults`, `/train/runs`, `/models`, `/datasets`, `/snapshots`; `POST /api/v2/train/runs`, `/datasets/import`, `/datasets/preview`; `DELETE /datasets/{id}` and `/train/runs/{id}`.

## Tested and seen

- `/train` returns 200 and renders the form in the browser.
- With no model and no dataset the selects and Start are disabled, and the page names the missing part.
- Typing 8,193 shows the 12 GB warning while Start stays disabled only because no model or dataset exists.
- The 47-test rebuilt suite (40 pass, 7 skip) covers the form shape, 256k request boundary, import/copy, guarded delete, run recovery and the error shape.
- No real training run was started. mrbubba starts every real run.

Back to [[50 Website]].

## Open

- Export/merge, snapshot rollback and snapshot delete return `503 not_built`; the buttons are not presented as working.
- The doctor job and the trainer-workstream seam are not built here.
- The model and dataset lists are empty in this home; the form cannot start until a model folder and a dataset are added.
