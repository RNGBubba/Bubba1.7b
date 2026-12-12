---
title: Eval
tags: [website, page, eval]
status: partial
updated: 2026-12-12
path: TrainWebsite/web/site/pages.js
route: /eval
api: /api/v2
---

# Eval

Eval plans a run against a served model. It is live at `/eval`.

## What the page shows

- One form with a suite choice: `fixed` or `evalscope`.
- Model, limit, context and seed.
- A preview with the plan, the estimate and the preflight: model ready, server ready, same model and card free.
- Start, stop, job history, score rows with correct/total, noise band, set size and seeds.
- The EvalScope dashboard card.

## Calls

`GET /api/v2/eval/defaults`, `/eval/jobs`, `/eval/dashboard`; `POST /eval/preview`, `/eval/jobs`, `/eval/dashboard`; `POST /eval/jobs/{id}/stop`; `DELETE /eval/dashboard`.

## Tested and seen

- `/eval` is served by the rebuilt page, not the old static page; `/eval` returns 200 and the shell loads.
- An eval start with no running server returns `409 server_required`; it does not start a doomed job or a second model.
- The suite choice and the preview are present. The runner itself returns `503 eval_not_built`.
- No eval was run; no score is shown.

Back to [[50 Website]].

## Open

- The fixed and EvalScope runners are not built in this pass.
- The EvalScope dashboard is not built; its start returns a plain error.
- Feature 50, a second separate EvalScope form, is dropped because the suite choice covers both paths. It stays listed as open, not silently missing.
