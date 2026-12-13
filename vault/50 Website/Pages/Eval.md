---
title: Eval
tags: [website, page, eval]
status: partial
updated: 2026-12-13
path: TrainWebsite/web/site/pages.js
route: /eval
api: /api/v2
---

# Eval

Eval plans a run against a served model. It is live at `/eval`. The page uses the config's display name, `Bubba 1.7B`; the older file names below are the actual local files on disk.

## What the page shows

- One form with a **Transport** choice: `llama.cpp (GGUF)` or `PyTorch`. The GGUF choice shows the same served model the Serve page uses. On the 2026-12-12 run it showed `LFM3-1.7B-F16.gguf (llama.cpp) - ready`; the serving config later moved to `LFM3-1.7B-Q4_K_M.gguf`, so the page follows the config, not a fixed file.
- Model, suite (`fixed` or `evalscope`), limit, context, batch and seed.
- The fixed set's real size on the page: `/eval/defaults` counts `data/eval/fixed_v2.jsonl` and returns `fixed.items` (300 on 2026-12-12). The badge says `fixed set: 300 items`, the suite option says the same, and the limit starts at 300. mrbubba can press Start for the whole fixed set; this pass did not run it.
- A preview with the plan and the preflight: model ready, server ready, same model and transport. A mismatch is refused before a job starts.
- Start, stop, job history, and score rows with correct/total and the transport that produced them. The transport and score come from `result.json`, not from the form.
- The EvalScope dashboard card. The second EvalScope command form is still not built.

## Calls

`GET /api/v2/eval/defaults`, `/eval/jobs`, `/eval/jobs/{id}`, `/eval/dashboard`; `POST /eval/preview`, `/eval/jobs`, `/eval/dashboard`; `POST /eval/jobs/{id}/stop`; `DELETE /eval/dashboard`. A fixed run starts `scripts/run_eval.py --base-url <running proxy> --limit <n> --greedy`; it never starts a second model.

## Tested and seen

- `/eval` is served by the rebuilt page, not the old static page; `/eval` returns 200 and the shell loads.
- `GET /api/v2/eval/defaults` returns `fixed: {path: E:/BubbaAIv2/data/eval/fixed_v2.jsonl, items: 300}`. The test reads the file's real line count; it is not a hard-coded 300.
- The page shows the fixed count and the current transport in the badge row, and the form's limit starts at 300 for the fixed suite.
- An eval start with no running server returns `409 server_required`; it does not start a doomed job or a second model. A GGUF preview against a PyTorch server is blocked with "not llama.cpp".
- The GGUF transport was seen in the browser on 2026-12-12: the form showed `llama.cpp (GGUF)`, the model `LFM3-1.7B-F16.gguf (llama.cpp) - ready`, and the jobs table showed `20261212-053703-1a01`, state `finished`, transport `llamacpp`, suite `fixed`, score `1/1`. Screenshots: `proofs/eval-gguf-transport-20261212.png` and `proofs/eval-gguf-results-20261212.png`.
- The clean run used the running server on port 8090, the then-served GGUF `F:/bubba-cache/lfm3/LFM3-1.7B-F16.gguf`, one fixed item and greedy decoding. The result names the file it used; a later run can use the Q4 file. `result.json` records `transport: llamacpp`, `score: 1`, `total: 1` and that GGUF path. This is a 1-item smoke, not the 300-item score.
- An earlier run `20261212-053541-6ec0` also scored 1/1 but was marked `failed` before the exit-0-with-report rule; it stays in the table as the pre-fix attempt.
- `TrainWebsite/tests/test_eval_gguf.py`: **5 passed** with no card. It covers the GGUF defaults and preview, the PyTorch-server refusal, the result sidecar, the job view config and `_finish`'s exit-0-with-report rule, and the page source for the transport selector and result columns.

Back to [[50 Website]].

## Open

- The **fixed** runner is built and ran on the GGUF transport. The **EvalScope** suite still returns `503 eval_not_built`; the dashboard is not built.
- The 300-item fixed score is not run. The 1-item smoke proves the transport and the result file, not a model comparison. The page now shows the count and the GGUF transport so mrbubba can run it.
- Feature 50, a second separate EvalScope form, is dropped because the suite choice covers both paths. It stays listed as open, not silently missing.
