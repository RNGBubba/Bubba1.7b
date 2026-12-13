---
title: Recovery States
tags: [trainer, site, recovery, states]
status: done
updated: 2026-12-12
summary: The four run states and how the page resumes each one.
path: TrainWebsite/trainer/recover.py
---

# Recovery States

These are the four states a run can have when it is no longer training. The trainer and the site use the same words. The page offers **Resume** for all four when a complete checkpoint exists.

| State | Who writes it | What the page does |
|---|---|---|
| `interrupted` | `trainer/recover.py` when the recorded pid is gone. The site's recovery scan copies it from `status.json`. | Shows the step and last checkpoint; offers Resume; disables Stop and Export; allows Delete. Export says it was interrupted at step N. |
| `stopped` | The trainer on `STOP` or an owner stop. The site also maps `cancelled` to it. | Offers Resume; disables Stop and Export; allows Delete. Export says it stopped at step N. |
| `failed` | The trainer on an error, and the site when a stale pid does not match the saved fingerprint or a hard kill leaves no `interrupted` status. | Shows the reason; offers Resume; disables Stop and Export; allows Delete. Export says it failed at step N. |
| `finished` | The site when the trainer's `completed` status and exit code 0 agree. | Offers Resume from a checkpoint; disables Stop; allows Delete; enables Export. If an export exists, the page shows its path. |

`completed` is the trainer's word for a clean end. The site stores that run as `finished`. `interrupted` is not `failed`: the process reached no verdict, so there is no error to report.

Only `finished` can export. The export route keeps its `409` for every other state and returns a short `error.reason`: `run_not_finished`, `run_stopped`, `run_interrupted` or `run_failed`. The run page uses one server advice record (`job.export`) and the step to say the truth in plain words. A finished run whose export failed offers Export again; a finished run with an export shows its path instead.

The code that writes the states: `TrainWebsite/trainer/recover.py`, `TrainWebsite/app/site_jobs.py` (`_finish`, `recover`, `record_recovery`) and `TrainWebsite/app/site_store.py` (`STATES`, `TERMINAL`). The page's Resume condition is in `TrainWebsite/web/site/site.js`.
