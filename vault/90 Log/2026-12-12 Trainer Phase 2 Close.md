---
title: 2026-12-12 Trainer Phase 2 Close
tags: [trainer, site, run, log]
status: done
updated: 2026-12-12
path: TrainWebsite/trainer
---

The Phase 2 trainer pass was accepted. This pass closed the five things it left open: the interpreter, the page warning, the dead MoE code, the long-sequence table, and a local commit. It also found and fixed three defects in the new site's train path, because the end-to-end proof is what found them.

## 1. The interpreter blocker

**The fault.** The site's own environment has no torch. The job runner started the trainer with `sys.executable`, so a run started from the page stopped at `import torch`.

**The fix.** `configs/paths.json` now holds `trainer_python`. `config.trainer_python()` returns that path when the file exists, and falls back to `sys.executable` with a log line when it does not. `site_api.train_create` builds the trainer command with it; the legacy `TrainingManager`, the doctor and the internals view use it too. No second torch, no new environment.

**The proof.** The model was linked into a model root, not copied:

```powershell
New-Item -ItemType Junction -Path E:\BubbaAIv2\TrainWebsite\exports\lfm3 -Target F:\bubba-cache\lfm3
```

Then the site's own path, from the HTTP route to the supervisor:

```powershell
E:/BubbaAI/.venv/Scripts/python.exe F:/bubba-cache/scratch/lfm3-gate/site_proof.py
```

```text
trainer_python: E:\BubbaAI\.venv\Scripts\python.exe
job command: ['E:\\BubbaAI\\.venv\\Scripts\\python.exe', '-u', 'trainer/train.py', '--config', '...\\20261212-022407-367f\\config.json']
config keys: {'model_path': '...\\TrainWebsite\\exports\\lfm3', 'dataset_path': 'F:\\bubba-cache\\scratch\\lfm3-gate\\data', 'seq_len': 4096, 'context': 4096, 'max_steps': 2}
final state: finished
terminal: {'exit_code': 0, 'reason': 'completed', 'state': 'finished'}
step 1/2  loss 3.97135  775.7 tok/s
step 2/2  loss 1.35590  1110.2 tok/s
result.json: True
trainer: {'status': 'completed', 'loss_first': 3.97135, 'loss_last': 1.3559, 'steps_done': 2, 'base_hash': '20c3da40fed3…', 'adapter_modules': 153}
```

The sample rows are shorter than 4,096 tokens, so each of the two steps saw about 1,440 tokens (2,883 in total): `seq_len` is a cap, as [[The Adapter Path]] says. The whole job took 27 s, including the 4-bit load. The base hash after the run is unchanged.

## 2. The sequence cap and the warning

The schema now caps `seq_len` at 32,768, the same number as the page and `MAX_TRAIN_CONTEXT`; the default is 8,192. Above 8,192 the page shows the measured cost (8.3 GiB and 954 tokens/s at 8,192; 12,012 MiB and 19.0 GB reserved at 32,768; one step 380.8 s at 86 tokens/s, about 11 times slower; measured 2026-12-12 on a 45,532-token document at batch 1). The warning is one string in `site_api.py`, shown by `site.js`; it does not block the choice. Tests cover the default, the cap, the sentence and the JS that renders it.

## 3. The MoE code: one flag, off, refused here

The expert path is kept, not cut, behind one flag: `legacy_moe_adapters`, false by default. The reason: it is a working, tested path for a stock MoE base whose experts are 3-D tensors, and cutting it would remove a capability the trainer may be asked for again. It cannot touch this base: the trainer refuses the flag when `model_type` is `lfm3`, and refuses any `expert_lora_*` key when the flag is off. Both refusals raise before a weight loads, so a stray config cannot half-enable it. A test proves both on the real base file.

## 4. The long-sequence table

The measured table is in [[The Adapter Path]] and in the README under "Train your own", both marked with the date, the document and the batch size, and both say that 32,768 spills. The README links were checked with a script; none are broken.

## 5. The seam defects the proof found

1. The rebuilt site wrote `model_id`/`model_folder`/`context` into `config.json`, but the trainer reads `model_path`/`seq_len`. Without a fix every page-started run failed before the load. The site now writes both sets.
2. The first attempt passed `model["folder"]`, which is only the folder name (`lfm3`). The run stopped with `model folder is missing config.json: E:/BubbaAIv2/TrainWebsite/lfm3`. It now passes `model["path"]`, the absolute folder.
3. The supervisor's own `result.json` overwrote the trainer's file, so the base hash and the loss curve were lost on the site path. The supervisor now keeps the trainer's file under the `trainer` key, and a test writes twice to prove it does not nest into itself.

## Files touched

| File | Change |
|---|---|
| `configs/paths.json` | `trainer_python` |
| `TrainWebsite/app/config.py` | `trainer_python()`, the 8,192 default, the settings payload |
| `TrainWebsite/app/jobs.py` | trainer, doctor and internals start under `trainer_python()` |
| `TrainWebsite/app/schemas.py` | 32,768 cap, `legacy_moe_adapters` |
| `TrainWebsite/app/site_api.py` | interpreter, the warning string, the trainer keys in `config.json` |
| `TrainWebsite/app/site_jobs.py` | keeps the trainer's `result.json` |
| `TrainWebsite/web/site/site.js` | renders the API's warning |
| `TrainWebsite/trainer/train.py` | the MoE guard |
| `TrainWebsite/tests/test_site_rebuild.py` | four site tests |
| `tests/test_trainer_build.py` | the MoE refusal test |
| `README.md` | interpreter, table, corrected counts and limits |
| `vault/20 Trainer/{The Adapter Path,Config Keys,Trainer Overview}.md` | the new facts |

## Tests

- Trainer: **32 passed** (`tests/test_trainer_build.py`).
- Rebuilt site: **44 passed, 7 skipped** (`TrainWebsite/tests/test_site_rebuild.py`).
- Full suite: **1,104 passed, 2 failed, 20 skipped** in 407 s. Both failures are in the serving owner's new llama.cpp files (`tests/test_serving_llamacpp.py` cannot start its server, and `tests/test_serving_truth.py` then sees two `kvgen` module objects). The graphrag and fixed-drive failures from the morning now pass, fixed by their owners. The trainer file was also the source of a second `kvgen` object in a mixed session; it now removes its copy from `sys.modules`, so its own tests no longer change another test's result.

## Open

- The trainer's `answer_check` is off by default, so a page-started run does not generate an answer. Turn it on per run when the adapter is real.
- Export/merge still starts under the site's environment; it is the export owner's path, not this one.
- The junction means the site lists LFM3 as ready. A copy into the new home is still a separate decision.
