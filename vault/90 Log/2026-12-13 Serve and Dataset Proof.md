---
title: 2026-12-13 Serve and Dataset Proof
tags: [log, website, serve, datasets, proof]
status: done
updated: 2026-12-13
path: TrainWebsite/app/site_api.py
---

# 2026-12-13: the chosen model serves, and both dataset paths work

No README edit: Chat 1 owns it. The private mix, store and run configs are not copied here.

## A chosen quant served a real answer

The Setup choice was **Q4_K_M at 8,192**, then Serve started from the site on the **NVIDIA GeForce RTX 3060**.

- Loaded file: `F:/bubba-cache/gguf-speed/LFM3-1.7B-Q4_K_M.gguf`.
- Loaded context: **8,192**; the server's own `/health` said `max_model_len: 8192`.
- The server command also names that file and `-c 8192`.
- Load: **4.243 s** as the server reports it; **6.75 s** wall until `/health` was ok.
- GPU at load: **1,943 MiB used of 12,288 MiB**, **10,168 MiB free**. Idle before: 659 MiB used.
- Prompt `Reply with exactly this word: ready`; answer `ready`; 2 completion tokens.
- Server timing: **80.147 tokens/s** generation (`predicted_per_second`); prompt 1,220.8 tokens/s. Wall time for the whole HTTP request was 0.474 s, which includes 408 prompt tokens and fixed work.
- Stop: API said `stopped`; the site health stopped answering; port 8090 refused; no `llama-server` process stayed; GPU fell to **656 MiB used, 11,455 MiB free**.
- Final card check after the site server was stopped: no `llama-server` process, ports 8090 and 8799 refused, GPU **695 MiB used, 11,416 MiB free**.
- The Setup choice was restored to **Q4_K_M at 8,192**, the value before the test.

A second `llama-server` from another workstream appeared after the stop and went away again. This pass did not start or stop that process; the final reading above is after it was gone.

## Dataset name and folder

Both paths were run through the live Train page on 2026-12-13.

### Hugging Face name

`roneneldan/TinyStories`, public, no token.

- Before download: full card size **1.00 GB**; 100-row slice need **209.96 MB**; free **1.54 TB** on `E:`; format **text**, field `text`, one streamed row checked.
- Download: job `dl-20261213-010937-35ae` completed **100 rows**, **1 shard**, **31,729 bytes**.
- The dataset then appeared in `/api/v2/datasets` and in `/api/v2/train/defaults`.
- The page test with a 10-row slice showed `Rows: 2.1M`, split size 1.0 GB, need 209.7 MB, free 1.5 TB on `E:`, format text, and an enabled `Download 10 rows` button.
- A real page click downloaded the 10-row job and refreshed the list.

### Folder on disk

A temporary folder on **C:** (not `E:` or `F:`) held one `train.jsonl` with 4 text rows.

- Scan: **4 rows, 1 shard, 100 bytes, jsonl**, readable text rows.
- Import: registered in place; `/api/v2/datasets` and `/api/v2/train/defaults` both listed it with `source: local`.
- The page scanned a second C: folder with 3 rows and 1 shard, showed `Trainable: yes`, and remembered the path after a reload.
- Cleanup removed the test folder and its registry entry. No sample data was added to the repository.

## Checks before spending a download or starting a run

- A Hub check reads the card size, the target path's free space and the need for the chosen rows. It also streams one row and refuses if there is no `text` or `messages` column.
- The download endpoint repeats the space check and the format check before it queues the worker.
- The run form now says the run drive and its free space. Before a job is created, the site refuses a run that cannot hold the first checkpoint and merged export, and gives the drive, the need and the shortfall in GB. The test uses a 1-byte free drive.
- The folder field accepts any drive, has no `E:`/`F:` placeholder, lists installed paths, and stores the last folder in `localStorage`.
- Changing the Hub name, row count or folder path clears the old check and disables its action. A missing target folder is a red refusal, not a green check. The v2 download route repeats the owner's space and format checks before it queues anything.

## Tests

- `tests/test_site_dataset_paths.py`: **6 passed** (format pass/refusal, download format refusal before queue, run-drive shortfall, page drive/remember checks, stale-check clearing).
- `tests/test_local_datasets.py`, `test_datasets.py`, `test_datasets_errors.py`, `test_contract.py`: **50 passed** with the new file.
- `tests/test_site_rebuild.py -k dataset`: **3 passed**.

Back to [[50 Website]].
