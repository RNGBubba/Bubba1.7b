---
title: Dataset Checks 2026-12-13
tags: [data, datasets, website, train, 2026-12-13]
status: live
updated: 2026-12-13
summary: The two dataset paths, their space and format gates, and the measured live runs.
path: TrainWebsite/app/site_api.py
---

# Dataset Checks 2026-12-13

Train accepts a Hugging Face dataset name or a folder on any drive. Both paths were run through the live page on 2026-12-13.

## Hugging Face name

`roneneldan/TinyStories` is public and needs no token.

- Before the download: full card size **1.00 GB**; the 100-row slice needed **209.96 MB**; **1.54 TB** was free on the target drive; format **text**, field `text`, one streamed row checked.
- Download job `dl-20261213-010937-35ae`: **100 rows**, **1 shard**, **31,729 bytes**.
- The page's 10-row test showed **2.1M rows**, a 1.0 GB split, **209.7 MB** needed, **1.5 TB** free, format text, and a working `Download 10 rows` button.

## Folder on disk

A temporary folder on **C:** held one `train.jsonl` with four text rows.

- Scan: **4 rows, 1 shard, 100 bytes, jsonl**, readable text rows.
- Import registered it in place. `/api/v2/datasets` and `/api/v2/train/defaults` both listed it with `source: local`.
- The page scanned a second C: folder with **3 rows, 1 shard**, showed `Trainable: yes`, and remembered the path after a reload.
- Cleanup removed the test folder and its registry entry. No sample data was added.

## Checks before a download or run

- The Hub check reads the card size, the target free space and the need for the chosen rows. It streams one row and refuses if there is no `text` or `messages` column.
- The download endpoint repeats the space and format checks before it queues the worker.
- The run form names the run drive and its free space. Before a job is created, the site refuses a run that cannot hold the first checkpoint and the merged export, and gives the drive, the need and the shortfall in GB. The test uses a 1-byte free drive.
- The folder field accepts any drive, lists installed paths, and stores the last folder in `localStorage`.
- Changing the Hub name, row count or folder path clears the old check and disables its action. A missing target folder is a red refusal, not a green check.

## What was rejected and why

- **A dataset without a `text` or `messages` column** was rejected before download. The check reads a real row, not only the card.
- **A download that did not fit** was rejected before the worker was queued; the endpoint repeats the check.
- **A run without room for the first checkpoint and merged export** was rejected before the job; the test uses a 1-byte free drive.
- **A missing target folder** was rejected; it never became a green check.
- **Sample data in the repository** was rejected. The live proofs used a public slice and temporary folders, then cleaned up.

## Sources

- [[2026-12-13 Serve and Dataset Proof]]: the live 100-row, 10-row and C: folder runs.
- [[Train]]: the page fields, the check routes and the stale-check rule.
- `TrainWebsite/tests/test_site_dataset_paths.py`: the six format, space, drive and stale-check tests.
- `tests/test_local_datasets.py`, `test_datasets.py`, `test_datasets_errors.py` and `test_contract.py`: the 50-test dataset group.
