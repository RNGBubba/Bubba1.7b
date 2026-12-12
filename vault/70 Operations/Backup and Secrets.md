---
title: Backup and Secrets
tags: [operations, backup, secrets]
status: done
updated: 2026-12-12
path: scripts/backup_workspace.py
---

One main backup is kept forever, five rotating slots cover the recent past, and every secret stays in `.env`, which git never sees.

## The workspace backup

`scripts/backup_workspace.py` makes one MAIN copy and then five rotating slots.

```powershell
.\.venv\Scripts\python.exe scripts\backup_workspace.py --slot main   # once, never again
.\.venv\Scripts\python.exe scripts\backup_workspace.py --slot next   # the next free slot
```

Rules the script keeps:

- MAIN is made once and never deleted or overwritten.
- Slots rotate 1 to 5. Only when all five are full is the oldest deleted and reused.
- A file over the `BIG_FILE` limit is not copied. It goes into the manifest with its path, size and how to rebuild it, so a rollback never needs a download.
- Every backup is verified: the git bundle is checked, the tree is walked, and the file count and size are printed and logged to `reports/overnight_backups.md`.

Plan policy: one main plus five rotating, under 400 GB. That is a policy, not a measurement; check `backup_root` before the first run.

## The memory backup

`scripts/backup_memory.py` copies the SQLite store with the backup API, which is safe while the daemon writes, and archives `store/raw` next to it. The source store is opened read-only.

```powershell
.\.venv\Scripts\python.exe scripts\backup_memory.py --verify
```

## Secrets

| Secret | Where it lives | Rule |
|---|---|---|
| `HF_TOKEN` | `.env` | Never committed. Needed for gated datasets and weights. |
| `HUGGING_FACE_HUB_TOKEN` | `.env` | Same token, older name. |
| SSH and git credentials | The OS keychain | Never in the repo. |
| Permission notes | Outside the repo | Never in the vault, the site or a commit. |

`.gitignore` ignores `.env` and every `.env.*` except `.env.example`. `tests/test_secrets_hygiene.py` scans every tracked file for four common token shapes and fails on a hit.

## The rule for a public repo

Before any push: run the secrets test, run `git status`, and read the file list. A token in history is a token leaked, even if a later commit deletes it.

## The public repo guard (2026-12-12)

`.gitignore` now also excludes the live store files (`*.sqlite3`, `*.sqlite`, `*.db`), `real-store/`, `TrainWebsite/artifacts/` and the whole `vault/.obsidian/` folder.

The scan of every local commit found no token, key, password or `.env` file. It did find two proof files under `data/eval/memory/` that carry a Windows home-folder path in a temp path: `live_capacity.json` (added in `420a8d4`) and `live_turn_proof.json` (added in `4bdd454`). The push stopped there. The break-pass screenshots, committed in `bbd4731`, and the guard-proof screenshots, committed in a later commit, name the card and a local test path; they are now untracked and stay on disk.

The stop is resolved. On 2026-12-12 the history was rewritten: the two files now say `<temp>` in every commit, the screenshots are out of every commit, and the messages and order are unchanged. The old history is in the slot-2 backup and in `full-2026-12-12.bundle`.

The backup script used to bundle the old `release-clean` branch, not `main`. It now bundles `--all`, and the slot-2 bundle records a complete history. See [[2026-12-12 Public Repo]].

## What is not built

- No scheduled backup task exists yet. The scripts are manual.
- The 400 GB budget is not enforced by code. It is checked by eye.
