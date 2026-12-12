---
title: 70 Operations
tags: [index, operations]
status: done
updated: 2026-12-12
path: scripts/backup_workspace.py
---

How the machine is kept: where every big folder lives, what is backed up, what is secret, and exactly what moved from the old home.

- [[Drives and Folders]]: the measured space on `E:` and `F:`, and every configured folder.
- [[Backup and Secrets]]: the backup rotation, the store backup, and the rules for tokens.
- [[The Move]]: the inventory, the counts and the reasons.

## The three hard rules

1. Write only to `E:` and `F:`. Never write to `C:`.
2. Take a backup before any edit you might regret.
3. Nothing goes public without mrbubba's yes.

## The private list

Never commit: training data, model weights, run artifacts, the memory store, permission notes, tokens, or anything about this machine's local paths. The `.gitignore` covers the file classes: weights, stores, run folders, artifacts, env files and the local Obsidian config. It cannot remove a path from tracked prose; `tests/test_public_tree.py` scans the tracked text, and the one open exception is named there. The vault is public; the memory mirror inside it is not.
