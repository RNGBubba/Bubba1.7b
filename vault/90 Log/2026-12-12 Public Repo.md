---
title: 2026-12-12 Public Repo
tags: [log, release, public, security]
status: done
updated: 2026-12-12
path: README.md
---

mrbubba created the first public repo (now deleted) and made the calls: rewrite the local history, add MIT, keep the drives and the card, and push once to that repo only.

## The stop, and the call

The first scan found the Windows home path in two proof files. The push stopped there. mrbubba chose the rewrite. Nothing was public yet.

## The rewrite

The 49 commits from before the rewrite keep their messages and order; the later commits sit on top. The screenshot-removal message is restored as an empty commit, in its original place.
- `420a8d4` -> `084de26`: `live_capacity.json` now says `<temp>` in place of the home path.
- `4bdd454` -> `369672f`: `live_turn_proof.json` now says `<temp>`.
- `bbd4731` -> `a77671f`: the break-pass screenshots are gone from the commit; the files stay on disk. The later guard commit lost its two guard-proof screenshots the same way.
- The tip is `b55fbdb`.
- The old history is in `E:\BubbaAIv2-backups\slot-2` and `full-2026-12-12.bundle`.

## The scan after the rewrite

- Every commit's tree, diff and message: no home-folder path, no account name, no break-pass or guard-proof file.
- No token, key, password or `.env` in the history; only `.env.example`.
- No weights, GGUF, checkpoint or SQLite file is tracked.
- `tests/test_public_tree.py` is the standing guard.

## The remote

- The remote README was 12 bytes: GitHub's default. It holds nothing real, so ours replaces it.
- The remote had one commit, `c92fd00`, with no common ancestor. The push was a force-push, allowed this once, to this repo only. Branch `main`.

## The licence

- MIT in `LICENSE` for the code. The weights are not covered; they follow the base licence.
- Apache-2.0 is a one-line change if the patent grant is wanted.

## What may appear

- Drives, the card and run commands are allowed.
- The account name, home folder, token and permission notes never appear.

## The proof

- The push replaced `c92fd00` with the rewritten `main`. The remote README was 12 bytes, GitHub's default; it held nothing real.
- `git ls-remote` returned the rewritten `main`.
- A fresh clone of the public URL ran `tests/test_public_tree.py` and `tests/test_secrets_hygiene.py`: all passed. The home-path scan found no hit, no artifact folder and no weight or store file.

## The new public repo

- The old repo was deleted. The new public repo is https://github.com/RNGBubba/Bubba1.7b.
- Only `main` goes there; `release-clean` stays local.
