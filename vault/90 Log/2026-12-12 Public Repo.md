---
title: 2026-12-12 Public Repo
tags: [log, release, public, security]
status: open
updated: 2026-12-12
path: README.md
---

mrbubba created the public repo https://github.com/RNGBubba/Bubba-1.7B and asked for the work to go there. The guards are done. The push is stopped by one finding.

## The guard

`.gitignore` covers training data, weights and GGUF, run artifacts and checkpoints, the live memory store, the memory vault mirror, permission notes (kept outside the repo) and machine files. Added this pass: `*.sqlite3`, `*.sqlite`, `*.db`, `real-store/`, `TrainWebsite/artifacts/` and `vault/.obsidian/`.

## The scan

I scanned the working tree and every local commit (45 when the scan ran; other chats keep adding) for token shapes, keys, passwords, `.env` files, the memory database and home-folder paths. No token, key, password or `.env` file is in the tree or the history. The only `.env` path is `.env.example`.

The finding: two tracked proof files carry the Windows home folder in a temp path. `data/eval/memory/live_capacity.json` (added in `420a8d4 Make memory records evidence with dated live checks`) and `data/eval/memory/live_turn_proof.json` (added in `4bdd454 Run live memory checks inside the turn`). Both files are at HEAD. The paths are temp folders from the proof runs. No other text file at HEAD names the account; two tests use `C:/Users/Public` and `C:/Users/someone`, which are not his.

One more class was tracked: three break-pass screenshots in `TrainWebsite/artifacts/break-pass/`, committed in `bbd4731`. They name the card and a local test path. They are now untracked and stay on disk; the commit that added them still holds them.

## What I did not do

I did not push, merge or rewrite history. The plan says a private path in a commit stops the push, and history changes are mrbubba's call. The fresh-clone proof is not run because nothing was pushed.

## The remote

`origin` is set. The remote has one commit, `c92fd00 Initial commit`, with only `README.md`. The local branch is `main`, 45 commits when the scan ran. There is no common ancestor. A reconciliation is a merge, not a force-push; the remote README is a one-line placeholder and ours would win.

## Done in this pass

- The `.gitignore` guard, including the store files, `TrainWebsite/artifacts/` and `vault/.obsidian/`.
- The README licence block: use and publication, 10 million US dollar cap, not open source, the base stays as it is, a public repo does not change it, no weights here. The intro no longer claims a trained adapter.
- `MODEL_CARD.md`: the same block, the measured Q4/F16 numbers, the limits.
- The three screenshots left git and stay on disk.
- `tests/test_public_tree.py`: a guard for weights, stores, artifacts, `.env` files and home paths in tracked text.
- The vault release notes and decisions.
- A backup before the edits.

## What mrbubba must choose

1. Rewrite `420a8d4` and `4bdd454` to strip the home-folder path, and decide whether `bbd4731` keeps the three screenshots (a history change), or accept both in the public history.
2. The code licence. No `LICENSE` file exists.
3. Then the push and the merge of the remote initial commit.

Until choice 1 is made, the branch is not published.

## What is still open for the public page

The README and 54 tracked notes name local drives, the old folder and the card's memory. That is the measured runbook, and it is useful to mrbubba. If the plan's "anything about his machine" covers prose too, the public front page needs a separate short README and the runbook moves into the vault. That is a separate pass, not a history change.
