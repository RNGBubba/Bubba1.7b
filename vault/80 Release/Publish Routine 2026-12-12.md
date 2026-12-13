---
title: Publish Routine
tags: [release, publish]
status: active
updated: 2026-12-12
path: scripts/publish.py
---

# Publish routine

`python scripts/publish.py` is the one command for a public release. It backs up the local worktree, checks the tree it will publish, applies only the local commits that are not already in the published base, and pushes only `https://github.com/RNGBubba/Bubba1.7b.git`.

## What it does

1. It writes a full all-refs bundle, a source and untracked archive, a tracked dirty patch, the status and copies of both stores under `E:/BubbaAIv2-backups/publish-<time>`.
2. It clones the local committed line into a clean work directory. The main worktree is never used for the merge.
3. It finds the last local commit whose tree is already in the publish line. It applies only the commits after that base, so the old local history is not published again.
4. It records the source local id in `release/PUBLISHED_LOCAL` and the published id in `release/PUBLISHED_ID` on the publish line. The next run uses the local marker as its base; the check uses the published id as its fast-scan base.
5. It runs the name guard and the release check on the publish tree. It stops on a current-tree failure. The guard always scans the current tree.
6. The history guard scans only commits new since `release/PUBLISHED_ID`. It scans all history only with `--full-history`, on a release or a suspicion. A clean new range is published without a rewrite.
7. It pushes with a lease against the fetched remote id, then clones fresh. It proves the same id, a passing release check, a zero name scan, README and LICENSE at 200, and the Actions conclusion.
8. It prints one short report and names anything it refused to do.

## Safety

- A conflict stops the command. It does not guess a resolution.
- A non-real remote is allowed only with `--scratch`; the scratch path skips the GitHub page and Actions proofs.
- A private name in a committed path stops the command; a path rewrite is not guessed.
- The command never commits or discards another lane's uncommitted files.
- The command pushes only to `RNGBubba/Bubba1.7b` in real mode.

## Scratch proof

The routine was tested on a local bare remote, never on the real remote:

- Clean-history test: one clean local commit, no history rewrite, the published id was `341c178c7ff12b898bf9578fb5aa94647c2a179b`, the fresh clone matched, the release check passed and the name scan was 0.
- Planted-name test: done once, not rerun. It proved the rewrite path; it is not part of a normal publish.

The full command report is printed by the script; the test reports are kept with the release record.

## The first real run

The next real run publishes the local line that contains this note. The command prints the published id and the proof lines. A later run reuses the two markers and does not replay this work.
