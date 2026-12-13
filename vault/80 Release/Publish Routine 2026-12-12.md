---
title: Publish Routine
tags: [release, publish]
status: active
updated: 2026-12-13
summary: The publish routine, its id rule, protected files and the README and vault guard.
path: scripts/publish.py
---

# Publish routine

Run the copy in the checked-out source worktree: `python scripts/publish.py` from that tree. The driver refuses when the running file is not that tree's `scripts/publish.py`, or when the worktree HEAD is not the branch being published. Its report prints the driver path and the protected-file count before it backs up anything. It makes one content commit from the committed local tree and pushes only `https://github.com/RNGBubba/Bubba1.7b.git`.

## What it does

1. It checks the driver path and the worktree HEAD against the branch it will publish, then prints both. A mismatch stops with no backup and no publish.
2. It writes a full all-refs bundle, a source and untracked archive, a tracked dirty patch, the status and copies of both stores under `E:/BubbaAIv2-backups/publish-<time>`.
3. It clones the local committed line into a clean work directory and fetches the published head. The main worktree is never used for the merge.
4. It compares the current local version of each protected file with the incoming published version. The five protected files are `NOTICE.md`, `MODEL_CARD.md`, `release/DERIVATIVE_STATEMENT.md`, `release/HF_MODEL_CARD.md` and `vault/80 Release/Licence.md`. If a file is not byte-identical, it stops, names the file, shows both blob ids and prints the first lines of the diff. Protected files never enter a rebase.
5. It makes one content commit on the published head from the committed local tree. There is no rebase and no local history replay. The commit message names the source local id; the content tree uses the current local version of every file.
6. It makes one marker commit on top. The marker commit writes `release/PUBLISHED_ID` and `release/PUBLISHED_LOCAL` to the content id. A commit cannot contain its own id, so this small follow-up is necessary. Both files describe what was actually pushed.
7. It runs the name guard and the release check on the marker commit. The check covers the current tree and the new commits from the incoming head. It stops on a failure.
8. Before any content commit, it reads the incoming id files. It accepts both absent, a valid pair whose id is the direct parent of the incoming head, or the documented one-time legacy pair at `a827429`. Any other pair stops the run.
9. It pushes the content commit and the marker commit once, with a lease against the incoming head. It then reads both id files from the remote and requires both to equal the content id and the content id to be the direct parent of the remote head. A disagreement stops the run before the fresh proof.
10. It clones fresh. It requires the same remote head, both id files, a passing release check, a zero name scan, README and LICENSE at 200, and the Actions conclusion. A scratch run skips the GitHub page and Actions proofs.

## Markers

- `release/PUBLISHED_ID` and `release/PUBLISHED_LOCAL` are both the content commit id. The remote head is the marker commit that records that id; the content id is the direct parent of the remote head.
- The next fast scan starts at the content id. The marker commit is the only commit after it in the published line.
- A local commit that was not itself pushed is never named as published. The source local id is only in the content commit message, not in either id file.
- The hand-published `a827429` is the incoming base for the repair publish. Its old id files are shown in the report and replaced by the marker commit.

## Safety

- A missing or different protected file stops the command before the content commit. It does not guess a resolution.
- A non-real remote is allowed only with `--scratch`; the scratch path skips the GitHub page and Actions proofs.
- The command never commits or discards another lane's uncommitted files.
- The command pushes only to `RNGBubba/Bubba1.7b` in real mode.
- The history guard scans the current tree always, the new commits after the published id by default, and all history only with `--full-history` on a release or a suspicion. The planted-history test was proven once and is not rerun.

## Scratch proof

Two scratch remotes are used before a real publish:

- Clean case: a scratch remote at the current base and a source with matching protected files. The run must make the content and marker commits, write both id files, read them back, pass the fresh check and report the name scan as 0.
- Protected-file conflict: a source with one protected file changed. The run must stop before the content commit and name the file, both blob ids and the diff.

The full command reports are kept with the release record.

## README and vault guard

`scripts/check_release.py` now has two checks. `README shape` fails above 90 lines and warns above 80. It requires exactly the six sections in order. It fails with a line number for a fenced block over 8 lines, a table over 4 data rows, a bare 40-character hash, a commit id, a test-count sentence, a run or proof file path, a badge wall, or a repeated performance table. A number needs a date and an adjacent relative link to a vault note, or the word `estimate`. Every relative link must resolve. A broken relative link, a fenced block over 8 lines and a table over 4 data rows fail even inside a fenced block; the README must not show slop as an example.

`vault freshness` requires every README-linked vault note to exist and carry a date and a one-line `summary`. It fails when a code or site path changes in the new commits since the published id and its note does not change. The owner is the note's own `path:` frontmatter: a changed file must match that path or a directory prefix. A small fallback covers scripts, configs, web, tests and root start scripts, so `bubba/cognition/memory/retrieval.py` stays with `Retrieval` and `db.py` with `Store Layout and Honesty`. The test-contradiction check reads `N passed` next to one `test_*.py` and compares it with the `def test_` count; it does not parse other prose claims, so a person still reviews a note against its test. The same check scans every note for a `scripts/` path and fails when the file is missing; a note may not name a script that does not exist.

The rule is five numbered lines in `AGENTS.md`. The guard is proven on scratch copies only. It fails a 120-line README with the count, a test-count sentence with its line, a number with no date or link, a broken relative link with its line, a fenced block over 8 lines with its line, a table over 4 data rows with its line, and a code change with no note; each restored copy passes.

## Weight release package

`scripts/package_weight_release.py` assembles the 14 base-and-document files that a weight release carries: the ten base model files, the base `LICENSE`, `NOTICE.md`, `release/DERIVATIVE_STATEMENT.md` and the Hugging Face model card `release/HF_MODEL_CARD.md` (copied to `README.md`). It refuses a missing source file or a changed base licence SHA-256. The hand upload also has five separate GGUF weight files; they are not part of the 14. The proof is in [Package Proof 2026-12-13](Package%20Proof%202026-12-13.md).
