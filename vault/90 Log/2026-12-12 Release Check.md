---
title: 2026-12-12 Release Check
tags: [log, release, testing, security]
status: done
updated: 2026-12-12
path: scripts/check_release.py
---

The publish question is now a program. `scripts/check_release.py` uses the standard library, exits 0 only when every rule passes, and prints one short report.

## What it checks

1. Tracked files: no weights, GGUFs, checkpoints, memory databases, store files or large blobs. The size cap is 10 MiB; source and notes are far below it, while weights are gigabytes.
2. `LICENSE` is the planned MIT licence, and the README states the base, that it is not open source, and the 10 million US dollar revenue cap.
3. No home path, private name, token, key or `.env` file or content, in any letter case. It reuses the two standing guards. It scans all current public files and the last 100 commits (all 72 at the time of this pass), including history diffs and author metadata. Token shapes are scanned in every file; `.env` assignments are checked in environment and text files.
4. The README has its six sections: the what-is introduction plus Run it, Train, Memory, Documentation, and Licence and limits. Each section has a body, not only a heading. Every relative link resolves.
5. Every vault note linked from the README exists and has a body of at least 200 characters.
6. Every performance paragraph has a date and a source link, or says it is an estimate. The units cover `tokens/s`, `tok/s`, `GiB`, memory `MiB`, `ms`, seconds, steps and `times slower`.

## The clean result

The clean release-check commit prints:

```text
RELEASE CHECK: PASS
- files: PASS (503 tracked; 0 banned or oversized; limit 10 MiB)
- licence: PASS (MIT; README states the base, the closed licence and the 10M revenue cap)
- privacy: PASS (503 public files and 72 commits (last 100); 0 hits)
- README: PASS (6/6 sections; 34 relative links, 0 broken)
- vault: PASS (31 linked vault notes; 0 empty stubs)
- performance: PASS (1 performance paragraph; 0 unlabelled)
```

The commit adds the script and this note; `80 Release` and `90 Log` are updated; the README is checked, not changed.

## The two deliberate failures

The same clean worktree, with one thing broken each time:

- A dummy OpenAI-shaped key in `fake_key.txt`: `RELEASE CHECK: FAIL`, `openai shape: fake_key.txt`, exit 1.
- `## Licence and limits` removed from the README: `missing README section: Licence and limits`, exit 1.

The copy was restored after each break. The clean check passed again with exit 0.

## The workflow

`.github/workflows/guard.yml` has a second `release` job. It checks out the full history, uses Python 3.12, installs nothing, and runs the script. The existing guard job is unchanged.

## Review and doc audit

- The Review agent read this pass before the doc audit. It found that the unpushed local main (`55d17e6`) contains private names; that commit was not used or pushed. It also found the token-example skip, the narrow `.env` and performance rules, section headings that could pass with an empty body, missing history diffs and author metadata, and stale note counts. Each is fixed: token shapes are scanned in every file; `.env` assignments are checked in env/text files; section bodies are checked; history diffs and authors are scanned; this note has the final counts.
- The Doc audit checked the README's six sections and 34 relative links (0 broken), the licence words, the one performance paragraph, and the 31 linked vault notes. No change to how to run, train, configure or use memory means the README needs no edit. `80 Release` (including the stale no-licence line), `90 Log` and this note are current; no wikilink is dead.
