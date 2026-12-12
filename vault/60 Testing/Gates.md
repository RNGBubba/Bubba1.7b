---
title: Gates
tags: [testing, gates, phase0]
status: done
updated: 2026-12-12
path: INVENTORY.md
---

The Phase 0 gate has five items, and each one is either proved with a command or named as not proved.

| # | Gate item | State | Proof |
|---|---|---|---|
| 1 | The new folder imports cleanly | Pass | `import bubba`, `bubba.cognition.memory`, `bubba.serving`, `bubba.data_pipeline`, `bubba.evaluation`; and `import app.main`, `trainer.train` with `TrainWebsite/` on the path |
| 2 | The kept test suite runs | Pass | 1002 passed, 12 skipped, 0 failed in 280.07 s |
| 3 | The vault explains how to run the project | Pass | [[00 Start Here]] to [[How to Run It]], every wikilink checked |
| 4 | A fresh clone of the local repo has what it needs | Pass | A clone at the final commit imported and passed the full suite: 1002 passed, 12 skipped in 257.35 s |
| 5 | Nothing came from the old folder without a reason | Pass | `inventory.json`, 237 entries, plus the new-file list |

## What the gate does not cover

- The trainer has not trained LFM3. That is Phase 1.
- The site has not been rebuilt. That is Phase 3B.
- The memory store is empty, so no recall number exists. That is Phase 7.
- The repo is local only. A public GitHub repo and a licence need mrbubba's yes.

## The rule for the next gate

A gate opens only when the Auditor and the Verifier both pass, the Breaker reports nothing open, and the Doc Audit says the vault is current. A change with no vault note does not pass.
