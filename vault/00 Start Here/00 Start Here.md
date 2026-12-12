---
title: 00 Start Here
tags: [index, start]
status: done
updated: 2026-12-12
path: README.md
---

The front door of the vault: what Bubba is, how to run it, what the words mean, and every decision on the record.

Start with [[What This Is]], then follow [[How to Run It]]. If a word stops you, [[Glossary]] has it. If you want to know why something is the way it is, [[Decisions Log]] has the date, the choice and the reason.

## The folders

- [[10 Architecture]]: the base, the adapter, the wrapper and serving.
- [[20 Trainer]]: the trainer core, the run lifecycle and every config key.
- [[30 Memory]]: the tiers, retrieval, facts, the graph and the honesty rules.
- [[40 Data]]: the mix, each area, each licence and the build scripts.
- [[50 Website]]: the pages, the API and how to start the site.
- [[60 Testing]]: the suites, the gates and the last real run.
- [[70 Operations]]: the drives, the backups, the secrets and the move.
- [[80 Release]]: the model card, the licence and the Hugging Face steps.
- [[90 Log]]: one dated note per change pass.
- [[Templates]]: the note and decision templates.

## The five rules

1. Everything is researched and tested, never guessed.
2. If a document and a test disagree, the document is wrong.
3. Every pass is tested end to end.
4. A review comes before the doc audit.
5. Nothing is withheld.

## The state today

- The new home exists at `E:\BubbaAIv2`. Measured: 237 files moved from `E:\BubbaAI`, each with a written reason ([[The Move]]).
- The kept code imports cleanly and the kept suite runs. See [[Test Run 2026-12-12]].
- Git has one public remote, https://github.com/RNGBubba/Bubba-1.7B. The code is MIT (`LICENSE`); the weights are not covered.
- The base is LFM3-1.7B at `F:/bubba-cache/lfm3`; the site, the trainer and the memory wrapper run. No adapter is trained for release yet; [[20 Trainer]] says what is left.
