---
title: 40 Data
tags: [index, data]
status: planned
updated: 2026-12-13
path: configs/mix-v2.json
---

The data folder explains the training mix: what goes in, how many tokens each area gets, where every source comes from, and which script builds it.

- [[The Mix]]: the target total, the measured built total and the seven areas.
- [[Data Areas and Licences]]: what each area teaches, and the licence rule for every source.
- [[Build Scripts]]: the scripts, in the order they run, and what each one writes.
- [[Dataset Checks 2026-12-13]]: the Hub and folder paths, their space and format gates, and the measured live runs.
- [[Memory Tool Training Set]]: the 24,000-row memory-as-a-tool set, its mix, invented facts and validator.

## The state today

- The mix contract is here: `configs/mix-v2.json`, 42 slices, target 1,200,400,000 tokens.
- The build record says 1,153,355,602 tokens were built (96.08% of target), short by 47,044,398. Source: `plans/bubba-mix-v2.md`, section on the build result, dated 2026-12-11.
- None of the built shards are in this folder. They live under `E:/Datasets`, outside the repo, as all training data must.
- Nothing is re-downloaded or rebuilt in this pass.

## The rule

Data is never committed. The repo keeps the contract, the scripts and the licences. The shards, the raw downloads and the token caches live on `E:` and `F:`.
