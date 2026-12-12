---
title: 2026-12-12 README Rebuild
tags: [log, readme, public, docs]
status: done
updated: 2026-12-12
path: README.md
---

# README Rebuild, 2026-12-12

The root README was a lab notebook: 180 lines and 43,426 bytes of test counts, site passes, serving arms and memory histories. It is now the front door in the plan's six sections, about two screens, with one canonical vault note per topic.

## What stayed

- The one-line description and the 2026-12-12 state line.
- The install, start and serve commands, the drives, the card and the `trainer_python` note.
- The training facts: 153 modules, the 400-step gate at 3.854 GiB / 939.0 tokens/s, the 200-step 1,036.5 tokens/s, the 8-hour plan, the 8,192 limit and the 32,768 spill.
- Memory in plain words, the live store path and count, the honesty rules.
- The licence block, MIT for the code, the missing list, and the documentation map.

## What moved, and where

- The full-suite counts (1,195 / 35 / 9 and the release-chain run) were already recorded in [[2026-12-12 Overnight Safety]]; the README now links the testing notes instead of repeating them.
- The site counts, the 51-row parity and the defect list were already in [[Site Rebuild Results 2026-12-12]]; the README keeps one link.
- The serving speed table, the refusal arms and the tool loop were already in [[The llama.cpp Serving Path]]; the README keeps one line and one link.
- The memory S0-S7 histories were already in their S-notes; the README keeps the plain-words version and links [[S8 Memory Honesty 2026-12-12]] and [[S9 Project Memory 2026-12-12]].
- The sequence table was already in [[Hardware Budget]] and [[The Adapter Path]].
- The night plan was already in [[2026-12-12 Night Plan Proof]].
- The five rules were already in [[00 Start Here]]; the README section is gone.
- The old `TrainWebsite/CONTRACT.md` warning is recorded in [[Test Run 2026-12-12]] and [[50 Website]].
- The junction and the `trainer_python` fallback are now in [[How to Run It]]; the part states are current in [[What This Is]].

## Links checked

Every relative link in the README was resolved on disk:

- 30 links, 0 broken.
- The targets opened as the named notes: What This Is, How to Run It, Running the Site, The llama.cpp Serving Path, The Adapter Path, The Base Cache Defect, Trainer Overview, Hardware Budget, Night Plan Proof, Memory Tiers, Retrieval, Store Layout and Honesty, S8, S9, 00 Start Here, the nine folder indexes, INVENTORY.md, Release Plan, Test Run, Site Rebuild Results and Licence.

## Commands run

- `py -3.15 --version` (3.15.2) and `py -3.15 -m venv --help`.
- `pip install --dry-run --no-deps -r TrainWebsite/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu132`.
- `TrainWebsite/start.ps1 -Port 8799`; `/api/v2/health` and `/` answered.
- `bubba.serving --help`, then a real `--engine llamacpp --port 8090` start and `/health`.
- `TrainWebsite/trainer/train.py --help` (`--config` is the only flag).

## Unverified

- A fresh `pip install` of the full stack; the dry run resolved the pins, but the packages were already present.
- A new training run; the 400-step gate and the 2-step site run are the measured evidence.
- The full test suite; it was not rerun in this pass. The last full run is in [[2026-12-12 Overnight Safety]], and its unrelated failures are listed there.

## Inconsistencies fixed

- The README said "no code licence yet"; the repo has MIT in `LICENSE`.
- [[What This Is]] still said the base was not downloaded, the store was empty and the site was a skeleton; it now matches the live state.
- [[How to Run It]] still said training was not built and named the F16 GGUF; it now names the Q4_K_M default and the real train path.
- [[00 Start Here]] still said there was no remote and no licence; it now names the public remote and MIT.
