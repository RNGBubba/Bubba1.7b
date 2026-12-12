---
title: Licence
tags: [release, licence, legal]
status: planned
updated: 2026-12-12
path: README.md
---

The base's licence allows use and publication with a revenue cap and is not open source, and this repository has no licence file yet because that choice is mrbubba's.

## What is known

- LFM3-1.7B is free to use and publish, with a 10 million US dollar revenue cap. Not open source.
- The model card must say this in plain words, near the top.
- The base's terms govern the weights and any model made from them. A code licence on this repository cannot widen them.

Source: the project plan (`bubba-ai-the-end-goal-and-the-plan-to-it.md`). The licence text itself has not been read in this pass. Read it before publishing anything.

## What is open

1. **The repo licence.** No `LICENSE` file exists. Options include Apache-2.0 for our code, or a stricter licence that matches the base's cap. mrbubba decides.
2. **The name.** The public name is Bubba 1.7B. Folder names and config keys keep their old names, per the plan.

## Rules until the decision

- Do not add a licence file on your own.
- Do not create a public repository.
- Do not publish weights or a model card.
- Keep the licence question visible in the README and in [[Decisions Log]] (D7).

## What the decision needs

- Whether the code and the vault are public.
- Which licence the code carries, and whether it is compatible with the base's cap.
- Whether the adapter is distributed separately from the base, and what its card says.
