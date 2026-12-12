---
title: Licence
tags: [release, licence, legal]
status: open
updated: 2026-12-12
path: README.md
---

The base's licence allows use and publication with a revenue cap and is not open source. The public repository exists at https://github.com/RNGBubba/Bubba-1.7B. This repository has no code licence file yet because that choice is mrbubba's.

## What is known

- LFM3-1.7B is free to use and publish, with a 10 million US dollar revenue cap. Not open source.
- The model card states this in plain words near the top: `MODEL_CARD.md`.
- The base's terms govern the weights and any model made from them. A code licence on this repository cannot widen them, and a public repository does not change them.
- No weights are in this repository. Weights go to Hugging Face when mrbubba says so.

Source: the project plan. The licence text itself has not been read in this pass. Read it before publishing anything.

## The public repository

`origin` is https://github.com/RNGBubba/Bubba-1.7B. The remote has one initial commit (`c92fd00`) that holds only `README.md`. The local branch is `main`. The two histories have no common ancestor, so the reconciliation is a merge, not a force-push.

## What is open

1. **The repo licence.** No `LICENSE` file exists. Options include Apache-2.0 for our code, or a stricter licence that matches the base's cap. mrbubba decides.
2. **The name.** The public name is Bubba 1.7B. Folder names and config keys keep their old names, per the plan.
3. **The push.** It is stopped until the home-folder path in two proof files is resolved. See [[2026-12-12 Public Repo]].

## Rules

- Do not add a licence file on your own.
- Do not publish weights or a trained model.
- Do not push a branch that contains a home-folder path or a secret.
- Keep the licence question visible in the README, the model card and [[Decisions Log]].
