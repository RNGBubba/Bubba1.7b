---
title: 80 Release
tags: [index, release]
status: active
updated: 2026-12-12
path: README.md
---

The release is a GGUF, a model card, a serve command and a vault that matches them. The public repository is live on `main`; the history is rewritten and the push follows this commit.

- [[Release Plan]]: the artefacts, the quantisation and the gate.
- [[Licence]]: what the base allows, what is still open, and why there is no code licence file.
- [[2026-12-12 Public Repo]]: the guard scan, the stop and the open decision.

## The rule

No weights, datasets, run artifacts, checkpoints or live memory store leave the machine. The history scan passes before a push. Only https://github.com/RNGBubba/Bubba-1.7B is pushed to.
