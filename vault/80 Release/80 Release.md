---
title: 80 Release
tags: [index, release]
status: active
updated: 2026-12-13
path: README.md
---

The release is a GGUF, a model card, a serve command and a vault that matches them. The public repository is live on `main`; the history is rewritten and the guard tests pass.

- [[Release Plan]]: the artefacts, the quantisation and the gate.
- [[Licence]]: what the base allows and what is still open.
- [[Package Proof 2026-12-13]]: the 14-file weight package, its exact hand-upload match and its two refusals.
- [[Base and Five GGUFs 2026-12-13]]: the public base, the five Hub GGUF sizes and the measured Q4_K_M serve.
- [[2026-12-12 Public Repo]]: the guard scan, the stop and the open decision.

## The rule

No weights, datasets, run artifacts, checkpoints or live memory store leave the machine. The history scan passes before a push. Only https://github.com/RNGBubba/Bubba1.7b is pushed to.
