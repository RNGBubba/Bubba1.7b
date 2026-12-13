---
title: Project Derivation Rule 2026-12-13
tags: [memory, projects, agentic, rule, 2026-12-13]
status: built; CPU stub pass; real card run blocked
updated: 2026-12-13
summary: A turn's project is its tool root, with the refusals and the unproven two-session card run.
path: bubba/cognition/project_scope.py
---

# Project Derivation Rule 2026-12-13

The agentic trial needed one rule for a turn's project. The rule is the **tool root**: the one folder the turn's file and shell tools are rooted in. The folder is resolved (junctions followed) and case-folded on Windows. The id is `proj_` plus the first 16 hex characters of `sha256(real_path)`. The same folder gives the same id in every process.

## What the rule refuses

A turn runs with no project when there is no root, the path is relative, it does not exist, it is a file, it is a drive or share root, or the turn has more than one root. No project means no memory reader is opened, no records are read, and the answer carries a no-project notice.

The one override is an explicit `--project <id>`. It is validated by the store's `clean_project_id` and logged with `source=override`. The trial never passes it.

## Why this rule

The tool root is already the hard file boundary, so memory cannot cross it. The rule needs no IPC and no process inspection, and it cannot drift from the files the model sees. Every turn appends one line to `derivations.jsonl` with the raw root, real root, project id, source, reason, time and session.

## What is proven and what is not

- The CPU tests pass: **15 passed** across `tests/test_project_scope_derive.py` and `tests/test_agentic_memory_trial.py`. They cover the same-folder id, two folders, every refusal, the override, one log line per turn, A never seeing B, a no-project turn opening no reader, and the shared scope.
- The dry run is a stub. Session A built the form, Session B cited the memory-only fact (age limit 21, first-year students), the postcode edit passed, and the isolation checks passed. The run is `E:/BubbaAIv2-tmp/agentic-memory-trial/20261213-020607-stub/report.json`; it is not a model result.
- The real two-session run did not start on 2026-12-13: `card_free_before: false`, reason `llama-server on the card: pid 4392`. The other owner's server was not stopped. No model result exists yet.

## What was rejected and why

- **No root, a relative path, a missing path, a file, a drive root or more than one root** were rejected as project sources. None is a stable file boundary, so memory could cross or become ambiguous.
- **A guessed project from the process or environment** was rejected. The tool root is the boundary the model actually sees.
- **The explicit override as the normal path** was rejected. It is logged and kept for a deliberate case; the trial never uses it.
- **A pass from the CPU stub** was rejected as evidence for the model. The card run is still open.

## Sources

- [[Agentic Memory Trial 2026-12-13]]: the rule, the harness, the two tasks, the CPU proof and the blocked card run.
- `bubba/cognition/project_scope.py`: the rule.
- `scripts/run_agentic_memory_trial.py`: the two-session harness.
- `tests/test_project_scope_derive.py` and `tests/test_agentic_memory_trial.py`: the 15 CPU tests.
