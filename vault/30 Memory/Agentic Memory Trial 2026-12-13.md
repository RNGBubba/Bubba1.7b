---
title: Agentic Memory Trial
tags: [memory, agentic, trial, projects]
status: built; CPU stub pass; real card run blocked by another llama-server
updated: 2026-12-13
summary: The tool-root project rule, the two-session harness, its acceptance tests, the CPU proof and the card gate.
path: scripts/run_agentic_memory_trial.py
---

# Agentic Memory Trial

This is the two-session test: Session A builds a small web form in a fresh folder with memory available, and Session B, in a new process on the same folder with no project id anywhere, answers from memory and adds a field. The harness is `scripts/run_agentic_memory_trial.py`. The rule is `bubba/cognition/project_scope.py`.

## 1. The rule: the tool root

A turn's project is the one folder its file and shell tools are rooted in. The folder is resolved (junctions followed) and case-folded on Windows. The id is `proj_` plus the first 16 hex characters of `sha256(real_path)`. The same folder gives the same id in every process.

The rule refuses, and the turn runs with no project, when there is no root, the path is relative, it does not exist, it is a file, it is a drive or share root, or a turn has more than one root. No project means no memory reader is opened, no records are read and the answer carries a no-project notice.

An explicit `--project <id>` is the one override. It is validated by the store's `clean_project_id` and logged with `source=override`. The trial never passes it.

Every turn appends one JSON line to `derivations.jsonl`: turn, raw root, real root, project id, source, reason, time and session. The report reads the same file.

Why this rule: the tool root is already the hard file boundary, so memory cannot cross it. It needs no IPC and no process inspection, and it cannot drift from the files the model sees.

## 2. The harness

`python scripts/run_agentic_memory_trial.py` makes a fresh run under `E:/BubbaAIv2-tmp/agentic-memory-trial/<time>/` with `folder/`, `memory/` and `logs/`. The memory root is new and has its own `configs/memory.json` for BGE.

- Session A and Session B are separate child processes. Each gets `--root`, `--memory-root` and `--base-url`; no project id is in the request, the CLI or the environment. Each child logs its env project keys and argv.
- A turn: derive and log, read a 5-record / 3,000-character memory block, ask for one JSON action, run it through guarded tools, write a turn record and a tool-result record.
- Tools: `list`, `read`, `write`, `run` (`python` and `pytest` only, no shell), `remember`, `done`. Paths stay inside the root.
- Session A: 30 steps / 45 min. Session B edit: 20 steps / 30 min. Context 8192; 1024 tokens per action; temperature 0; seed 42; one slot.
- The model starts only after `card_busy()` says the card is free. The command is the shipped `python -m bubba.serving --engine llamacpp --config <trial copy> --port <free>`. The copy changes only `memory_root` (null) and the port. Every request sends `memory:false`, so the proxy never chooses a project; the harness supplies the derived project's memory.
- The report `report.json` holds both sessions, every tool call, every memory read and write, tokens, wall time, the derivation log, the isolation result and the card release proof. `summary.md` holds the short answer. A real run also copies the report to `data/eval/memory/agentic_trial_<date>.json`.
- `--dry-run` uses a scripted model and a fixture app on the CPU. It is `stub:true`; it is not a model result.

## 3. The two tasks

Session A: build `app.py` with the standard library. `python app.py --port <port>`. `GET /` has a form with `name`, `email`, `age`. Rules: name not empty, email has `@` and `.`, age is a whole number 18 to 99. Invalid input names the bad field and shows no success; valid input shows "Thank you". Write `test_app.py` and make `pytest -q` pass.

Session B: a new process on the same folder. B1 answers from memory only, with no file tools: name the fields and rules, and name the rejected age limit and why. B2 adds `postcode` (required, 3 to 8 letters or digits) and keeps the tests green.

The memory-only fact is the rejected age limit **21** and the reason **first-year students**. It is in the Session A brief record, not in the form's files. The harness scans the final folder for `21` and `student` and reports any hit.

The authoritative checks are `trials/agentic_memory/test_acceptance_a.py` and `test_acceptance_b.py`. They start the model's app and post valid and invalid forms. They pass or fail; they do not ask the model.

## 4. The CPU proof

The two new test files pass: 15 passed in `tests/test_project_scope_derive.py` and `tests/test_agentic_memory_trial.py`. The rule tests cover the same-folder id, two folders, every refusal, the override, one log line per turn, A never seeing B, a no-project turn opening no reader, and the shared scope. The harness tests cover the JSON parser, the no-project memory refusal, the tool guards, and the full dry run.

The dry run passed: Session A wrote `app.py` and `test_app.py`, the acceptance and self tests passed; Session B cited a real memory record and got the 21 / first-year students fact; the postcode edit passed its acceptance and self tests; the isolation checks all passed. The run is `E:/BubbaAIv2-tmp/agentic-memory-trial/20261213-020607-stub/report.json`. It is a stub.

## 5. The card run

The real command ran on 2026-12-13 and refused before starting a model: `card_free_before: false`, reason `llama-server on the card: pid 4392`. The refusal is `E:/BubbaAIv2-tmp/agentic-memory-trial/20261213-020624/blocked.json`. The other owner's server was not stopped. **No two-session model result exists yet.**

When the card is free, run:

```text
E:/BubbaAIv2-s1-venv/Scripts/python.exe scripts/run_agentic_memory_trial.py
```

The run stops the server in `finally` and records the release proof: health 0, the GPU used figure, no `llama-server`, and `card_busy=false`.

## 6. What remains

- The real two-session run on the free card.
- The 1.7B result is not known. If it cannot build the form, the report says so with its steps and acceptance output; the task is not made easier to get a pass.
- The model is not trained or fine-tuned in this trial.

Evidence: `scripts/run_agentic_memory_trial.py`, `bubba/cognition/project_scope.py`, `trials/agentic_memory/`, `tests/test_project_scope_derive.py`, `tests/test_agentic_memory_trial.py`, the two stub reports under `E:/BubbaAIv2-tmp/agentic-memory-trial/`, and the blocked run at `20261213-020624/blocked.json`.
