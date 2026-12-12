---
title: Test Suite
tags: [testing, suite, pytest]
status: done
updated: 2026-12-12
path: tests
---

The suite has two roots, `tests/` for the library and `TrainWebsite/tests/` for the site, and it runs with one command from the repo root.

## Run it

```powershell
.\.venv\Scripts\python.exe -m pytest
```

`pyproject.toml` sets `testpaths = ["tests", "TrainWebsite/tests"]` and `--strict-markers`, so a misspelled marker fails instead of passing silently.

## What is covered

| Area | Folder | Examples |
|---|---|---|
| Memory | `tests/test_memory*`, `test_graph*`, `test_gnn` | Tiers, durability, integrity, retrieval, contradictions, the graph |
| J-Space | `tests/test_jspace_lows` | Hooks, interventions, one Jacobian row |
| Wrapper | `tests/test_serving*`, `test_api_links`, `test_web_routing` | Server, streaming, KV, bind, concurrency |
| Tokenizer and tools | `tests/test_tokenizer`, `test_tool_calls` | Chat rendering, stop strings, native calls |
| Data | `tests/test_data_programme`, `test_memory_rows` | The pipeline and the memory-row shape |
| Site | `TrainWebsite/tests` | 50+ files: jobs, datasets, runs, serving, chat, code, eval, snapshots, UI |
| Hygiene | `tests/test_secrets_hygiene`, `test_entry_points` | No token shapes, console scripts import |

## The markers

| Marker | Meaning |
|---|---|
| `cuda` | Needs a CUDA GPU |
| `slow` | Takes more than a few seconds |
| `model` | Needs a trained checkpoint |

A test that needs a live store, a model export, a model folder or the local Plotly copy skips when the artefact is absent. A skip is not a pass: [[Test Run 2026-12-12]] names every one and its reason.

## What the suite does not prove

- That the site looks right. No browser session ran in this pass.
- That LFM3 trains or serves. No LFM3 weights are on this machine.
- That 256k works. That is Phase 9.
- That a fresh machine installs cleanly. Only a clone of this machine was tested.

## The suite that stayed behind

The old-base tests import `bubba.modeling`, the custom decoder. They are not in the new folder. `INVENTORY.md` lists each one and why. The tests that remain were trimmed of old-base expectations in nine places, each recorded in [[The Move]].
