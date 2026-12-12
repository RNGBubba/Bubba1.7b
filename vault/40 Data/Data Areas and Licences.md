---
title: Data Areas and Licences
tags: [data, licences, sources]
status: planned
updated: 2026-12-12
path: configs/hf_datasets.json
---

Every source has a licence row, and a source with no clear licence does not enter the mix; the catalogue in `configs/hf_datasets.json` is the list the site shows and the only list the build may read.

## The licence rule

| Grade | Meaning | Action |
|---|---|---|
| A | Permissive: Apache-2.0, MIT, BSD, CC-BY | Use with credit |
| B | Open but conditional: ODC-By, CC-BY-SA | Check the share-alike effect before use |
| R | Restricted or non-commercial | Keep out unless mrbubba rules otherwise |
| U | Unclear | Keep out |

Measured facts from the plan:

- `Salesforce/APIGen-MT-5k` is CC-BY-NC-4.0, so it is not used.
- HotpotQA stays out because it is CC-BY-SA.
- Spider and WebLINX are grade R, and the plan asks for a ruling before they enter.

## The areas and their main sources

| Area | Main sources | Note |
|---|---|---|
| General | FineWeb-Edu and replay of the old general shards | The replay is already tokenised, so it re-tokenises to a different count on LFM3 |
| Code | OpenCodeInstruct, OpenCodeReasoning, Magicoder, CodeFeedback, self-made OSS traces | All permissive; the self-made rows come from our own generator |
| Reasoning | Orca-Math (MIT), OpenThoughts, OpenR1-Math, DeepScaleR, Numina, synthetic chains | The synthetic chains are ours |
| Tools | Toucan, Nemotron tool data, When2Call, ToolACE, plus self-made broken and nested calls | Toucan is the largest single source |
| Agentic | Open-SWE traces, UltraData code agent, SWE-Smith, Rebench, NanoSWE | The traces are permissive; the generators are written by us |
| Memory | Self-made long-horizon conversations, Musique long | The self-made rows state a fact early and ask late |
| Identity | 400k tokens of self-made identity text | Small, repeated, and checked by a test |

## The checks that must run

- A licence audit for every dataset and base, with the exact terms, in every phase.
- A build check that no source outside the catalogue and no grade-R source entered a shard.
- A credit list in the model card and the notice file.

## Open questions

- The exact terms of the replay shards depend on the old mix's sources, which are documented in the old folder. The new vault does not copy them. A fresh licence table for the replay is an open item.
- `bge-small-en-v1.5` is a model download, not a dataset, but it needs the same licence check before it enters the repo's dependency list.
