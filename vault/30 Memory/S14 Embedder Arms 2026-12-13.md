---
title: S14 Embedder Arms 2026-12-13
tags: [memory, embedder, recall, latency, cpu, s14, open]
status: open
updated: 2026-12-13
---

# S14 Embedder Arms

S14 asked whether a heavier CPU embedder can lift different-words R@5 without losing an exact answer. The answer is no for every completed arm. **BGE-small remains the live embedder.** One larger arm is unfinished and is not used as a decision.

## 1. Gate and setup

The evidence store was backed up first to `real-store/backup-before-s14.sqlite3`, SHA-256 `b887be6d…`, identical to `real-store/store/memory.sqlite3`. All runs used copies. The live store was not written.

The frozen set is `real_questions_frozen_2026-12-12_100.json`: 50 same-words and 50 different-words, 100 questions, 6,103 records. Fusion stayed `vector_first`, chunks stayed 256/32, and no reranker was used. Each candidate got its own new vector shard on a store copy.

The gate was fixed before the arms:

- different-words R@5 must rise above **0.52**;
- same-words R@5 must not fall below **0.88**;
- same-words R@20 must not fall below **0.96**;
- different-words R@20 was also recorded and could not fall;
- the whole search must stay at **150 ms median / 250 ms p95** or better.

One lost same-words answer is a loss. There is no rounding allowance.

## 2. Every arm

The current row is the baseline. Full re-embed is the time to encode all 6,103 records once plus write the new shard. It is a one-time migration, not a per-add cost. Vector disk is the new float32 shard only. Model RAM is the process rise when the model loads; the matrix is separate.

| Arm | Same R@5 / R@20 | Different R@5 / R@20 | Query embed median / p95 | Search median / p95 | Full re-embed | Vector disk | Model RAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| BGE-small, current | **0.88 / 0.96** | **0.52 / 0.64** | 12.4 / 88.6 ms | 71.0 / 152.2 ms | reuse | 9.37 MB | 168 MB |
| MiniLM-L6 | 0.78 / 0.88 | 0.48 / 0.68 | 5.8 / 28.3 ms | 50.3 / 70.2 ms | 266 s | 9.37 MB | 148 MB |
| BGE-base | 0.88 / **0.94** | 0.52 / 0.64 | 29.2 / 53.0 ms | 71.9 / 97.0 ms | 1,279 s | 18.75 MB | 432 MB |
| Nomic-Q, no prefix | 0.88 / **0.94** | 0.54 / 0.72 | 21.3 / 73.3 ms | 66.5 / 133.6 ms | 1,395 s | 18.75 MB | 200 MB |
| Arctic-M, no prefix | 0.38 / 0.48 | 0.16 / 0.22 | 22.1 / 67.4 ms | 63.1 / 133.9 ms | 1,172 s | 18.75 MB | 478 MB |
| Arctic-M, prefixed | 0.64 / 0.72 | 0.22 / 0.34 | 28.7 / 68.6 ms | 73.3 / 126.0 ms | 899 s | 18.75 MB | 477 MB |
| Nomic-Q, prefixed | **unfinished** | **unfinished** | **unfinished** | **unfinished** | stopped at 4,480 / 6,103 | — | — |

The baseline was rerun after the arms. It scored the same **0.88 / 0.96** and **0.52 / 0.64**. Its search was **106.6 / 196.2 ms** in that loaded run; the earlier quiet run was **71.0 / 152.2 ms**. Both are inside the 150 / 250 ms gate.

## 3. Exact top-20 comparison

The rerun baseline was compared question by question with every completed arm. **Every completed arm changed all 100 top-20 sets**, and all 50 same-words top-20 sets changed. A new embedding space cannot preserve exact record sets; recall is the gate. The losses below are the ones that decide it.

| Arm | Top-20 sets changed | Same R@5 lost | Same R@20 lost | Different R@5 gained | Different R@20 gained |
|---|---:|---:|---:|---:|---:|
| MiniLM-L6 | 100 / 100 | 9 | 4 | 4 | 4 |
| BGE-base | 100 / 100 | 4 | 1 | 5 | 4 |
| Nomic-Q, no prefix | 100 / 100 | 4 | 1 | 9 | 7 |
| Arctic-M, no prefix | 100 / 100 | 29 | 24 | 1 | 0 |
| Arctic-M, prefixed | 100 / 100 | 16 | 12 | 1 | 0 |

MiniLM lost same-words R@20 on `real-same-02`, `real-same-13`, `real-same-38` and `real-same-49`. BGE-base lost `real-same-10`. Nomic-Q without prefixes lost `real-same-02`; that one answer is why its +0.02 different-words R@5 is not enough. The full changed-set record is in `data/eval/memory/embedder_answer_diff.json`.

Nomic-Q with prefixes and BGE-large have no top-20 set to compare because neither completed a pass.

**Nomic-Q with prefixes is not a result.** It stopped at **4,480 of 6,103** records after **1,008 s** of encoding. It produced no quality, query or search numbers, so it cannot be adopted or rejected on quality. The checkpoint is in `.cache/s14-embedders/nomic-q/` and is not committed. It was not resumed because the time budget did not allow a complete pass.

**BGE-large was loaded on CPU but no full pass was started.** No recall or latency result exists for it. A full 1,024-dimension pass would cost more than the completed BGE-base pass and BGE-base did not lift recall. The 768-dimension arms are the largest completed set; BGE-large is not part of the decision.

## 4. Decision

**No embedder is adopted. BGE-small stays.**

| Arm | Reason |
|---|---|
| MiniLM-L6 | Same R@5 fell 0.10 and different R@5 fell 0.04. Rejected. |
| BGE-base | Different R@5 did not move; same R@20 fell 0.02. Rejected. |
| Nomic-Q, no prefix | Different R@5 rose 0.02, but same R@20 fell 0.02. The strict no-drop gate fails. Rejected as a final arm; the prefixed retest is unfinished. |
| Arctic-M, no prefix | The required prefixes were missing; these numbers are not a fair model result. Rejected. |
| Arctic-M, prefixed | Same R@5 fell 0.24 and different R@5 fell 0.30. Rejected. |
| Nomic-Q, prefixed | Unfinished. Not adopted and not called a loss. |
| BGE-large | Not run. Not adopted. |

This is a finding, not a failed run. A larger encoder did not fix the paraphrase gap on this store. The only arm that raised different-words R@5 paid for it with one same-words R@20 answer. Raising different-words R@5 from 0.52 to 0.54 is not enough to give up a same-words answer under the rule.

## 5. Cost if a later arm wins

The full re-embed is one-time; a normal add pays only the document-embedding cost:

| Arm | Full re-embed | Document embed median | New vector disk |
|---|---:|---:|---:|
| MiniLM-L6 | 266 s | 11.5 ms | 9.37 MB |
| BGE-base | 1,279 s | 63.0 ms | 18.75 MB |
| Nomic-Q | 1,395 s | 68.0 ms | 18.75 MB |
| Arctic-M, prefixed | 899 s | 63.0 ms | 18.75 MB |

No migration was run because no arm passed. The real store, its BGE vectors and `configs/memory-real.json` are unchanged. A future winning arm would need one full pass and then would replace the old shard; keeping both shards costs the sum on disk.

## 6. Evidence

| File | Contents |
|---|---|
| `data/eval/memory/embedder_baseline.json` | Frozen-set baseline, rerun |
| `data/eval/memory/embedder_minilm.json` | MiniLM arm |
| `data/eval/memory/embedder_bge-base.json` | BGE-base arm |
| `data/eval/memory/embedder_nomic.json` | Nomic-Q without prefixes |
| `data/eval/memory/embedder_arctic.json` | Arctic-M without prefixes |
| `data/eval/memory/embedder_arctic_prefixed.json` | Arctic-M with `query:` / `passage:` |
| `data/eval/memory/embedder_answer_diff.json` | Exact top-20 changes and lost same-words answers against the rerun baseline |
| `scripts/measure_embedders.py` | Resumable re-embed and frozen-set harness |

The harness writes the checkpoint and per-arm JSON. The model cache is `E:/BubbaAIv2-cache/fastembed`. CPU only; no model was placed on the card.

The README was not edited in this pass. Chat 1 owns the README line.

Linked: [[30 Memory]], [[Retrieval]], [[S11 100-Question Paraphrase and Index 2026-12-12]], [[60 Testing]].
