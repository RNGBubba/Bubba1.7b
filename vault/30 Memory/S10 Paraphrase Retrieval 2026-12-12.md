---
title: S10 Paraphrase Retrieval 2026-12-12
tags: [memory, retrieval, paraphrase, recall, embedding, s10, open]
status: open
updated: 2026-12-12
---

# S10 Paraphrase Retrieval

> **Historical after S11 (2026-12-12).** S11 replaced the 40-question judgment set with **100** questions and measured the cached exact stage. S10's 40-question numbers remain valid for that smaller set, but they are not the current decision set; the current result is [[S11 100-Question Paraphrase and Index 2026-12-12]].

S10 asks one question: can a CPU-only arm lift the different-words half of the real 256/32 store without lowering the same-words half? The answer on this pass is **no**. No arm cleared both recall and the fixed latency gate. The live `vector_first` path stays unchanged.

## 1. Frozen test set

The set was frozen before any arm:

| Fact | Value |
|---|---:|
| Questions | **40** |
| Same words | **20** |
| Different words | **20** |
| Store | `E:/BubbaAIv2/real-store/store/memory.sqlite3` |
| Records / active / BGE rows | **6,103 / 6,103 / 6,103** |
| Chunk rule | **256 / 32**, heading kept |
| Store SHA-256 | `b887be6dfea09631ba3cb7b6efc2a17e312bc09068f619198502a22fe5387157` |
| Frozen file | `data/eval/memory/real_questions_frozen_2026-12-12.json` |
| Source/store heading | The two “Decisions for mrbubba” questions keep their public heading; the built store's private heading is redacted to “Decisions for mrbubba” in this tree. The frozen record keeps both (`source_heading` and `heading`); the question text, split and gold ids are unchanged |

Gold is the full record-id set for the named path and full heading. A hit at k is any gold id in the top k. The source questions are the existing 40 real questions, not a new set written after the arms; the two source/store heading variants are metadata, not a changed question. The backup is `real-store/backup-before-s10.sqlite3`.

Limitation: each different-words question is worth **5 recall points**. A one-question gain is not a strong estimate. The frozen set is small; the result is a gate, not a general claim.

## 2. Research first

Published evidence says:

- **BGE instruction**: the BGE-small-en-v1.5 card says the query instruction is recommended for short queries, but v1.5 is trained to work without it and only has a “slight degradation” without it. It must be measured on the task. [Model card](https://huggingface.co/BAAI/bge-small-en-v1.5)
- **Hybrid fusion**: a measured small-model comparison found hybrid RRF helped an all-MiniLM model by about 10% on SciFact and NFCorpus, and tied vector search with bge-base. [Opsware measurement](https://www.opsware.co/blog/hybrid-search-rag) The 2026 “Fusion Tax” analysis finds fusion can still rank a query worse than its better channel, especially when one retriever is clearly stronger; RRF carries a higher tax in that case. [Fusion Tax](https://arxiv.org/html/2610.30612) A measured comparison found weighted fusion beat RRF, but the reranker added about 2 s per query and did not help. [Hybrid benchmark](https://github.com/sahooamita/hybrid-rag-benchmark)
- **Cross-encoder rerank**: measured CPU runs put a MiniLM cross-encoder at about 1.7 s for 20 candidates, and another at 1.9 s; it improved ranking but recall@10 moved little. [RecallRun](https://recallrun.dev/posts/rag-reranking-when-worth-it) An Elasticsearch benchmark found +357 ms and no measurable gain. [Benchmark](https://github.com/regankight/es-hybrid-retrieval-benchmark) This is evidence for ranking, not for free recall.
- **Query expansion and rewriting**: generated expansions can add noise and false positives; the recommendation is to use them for weaker models or shifted domains, not everywhere. [Expansion failures](https://aclanthology.org/2024.findings-eacl.134.pdf) Prompt-only rewriting degraded BGE nDCG@10 on FiQA by 8.7% and helped slightly on SciFact/TREC-COVID; the effect is domain-dependent. [Rewrite study](https://arxiv.org/html/2603.13301) A 2026 guardrail study found unconstrained rewrites harm 26–76% of queries on some settings by dropping evidence anchors. [Guardrails](https://aclanthology.org/2026.groundlm-1.62.pdf)
- **Chunk size**: 256-token chunks scored best with a reranker in one measured comparison; 512-token chunks lost same-word R@5 in our own S7. [Chunking evidence](https://www.trychroma.com/research/evaluating-chunking) S7 already measured 96/16, 256/32, 512/64 and 256/32 without the heading on this store; 256/32 with the heading won. [[S7 Chunk Rule 2026-12-12]]

What is only claimed: vendor “hybrid always helps” claims, that a cross-encoder must improve recall@5, and that LLM rewriting is safe. None is adopted here.

## 3. Gate fixed before the arms

An arm is adopted only if all of these hold against the baseline:

1. different-words R@5 rises;
2. same-words R@5 does not fall;
3. both R@20 values do not fall;
4. search median is **≤ 150 ms** and p95 is **≤ 250 ms** on this CPU.

The 150/250 ceiling is for the 6,103-record store. The old 223-record fixture measured **9.900 ms** median; it is not the same corpus. Baseline repeat runs were **93.2 / 117.5 ms** and **125.4 / 172.6 ms**; the latest baseline was **92.0 / 106.9 ms**. The table uses the latest run, and the earlier runs are stated so the ceiling is not hidden by a quiet machine. CPU load varied during the pass; the no-adoption result held under every repeat.

## 4. Measured arms

All runs use the same frozen file, store hash and gold ids. Search time includes query embedding, both channels, any second search and any rerank; it excludes model loading and gold lookup.

| Arm | Same R@5 | Same R@20 | Diff R@5 | Diff R@20 | Overall R@5 | Median ms | p95 ms | Decision and reason |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **vector_first (control)** | **95%** | 95% | **55%** | 60% | 75% | 92.0 | 106.9 | Kept; control |
| BGE query instruction | 90% | 95% | 50% | 75% | 70% | 90.7 | 119.7 | Rejected: same R@5 **−5**, different R@5 **−5** |
| BGE original + instruction union | 90% | 95% | 55% | 70% | 72.5% | 185.7 | 262.5 | Rejected: same R@5 **−5**, no different R@5 gain, median and p95 over |
| safe | 80% | 90% | 40% | 50% | 60% | 108.7 | 135.5 | Rejected: both R@5 fall |
| conditional | 85% | 95% | 40% | 55% | 62.5% | 105.7 | 125.2 | Rejected: both R@5 fall |
| weighted RRF (vector 2, lexical 1) | 85% | 95% | 55% | 70% | 70% | 112.3 | 144.9 | Rejected: same R@5 **−10**, no different R@5 gain |
| score fusion (vector .75, lexical .25) | 85% | 95% | 55% | 70% | 70% | 113.1 | 141.3 | Rejected: same R@5 **−10**, no different R@5 gain |
| stem expansion | 90% | 100% | 45% | 65% | 67.5% | 114.8 | 144.9 | Rejected: both R@5 fall |
| conditional synonym expansion | 85% | 95% | 55% | 60% | 70% | 180.2 | 266.1 | Rejected: same R@5 **−10**, no different R@5 gain |
| pseudo-relevance expansion (PRF) | 55% | 85% | 50% | 55% | 52.5% | 319.0 | 454.6 | Rejected: both R@5 fall; median and p95 over |
| int8 MiniLM rerank, top 10 of 20 | 95% | 95% | 55% | 60% | 75% | 778.5 | 1124.6 | Rejected: no R@5 gain; median and p95 over |
| int8 TinyBERT rerank, top 20 | 95% | 100% | **65%** | **65%** | 80% | 389.8 | 552.9 | Rejected: best recall, but median and p95 over |
| int8 TinyBERT rerank, top 10, keep 10 | 95% | 95% | **60%** | 60% | 77.5% | 247.0 | 337.4 | Rejected: quality clears the gate, latency does not. Earlier run was **191.3 / 248.9**, median over |
| full MiniLM rerank, top 40 → 20 | 95% | 100% | **60%** | **70%** | 77.5% | 2952.5 | 4510.6 | Rejected: quality clears the gate, latency is ~12× the median ceiling |
| Prior S7 evidence: 96/16 chunk, heading kept | 90% | 95% | 45% | 60% | 67.5% | — | — | Rejected from S7: different R@5 falls 10 points |
| Prior S7 evidence: 512/64 chunk, heading kept | 80% | 90% | 50% | 70% | 65% | — | — | Rejected from S7: same R@5 falls 15 points |
| Prior S7 evidence: 256/32 chunk, heading dropped | 35% | 70% | 55% | 70% | 45% | — | — | Rejected from S7: same R@5 falls 60 points |
| small model query rewrite | — | — | — | — | — | — | — | Not built: no generator in the CPU path; published rewrites cost seconds or degrade BGE; the guardrail study shows anchor loss |

The control R@5 and R@20 match S7 (95/95 same, 55/60 different). MRR is 0.4774 here versus 0.4627 in S7; the ranked ids and the frozen run differ, and no cause is claimed.

## 5. Decision

**No arm is adopted.** The best quality arm that fits the recall gate is the int8 TinyBERT top-10 reranker: different words 55 → **60** at R@5, same words stays **95**, different R@20 stays 60, same R@20 stays 95. It fails latency: **247.0 ms median / 337.4 ms p95** on the latest run; an earlier run was **191.3 / 248.9**, also over the median gate. The full cross-encoder has the best R@20 (70) and same 95/100, but costs **3.0 s / 4.5 s**.

The full cross-encoder and the tiny rerankers prove the quality is available. They do not prove it is available inside this local CPU budget. Moving the 150/250 gate after seeing the result would be the same error as loosening a retrieval assertion. The baseline stays.

## 6. Evidence files

| File | Contents |
|---|---|
| `data/eval/memory/real_questions_frozen_2026-12-12.json` | Frozen 40 questions, gold ids, store hash |
| `data/eval/memory/paraphrase_arms.json` | Every arm’s question rows, metrics and latency |
| `scripts/freeze_real_questions.py` | Rebuilds the frozen file at a deliberate store pin; the one metadata refreeze in this pass kept the same question text, split and gold ids |
| `scripts/measure_paraphrase_arms.py` | One-arm-at-a-time harness; the synonym arm needs NLTK WordNet, and the rerank arms use the E: ONNX cache; no production path uses them |
| `scripts/finalize_paraphrase_arms.py` | Validates the frozen hash and writes the no-adoption decision and rejection reasons |
| `real-store/backup-before-s10.sqlite3` | SQLite backup made before the pass |

## 7. Open

1. **The different-word half is still open.** S10 did not close it; it rejected the cheap arms and named the quality/latency trade-off.
2. **Tiny10 is close.** A faster search path or a cheaper way to score the same top-10 candidates could make it fit; do not adopt it until the same gate passes. One question of 20 is the whole R@5 gain, so a larger frozen set is needed before calling it robust.
3. **No small rewrite was run.** The CPU path has no generator; the published evidence is mixed and the measured costs do not fit. A future pass can test a local 0.5B rewrite only with a separate latency budget.
4. **No capacity rerun.** S5 capacity numbers remain the 96/16, 10,000-record measurement; do not apply them to this 6,103-record store.

Linked: [[Retrieval]], [[S7 Chunk Rule 2026-12-12]], [[30 Memory]], [[60 Testing]].
