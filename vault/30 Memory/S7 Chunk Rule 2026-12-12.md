---
title: S7 Chunk Rule
tags: [memory, real-store, chunks, chunking, recall, s7]
status: done
updated: 2026-12-12
---

# S7 Chunk Rule

S7 measures four chunk rules on one frozen copy of the project source, the same 40 real questions, the same BGE embedder and the same ranking rule. It adopts a rule only on the stated gate, rebuilds the real store from that same snapshot, and re-runs the restart proof and one served answer.

## 1. The frozen corpus

The first arm run read the live tree while other owners were editing it. The review found different source-file counts per arm, so that run is discarded. `scripts/freeze_corpus.py` copied every file the real corpus reads into:

```text
E:/BubbaAIv2/.cache/chunk-snapshots/20261212T075457
```

| Fact | Value |
|---|---:|
| Snapshot files | **388** |
| Snapshot bytes | **4,145,266** |
| Corpus SHA-256 | **e6793f9a7e88809922b480e5fbf327e1fdff0adbff7200fd23a3e2da1c78bf1b** |
| Contributing source files per arm | **381** |

The hash covers every relative path and its bytes. `measure_chunk_arms.py` verifies the snapshot hash again before each arm. The 388 files include 381 files that yield chunks; the remaining 7 are empty or yield no body. The result is `data/eval/memory/corpus_snapshot.json`; the per-arm `source_files` field is **381** for all four arms.

The 40 questions are in `data/eval/memory/real_questions.json`: 20 reuse document words and 20 are paraphrases. Gold is a file path plus full heading; a hit at k is any gold chunk in the top k. The embedder is `bge-small-en-v1.5` (384), on CPU, and the ranking is the live `vector_first` fusion. The 10,000 cap was not used in the arms because a cap would give the arms different coverage; every arm read all unique chunks.

## 2. The four arms

| Arm | Chunk chars | Overlap | Heading in text | Candidate chunks | Unique records | Ingest s | Store bytes |
|---|---:|---:|---|---:|---:|---:|---:|
| Current | 96 | 16 | yes | 13,504 | **13,481** | **717.615** | **71,992,909** |
| Measured | 256 | 32 | yes | 6,116 | **6,103** | **505.940** | **34,933,325** |
| Measured | 512 | 64 | yes | 4,096 | **4,083** | **478.530** | **24,814,157** |
| Best size, no heading | 256 | 32 | no | 6,116 | **6,103** | **382.456** | **34,040,397** |

Candidate chunks are before exact-body dedupe. The duplicate skip is explicit: 96/16 skipped **23** candidates, 256/32 skipped **13**, 512/64 skipped **13**, and 256/32 without the heading skipped **13**. All four arms used the same 381 source files and the same 388-file snapshot.

## 3. The measured result

| Arm | Same R@5 | Same R@20 | Same MRR | Different R@5 | Different R@20 | Different MRR | Overall R@5 | Overall R@20 | Overall MRR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 96/16 heading kept | **90.0%** | 95.0% | 0.6905 | **45.0%** | 60.0% | 0.3299 | 67.5% | 77.5% | 0.5102 |
| 256/32 heading kept | **95.0%** | 95.0% | 0.5875 | **55.0%** | 60.0% | 0.3380 | 75.0% | 77.5% | 0.4627 |
| 512/64 heading kept | **80.0%** | 90.0% | 0.5609 | **50.0%** | 70.0% | 0.4058 | 65.0% | 80.0% | 0.4833 |
| 256/32 no heading | **35.0%** | 70.0% | 0.2422 | **55.0%** | 70.0% | 0.3513 | 45.0% | 70.0% | 0.2968 |

The adoption gate was fixed before the run: **different-words R@5 must rise and same-words R@5 must not fall** against the current 96/16 arm. Only **256/32 with the heading kept** passes: different-words R@5 rises **45 → 55** and same-words R@5 rises **90 → 95**.

The 512/64 arm raises overall R@20 to 80% and different-word R@20 to 70%, but it drops same-word R@5 to **80%**, so it fails the gate and is not adopted. Dropping the heading leaves different-word R@5 at 55% but drops same-word R@5 to **35%**, so it fails; the heading stays in the text. The **256/32** rule is adopted.

The result is `data/eval/memory/chunk_arms.json`. The arm order was: 96/16 on the frozen snapshot; 256/32 and 512/64 after the interrupted run resumed; then the 256/32 no-heading arm. The snapshot hash was the same for all four.

### Fail-first test for the rule

The chunk-rule test was run against the old `HEAD` code from `git archive`, with the new test file copied in. It fails for the missing options:

```text
TypeError: iter_real_chunks() got an unexpected keyword argument 'chunk_chars'
1 failed
```

Log: `.cache/chunk-fail-first.log`. The same test passes **3/3** in `tests/test_memory_real_store.py` on the current code. This is the fail-first record for the chunk rule.

## 4. Rebuilt real store

`scripts/build_real_memory.py --chunk-chars 256 --overlap 32` rebuilt `E:/BubbaAIv2/real-store/store/memory.sqlite3` from the same frozen snapshot. It does not read the current tree; the output records the snapshot hash.

| Fact | Value |
|---|---:|
| Source files | 381 |
| Candidate chunks | 6,116 |
| Unique chunks | **6,103** |
| Active records | **6,103** |
| BGE rows | **6,103** |
| Store bytes | **34,933,325** |
| Ingest wall time | **303.560 s** |
| Exact duplicate bodies skipped | 13 |
| Chunks beyond the 10,000 cap | 0 |
| Chunk / overlap / heading | 256 / 32 / kept |
| Corpus SHA-256 | **e6793f9a7e88809922b480e5fbf327e1fdff0adbff7200fd23a3e2da1c78bf1b** |

Result: `data/eval/memory/real_store.json`.

Final 40-question recall on the rebuilt store (`scripts/eval_real_memory.py`, result `data/eval/memory/real_recall.json`):

| Set | Questions | R@5 | R@20 | MRR |
|---|---:|---:|---:|---:|
| Overall | 40 | **75.0%** | **77.5%** | **0.4627** |
| Same words | 20 | **95.0%** | **95.0%** | **0.5875** |
| Different words | 20 | **55.0%** | **60.0%** | **0.3380** |

The final recall matches the 256/32 arm exactly. The different-word R@5 is **10 points above** the 96/16 arm; the same-word R@5 is **5 points above** it. The different-word R@20 is **equal** to the 96/16 arm at 60%; no R@20 gain is claimed. The adopted gate was R@5.

## 5. Restart and one served answer

Restart proof: `scripts/prove_memory_restart.py --question-id real-same-03` started a **fresh Python process**, loaded BGE from the `E:` cache, opened the saved store, and answered without re-embedding. Load time **0.663 s**; top hit `rec_real_e075c3a07ab116a3`, path `vault/30 Memory/S4 Live Writable Store 2026-12-12.md`, heading `S4 Live Writable Store > 3. The store is writable`; **gold_hit true**. Result: `data/eval/memory/restart_proof.json`.

One served answer on the rebuilt store used `scripts/prove_real_serving.py`. It started the live serving path against the real store with a temporary config, asked “What condition makes the `sourced` flag true in the memory serving proof?”, and stopped the child server. The answer names `rec_real_5422bc7d7395a271` from `vault/30 Memory/S7 Chunk Rule 2026-12-12.md`; that id is in the used list, and so are four other records. `server_stopped: true`. Result: `data/eval/memory/real_answer.json`.

The answer is a grounded serving answer on the rebuilt store, not a claim about a fact that the store does not contain: the S7 note now carries the serving condition, so the model found it in the new store.

## 6. Tests and boundaries

- Chunk-rule fail-first test: **failed 1** on old code with `TypeError`, passes now.
- `tests/test_memory_real_store.py`: **3 passed** on 2026-12-12.
- Focused procedure/real-store/readiness group: **12 passed in 30.91 s** (7 procedures, 3 real store, 2 readiness).
- Scoped memory suite (7 files): **81 passed in 30.09 s** after S6/S7; core memory/S3 pair: **20 passed in 12.15 s**.
- The arm measurement used BGE on CPU. No model was loaded on the card while another owner used it; the only served answer started its own child and stopped it.
- Temp stores and logs stayed on `E:`; the live store and old `E:/BubbaAI/store` were not written by S7.
- No trainer, site or serving source was edited.

## 7. Open items

1. **The different-word half is still the weak half.** It moves 45% → 55% at 5, but stays 60% at 20. A larger gain needs a different retrieval idea, not a different chunk size. S10 tested that idea against a frozen 40-question set and found no arm; S11 raised the set to 100 and adopted only the cached exact candidate stage. The TinyBERT reranker lifted quality but missed the latency gate on repeats, so 256/32 `vector_first` stays. See [[S11 100-Question Paraphrase and Index 2026-12-12]].
2. **No capacity rerun.** The S5 capacity table remains a 96/16, 10,000-record measurement; the 6,103-record 256/32 store was not put through the 50-add capacity run. Do not apply the S5 add/search numbers to this store.
3. **The site memory page is fixed (2026-12-12).** It now shows 224 active records, 3 superseded records, one tombstone and one current procedure from `/api/v2/memory/status`; the old schema-row wording is gone.
4. **The procedure reader is exact.** It matches a name or normalized trigger. A paraphrase that names neither does not find the procedure. The normal record fallback is separate.
5. **No database-level uniqueness for current procedures.** The writer checks inside a transaction, but a concurrent save is not protected by a partial unique index. This is an open design item, not a measured failure.
6. **No full suite was run.** The focused and scoped counts above are the evidence.

Linked: [[30 Memory]], [[Retrieval]], [[S5 Real Content Memory 2026-12-12]], [[S6 Procedural Memory 2026-12-12]], [[60 Testing]].
