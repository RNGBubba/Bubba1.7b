---
title: Retrieval
tags: [memory, retrieval, rag]
status: in progress
updated: 2026-12-12
summary: The keyword, meaning and graph retrieval turn with its budget.
path: bubba/cognition/memory/retrieval.py
---

Retrieval turns a question into a small, sourced pack of evidence under a hard token budget, and it records what it used so an answer can be checked.

## The turn loop

1. **Rewrite.** Clean the question, expand aliases and add the topic of the last two turns.
2. **Search three ways.** Keyword search, meaning search and graph expansion. Every channel reads the turn's project plus `shared`, never another project.
3. **Fuse.** Merge the three lists into one ranking. The fusion is reciprocal-rank style: the code returns one fused score, not three raw ranks.
4. **Re-rank.** Take the top 40 and keep 12.
5. **Pack.** Fit the 12 under a token budget, best item last, so the model reads the strongest evidence closest to the question.
6. **Write back.** One record, and any new fact that has a source.

## Procedures in the turn path

Before the three channels, `MemoryFabric.search` checks the current procedures for a normalized trigger or name match in the turn's project plus `shared`. On a match it prepends the procedure's `procedural` record, so the serving prompt carries `PROCEDURE: <name>` and the ordered `1.`…`n.` steps as the first record. The reader then updates `last_used_at` and `use_count`. Stale or superseded rows are never prepended. This is a name/trigger match, not a meaning match; see [[S6 Procedural Memory 2026-12-12]].

## The budgets

| Budget | Tokens | Rule |
|---|---:|---|
| `cheap` | 2,048 | Short lookups |
| `standard` | 8,192 | The normal turn |
| `deep` | 253,952 | Needs a written reason of 12 characters or more |

The budget is a hard limit, not a target. `stopped_short` says the pack ran out of room.

## Live evidence wins

A retrieved record is evidence, not truth. `MemoryFabric.search` returns the current record after a correction and never returns the superseded one as current. The new record text begins `LIVE VALUE (verified from file|code|tool: ... at ...)` and adds `MEMORY CHECK: record ... was recorded ... The current ... disagrees. The live value above is used.` The reader passes that text unchanged, so a served answer can say plainly that it used a record and a newer source disagrees. A record with `check_status="unverified"` is prefixed `UNVERIFIED MEMORY (record ..., checked ...): <reason>` before the reader sees it. A model guess cannot create a correction.

**The check runs in the turn.** For each current hit with a file/code `source_ref`, or a fresh normal `meta.source` that resolves to a real file, `MemoryFabric.search` reads the source once, with a 50 ms worker deadline and a 512 KB cap. It uses the record's `source_pattern` and `live_template` (or a stored `live_value`) to extract the fresh value; it never guesses. An unchanged value gets a new `checked_at`. A changed value runs `verify_record` in one transaction, keeps the rule on the new record, and replaces the hit with the new current record before packing. A missing path, a fresh path with no rule, a lost pattern or a slow read marks the hit unverified. The proof is in [[S8 Memory Honesty 2026-12-12]].

## Sources are not optional

Every item carries its source ids and its channels. A pack with no source is a bug, not an answer. When nothing is found, the pack is empty and the reply says so.

## The graph channel

Up to 12 records seed a two-hop walk. The walk reads at most 60 nodes and 100 edges and emits at most 6 graph items. It stays in the turn's project plus `shared`; a node or edge from another project is never a seed, an intermediate node or an item. An edge item names the relation and both ends, so a reader can see why it was included.

## Project scope

`MemoryFabric.search`, `pack`, `graphrag`, the lexical and vector indexes, assertions and procedures all take a `project_id`. The default is `default`; `shared` is the explicit standing-rule scope and reaches every project. `MemoryReader(project_id=...)` sets the turn project, and the serving payload can override it. The real proof put A, B and shared in the live store; A returned its own record and shared, B returned its own record and shared, and neither returned the other's code. See [[S9 Project Memory 2026-12-12]].

## Measured targets

| Item | Target | Kind |
|---|---:|---|
| Recall at 20 | 85% or better on the 141 retrieval questions (9 more are state checks) | Pass: 100% BGE live (S4, vector-first) |
| Mixed-set correctness | 60% or better | Target |
| Retrieval time | under 170 ms | Target |
| Standard answer | under 8 s | Target |
| Stale facts left open | zero | Target |

S0 measured the first row on 2026-12-12 at **31.21%**. S1 fixed the fusion and measured **99.29%** with the old hash vector and again with the BGE model; the target passes. S1 recall@5 is **97.16%**. S2 re-embedded the 49 old records on a snapshot: the 222-record BGE index finds **141/141 at 20** and **99.29% at 5** on the store-word set, and closes `S0-SEM-038`. S3 wrote the 222 BGE vectors into the live store; the live BGE path verifies **141/141 @20** and `S0-SEM-038` rank 1. The other rows are not measured yet. [[S1 Fusion and Embedder 2026-12-12]] has the three columns and the cause; [[S2 Paraphrase and Reranker 2026-12-12]] has the paraphrase table; [[S3 Conditional Fusion, Live 49 and Expansion 2026-12-12]] has the live write and the conditional rule.

## The state of meaning search

The old store has 49 rows under `hashing-1024`, the retired name, and 173 rows under `hashing-1024-v3`, the active name. The vector channel does return rows. They are hash matches: chat turns and jspace capture stubs. The 49 records written on 2026-12-06 have no active vector, and they hold every semantic fact.

S0 measured what that does to the fused list. Lexical alone finds **99.29%** of the retrieval questions at 20. The fused list found **31.21%**. The vector channel pushed 96 lexical hits out of the top 20, because the old RRF **added** a weak dual rank to a strong single rank: a 60/60 dual hit beat a lexical rank 1. S1 changed the fusion to the best rank from either channel, not the sum, and protects every keyword-only record from the lexical top 20. The safe fusion finds **99.29%**. One question still misses lexically: "storage engine and search feature" against a record that says "SQLite with WAL and FTS5". Its gold is one of the 49 records without an active vector, so the BGE index cannot see it. The 3 multi-hop strict misses are graph joins for S5.

The v2 store now holds **227 live BGE rows**; the old hash arm still has 222 rows, and the 222 number in the S0-S3 paragraphs is that historical baseline. S1 installed `bge-small-en-v1.5` for the evaluation arm: 173 records, the same coverage as the old active shard, with the 49 old records still keyword-only. S2 embedded all 222 on a snapshot; the 49 add the semantic records and change the vector-only arm from 17/141 to 141/141 at 20 on the store-word set. S3 wrote all 222 BGE vectors into the working store; S4 copied that store into v2 and made BGE the live embedder. The live BGE path has meaning search for the 49; the hash path does not, and the live app no longer defaults to hash.

S2's 40 no-shared-word paraphrases are the honest test of meaning search. The lexical channel finds 6/40 at 20; the BGE vector channel finds 31/40; the keyword-first fused path finds 14/40. S3's conditional rule finds **28/40 at 20 (70%)** and **15/40 at 5 (37.5%)** with BGE, against 14/40 and 11/40 safe. S4 ran the vector-first union on the same 222-record index: **31/40 at 20 (77.5%)** and **17/40 at 5 (42.5%)**, with store R@20 tied at 100%. Vector-first is the live rule; its cost is 2.13 store R@5 points and 0.0122 store MRR. Conditional remains the fallback if R@5 becomes the gate. The hash conditional is worse (1/40 at 20, 2.5%), so it was never adopted. The reranker over the fused top 20 was rejected on the 223-record fixture: about 1 s mean at batch 1 against the 170 ms budget, and it lowered paraphrase recall@5 and MRR. S10 rechecked reranking on the 6,103-record store under a fixed gate; the full reranker lifted different-word R@5 by 5 points but cost **3.0 s median / 4.5 s p95**, so it is still rejected. [[S4 Live Writable Store 2026-12-12]] has the current table; [[S2 Paraphrase and Reranker 2026-12-12]], [[S3 Conditional Fusion, Live 49 and Expansion 2026-12-12]] and [[S10 Paraphrase Retrieval 2026-12-12]] have the history.

The safe fusion protects every keyword-only top-20 hit. A symmetric protection of the vector-only top 20 was trialled on 2026-12-12 and cost 5.0 recall points at 20, because that channel's top 20 is mostly noise. **Keyword-first is accepted** (2026-12-12): 99.29% against 94.33% (hash) and 90.78% (BGE). The symmetric rule is not built. [[S1 Fusion and Embedder 2026-12-12]] has the trial and the measured cost.

**S10 (2026-12-12)** froze the 40 real questions with their 6,103-record gold ids before any arm. The control is **95/95 same, 55/60 different** at **92.0 ms median / 106.9 ms p95** (earlier baselines were 93.2 / 117.5 and 125.4 / 172.6). Query instruction, BGE union, safe, conditional, weighted RRF, score fusion, stem, synonym, PRF and rerank arms all failed the fixed gate. The tiny int8 top-10 reranker cleared recall (**95/95 same, 60/60 different**) but cost **247.0 / 337.4 ms** (an earlier run 191.3 / 248.9); the full reranker cost **3.0 / 4.5 s**. **No arm was adopted; vector_first stays.** The frozen set is `real_questions_frozen_2026-12-12.json`; every arm is in `paraphrase_arms.json`. [[S10 Paraphrase Retrieval 2026-12-12]] has the full table and the rejected reasons.

**S13 (2026-12-12)** turned to the write path. Search was **43.1 / 49.8 ms** on 30 repeats, with a **3.7 ms** exact vector compare and **no reranker**. One add was **144 ms**, one edit through supersede **126 ms** and one delete **12.7 ms**. A one-transaction `add_many` / `edit_many` path cut 50 adds from **9.455 s to 3.867 s** and 50 edits from **3.324 s to 0.710 s**. The frozen search quality stayed at **88/96 same** and **52/64 different** at R@5 / R@20. Int8 shortlists, fewer dimensions and keyword prefilters all changed the exact top-20 set and were rejected. [[S13 Write Path and Search Levers 2026-12-12]] has the table.

**S11 (2026-12-12)** replaced the small judgment set with **100** real questions: 50 same-words and 50 different-words, with 37 short, 25 medium and 38 long questions and 21 exactly-two-record answers. The exact shard control scored **88/96 same** and **52/64 different** at **122.1 / 238.6 ms**. The cached exact candidate stage (not an approximate cut: it still scans every vector) kept **100/100** exact top-20 sets at **3.5 / 12.9 ms** for the vector stage, and the full control dropped to **71.0 / 153.6 ms**. An IVF at 16 probes recovered only **91.8%** of exact neighbours, so it was rejected for recall; the exact cache is lossless, although IVF is faster in its own timer. TinyBERT top-10 raised same R@5 to **94** and different R@5 to **58**, with both R@20 equal, but its p95 failed **4 of 7** runs (**203.3–308.1 ms**). **The stage is adopted; no reranker is adopted; vector_first stays.** The frozen file is `real_questions_frozen_2026-12-12_100.json`; the evidence is `paraphrase_arms_100.json` and `vector_stage_100.json`. [[S11 100-Question Paraphrase and Index 2026-12-12]] has the full table.

S5 measured retrieval on a different thing: **40 real project questions** against the separate real store. The gold is a file and a full heading, not a record id. S5's historical 96/16 store scored **R@5 70.0%, R@20 85.0%, MRR 0.5619**; same words **90/95%**, different words **50/75%**. S7 then measured four chunk rules on one frozen source snapshot, the same questions, embedder and ranking, adopted **256/32 with the heading kept**, and rebuilt the store. The rebuilt **6,103**-record store scores **R@5 75.0%, R@20 77.5%, MRR 0.4627**; same words **95/95%**, different words **55/60%**. The gain is in different-word R@5, not R@20. This is the honest split: one heading is many records, and a hit at k is any gold chunk in the top k. The 223-record benchmark numbers above are not comparable to this set. [[S5 Real Content Memory 2026-12-12]] has the historical table; [[S7 Chunk Rule 2026-12-12]] has the four arms and the final store.
