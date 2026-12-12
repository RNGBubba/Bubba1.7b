# Memory evaluation: S0, S1, S2, S3, S4, S5, S6, S7, S8, S9, S10, S11 and S12

> **S13 write-path state (2026-12-12):** the real store has **6,103 records**. Search is **43.1 / 49.8 ms** over 30 repeats: query embedding **7.2 ms**, exact vector compare **3.7 ms**, SQLite read **12.2 ms**, rerank **0**. One add is **144 ms**, one edit through supersede **126 ms**, one delete **12.7 ms**. The one-transaction `add_many` / `edit_many` path cuts **50 adds 9.455→3.867 s** and **50 edits 3.324→0.710 s**. Frozen search quality is unchanged at **88/96 same** and **52/64 different** at R@5/R@20. Int8 shortlists, fewer dimensions and keyword prefilters changed the exact top-20 set and were rejected. Evidence: `crud_baseline.json`, `crud_after.json`, `crud_search_before.json`, `crud_search_after.json`, `search_levers.json`. See [[S13 Write Path and Search Levers 2026-12-12]].

> **S11 100-question state (2026-12-12):** the real 256/32 store has **6,103 records / 6,103 BGE rows**. The frozen set is **100** questions: **50 same-words / 50 different-words**, with **37 short, 25 medium and 38 long** questions and **21** exactly-two-record answers. Store hash `b887be6d…`; backup `real-store/backup-before-s11.sqlite3`. The exact shard control scored **88/96 same**, **52/64 different**, at **122.137 / 238.619 ms**. The cached exact candidate stage (not an approximate cut: it still scans every vector) kept **100/100** exact top-20 sets and cut the control to **70.951 / 153.611 ms**. TinyBERT top-10 raised same R@5 to **94** and different R@5 to **58**, with both R@20 equal, but p95 failed **4 of 7** repeat runs (**203.3–308.1 ms**); no reranker was adopted. The stage is adopted; `vector_first` stays. Files: `real_questions_frozen_2026-12-12_100.json`, `paraphrase_arms_100.json`, `vector_stage_100.json`, `s11_gate.json`. See [[S11 100-Question Paraphrase and Index 2026-12-12]].

> **S10 paraphrase state (2026-12-12):** the real 256/32 store has **6,103 records / 6,103 BGE rows**. The frozen 40 questions are 20 same-words and 20 different-words, with gold record ids and store hash `b887be6d…`; backup `real-store/backup-before-s10.sqlite3`. The control is **95/95 same**, **55/60 different**, **92.0 ms median / 106.9 ms p95** in the latest run (earlier runs 93.2 / 117.5 and 125.4 / 172.6). No arm cleared both recall and the fixed **150/250 ms** gate. The tiny int8 TinyBERT top-10 reranker reached **95/95 same, 60/60 different** but **247.0 / 337.4 ms** (an earlier run was 191.3 / 248.9). The full MiniLM reranker reached **95/100 same, 60/70 different** at **3.0 / 4.5 s**. The live `vector_first` path stays. Files: `real_questions_frozen_2026-12-12.json`, `paraphrase_arms.json`. See [[S10 Paraphrase Retrieval 2026-12-12]].

> **S9 project state (2026-12-12):** schema **4**. Every project-owned row has a `project_id`; all 228 existing records, 39 assertions, 41 graph nodes, 36 graph edges and one procedure are in **`default`**. `shared` is the explicit standing-rule scope and reaches every project; nothing else crosses. The verified backup before migration is `E:/BubbaAIv2/backups/20261212-143854`; before/after table counts are identical in `project_migration.json`. The project suite is **20 passed in 14.12 s**; the wider scoped group is **172 passed in 149.00 s**. Low-level list, node and edge reads require a project or an explicit `all_projects=True`; by-id record reads default to the default project. The real proof on the migrated live store answered `ALPHA-731` in project `alpha` with no `BETA-942`, then restored the live snapshot with **0** proof rows left; result `project_turn_proof.json`. The earlier S8 turn check added 33.0 ms median; **the 11.045 s CPU answer is the CPU model, not the check**. See [[S9 Project Memory 2026-12-12]].

> **S8 current state (2026-12-12):** the live proof store is `E:/BubbaAIv2/store/memory.sqlite3`; BGE is the live embedder and **vector-first** is the live rule. It has **224 active records, 227 BGE rows and one current procedure** (228 `memory_record` rows: 224 active, three superseded, one tombstone). The S8 honesty chain kept the old S4 222 claim record (`rec_4e311a196777c945`, written for the proof), the 223 correction (`rec_f68ad25bb2c918d5`) and the long 224 correction (`rec_466b43e2c0fea544`), all superseded; the current concise record is `rec_351a96cd3f36a5f9` (224). The live snapshot at **223 active** measured **50 adds: 23.877 ms median / 43.643 ms p95** and **40 searches: 9.900 ms median / 11.816 ms p95**; BGE on CPU, live DB read-only, adds on the verified copy (`live_capacity.json`). The S5 96/16 table is historical. The honesty result is `honesty_proof.json`; the automatic turn result is `live_turn_proof.json`. That turn copied the live store, wrote a record for a real file, changed the file, and let the normal reader correct it without a manual call: `rec_bfce59ff9f6cff72` -> `rec_7abcddf71b786448`, answer 2, check added 33.0 ms median to the warm search (0.903 ms direct). The CPU answer took 11.045 s, over the 8 s line by 3.045 s; the check is 0.033 s of that, so the CPU model is the cost, not the check. The rule is in [[S8 Memory Honesty 2026-12-12]].
>
> **S6/S7 historical state (2026-12-12):** it had **223 active records, 223 BGE rows and one current procedure** (`prc_dc0d3956caa8931c` / `rec_367e229dab420b31`, five ordered steps, 0 stale). The writer moved active records **222 → 223** after a verified backup; the served answer named the procedure and all five steps. The separate real content store was rebuilt with the adopted **256/32** rule from one frozen 388-file snapshot (`e6793f9a…`): **6,103** records, **6,103** BGE rows, **34,933,325** bytes; the arm build was **505.940 s** and the final rebuild **303.560 s**, with **13** duplicate bodies skipped and **0** beyond the cap. Final **40**-question recall is **R@5 75.0%, R@20 77.5%, MRR 0.4627**; same words **95/95%**, different words **55/60%**. Restart load **0.663 s** with a gold top hit; one served answer on the rebuilt store names a used record. The full notes are [[S6 Procedural Memory 2026-12-12]] and [[S7 Chunk Rule 2026-12-12]].
>
> **S5 historical (2026-12-12):** the 10,000-record, 96/16 store, **R@5 70.0%, R@20 85.0%, MRR 0.5619** (same **90/95%**, different **50/75%**), **464.5 s** build, **11** duplicate bodies and **2,591** beyond the cap. The corrected 50-add capacity table is **126.7/99.7/105.6 ms** median add and **13.5/22.0/75.7 ms** median search at 222/2,000/10,000; it was not re-run for the S7 store. The old restart load was **0.855 s** and one real serving answer used `rec_real_793311268fd5464d`. The full S5 note is [[S5 Real Content Memory 2026-12-12]].
>
> The S4 state was: the live store is `E:/BubbaAIv2/store/memory.sqlite3`; BGE is the live embedder and **vector-first** is the live rule. The S0-S3 sections below are the historical measurements on the old tree. S4 moved the verified 222-record store, proved 1.000 store R@20 and `S0-SEM-038` rank 1 on v2, and measured vector-first at **1.000 store R@20 / 0.775 paraphrase R@20** against conditional's **1.000 / 0.700**. The full S4 note is [[S4 Live Writable Store 2026-12-12]].

This folder holds the measuring stick for the memory rebuild. It asks questions
of the current store and checks whether retrieval finds the record that carries
the answer. S0 is the accepted baseline. S1 fixes the fusion and measures the
real embedder on the same 150 questions and the same store snapshot. S2
re-embeds the 49 old records on a snapshot, adds 40 no-shared-word paraphrase
questions, and measures a reranker on both sets. S3 builds the conditional
merge, writes all 222 BGE vectors into the live store, and measures one query
expansion against the 77.5% vector arm.

## The store is private

`E:/BubbaAIv2/store/memory.sqlite3` is now the live store. The S0-S3 runs read
the old-tree copy at `E:/BubbaAI/store/memory.sqlite3`; S4 copied that working
store into v2, verified the same DB and BGE hashes, and now uses the v2 path.
The data is mrbubba's private user data. The runner makes a temporary snapshot
under `E:/BubbaAIv2-tmp`, folds the write-ahead log into the copy, reads the
copy, and deletes it. The source database and WAL are hashed before and after
the copy, and the run fails if either changed.

A direct read-only SQLite open of a WAL database still touches its `-shm` file.
That is why the runner uses a snapshot. The old folder stays untouched. This
snapshot read is accepted; do not reopen it.

## The questions

`questions.jsonl` holds 150 labelled questions and their answers. Every item has:

- `tier`: `working`, `episodic`, `semantic` or `procedural`.
- `type`: `lookup`, `multi_hop`, `update`, `temporal` or `state`. A temporal
  question can also carry a `state_key`; then it is scored against the live
  store, not retrieval.
- `gold_record_ids`: every record that carries the answer. A hit on any one of
  them counts.
- `required_record_ids`: the records that a strict multi-hop answer needs.
  For a single-fact question this is the first gold record.
- `check`: `content` checks the answer against the record text; `created_at`
  checks it against the record timestamp. A `state_key` means the answer is a
  live store row, not a record.

The set is public. It contains no private personal fact: no code name and no
personal message. Some questions use generic chat turns (a short story, a
greeting, a public product question); they contain no personal identifier or
private fact. They stay because they test a real chat-turn path without
touching private data. The private code-name records in the store are
deliberately not used.

Procedural memory has **0 rows**, so the set has one honest state question that
checks the count; it does not invent procedure questions. Working memory has
**0 stored slots**, so five state questions cover the open session and the slot
count. Three date questions also carry a state key (the latest record time, the day
span and the busiest day), so nine questions are scored against the live store
and 141 measure record retrieval. The 141 questions use 57 distinct records: 34
semantic and 23 episodic.

The 49 records written on 2026-12-06 have no vector under the active name. They
stay keyword-only for S1 by decision. S2 re-embedded all 49 on the same
snapshot on 2026-12-12; all had text, and `S0-SEM-038` closed 1→0. S3 then
wrote all 222 BGE vectors into the live store; the live BGE path verifies
141/141 @20. The 49 still have no active **hash** vector, and the live app's
default embedder is now BGE on the v2 path; the old hash arm is not the live path. The S1 BGE index covers the 173 records that
have an active vector, the same coverage as the S0 hash channel. The one S1
failure is in the 49.

## How the labels were checked

`validate_questions()` reads the store and fails when:

- a gold record id does not exist or is tombstoned;
- the answer is not in any gold record;
- `required_record_ids` is not a subset of the gold ids;
- a multi-hop question has fewer than two required records;
- a state answer does not match the store.

Nothing is scored until that check passes.

## Run it

S0, the accepted baseline, uses the legacy fusion. The current code default is
safe, so ask for the legacy path explicitly:

```powershell
.\.venv\Scripts\python.exe scripts\eval_memory.py --validate
.\.venv\Scripts\python.exe scripts\eval_memory.py --run --fusion legacy
```

S1 needs the Python 3.12 environment on E:, the cached model, and no torch. The
script forces every cache and temp path to E: before FastEmbed imports:

```powershell
E:\BubbaAIv2-s1-venv\Scripts\python.exe scripts\eval_memory_s1.py
```

The S0 run writes `results_s0.json`. The S1 run writes `results_s1.json` with
the S0 summary, the safe hash arm, the safe BGE arm, the legacy check and the
embedder env map. The primary numbers are `recall_at_5` and `recall_at_20`: the
share of questions with at least one gold record in the top 5 or top 20.
`strict_all_at_5` and `strict_all_at_20` require every required record and are
the honest number for multi-hop. `mrr_at_20` counts a question with no relevant
record as zero and divides by every retrieval question. Latency is measured
around `Retriever.search()` with `limit=20`, after one warm-up query, and
reported as mean, p50, p95 and max.

## The three columns

Same 141 retrieval questions, same snapshot. The S1 legacy check reproduces the
S0 table exactly: all five metric differences are zero, all 150 question ids
match and the snapshot matches.

| Arm | Recall@5 | Recall@20 | Strict@20 | MRR@20 | Mean ms | P95 ms | Max ms | Failed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S0 legacy, hash vector | 12.06% | 31.21% | 30.50% | 0.1254 | 4.23 | 5.39 | 16.45 | 97 |
| S1 safe, hash vector | 97.16% | 99.29% | 97.16% | 0.8154 | 4.09 | 5.15 | 12.22 | 1 |
| S1 safe, BGE small | 97.16% | 99.29% | 97.16% | 0.8365 | 11.70 | 15.84 | 76.90 | 1 |

The fusion fix is the large gain and has no measured latency cost. The BGE adds
0.0211 MRR and no recall on this set. The one failure is `S0-SEM-038`; its gold
is a semantic record in the 49 without an active vector, so the BGE index cannot
see it. The 3 multi-hop strict misses are `S0-MH-001`, `S0-MH-004` and
`S0-MH-008`; the graph channel is S5.

S2 re-ran the same 141 questions with a 222-record BGE index. The 49 add the
semantic facts: safe BGE 222 is **99.29% @5, 100% @20, 97.87% strict, 0.8853
MRR, 0 failed**, against 97.16/99.29/97.16/0.8365/1 for the 173-record S1 index.
`S0-SEM-038` is rank 1 fused and rank 1 vector. At S2 close the live store was
unchanged; S3 wrote the 222 BGE rows and S4 moved the store to v2. The 49 are
embedded only in the S2 snapshot.

## S2: the 49, the paraphrase set and the reranker

S2 uses the same snapshot (`b64c7541…`) and a copy. It embeds all 222 active
records in memory; all 49 old records had text. S2 itself writes no vector; S3
later writes the 222 BGE rows to the live store. The command is:

```powershell
E:\BubbaAIv2-s1-venv\Scripts\python.exe scripts\eval_memory_s2.py
```

It writes `results_s2.json`.

`questions_paraphrase.jsonl` has 40 questions and 40 distinct old-only targets
(38 semantic, 2 episodic). Every question has no shared content word or 4-gram
with its target and no record identifier; the answer is in the target. The
store-word and paraphrase sets are kept separate; no number is averaged across
them.

| Arm | Store R@5 | Store R@20 | Store MRR | Para R@5 | Para R@20 | Para MRR |
|---|---:|---:|---:|---:|---:|---:|
| Keyword only (lexical) | 97.87% | 99.29% | 0.8571 | 0.00% | 15.00% | 0.0120 |
| Vector only, hash | 12.06% | 12.06% | 0.1170 | 0.00% | 0.00% | 0.0000 |
| Vector only, BGE 222 | 97.16% | 100.00% | 0.8731 | **42.50%** | **77.50%** | **0.3343** |
| Fused safe, hash | 97.16% | 99.29% | 0.8154 | 0.00% | 15.00% | 0.0104 |
| Fused safe, BGE 173 | 97.16% | 99.29% | 0.8365 | — | — | — |
| Fused safe, BGE 222 | 99.29% | 100.00% | 0.8853 | 27.50% | 35.00% | 0.2363 |
| BGE 222 + reranker | 100.00% | 100.00% | 0.9230 | 20.00% | 35.00% | 0.1692 |

The paraphrase set is the honest test of meaning search. The BGE vector channel
finds 31/40 at 20; the keyword-first fused path finds 14/40. It protects 625
lexical-only slots across the 40 questions and pushes out 17 of the 31 vector
hits. The keyword-only rule itself passes (0 lost); the broader lexical-hit
survival is 37/40 because 3 dual hits (`P2-023`, `P2-025`, `P2-028`) are not
protected. The real embedder earns its time; the fusion rule is the bottleneck
on this set. The rule is unchanged; a conditional rule is a decision for
mrbubba, not a change made here.

The reranker is `Xenova/ms-marco-MiniLM-L-6-v2` on FastEmbed/ONNX, no torch,
Apache-2.0, 91,753,946 bytes. It reorders the fused top 20 and drops no id. It
raises store-word recall@5 by 0.71 points and MRR by 0.0377, but lowers
paraphrase recall@5 by 7.5 points and MRR by 0.0671. Its mean is 1039 ms
(store) and 990 ms (paraphrase), p95 1706/1539 ms, against limits of 170/250.
It peaks at about 5.1 GB in the batch-1 run (6.3 GB in the first batch-20 run).
**It is not shipped.** It cannot recover the 17 vector
hits the fusion drops because they are not in its input. The longest document in
the Review probe was 2,675 words; the 512-token model truncates it, so a chunked
reranker is a later experiment. The recorded run uses batch 1; batch 20 was the
first run and inflated the latency. S1 has no paraphrase baseline; the
`not_worse_than_s1` gate is store-word only.

`--validate --run` now opens and deletes one snapshot; the output carries
`question_set`, `source` and `fusion`. The regression test counts one
`snapshot_store` call.

The full S2 note is `vault/30 Memory/S2 Paraphrase and Reranker 2026-12-12.md`.

## S3: conditional, live write and expansion

S3 runs the conditional merge on the same snapshot, then writes the BGE index
to the live store, then measures one expansion arm on the 40 paraphrases. The
command is:

```powershell
E:\BubbaAIv2-s1-venv\Scripts\python.exe scripts/eval_memory_s3.py
```

It writes `results_s3.json`. The live write is a separate guarded command:

```powershell
E:\BubbaAIv2-s1-venv\Scripts\python.exe scripts/reembed_live_bge.py --apply --backup <verified store backup>
```

It writes `results_s3_live.json`. The backup is
`E:/BubbaAIv2-backups/slot-1/live-store/20261212-041455` (integrity `ok`, 222
records, 222 vector rows); the workspace slot-1 copy is 296 files, 0.01 GB, with
verified `bubba-main.bundle` at `c9ae943` and `release-clean.bundle` at
`49ca8b6`.

| Arm | Store R@5 | Store R@20 | Store MRR | Para R@5 | Para R@20 | Para MRR |
|---|---:|---:|---:|---:|---:|---:|
| Fused safe, hash | 97.16% | 99.29% | 0.8154 | 0.00% | 15.00% | 0.0104 |
| Conditional, hash | 97.16% | 99.29% | 0.8154 | 0.00% | 2.50% | 0.0023 |
| Fused safe, BGE 222 | 99.29% | 100.00% | 0.8853 | 27.50% | 35.00% | 0.2363 |
| **Conditional, BGE 222** | **99.29%** | **100.00%** | **0.8853** | **37.50%** | **70.00%** | **0.3140** |
| BGE 222 + reranker | 100.00% | 100.00% | 0.9230 | 20.00% | 35.00% | 0.1692 |

Confidence is the top keyword hit's coverage of the query's content words; the
threshold is **1/6**, the lowest store-word coverage. Store: 141 confident, 0
weak. Paraphrase: 9 confident, 31 weak. The confident branch keeps the safe top
20 and appends vector top-20 hits; the weak branch lets the vector list lead;
both return the union. The BGE conditional met both gates at S3. S4 replaced it
with **vector-first** after that arm tied store R@20 at 100% and raised paraphrase
R@20 to 77.5% against conditional's 70%; the hash conditional was worse on
paraphrases (2.5% against 15%). Keyword-only top 20: store 0 lost;
paraphrase 71 lost, all still in the 40-item union.

The live write, from the recorded run:

- Before DB `4756dcb5f13d38ca717534fcf1d15924aff539fdaba95239bcf30ec271644d1f`;
  WAL `47e12a5c65c6c32e120e6755c8e654b3cd0b3f84f6abff47f52adfa87a468137`.
- After DB `304bcb169daa33ab845e29ee2b1edbb57c19f502899d457d6ef9be7ce2c1e4a9`;
  WAL absent. 222 BGE rows, 340,992 bytes; BGE missing 0; hash missing old 49.
- Live BGE: **99.29% @5, 100% @20, 97.87% strict, 0.8853 MRR, 0 failed**;
  `S0-SEM-038` rank 1 fused and vector.

The expansion is PRF, not an LLM rewrite: the BGE vector top 20 seeds two
variants, and the original and both variants are merged by best rank. Baseline
**42.50/77.50/0.3343** (mean 10.64 ms, p95 26.32 ms); expanded
**35.00/77.50/0.3174** (mean 35.20 ms, p95 70.99 ms); peak VRAM **0 MB**. It
does not pay and is not adopted. No larger embedder is on disk; none was
downloaded.

The reranker is out for good: store +0.71 R@5/+0.0377 MRR, paraphrase −7.5
R@5/−0.0671 MRR, 1039/1706 ms store and 990/1539 ms paraphrase against 170/250,
5.1 GB peak, 512-token window. Do not rerun it.

The full S3 note is
`vault/30 Memory/S3 Conditional Fusion, Live 49 and Expansion 2026-12-12.md`.

## What the arms measure

The ranked search (`bubba/cognition/memory/retrieval.py`) has two fusion paths:

- `safe` is the default. A record's RRF term is the best of its two channel
  ranks, not the sum. Every record in the lexical top `limit` that is not in the
  vector top `limit` is protected into the final top `limit`. This is the rule
  that a keyword-only hit cannot be hidden by a weak dual hit. A vector-only
  record can still enter by score; it is not protected.
- `legacy` is the S0 sum. It exists to reproduce the accepted baseline. It is
  not the production default.

The absolute two-channel rule is not enforced. A symmetric trial on
2026-12-12 protected the vector-only top 20 as well and scored 94.33% at 20
with the hash vector and 90.78% with BGE, against 99.29% for both keyword-only
arms. The vector top 20 is mostly noise, and the 20/20 case cannot hold 40
records in 20 slots. The final result file is the keyword-only run; the trial
is recorded in the S1 log. Keyword-first is accepted: 99.29% against 94.33% (hash) and 90.78% (BGE) for the symmetric trial. The symmetric rule is not built; the S1 note has the measured cost.

The S0 arm used the active `hashing-1024-v3` vector shard. The S1 BGE arm uses
`BAAI/bge-small-en-v1.5` (384 dimensions) through FastEmbed and ONNX Runtime,
with 173 records. The checkpoint is `Qdrant/bge-small-en-v1.5-onnx-Q`. The model
cache is `E:/BubbaAIv2-cache/fastembed` (64.07 MB); the S1 environment is
`E:/BubbaAIv2-s1-venv`. The 49 old records stay keyword-only on the hash arm.
The BGE model is now the **live** embedder, with 222 v2 rows; the old hash arm
still has 222 rows. `configs/memory.json` selects BGE and `vector_first`.

S4 is the live proof: the 222-record v2 index gives **1.000 store R@20**
and `S0-SEM-038` rank 1; the vector-first arm gives **0.775 paraphrase R@20**
against **0.700** conditional. The store is writable; the live proof wrote an
id/source record, found it as the top hit through both arms, refused an
unconfirmed forget, and compacted the shard back to 222. The old one-add
capacity numbers are withdrawn; the corrected 50-add table is in
[[S5 Real Content Memory 2026-12-12]] and `real_capacity.json`.
The full tables and the serving dependency are in [[S4 Live Writable Store 2026-12-12]].

The graph channel adds up to six items to an evidence pack after the ranking; it
is not a ranked record list, so it is not part of S0 or S1 and is measured in
S5.

## Tests

`tests/test_memory_eval.py` covers the labels, the metrics, the read-only
snapshot, the vector read path, the privacy rule and a short end-to-end run.
`tests/test_memory_fusion.py` covers the safe rule: a keyword-only top-20 hit
survives, a 20/20 dual hit cannot beat a lexical rank 1, a vector-only hit can
enter, a channel filter does not borrow the vector channel, and the legacy path
drops the keyword-only hit.

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_memory_eval.py tests\test_memory_fusion.py --basetemp=E:\BubbaAIv2\.cache\pytest-tmp -q
```

`24 passed` in the eval/fusion pair (16 S0/eval, 8 fusion); S3 adds 5. The S1 tests need the S1 environment and the cached
model:

```powershell
E:\BubbaAIv2-s1-venv\Scripts\python.exe -m pytest tests\test_memory_s1.py --basetemp=E:\BubbaAIv2\.cache\pytest-s1 -q
```

`4 passed` on 2026-12-12; the 173-record index test takes most of the 43 s. The
S2 tests need the same S1 environment and the cached BGE and reranker models:

```powershell
E:\BubbaAIv2-s1-venv\Scripts\python.exe -m pytest tests\test_memory_s2.py --basetemp=E:\BubbaAIv2\.cache\pytest-s2 -q
```

`8 passed in 60.68 s` on 2026-12-12 after the current repin (228 total / 224 active, schema 4, 51 active old-only, 224-record index); the dated pin is in the S2 note. The S3 tests:

```powershell
.\\.venv\\Scripts\\python.exe -m pytest tests\\test_memory_s3.py --basetemp=E:\\BubbaAIv2\\.cache\\pytest-s3 -q
```

`5 passed` in 0.65 s on 2026-12-12. The S2-close mixed session was `30 passed` in 103.71 s
(19 eval/fusion + 4 S1 + 7 S2); with S3 the pieces are 24 + 4 + 8 = 36, but the
mixed session was not rerun. The current scoped memory suite (7 files, no S1,
S2, S3 or rows) is **81 passed** in 30.09 s; it includes the 24 eval/fusion tests,
the procedure migration test and the 7 writable/confirmation tests. The procedure
file is **7 passed**; the rebuilt-store file is **3 passed**; readiness is **2
passed**; those three files are **12 passed in 30.91 s**. The seventh procedure test caught an id-only erase that left the
superseded row behind. The graph suite was
`14 passed` in 10.49 s; the site path guard was `2 passed` in 0.42 s after the
live script stopped hard-coding its cache drive. `test_memory_rows.py` needs
`pyarrow`, which the S0 environment does not have. The full project suite was
not rerun in the S0-S7 passes. A broad `pytest -k memory` in the S0 venv collects
unrelated torch modules and stops on `ModuleNotFoundError: torch`; use the scoped
command.

## The embedder cost

- Model/download: 64.07 MB, 384 dimensions, cached on E:.
- Load: 0.71 s from the cache.
- One-time document embedding: 173 records in 29.72 s, about 5.82 a second.
  S2 embedded 222 records in 46.0 s on the same machine, under load.
- Query embedding: 7.23 ms mean, 10.20 ms p95, 17.30 ms max.
- Retrieval with BGE: 11.70 ms mean, 15.84 ms p95, 76.90 ms max versus
  4.09/5.15/12.22 with the safe hash arm. S2's 222-record arm measured
  17.39/42.80 ms on the store-word set and 10.00/12.74 ms on the paraphrase
  set; the machine was under load, and the 173 arm was slower than the 222 arm
  in that run, so index size is not the explanation. Both are under the
  170/250 ms limit without the reranker.
- The index is 265,728 bytes in memory; no shard is written to the store.

The first S1 run inherited `TMP`/`TEMP` on C: and `HF_HOME` on the old
`E:/BubbaAI/.hf-cache`. The Review agent caught it; the code now assigns every
cache and temp path to E:, refuses a non-E:/F: path, and the recorded run was
rerun. The result's `embedder.env` map is all E:. The C: files were transient
temp files, not model caches.

The full explanation is in `vault/30 Memory/S1 Fusion and Embedder 2026-12-12.md`.
