# Memory evaluation: S0, S1 and S2

This folder holds the measuring stick for the memory rebuild. It asks questions
of the current store and checks whether retrieval finds the record that carries
the answer. S0 is the accepted baseline. S1 fixes the fusion and measures the
real embedder on the same 150 questions and the same store snapshot. S2
re-embeds the 49 old records on a snapshot, adds 40 no-shared-word paraphrase
questions, and measures a reranker on both sets.

## The store is private

`E:/BubbaAI/store/memory.sqlite3` is mrbubba's private user data. It is read,
never written, and never copied into this repository. The runner makes a
temporary snapshot under `E:/BubbaAIv2-tmp`, folds the write-ahead log into the
copy, reads the copy, and deletes it. The source database and WAL are hashed
before and after the copy, and the run fails if either changed.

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
snapshot on 2026-12-12; all had text, and `S0-SEM-038` closed 1→0. The live
store was not written; the 49 still have no active vector there. The S1 BGE
index covers the 173 records that have an active vector, the same coverage as
the S0 hash channel. The one S1 failure is in the 49.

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
`S0-SEM-038` is rank 1 fused and rank 1 vector. The live store is unchanged; the
49 are embedded only in the snapshot.

## S2: the 49, the paraphrase set and the reranker

S2 uses the same snapshot (`b64c7541…`) and a copy. It embeds all 222 active
records in memory; all 49 old records had text. No vector is written to the live
store. The command is:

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
`E:/BubbaAIv2-s1-venv`. The 49 old records stay keyword-only. The BGE model is
an evaluation path on the old store; the new store has no file yet and no vectors.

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

`19 passed` on 2026-12-12 (15 S0, 4 fusion). The S1 tests need the S1 environment and the cached
model:

```powershell
E:\BubbaAIv2-s1-venv\Scripts\python.exe -m pytest tests\test_memory_s1.py --basetemp=E:\BubbaAIv2\.cache\pytest-s1 -q
```

`4 passed` on 2026-12-12; the 173-record index test takes most of the 43 s. The
S2 tests need the same S1 environment and the cached BGE and reranker models:

```powershell
E:\BubbaAIv2-s1-venv\Scripts\python.exe -m pytest tests\test_memory_s2.py --basetemp=E:\BubbaAIv2\.cache\pytest-s2 -q
```

`7 passed` on 2026-12-12. All four memory suites together: `30 passed` in 103.71 s in one mixed session. The scoped memory suite without S1, S2 and rows was
`80 passed` (the 80 include the 19 eval/fusion tests). The graph suite was
`14 passed` after the plan assertion changed; the site path guard was
`2 passed` after the S1 script removed the fixed drive literal.
`test_memory_rows.py` needs `pyarrow`, which the S0 environment does not have.
The full project suite was not rerun in the S0, S1 or S2 pass. A broad
`pytest -k memory` in the S0 venv collects unrelated torch modules and stops on
`ModuleNotFoundError: torch`; use the scoped command.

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
