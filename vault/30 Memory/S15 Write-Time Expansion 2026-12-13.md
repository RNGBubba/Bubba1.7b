---
title: S15 Write-Time Expansion 2026-12-13
tags: [memory, retrieval, lexical, expansion, field-weight, s15, null]
status: done
updated: 2026-12-13
---

# S15 Write-Time Expansion

S15 asked whether the stored words can close the different-words gap without a new embedder. It cannot, under the current `vector_first` ranking. A rule-based write-time expansion did not lift the current top 20, and every field-weighted cell that changed the ranking lost at least one same-words answer.

The result is a null, not a failed build. The gap remains in the question wording; more storage text of this kind is not the next lever.

## 1. Gate and setup

The test used copies of `real-store/store` and the frozen 100-question set `real_questions_frozen_2026-12-12_100.json`: 50 same-words and 50 different-words questions, 6,103 records. The source database SHA-256 was `b887be6d…`, the same as the S14 backup. The live store was never opened for writing, and the embedder was not changed.

The gate was fixed before the run:

- different-words R@5 must rise above **0.52**;
- same-words R@5 must not fall below **0.88**;
- same-words R@20 must not fall below **0.96**;
- different-words R@20 must not fall below **0.64**;
- no same-words question may be lost at R@5 or R@20, even if another is gained;
- search must stay at **150 ms median / 250 ms p95** or better.

The expansion rule is `bubba/cognition/memory/expansion.py`. It uses no model, network or outside dictionary:

- the existing `[source: path | heading: heading]` line is split: the path goes to a **zero-weight column**, and only the heading text is the **heading** field;
- the existing text after that line is the **body** field;
- the **phrases** field gets only new strings derived from the record: repeated content n-grams, capitalized phrases, hyphen/space variants, parenthetical acronym expansions, and simple stem/plural variants.

The parenthetical acronym rule found **0** usable additions. A record that defines an acronym already carries its expansion, so the honest per-record rule has nothing new to add. This is a real limit of the rule, not a hidden model failure.

## 2. Three diagnostics

Three rankings were measured because the current `vector_first` rule fills its top 20 from the unchanged BGE list. A lexical change cannot enter that list. The diagnostics show what the storage change can and cannot do.

| Diagnostic | Same R@5 / R@20 | Different R@5 / R@20 | Search median / p95 |
|---|---:|---:|---:|
| Current `vector_first` control | **0.88 / 0.96** | **0.52 / 0.64** | 43.0 / 91.1 ms |
| `safe` hybrid control | 0.82 / 0.94 | 0.66 / 0.72 | 41.3 / 54.2 ms |
| Lexical-only control | 0.80 / 0.92 | 0.54 / 0.68 | 19.8 / 24.0 ms |

Only the current `vector_first` control keeps same-words at 0.88/0.96. The `safe` control already trades same-words for different-words (0.82/0.94 against 0.66/0.72) before any expansion is added. The lexical-only control also starts below the current answer set. So no cell in those two diagnostics can pass the same-words gate without first winning back answers the fusion itself loses.

Every grid cell below is compared with the **current vector-first control**, not with its diagnostic's starting point.

## 3. The grid

`H`, `P`, `B` are the heading, phrase and body weights. `X` is the both-match boost: the score is multiplied when a query term matches the heading or phrases **and** another part of the query matches the body. Both checks use exact FTS5 matches on the same Porter tokens as the score, and the source path can never earn a heading match. `Changed` is the count of the 100 top-20 sets that differ from the current control. `Lost 5/20` is the number of same-words questions lost at R@5 and R@20. The complete top-20 lists and the lost question ids are in `data/eval/memory/write_expansion_grid.json`.

### Current `vector_first`

All 14 cells are identical to the control. The BGE top 20 fills the list before the lexical channel is appended, so no lexical expansion can change it.

| Cell | Same R@5 / R@20 | Different R@5 / R@20 | Changed | Lost 5/20 | Median / p95 |
|---|---:|---:|---:|---:|---:|
| control H1 P0 B1 | 0.88 / 0.96 | 0.52 / 0.64 | 0 | 0 / 0 | 78.0 / 125.0 ms |
| control H1 P1 B1 | 0.88 / 0.96 | 0.52 / 0.64 | 0 | 0 / 0 | 73.3 / 102.8 ms |
| control H2 P1 B1 | 0.88 / 0.96 | 0.52 / 0.64 | 0 | 0 / 0 | 91.0 / 158.3 ms |
| control H1 P2 B1 | 0.88 / 0.96 | 0.52 / 0.64 | 0 | 0 / 0 | 69.5 / 86.2 ms |
| control H2 P2 B1 | 0.88 / 0.96 | 0.52 / 0.64 | 0 | 0 / 0 | 83.6 / 128.4 ms |
| control H2 P1 B1 X1.25 | 0.88 / 0.96 | 0.52 / 0.64 | 0 | 0 / 0 | 71.5 / 104.7 ms |
| control H1 P1 B1 X1.25 | 0.88 / 0.96 | 0.52 / 0.64 | 0 | 0 / 0 | 79.7 / 142.7 ms |
| expanded H1 P0 B1 | 0.88 / 0.96 | 0.52 / 0.64 | 0 | 0 / 0 | 94.4 / 154.4 ms |
| expanded H1 P1 B1 | 0.88 / 0.96 | 0.52 / 0.64 | 0 | 0 / 0 | 95.8 / 154.3 ms |
| expanded H2 P1 B1 | 0.88 / 0.96 | 0.52 / 0.64 | 0 | 0 / 0 | 84.6 / 149.0 ms |
| expanded H1 P2 B1 | 0.88 / 0.96 | 0.52 / 0.64 | 0 | 0 / 0 | 100.7 / 140.5 ms |
| expanded H2 P2 B1 | 0.88 / 0.96 | 0.52 / 0.64 | 0 | 0 / 0 | 86.2 / 158.6 ms |
| expanded H2 P1 B1 X1.25 | 0.88 / 0.96 | 0.52 / 0.64 | 0 | 0 / 0 | 82.6 / 118.8 ms |
| expanded H1 P1 B1 X1.25 | 0.88 / 0.96 | 0.52 / 0.64 | 0 | 0 / 0 | 87.1 / 125.2 ms |

### `safe` hybrid

Every cell changed the top 20 because `safe` protects the lexical top 20 and fuses it differently. None passed: every cell lost at least one same-words question, and every cell also starts below the current same-words average.

| Cell | Same R@5 / R@20 | Different R@5 / R@20 | Changed | Lost 5/20 | Median / p95 |
|---|---:|---:|---:|---:|---:|
| control H1 P0 B1 | 0.82 / 0.94 | 0.60 / 0.72 | 100 | 5 / 2 | 106.6 / 188.1 ms |
| control H1 P1 B1 | 0.82 / 0.94 | 0.60 / 0.72 | 100 | 5 / 2 | 78.0 / 136.4 ms |
| control H2 P1 B1 | 0.86 / 0.94 | 0.62 / 0.72 | 100 | 4 / 2 | 84.0 / 134.3 ms |
| control H1 P2 B1 | 0.82 / 0.94 | 0.60 / 0.72 | 100 | 5 / 2 | 76.8 / 118.1 ms |
| control H2 P2 B1 | 0.86 / 0.94 | 0.62 / 0.72 | 100 | 4 / 2 | 83.8 / 134.6 ms |
| control H2 P1 B1 X1.25 | 0.86 / 0.94 | 0.64 / 0.72 | 100 | 4 / 3 | 70.5 / 120.1 ms |
| control H1 P1 B1 X1.25 | 0.80 / 0.96 | **0.68 / 0.76** | 100 | 6 / 2 | 71.7 / 99.1 ms |
| expanded H1 P0 B1 | 0.80 / 0.92 | 0.60 / 0.70 | 100 | 6 / 3 | 105.8 / 161.5 ms |
| expanded H1 P1 B1 | 0.78 / 0.90 | 0.60 / 0.76 | 100 | 7 / 4 | 101.4 / 162.5 ms |
| expanded H2 P1 B1 | 0.84 / 0.92 | 0.64 / 0.76 | 100 | 5 / 3 | 100.4 / 159.9 ms |
| expanded H1 P2 B1 | 0.78 / 0.90 | 0.58 / 0.74 | 100 | 7 / 4 | 101.8 / 137.5 ms |
| expanded H2 P2 B1 | 0.82 / 0.90 | **0.66 / 0.74** | 100 | 6 / 4 | 101.2 / 146.9 ms |
| expanded H2 P1 B1 X1.25 | 0.84 / 0.92 | 0.64 / 0.76 | 100 | 5 / 3 | 85.2 / 139.6 ms |
| expanded H1 P1 B1 X1.25 | 0.78 / 0.90 | 0.60 / 0.76 | 100 | 7 / 4 | 85.6 / 147.7 ms |

The highest different-words cell was `control H1 P1 B1 X1.25`: same **0.80 / 0.96**, different **0.68 / 0.76**. It lost `real-same-02`, `real-same-08`, `real-same-11`, `real-same-17`, `real-same-33` and `real-same-48` at R@5, and `real-same-08` and `real-same-48` at R@20. Its same R@20 average stays at 0.96 only because it gains `real-same-15` and `real-same-42` while losing the other two; the strict rule counts that as a loss.

The strongest expanded `safe` cell was `expanded H2 P2 B1`: same **0.82 / 0.90**, different **0.66 / 0.74**. It lost six same-words questions at R@5 (`real-same-02`, `08`, `11`, `17`, `33`, `48`) and four at R@20 (`real-same-08`, `11`, `44`, `48`). It is a useful diagnostic, not an adopted change.

### Lexical-only

The lexical-only grid uses no BGE call and the candidate three-field table only. That table splits the source path out and scores heading and body separately, so even its `control H1 P0 B1` row is not the production lexical channel; it is the same candidate table without generated phrases. Every cell is far below the current same-words result.

| Cell | Same R@5 / R@20 | Different R@5 / R@20 | Changed | Lost 5/20 | Median / p95 |
|---|---:|---:|---:|---:|---:|
| control H1 P0 B1 | 0.72 / 0.90 | 0.48 / 0.68 | 100 | 11 / 4 | 47.6 / 58.0 ms |
| control H1 P1 B1 | 0.72 / 0.90 | 0.48 / 0.68 | 100 | 11 / 4 | 46.9 / 59.9 ms |
| control H2 P1 B1 | 0.82 / 0.92 | 0.54 / 0.70 | 100 | 7 / 3 | 44.8 / 53.6 ms |
| control H1 P2 B1 | 0.72 / 0.90 | 0.48 / 0.68 | 100 | 11 / 4 | 45.3 / 56.1 ms |
| control H2 P2 B1 | 0.82 / 0.92 | 0.54 / 0.70 | 100 | 7 / 3 | 45.0 / 54.5 ms |
| control H2 P1 B1 X1.25 | 0.82 / 0.92 | 0.54 / 0.70 | 100 | 7 / 4 | 46.5 / 58.5 ms |
| control H1 P1 B1 X1.25 | 0.78 / 0.94 | 0.54 / 0.72 | 100 | 9 / 3 | 45.6 / 56.1 ms |
| expanded H1 P0 B1 | 0.72 / 0.90 | 0.52 / 0.68 | 100 | 11 / 4 | 52.0 / 64.7 ms |
| expanded H1 P1 B1 | 0.70 / 0.88 | 0.50 / 0.72 | 100 | 11 / 5 | 50.7 / 62.2 ms |
| expanded H2 P1 B1 | 0.78 / 0.92 | 0.50 / 0.72 | 100 | 8 / 3 | 55.1 / 68.0 ms |
| expanded H1 P2 B1 | 0.70 / 0.88 | 0.54 / 0.70 | 100 | 11 / 5 | 51.3 / 64.9 ms |
| expanded H2 P2 B1 | 0.76 / 0.90 | 0.54 / 0.68 | 100 | 9 / 4 | 53.0 / 66.6 ms |
| expanded H2 P1 B1 X1.25 | 0.80 / 0.92 | 0.50 / 0.72 | 100 | 7 / 3 | 50.9 / 66.3 ms |
| expanded H1 P1 B1 X1.25 | 0.70 / 0.88 | 0.50 / 0.72 | 100 | 11 / 5 | 59.5 / 73.9 ms |

All 42 cells are under **150 ms median** and **250 ms p95**; the slowest cell was 106.6 / 188.1 ms. Latency is not the rejection reason.

## 4. Decision and finding

**No write-time expansion is adopted. The live store and its BGE index are unchanged.**

The exact rule also tells the stronger finding: **more words of this kind cannot change the current `vector_first` answer set.** The lexical channel is appended after the vector top 20, and the vector list is full. The only cells that raised different-words recall did so by changing the fusion or the field weights, and every one of them lost same-words questions. The best different-words cell lost six; the best expanded cell lost six. Under the rule that one lost same-words answer is a loss, every cell is rejected.

The remaining gap is in the questions' vocabulary against the records' vocabulary. A storage expansion with this fixed rule does not bridge it. Before spending more on stored text, the next experiment should change the question side or the ranking contract, not add more variants of the same words.

## 5. Cost if a later rule wins

These are measured on the copies; no migration was run.

| Cost | Measurement |
|---|---:|
| Expansion rule, all 6,103 records | 1.908 s |
| Expansion rule per record | 0.313 ms |
| Candidate FTS table build, expanded store | 1.708 s |
| Added phrase text | 756,529 bytes |
| Database growth, control to expanded | 1,187,840 bytes |
| Store growth, control to expanded | 1,187,840 bytes |
| Records with a non-empty phrase field | 6,098 / 6,103 |
| Derived key phrases | 5,548 |
| Derived stem/plural variants | 90,750 |
| Acronym expansions | 0 |

If a later rule qualifies, a write would pay the expansion rule plus one extra FTS field insert. The measured rule cost is about **0.31 ms per record**; the table build was about **0.28 ms per record**. The full serving write was not measured because there is no adopted change. A one-time lexical reindex would add the 1.71 s table build and about 1.19 MB to this store. The BGE vectors would not be re-embedded for this field-only change.

## 6. Tests and the pyarrow block

`tests/test_memory_expansion.py`: **4 passed**. It checks the existing heading/body split, deterministic output, no invented words, a record without a source header, and the per-record acronym limit.

`tests/test_memory_rows.py` is blocked by a missing optional dependency, not by a code defect. `pyarrow` is absent from the S1 test venv (Python 3.12) and from the root `.venv` (Python 3.15). The exact pinned package is **`pyarrow==26.0.1`**, from `TrainWebsite/requirements.txt`; the root `pyproject.toml` asks for `pyarrow>=15` in the optional `data` and `site` groups. The test is not blocked everywhere: an environment that installs the pinned TrainWebsite requirements has it. To unblock this test environment once:

```text
pip install pyarrow==26.0.1
```

The public-tree CI guard installs only pytest and does not run this file.

## 7. Evidence

| File | Contents |
|---|---|
| `data/eval/memory/write_expansion_grid.json` | All 42 cells, all top-20 lists, lost ids, latency and disk |
| `scripts/measure_write_expansion.py` | Reproducible copy-only harness |
| `bubba/cognition/memory/expansion.py` | Deterministic expansion rule |
| `tests/test_memory_expansion.py` | Rule tests |

The README was not edited. The live store, `real-store/store`, its BGE shard and `configs/memory-real.json` were not changed.

Linked: [[30 Memory]], [[Retrieval]], [[S14 Embedder Arms 2026-12-13]], [[60 Testing]].
