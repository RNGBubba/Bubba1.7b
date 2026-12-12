---
title: S9 Project Memory
tags: [memory, projects, isolation, migration, s9]
status: done
updated: 2026-12-12
path: bubba/cognition/memory
---

# S9 Project Memory

Per-project memory is live. Every project-owned row carries a `project_id`; the normal reader sees the turn's project plus the explicit `shared` scope, and nothing else. A graph walk stays in that same scope. A procedure saved in project A never fires in project B. The migration moved every existing live row to `default` without changing row counts or row text.

## 1. The rule

- `default` is the one named project for the existing live store.
- `shared` is the small explicit scope for standing rules and requirements. It reaches every project, and no other project does.
- A lookup in project A reads `project_id IN (A, shared)`. A lookup of `shared` reads only `shared`.
- The reader, lexical index, vector index, graph nodes and edges, facts, contradictions, procedures, GraphRAG and the serving `MemoryReader` pass the project through. Deduplication and graph identity are scoped too, so identical text in A and B stays two records and two nodes.
- A live correction keeps the old record's project. Duplicate detection only pairs records in one project, `merge` refuses a cross-project pair, and the consolidation graph, working promotion and session summaries use the record or session project.
- Nothing is stored without a project id. The public defaults stay `default` so existing callers keep working; a missing project is not a shared fallback.

The project columns are in `bubba/cognition/memory/schema.sql`; the helpers are `DEFAULT_PROJECT`, `SHARED_PROJECT`, `clean_project_id` and `visible_projects` in `bubba/cognition/memory/config.py`.

## 2. Schema 4 and the live migration

`SCHEMA_VERSION` is **4**. Migration 3 adds `project_id` to `memory_record`, `assertion`, `contradiction`, `graph_node`, `graph_edge` and `procedure`, rebuilds `graph_node` from `UNIQUE(name_key, type)` to `UNIQUE(project_id, name_key, type)`, and creates the project indexes. Migration 4 makes the live open-edge unique key `(project_id, src, dst, relation)`, matching `schema.sql`. Both use individual statements, not `executescript`, so a migration stays in one transaction.

The backup was made first with the SQLite backup API and verified: `E:/BubbaAIv2/backups/20261212-143854`, integrity `ok`, no stray WAL. The migration command was:

```bat
E:\BubbaAIv2-s1-venv\Scripts\python.exe scripts\migrate_projects.py --store E:/BubbaAIv2/store --backup E:/BubbaAIv2/backups/20261212-143854
```

Counts before and after are identical:

| Table | Before | After | Project after |
|---|---:|---:|---|
| `memory_record` | 228 | 228 | 228 `default` |
| `assertion` | 39 | 39 | 39 `default` |
| `graph_node` | 41 | 41 | 41 `default` |
| `graph_edge` | 36 | 36 | 36 `default` |
| `procedure` | 1 | 1 | 1 `default` |
| `contradiction` | 0 | 0 | none |
| `raw_blob` | 220 | 220 | — |
| `record_revision` | 233 | 233 | — |
| `vector_entry` | 449 | 449 | — |

The result is `data/eval/memory/project_migration.json`; `changed_counts` is empty and the schema version is 4. The live store remains **224 active records, 228 total, 227 BGE rows and one current procedure**, now schema **4**. The old `E:/BubbaAI/store` fallback was not read, written or deleted.

## 3. Tests

`tests/test_memory_projects.py` was written before the implementation. The first run failed at import with `ImportError: cannot import name 'DEFAULT_PROJECT'`; the run is the fail-first record. The audit then added correction, dedupe, consolidation and shared-alias regression cases. The file now has **16 passed in 11.16 s**. It covers:

- A and B with near-identical text: A's search never returns B's record, and B's never returns A's.
- The graph walk from A reaches A's node and not B's node when both use the same name and relation.
- A's fact is not B's fact.
- A's procedure fires in A and not in B.
- A `shared` record and a `shared` procedure reach both A and B.
- A live correction of an alpha record stays in alpha, and beta cannot read it.
- Duplicate detection cannot pair or merge alpha with beta, even with identical text.
- The consolidation graph writes the assertion's project, not `default`.
- A shared graph alias resolves in alpha and beta.
- The serving `MemoryReader` filters the turn project and includes `shared`.
- A derived associative record keeps the edge's project and does not fall into `default`.
- The migration test builds an old v1-like store, migrates it, keeps table counts, and finds every row in `default`.

The wider scoped memory group without the stale S2 pins is **168 passed in 149.31 s**. That group is `test_memory`, projects, durability, eval, fusion, honesty, index, integrity, lows, procedures, readiness, real-store, S1, S3, writable and graph-temporal.

## 4. The live proof

The proof ran on the migrated live store and then restored it from a verified whole-store snapshot. It wrote a real alpha record, beta record, shared rule, facts, two graph edges with the same node name in each project, and three procedures. The normal reader and the CPU model answered one alpha question. The live counts after restore are the same 228/39/41/36/1; the proof rows after restore are **0**.

| Result | Value |
|---|---|
| Alpha record | `rec_e2823bd51bf6e5ee` (`ALPHA-731`) |
| Beta record | `rec_37f8d3eecbe68ea4` (`BETA-942`) |
| Shared record | `rec_33dff52b3dcf5d5b` |
| A search sees A and shared, not B | pass |
| B search sees B and shared, not A | pass |
| A graph walk names `Alpha Beacon`, not `Beta Beacon` | pass |
| A procedure sees shared, not B's procedure | pass |
| A prompt has `ALPHA-731`, not `BETA-942` | pass |
| CPU answer | **ALPHA-731**, record `rec_e2823bd51bf6e5ee`, no beta code |
| CPU answer time | **16.022 s** |
| Snapshot restored | pass; proof rows 0 |

The answer was produced by LFM3-1.7B-Q4_K_M on the CPU with `-ngl 0` and `--reasoning off`. No model was put on the card. The result is `data/eval/memory/project_turn_proof.json`. The wrapper is `scripts/run_project_proof.py`; it starts the proof in a child, waits for the child to exit, and only then restores, so Windows has no open database handle.

The earlier S8 turn check added **33.0 ms median** to a warm search and **0.903 ms** directly. The **11.045 s CPU answer is the CPU model, not the check**; the check is 0.033 s of that answer time.

## 5. What remains open

- The S2 tests that pin the old 222-record baseline fail against the current 228-row live store (`old_only` is 54, not 49; **5 failed / 3 passed**). That is a stale benchmark pin, not a project-isolation failure; the S2 tests are not part of the 16 project tests or the 168 passing scoped group.
- The original five scenarios were written before the implementation and failed first at import with the missing `DEFAULT_PROJECT` name. The later correction, dedupe, consolidation and shared-alias cases were added after the Review agent found the gaps; they are regression tests, not demonstrated fail-first cases.
- Low-level admin reads (`records.list_records`, `graph.node`, `graph.edges`) still accept no project and return the whole store. The normal reader, serving path and `MemoryFabric` procedure reads pass the project; these are maintenance calls.
- The site Memory page is the site owner's and was not edited. The site still reports the old count until that owner updates it.
- Vault mirror export is still a whole-store maintenance view; it does not filter by project. The normal reader and serving path do.
- No push was done. The project work is a local commit.

Linked: [[30 Memory]], [[Store Layout and Honesty]], [[S8 Memory Honesty 2026-12-12]], [[Retrieval]], [[60 Testing]].
