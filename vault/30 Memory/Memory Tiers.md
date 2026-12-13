---
title: Memory Tiers
tags: [memory, tiers]
status: in progress
updated: 2026-12-12
summary: The four memory tiers and their retention rules.
path: bubba/cognition/memory/api.py
---

Memory has four tiers: the turns in the window, the record of what happened, the facts and notes, and the named procedures, and each has one job and one retention rule.

## Working memory

The last 6 turns, the current task and the ids already shown. It lives in the model's context window and is rebuilt each turn. It is not a table.

## Episodic memory

One record per turn, file read, tool result or decision. Append only. Each record has a kind, a title, the text, a source, a time, a project and a confidence. Raw text is stored as a hash-addressed blob, so the same text is stored once.

The record's detail is enough to answer "when did we decide this" and "which file did that come from".

A record now also carries what it is worth: `source_kind` (file, code or tool), `checked_at`, the record's confidence, `check_status` and `changed_since`. A new observation is `unverified` until a trusted source checks it. `verify_record` accepts a file, code path or tool result; a model guess is refused. An unchanged check records the new date without a new version. A changed value creates a dated correction, keeps the old record as `superseded`, and puts `LIVE VALUE` and `MEMORY CHECK` in the current text. Search prefixes an unchecked record with `UNVERIFIED MEMORY`. On the turn path, `MemoryFabric.search` checks each current file/code-backed hit once, under a 50 ms worker deadline and 512 KB cap; a fresh path with no rule, a missing source or a slow check marks it unverified. See [[S8 Memory Honesty 2026-12-12]].

## Semantic memory

Two tables:

- **Notes**: one distilled line, with a source and a confidence.
- **Facts**: subject, verb, object, true-from, true-until, recorded-at, invalidated-at, source and confidence. Facts feed the graph.

Semantic memory is the only tier the graph reads. A note can be edited; a fact can only be closed and replaced.

## Procedural memory

A named procedure has a name, a task, ordered steps, an outcome, a confidence, a source, a last-used time, a use count and a stale mark. A version number and `superseded_by`/`superseded_at` keep the old version with a date. It is built, not planned: on 2026-12-12 the live store has **1 active procedure** (`prc_dc0d3956caa8931c`) and **0 stale** rows.

The writer is `MemoryFabric.save_procedure`. It writes a `procedural` memory record and the procedure row in one transaction. The reader runs in the turn path: `MemoryFabric.search` matches a current procedure by normalized trigger or name, prepends its record, and updates `last_used_at` and `use_count`. In the live proof the served answer named the procedure and all five ordered steps; the procedure record was in the prompt as the first record.

Rules:

- **One current row per normalized name.** Casefold and collapsed whitespace are the normalization. The same name and body returns the same row; a changed body creates version 2 and marks version 1 `superseded` with a date. An outcome change also marks the old row stale.
- **Stale, never current.** A procedure not used for `procedure_stale_days` (90) is marked stale, with `stale_reason`; an outcome change marks the earlier row stale at once. Stale rows are excluded from `current_procedures` and from `search`.
- **Erase needs confirmation.** `erase_procedure(name, confirm=True)` refuses without the exact bool, then removes every version's record, document, lexical rows and BGE vector and writes a tombstone. It uses the same confirmation rule as `forget`.
- **The reader is exact, not semantic.** It matches the normalized trigger or the procedure name. A paraphrase that names neither does not find the procedure; the normal record fallback is separate. This is a known limit, not a silent success.

The live writer proof and the served proof are in [[S6 Procedural Memory 2026-12-12]]. The table is `procedure`; the record kind is `procedural`; the erase proof is in `tests/test_memory_procedures.py`.

## Retention

- A record is never edited in place. A correction is a new record that points at the old one.
- A fact that changes is closed with a date. The erratum stays visible.
- Decay is a weight in ranking, never a delete.
- Evidence packs are an audit trail: the newest 20 are kept, older ones are pruned on a consolidation pass.
- An automatic session with no record activity for 3600 seconds is closed on a pass, so its working memory can be promoted.

## What is not built

- A semantic matcher for procedure triggers. The current reader is by name or exact normalized trigger.
- A background stale scheduler. Staleness is applied by `expire_stale_procedures` on the read/search path; the age threshold is stored in both memory configs.
- The site graph is a project-scoped table view now, not a drawn canvas. `/api/v2/memory/graph` and `/api/chat/graph` return one project plus `shared`; the Memory page chooses the project and the Chat page names it. See [[Graph Endpoint Project Scope Note 2026-12-12]].
