---
title: The Graph
tags: [memory, graph, facts]
status: in progress
updated: 2026-12-12
path: bubba/cognition/memory/graph.py
---

The graph is built from facts only: typed nodes, typed edges and a closed list of both, so an unknown type is refused instead of guessed.

## The shape

- **Nine node types** and **fourteen relations**, a closed list. Source: the project plan. The code enforces its own closed lists in `graph.py`; the exact names are in that file.
- A node has a type, a name, a confidence and a source record.
- An edge has a relation, a source, a target, a status, a confidence and a validity window.

## How a fact becomes an edge

1. The fact is written with a source and a confidence.
2. The subject and object become nodes, or reuse a node with the same type and name.
3. The verb becomes the edge relation. A verb outside the list is refused.
4. The window comes from the fact's true-from and true-until.

## What the graph is for

- **Retrieval**: a two-hop walk from a seed record finds connected evidence that keyword search would miss. See [[Retrieval]].
- **Reading**: the Internals page draws the graph, so a person can see why an answer had the evidence it had.
- **Contradictions**: two facts that cannot both be true are listed as `disputed`, with both sides shown.

## Rules

- No fact, no edge.
- A model's guess never walks.
- An expired edge is kept and shown faded; it is not deleted.
- A typed lookup never crosses types: a node named "Bubba" of type `model` is a different node from one of type `person`.

## What is not built

- A per-project graph. The graph is shared, and `GET /api/chat/graph` says so in one line.
- A graph view for the new site. The old Internals page draws it; the rebuild comes later.

## Counts

Measured 2026-12-12: the v2 store was copied from the old working store and has **41 nodes and 36 edges**, the same counts as the old tree. S0 read the old graph but did not use the graph channel; the new path has it. [[S0 Baseline 2026-12-12]] has the baseline; [[S4 Live Writable Store 2026-12-12]] has the move.
