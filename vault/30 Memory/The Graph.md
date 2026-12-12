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
- A node has a type, a name, a confidence, a source record and a `project_id`.
- An edge has a relation, a source, a target, a status, a confidence, a validity window and the same `project_id`.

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
- A node identity includes the project: `UNIQUE(project_id, name_key, type)`. The same name and type in two projects are two nodes.
- A graph walk from project A reads A plus `shared`; it never reaches a B node or a B edge. Low-level `graph.node`, `graph.nodes`, `graph.edges`, `graph.edges_page`, `graph.edges_all`, `graph.neighbors`, `graph.traverse`, `graph.degree` and `graph.top_nodes` require `project_id` or an explicit `all_projects=True`; an omitted project raises. The reader always passes the project.

## What is not built

- A drawn graph view for the new site. The old Internals page draws it; the new Memory page has a project-scoped table, not a canvas.
- The vault mirror still exports the whole graph; it is a maintenance view, not a project reader.

## Counts

Measured 2026-12-12: the v2 store was copied from the old working store and has **41 nodes and 36 edges**, the same counts as the old tree. The S9 migration put every node and edge in `default`; the project proof added two same-name nodes in A and B and a two-hop walk from A reached only `Alpha Beacon`, then the live snapshot was restored. See [[S9 Project Memory 2026-12-12]]. S0 read the old graph but did not use the graph channel; the new path has it. [[S0 Baseline 2026-12-12]] has the baseline; [[S4 Live Writable Store 2026-12-12]] has the move.
