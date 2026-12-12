---
title: Graph Endpoint Project Scope Note 2026-12-12
tags: [website, memory, graph, project, open]
status: open
owner: site
updated: 2026-12-12
---

# Graph endpoint project scope

The memory store now carries a project on every graph node and edge. The site does not use it. `GET /api/chat/graph` reads the whole-store snapshot and returns `per_project:false`; the Memory page calls `B.api('/memory/graph')`, which is `GET /api/v2/memory/graph`, and also gets the whole store. No site endpoint or page file was edited.

## Required endpoint behavior

Both graph routes must accept `project_id` and use the same scope rule as the memory reader.

- `project_id` is required. It reads that project plus `shared`, never another project. `project_id=shared` returns only `shared`.
- No project returns **400** with: `project_id is required; pass all_projects=true only for an explicit whole-store admin read`.
- `all_projects=true` is the only whole-store read. It must be explicit. Both `project_id` and `all_projects=true` returns **400**.
- A scoped response returns `per_project:true`, `project_id`, `shared:true`, and a line like `Project alpha plus the shared scope.` The counts, nodes, edges, degrees and `meta` use the same scope.
- An explicit admin response returns `per_project:false`, `all_projects:true`, and the line `All projects (admin view).`
- Keep `limit` at 1 to 500. A snapshot error must not fall back to the whole store.

Response shape stays as today: `{per_project, project_id, shared, all_projects, line, counts, nodes, edges, meta}`.

## Required page behavior

- Use the current turn's project. If there is no project, ask for one before drawing the graph.
- Show `Project alpha + shared` above the graph. Do not show an unlabelled "Graph".
- The empty state says `No nodes in project alpha or shared`.
- A project view must not show a node or edge from another project, even with the same name.
- The all-projects view is visibly labelled `All projects (admin view)` and is never the default.

## Tests

- A and B have the same node name; each route returns only its own node and edge.
- A shared node reaches both.
- No project is 400; both scopes is 400.
- `all_projects=true` returns both and says `per_project:false`.
- The page shows the project label and the project-specific empty state.
