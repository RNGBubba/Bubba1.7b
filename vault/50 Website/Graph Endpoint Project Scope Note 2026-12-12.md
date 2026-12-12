---
title: Graph Endpoint Project Scope Note 2026-12-12
tags: [website, memory, graph, project, done]
status: done
owner: site
updated: 2026-12-12
---

# Graph endpoint project scope

**Closed 2026-12-12.** Both graph routes now read one project plus `shared`; the Memory page has an explicit project control and the Chat page names the project of the turn. No model ran for this proof.

## Implemented

- `GET /api/v2/memory/graph` and `GET /api/chat/graph` share `TrainWebsite/app/site_graph.py`.
- `project_id` is required. It reads `project_id IN (project, 'shared')`; `project_id=shared` reads only `shared`.
- No project returns **400** with `project_id is required; pass all_projects=true only for an explicit whole-store admin read`.
- `all_projects=true` is the only whole-store read. Both a project and `all_projects=true` returns **400**.
- A scoped response returns `per_project:true`, `project_id`, `shared:true`, and `Project alpha plus the shared scope.`; counts, nodes, edges, degrees, `meta` and the record count use the same scope.
- An explicit admin response returns `per_project:false`, `all_projects:true`, and `All projects (admin view).`
- `limit` is 1 to 500. A snapshot error returns its error; it never falls back to the whole store.
- The Memory page uses the `bubba.memoryProject` localStorage value, default `default`, and shows `Project alpha + shared`, the own-project-plus-shared line, the scoped record count and `No nodes in project alpha or shared.` when empty. The count in the select is not shown twice; the page's record count is the scoped count.
- The Chat page shows `Next turn uses Project alpha + shared` in its composer line and sends `project_id` in the stream body and the tool stream. The API's non-stream route also forwards it. The server saves `project_id` on the assistant message; the saved answer renders `This turn ran as Project alpha + shared.` Old saved answers have no project field and make no claim.

## Tests and proof

- `TrainWebsite/tests/test_project_scope.py`: **8 passed**. It covers the refusal of two scopes on both routes, the exact missing-project error, the old route's admin read and limit validation, A/B/shared nodes and edges, counts matching the store, page source, `_chat_save` storing the turn project, `_chat_prepare` keeping the turn project, and a corrupt snapshot returning 503 instead of the whole store.
- The project/graph focused group was **33 passed**. A wider touched-file run had **190 passed, 1 skipped, 1 failed** before the final read-error code fix; the failure was `test_train_resume_passes_the_checkpoint_and_step_through_train_create`, an existing timing test that reads a stand-in checkpoint after the trainer has already written it. It does not touch this work.
- Browser, no model: `TrainWebsite/artifacts/project-scope/01-memory-default.png` shows **default**, `Project default + shared`, **227 live records in default + shared**, 41 nodes and 36 edges. `02-memory-shared.png` shows **shared**, `Project shared only`, 0 shared records and `No nodes in shared.` `04-memory-stale-project.png` starts with `bubba.memoryProject=ghost`, resolves to **default**, and still shows **227** live records instead of 0. `05-chat-stale-project.png` shows the Chat header as `next turn project default + shared`, not ghost. `06-chat-turn-project.png` renders a saved answer with `This turn ran as Project alpha + shared.`; that is a page fixture, not a model turn.
- The live composer line with no model is `Memory is off. no model server is running. No project records will be read.` It makes no project claim. `03-chat-project.png` is the earlier proof and is not used for the final wording.
- The live `/api/v2/memory/graph?project_id=default` returned `{'nodes': 41, 'edges': 36, 'records': 227}` and `Project default plus the shared scope.` The live `/api/v2/memory/projects` returned `default: 227`, `shared: 0`.

## Limits

- No model ran, so no real Chat turn was sent with a selected project. `_chat_prepare` keeps the project and the page source sends it; the live turn remains unproven in this pass.
- The old `web/app.js` Project panel is the old console, not the new site. It now asks for `project_id=default`; it has no project switch.
