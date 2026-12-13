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
- The Chat page shows `Next turn uses Project alpha + shared` in its composer line and sends `project_id` in the stream body and the tool stream. The API's non-stream route also forwards it. The server saves `project_id` on the assistant message; the saved answer renders `This turn ran as Project alpha + shared.` Old saved answers have no project field and render `Project: unknown, saved before projects.`; the page never invents a project for them.

## Live proof script

`scripts/prove_project_chat.py` is the one-shot proof for the card. It ran a real model turn on 2026-12-12; the check was free and the proof passed.

```text
E:/BubbaAIv2-s1-venv/Scripts/python.exe scripts/prove_project_chat.py --check
E:/BubbaAIv2-s1-venv/Scripts/python.exe scripts/prove_project_chat.py
```

- It refuses before any write if `llama-server` or a GPU lease is present, or if the site's Serve status says a model is running.
- It snapshots the whole store and verifies the snapshot. It writes one alpha record with an explicit fact and one beta record with an explicit fact, starts the site's own llama.cpp server on the card at context 4096, checks the served `-ngl` value against `configs/serving-llamacpp.json`, asks one short alpha question with `max_tokens=128`, and reads the real saved answer.
- It requires the answer and the saved `project_id` to be alpha, the alpha code to be present and the beta code absent, and serving's used-record ids to contain alpha but not beta. It prints the saved line `This turn ran as Project alpha + shared.`
- It stops the server, deletes its temporary conversation, restores the whole-store snapshot, and fails unless the post-restore counts equal the pre-restore counts and the proof record ids are gone.
- The live run returned `free: true` before it started: no `llama-server`, no lease. It answered `ALPHA-731` from `rec_1771c6bed6346417`, saved `This turn ran as Project alpha + shared.`, used no beta record, stopped the server, deleted the session and restored the store with **0 proof rows**.

## Tests and proof

- `TrainWebsite/tests/test_project_scope.py`: **8 passed**. It covers the refusal of two scopes on both routes, the exact missing-project error, the old route's admin read and limit validation, A/B/shared nodes and edges, counts matching the store, page source including the old-answer marker, `_chat_save` storing the turn project, `_chat_prepare` keeping the turn project, and a corrupt snapshot returning 503 instead of the whole store.
- `TrainWebsite/tests/test_project_chat_proof.py`: **9 passed**. It checks the proof's saved project line, its SSE parse, store-count named rows, a free card, a lease refusal, a `llama-server` refusal, `health=loading` refusal, the GPU-layer config and a clean parent failure when the child times out. No model runs in these tests.
- The project/graph focused group was **33 passed**. A wider touched-file run had **190 passed, 1 skipped, 1 failed** before the final read-error code fix; the failure was `test_train_resume_passes_the_checkpoint_and_step_through_train_create`, an existing timing test that reads a stand-in checkpoint after the trainer has already written it. It does not touch this work.
- Browser, no model: `TrainWebsite/artifacts/project-scope/01-memory-default.png` shows **default**, `Project default + shared`, **227 live records in default + shared**, 41 nodes and 36 edges. `02-memory-shared.png` shows **shared**, `Project shared only`, 0 shared records and `No nodes in shared.` `04-memory-stale-project.png` starts with `bubba.memoryProject=ghost`, resolves to **default**, and still shows **227** live records instead of 0. `05-chat-stale-project.png` shows the Chat header as `next turn project default + shared`, not ghost. `06-chat-turn-project.png` renders a saved answer with `This turn ran as Project alpha + shared.`; that is a page fixture, not a model turn.
- The live composer line with no model is `Memory is off. no model server is running. No project records will be read.` It makes no project claim. `03-chat-project.png` is the earlier proof and is not used for the final wording.
- The live `/api/v2/memory/graph?project_id=default` returned `{'nodes': 41, 'edges': 36, 'records': 227}` and `Project default plus the shared scope.` The live `/api/v2/memory/projects` returned `default: 227`, `shared: 0`.

## Limits

- The real Chat turn used project alpha: it answered `ALPHA-731`, used only `rec_1771c6bed6346417`, and never used the beta record. The saved line was `This turn ran as Project alpha + shared.` The server stopped, the temporary session was deleted, and the store restored with **0 proof rows**.
- The old `web/app.js` Project panel is the old console, not the new site. It now asks for `project_id=default`; it has no project switch.
