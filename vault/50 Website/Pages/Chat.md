---
title: Chat
tags: [website, page, chat]
status: partial
updated: 2026-12-12
path: TrainWebsite/web/site/pages.js
route: /chat
api: /api/v2
---

# Chat

Chat talks to the local served model. It is live at `/chat`.

## What the page shows

- The saved conversation list, with a new session, rename and delete.
- The model picker from the registry, a system prompt, temperature, max tokens and a memory switch.
- Streaming text, Stop, token rate and usage.
- The context card: prompt tokens, reserved answer tokens and the trim result.
- The canonical `model_id` comparison, not a folder-name comparison.

## Calls

`GET /api/v2/chat/sessions`, `/chat/sessions/{id}`; `POST /chat/sessions`, `/chat/sessions/{id}/stream`; `PATCH` and `DELETE` on a session.

## Tested and seen

- `/chat` returns 200. A session can be created and read with no model.
- The request budget counts prompt plus `max_tokens`: 256,000 max tokens is refused when the prompt makes the total over 256,000; the boundary is tested. The input ceiling is 256,000.
- A send with no running model returns `409 model_not_running` with a plain action, not a fake answer.
- A real llama.cpp answer was seen through the session API on 2026-12-12: one turn, and the answer named Paris. The Chat page itself was not clicked with a live model, and the stream route still chunks a complete answer, not a live SSE stream.

Back to [[50 Website]].

## Open

- Chat cannot answer until a model folder is added and served.
- The memory panel cannot show rows while the store is missing. It says so.
- Feature 51, a real tool loop, is dropped and open. There is no tools toggle that pretends to execute tools.
