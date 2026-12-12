---
title: Chat
tags: [website, page, chat, tools]
status: live
updated: 2026-12-12
path: TrainWebsite/web/site/pages.js
route: /chat
api: /api/v2
---

# Chat

Chat talks to the local served model. It is live at `/chat`.

## What the page shows

- The saved conversation list, with a new session, rename and delete.
- The engine line: the running model, the proxy port, and for llama.cpp the server pid and context. This is read from `/serve/status`, the same source as the Serve card.
- A composer with temperature, max tokens and a disabled memory switch (the memory store is missing).
- Streaming text and Stop. The token rate and usage are not shown.
- The request line: the 256,000-token rule; above the limit the site refuses with the numbers.
- **Tools**, on by default for llama.cpp: one switch, the state note, and the tool folder as an editable path (`E:\BubbaAIv2\toolbox` by default). The model may read only that folder. A missing folder refuses with its own path in the message; the switch cannot stay on.
- The tool steps after a turn, only when tools ran: the tool name, round, call id, the decoded arguments and the result. A plain answer gets no panel. The steps are saved on the assistant message, so a reload shows them again.

## Calls

`GET /api/v2/chat/sessions`, `/chat/sessions/{id}`; `POST /chat/sessions`, `/chat/sessions/{id}/stream`; `PATCH` and `DELETE` on a session. `GET` and `PUT /api/v2/chat/tools` read and save the switch and folder.

The stream sends `event: token` for each live answer delta, `event: tools` once with `{steps:[{round,call_id,name,arguments,output}]}` when the loop ran tools, and `event: done` with the message, the steps and the context. There is no second loop: `TrainWebsite/app/site_tools.py` imports `bubba.serving.tool_loop.ToolLoop` and only tees its stream.

## Tested and seen

- The real tool turn on 2026-12-12, from the page in the browser: session `chat-20261212-042400-727b`, the running server pid 4832, context 8,192, proxy port 8090. The question asked `list_files` on `docs`, then the file that starts with `q`.
- The answer: "The file `docs/q7-notes.txt` contains: **Project code: 31-F.**" The page showed both steps: `list_files({"folder":"docs"})` returned `docs/q7-notes.txt` and `docs/zz-other.txt`; `read_file({"path":"docs/q7-notes.txt"})` returned the file text and `Project code: 31-F.` Screenshot: `proofs/chat-tool-call-20261212b.png`.
- The switch was turned off in the page (`PUT /chat/tools` 200), the page reloaded, and the switch stayed off with the note "Tools are off." It was then turned back on.
- `TrainWebsite/tests/test_chat_tools.py`: **17 passed** with no card. It covers the default and persistence, the missing-folder and `C:` refusals (including a `C:` folder written through the settings route), the failed-record note, the PyTorch line, a plain answer with no steps, a tool turn saved with its arguments and answer, the stream order, a no-model stream refused before the stream, the page request shape, a Node render of the steps with escaped output, and the three VRAM sources.
- `/chat` returns 200. A session can be created and read with no model. The request budget counts prompt plus `max_tokens`; the boundary is tested. A send with no running model, including a stream send, returns `409 model_not_running` before the stream starts.
- A real llama.cpp answer streamed in the page: the first token, the tool steps, then the final answer.

## Open

- PyTorch says one plain line: tools are off. The switch is disabled there; a copied `PUT` is refused with `409 tools_off`.
- The memory panel cannot show rows while the store is missing. It says so.
- The page Stop button aborts the browser request; the site's `/chat/sessions/{id}/stop` route still answers `404 unknown_stream`, so a server-side cancel is not built.

Back to [[50 Website]].
