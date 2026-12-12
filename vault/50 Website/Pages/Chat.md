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
- A composer with temperature, max tokens and a disabled memory switch. The store is present (`/api/v2/memory/status` reports `available:true`), but the Chat path still sends `memory:false` and has no memory display, so the switch stays off.
- Streaming text and server-side Stop. The token rate and usage are not shown.
- The request line: the 256,000-token rule; above the limit the site refuses with the numbers.
- **Tools**, on by default for llama.cpp: one switch, the state note, and the tool folder as an editable path (`E:\BubbaAIv2\toolbox` by default). The model may read only that folder. A missing folder refuses with its own path in the message; the switch cannot stay on.
- The tool steps after a turn, only when tools ran: the tool name, round, call id, the decoded arguments and the result. A plain answer gets no panel. The steps are saved on the assistant message, so a reload shows them again.

## Calls

`GET /api/v2/chat/sessions`, `/chat/sessions/{id}`; `POST /chat/sessions`; `GET` and `POST /chat/sessions/{id}/stream`; `POST /chat/sessions/{id}/stop`; `PATCH` and `DELETE` on a session. `GET` and `PUT /api/v2/chat/tools` read and save the switch and folder.

The stream sends `event: token` for each live answer delta, `event: tools` once with `{steps:[{round,call_id,name,arguments,output}]}` when the loop ran tools, `event: done` with the message, the steps and the context, or `event: stopped` with the saved partial message after a stop. There is no second loop: `TrainWebsite/app/site_tools.py` imports `bubba.serving.tool_loop.ToolLoop` and only tees its stream. The tee reads the loop's private `_open`; the risk and the public-hook fix are in [[../10 Architecture/The llama.cpp Serving Path|The llama.cpp Serving Path]].

## Tested and seen

- The real tool turn on 2026-12-12, from the page in the browser: session `chat-20261212-042400-727b`, the running server pid 4832, context 8,192, proxy port 8090. The question asked `list_files` on `docs`, then the file that starts with `q`.
- The answer: "The file `docs/q7-notes.txt` contains: **Project code: 31-F.**" The page showed both steps: `list_files({"folder":"docs"})` returned `docs/q7-notes.txt` and `docs/zz-other.txt`; `read_file({"path":"docs/q7-notes.txt"})` returned the file text and `Project code: 31-F.` Screenshot: `proofs/chat-tool-call-20261212b.png`.
- The switch was turned off in the page (`PUT /chat/tools` 200), the page reloaded, and the switch stayed off with the note "Tools are off." It was then turned back on.
- The conversation-list refresh: after the real tool turn in session `chat-20261212-053157-036c`, the page's list showed the new conversation with `2 messages` and the new title, without a manual reload. Screenshot: `proofs/chat-list-refresh-20261212.png`.
- Server-side Stop, seen in a real browser on 2026-12-12. A long generation was left running, a **fresh page at the same URL** (the reload path) showed "A reply is still generating on the server. Press Stop...", and its Stop saved the partial text with a stopped note (`Stopped: Stopped from the Chat page. The partial reply was kept.`; the screenshot was taken before the final punctuation fix that removed the second period). The next turn answered normally. Screenshot: `proofs/chat-reload-stop-20261212.png`; next-turn screenshot: `proofs/chat-after-stop-turn-20261212.png`.
- The llama.cpp log proves the generation ended: `srv stop: cancel task, id_task = 46`, then `slot release: id 0 | task 46 | stop processing: n_tokens = 1703`; the next turn is task 1702.
- The early-end guard: a real page turn through a local truncating proxy cut the SSE stream after one event; the page removed the pending reply and showed "Not done / The reply did not finish. Check the Serve page." Screenshot: `proofs/chat-did-not-finish-20261212b.png`.
- `TrainWebsite/tests/test_chat_tools.py`: **17 passed** with no card. It covers the default and persistence, the missing-folder and `C:` refusals (including a `C:` folder written through the settings route), the failed-record note, the PyTorch line, a plain answer with no steps, a tool turn saved with its arguments and answer, the stream order, a no-model stream refused before the stream, the page request shape, a Node render of the steps with escaped output, and the three VRAM sources.
- `TrainWebsite/tests/test_chat_stop.py`: **5 passed** with no card. It covers the live-stream registry, a stop from a fresh request (the reload path), the partial message saved with `stopped:true`, the next turn, a stop with no stream (`404 unknown_stream`), the page source, and a real upstream socket close.
- `/chat` returns 200. A session can be created and read with no model. The request budget counts prompt plus `max_tokens`; the boundary is tested. A send with no running model, including a stream send, returns `409 model_not_running` before the stream starts.
- A real llama.cpp answer streamed in the page: the first token, the tool steps, then the final answer.

## Open

- PyTorch says one plain line: tools are off. The switch is disabled there; a copied `PUT` is refused with `409 tools_off`.
- The memory store is present, but the Chat page has no memory panel and sends `memory:false`.
- The page Stop asks the server to stop the live stream; the partial reply is saved and marked stopped. A closed page leaves the generation running until Stop or the end; there is no automatic stop on disconnect.
- The memory switch stays off and a Chat turn sends `memory:false`; the store is present but the Chat page does not show or use it yet.

Back to [[50 Website]].
