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
- The next-turn project, in plain words: `Next turn uses Project alpha + shared: this project plus shared, never another project's.` When memory is off the line says `Memory is off. ... No project records will be read.` and makes no project claim. It is not a second panel.
- A composer with temperature, max tokens and a memory switch. The switch is on only when the store is readable **and** serving's own `/health` says `memory_available:true`. When either side fails, the page sends `memory:false` and shows the plain reason; it never shows an empty memory as if it worked. The selected project is kept in `localStorage` as `bubba.memoryProject`, shared with the Memory page.
- The project each saved answer ran as: `This turn ran as Project alpha + shared.` It is read from `project_id` saved on that assistant message, not from the current page selection. An answer saved before this field existed shows `Project: unknown, saved before projects.` It makes no claim; the page never invents a project for an old answer.
- The memory records a turn used, as a plain list under the answer, not a card or a second panel. Each record gets one line: id, project, day written, a short first line of its text, match score, matched words and the live-check state. A lexical-only record that shares a subject word says it was used only for that word match. A record checked against a file or tool result says what it was checked against and when; a record with no check says **not re-checked**, and a check that was attempted and failed says when it ran and why it did not verify. A record that appears in the list but is not named by the answer is still listed as used; a `rec_...` id named by the answer that serving did not use is flagged, and the real ids stay listed. An answer with no used records says so in one line and says whether the model answered from its weights or refused. The list is built from serving's `bubba_memory` result or `X-Bubba-Memory` header; the page does not re-score a record or change the answer.
- The memory marker survives a Stop. A stopped tool turn is saved with the records serving used, exactly like a plain answer; the browser repeated this proof after the fix (screenshot below).
- Streaming text and server-side Stop. The token rate and usage are not shown.
- The request line: the 256,000-token rule; above the limit the site refuses with the numbers.
- **Tools**, on by default for llama.cpp: one switch, the state note, and the tool folder as an editable path (`E:\BubbaAIv2\toolbox` by default). The model may read only that folder. A missing folder refuses with its own path in the message; the switch cannot stay on.
- The tool steps after a turn, only when tools ran: the tool name, round, call id, the decoded arguments and the result. A plain answer gets no panel. The steps are saved on the assistant message, so a reload shows them again.

## Calls

`GET /api/v2/chat/sessions`, `/chat/sessions/{id}`, `/chat/memory`; `POST /chat/sessions`; `GET` and `POST /chat/sessions/{id}/stream`; `POST /chat/sessions/{id}/stop`; `PATCH` and `DELETE` on a session. `GET` and `PUT /api/v2/chat/tools` read and save the switch and folder.

The page's stream body includes `project_id`; the API's non-stream route and the tool stream forward it too. The server refuses an invalid project id and defaults a missing one to `default`, so the turn's scope is explicit at the route. The server saves `project_id` on the assistant message. The stream sends `event: memory` before the first token when serving used records, `event: token` for each live answer delta, `event: tools` once with `{steps:[{round,call_id,name,arguments,output}]}` when the loop ran tools, `event: done` with the message, the steps and the context, or `event: stopped` with the saved partial message after a stop. Serving now sends the same `X-Bubba-Memory` marker on a finished non-stream reply as on a stream, so the non-stream `POST /chat/sessions/{id}/messages` path gets the evidence too. The marker carries the evidence fields, including the score; only the full text is omitted. There is no second loop: `TrainWebsite/app/site_tools.py` imports `bubba.serving.tool_loop.ToolLoop` and only tees its stream. The tee reads the loop's private `_open`; the risk and the public-hook fix are in [[../10 Architecture/The llama.cpp Serving Path|The llama.cpp Serving Path]].

## Tested and seen

- The real tool turn on 2026-12-12, from the page in the browser: session `chat-20261212-042400-727b`, the running server pid 4832, context 8,192, proxy port 8090. The question asked `list_files` on `docs`, then the file that starts with `q`.
- The answer: "The file `docs/q7-notes.txt` contains: **Project code: 31-F.**" The page showed both steps: `list_files({"folder":"docs"})` returned `docs/q7-notes.txt` and `docs/zz-other.txt`; `read_file({"path":"docs/q7-notes.txt"})` returned the file text and `Project code: 31-F.` Screenshot: `proofs/chat-tool-call-20261212b.png`.
- The switch was turned off in the page (`PUT /chat/tools` 200), the page reloaded, and the switch stayed off with the note "Tools are off." It was then turned back on.
- The conversation-list refresh: after the real tool turn in session `chat-20261212-053157-036c`, the page's list showed the new conversation with `2 messages` and the new title, without a manual reload. Screenshot: `proofs/chat-list-refresh-20261212.png`.
- Server-side Stop, seen in a real browser on 2026-12-12. A long generation was left running, a **fresh page at the same URL** (the reload path) showed "A reply is still generating on the server. Press Stop...", and its Stop saved the partial text with a stopped note (`Stopped: Stopped from the Chat page. The partial reply was kept.`). The next turn answered normally. Screenshot: `proofs/chat-reload-stop-20261212.png`; next-turn screenshot: `proofs/chat-after-stop-turn-20261212.png`.
- The stopped **tool** turn was repeated after the marker fix: tools on, Stop before the first token finished. The saved turn kept `stopped:true`, serving's two used records `rec_444f094e087b8ae8` and `rec_b67355c1dfafc838` with their sources, and the superseded unsourced note. Screenshot: `proofs/chat-stop-memory-20261212b.png`.
- The llama.cpp log proves the generation ended: `srv stop: cancel task, id_task = 46`, then `slot release: id 0 | task 46 | stop processing: n_tokens = 1703`; the next turn is task 1702.
- The early-end guard: a real page turn through a local truncating proxy cut the SSE stream after one event; the page removed the pending reply and showed "Not done / The reply did not finish. Check the Serve page." Screenshot: `proofs/chat-did-not-finish-20261212b.png`.
- `TrainWebsite/tests/test_chat_tools.py`: **22 passed** with no card. It covers the default and persistence, the missing-folder and `C:` refusals (including a `C:` folder written through the settings route), the failed-record note, the PyTorch line, a plain answer with no steps, a tool turn saved with its arguments and answer, the stream order, a no-model stream refused before the stream, the page request shape, a Node render of the steps with escaped output, the three VRAM sources, the non-stream tool and plain memory markers, the header captured before the first token, and the new evidence lines (two records, a subject-word-only record, an unknown id, no records and a refusal).
- `TrainWebsite/tests/test_chat_memory_page.py`: **1 passed** with no card. It builds three answers and checks the DOM: two used records each get a line, a failed live check says **check attempted ... not verified**, and no records says **The model answered from its weights.** The list is a sibling after `.body`, has two list items for two records, and is outside `.card` and `.panel`. `tests/test_serving_memory.py` **29 passed** proves the serving record keeps its project, date, first line, score, matched terms, check state and refusal flag, and that the finished-answer proxy sends the marker with them. No model or card ran.
- `TrainWebsite/tests/test_chat_stop.py`: **8 passed** with no card, including the stalled no-tools stream measured at **0.460 s** (an earlier run was 0.134 s). It covers the live-stream registry, a stop from a fresh request (the reload path), the partial message saved with `stopped:true`, the stopped tool turn's memory marker, the next turn, a stop with no stream (`404 unknown_stream`), a stop that races a clean finish (it does not claim a stop), the page source, and a real upstream socket close.
- `/chat` returns 200. A session can be created and read with no model. The request budget counts prompt plus `max_tokens`; the boundary is tested. A send with no running model, including a stream send, returns `409 model_not_running` before the stream starts.
- The no-model line was seen in the browser: `Memory is off. no model server is running. No project records will be read.` A stale `bubba.memoryProject=ghost` resolved to `default`; the header said `next turn project default + shared`, not ghost. Screenshot: `TrainWebsite/artifacts/project-scope/05-chat-stale-project.png`.
- An old saved answer was seen in the browser with `Project: unknown, saved before projects.`; it made no claim. Screenshot: `TrainWebsite/artifacts/project-scope/07-chat-old-project-unknown.png`.
- A saved-answer fixture rendered `This turn ran as Project alpha + shared.` from `message.project_id`; no model ran. Screenshot: `06-chat-turn-project.png`. `TrainWebsite/tests/test_project_scope.py` saves a turn with `alpha` and asserts the saved message keeps it; it also checks the page source. The separate live project proof above is the real turn.
- A real llama.cpp answer streamed in the page: the first token, the tool steps, then the final answer.
- The live project proof ran on 2026-12-12: project alpha answered `ALPHA-731` from `rec_1771c6bed6346417`; beta `BETA-942` was absent. The saved line was `This turn ran as Project alpha + shared.` The server stopped, the session was deleted, the store was restored with **0 proof rows**, and the card was free again. Result: `data/eval/memory/project_chat_proof.json`.
- The evidence list was read in the real Chat page with a temporary saved conversation. Pictures: `TrainWebsite/artifacts/chat-evidence/01-all-three-answers.png` (all three), `02-answer-with-records.png` (two records), `03-answer-failed-check.png` (failed check) and `04-answer-no-records.png` (no records). The fixture was deleted after the pictures; no model ran for this pass.

## Open

- PyTorch says one plain line: tools are off. The switch is disabled there; a copied `PUT` is refused with `409 tools_off`.
- The page Stop asks the server to stop the live stream; the partial reply is saved and marked stopped. A closed page leaves the generation running until Stop or the end; there is no automatic stop on disconnect.
- A no-tools stream that never sends a token used to wait for the 15 s stop ceiling. `_plain_events` now reads upstream in a background thread and checks Stop every 0.2 s. The final route Stop was **0.460 s** in `test_stop_returns_in_seconds_when_the_no_tools_stream_never_sends_a_token`; an earlier run measured 0.134 s.
- The memory switch is on when the real store and serving probe both agree. The browser proof is recorded in [[Site Rebuild Results 2026-12-12]].
- The live project turn is proved; old saved answers have no project field and show `Project: unknown, saved before projects.`, not a guessed project.
- `bubba.serving` now honors an explicit `memory:false`: it skips retrieval and returns no `bubba_memory`; the page already sends that flag, so an unchecked switch is a real serving-side disable and its evidence line says the list was not saved for that answer.
- The public stream hook is still the serving owner's. `site_tools.py::_tee_loop` keeps the documented private `_open` coupling; this pass did not edit `bubba/serving`.
- The browser Stop must use a JavaScript click (`document.querySelector(...).click()`); a pointer click did not fire in the earlier proof.
- The reload proof is real: the page was reloaded while a reply streamed, showed the live note and an enabled Stop, and that Stop kept the partial answer. Screenshots: `proofs/chat-f5-reloaded-20261212b.png`, `proofs/chat-f5-stop-partial-20261212.png`. The browser tool uses `location.reload()`; it does not send the F5 key itself. The old partial in that screenshot shows the superseded **Unsourced** badge because the old disconnect path dropped the marker. `_plain_events` now yields a `memory` event before the first token and the disconnect path saves it; the repeated stopped tool turn is `proofs/chat-stop-memory-20261212b.png`.

Back to [[50 Website]].
