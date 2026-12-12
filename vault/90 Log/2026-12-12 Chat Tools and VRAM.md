---
title: 2026-12-12 Chat Tools and VRAM
tags: [log, website, chat, tools, serve]
status: open
updated: 2026-12-12
path: TrainWebsite/app/site_tools.py
---

# 2026-12-12: Chat tools, VRAM and the failed start

## What changed

- Chat now runs the serving owner's `bubba.serving.tool_loop.ToolLoop` through `TrainWebsite/app/site_tools.py`; there is no second loop. The stream tees the loop's answer deltas as `event: token`, sends one `event: tools` with the trail, and ends with `event: done`.
- The page has one tools switch (on by default for llama.cpp), one editable folder (`toolbox` by default), a plain refusal when the folder is missing, and a steps block only when tools ran. The steps are saved on the assistant message and load again after a reload.
- PyTorch says one plain line: tools are off; the switch is disabled and a copied `PUT` is refused.
- The Serve page has a sourced VRAM line: `/health` first, then `nvidia-smi` with the read time, then "not reported". The old disabled tool checkbox is gone; the page says tools are on in Chat.
- `toolbox/` holds the two sample files (`docs/q7-notes.txt` 31-F, `docs/zz-other.txt` 99-X) and a README.
- The 40-step run `20261212-034121-4d40` is kept with `checkpoints/step_000040` and `STOP_NOTE.txt`: the trainer finished at 09:43:05 and the site's stop at 09:43:10 (exit 15) is not a crash.

## Measured

- Real start from the page on port 8799: `llama-server` pid 4832, model port 56312, site port 8090, context 8,192, q8_0, load 3.522 s at 10:22:47Z.
- Real tool turn from the page: `list_files({"folder":"docs"})` and `read_file({"path":"docs/q7-notes.txt"})`; the answer named **31-F**; the page showed both steps with call ids, arguments and results. Screenshot `proofs/chat-tool-call-20261212b.png`.
- The switch was turned off in the page, the page reloaded, the switch stayed off, and it was turned back on.
- Failed start in the browser on port 8798 with a config whose `exe` is the site's Python: the block read "The last start failed. llama-server exited with 1 before it was ready. Log tail:"; screenshot `proofs/failed-start-20261212.png`.
- VRAM: 1.7 GB from `nvidia-smi` at 10:22:48Z; a later status read at 10:23:04 showed 5.4 GB while the model was loaded. The `/health` body had no VRAM field.
- `TrainWebsite/tests/test_chat_tools.py`: 17 passed with no card. The four site files: 72 passed, 7 skipped. The whole site test directory: 707 passed, 16 skipped, 0 failed in 214.30 s.

## What broke or stayed open

- The carried path guard is green on the final run (`2 passed`), with no current failure. The earlier failures were fixed by their owners: `scripts/reembed_live_bge.py:95`, the two memory proof scripts, the trainer's `recordbase.py` and the overnight proof. The real failed-start test skipped because another workstream's `llama-server` was recorded; the browser proof used a clean site. See [[Path Guard Known Issues]].
- The failed-start block shows the backend's first error line; the full log tail is in the Serve log, not in the block.
- PyTorch tools are off. The memory store is still missing, so the memory switch cannot work.
- The page Stop button aborts the browser request; the site's `/chat/sessions/{id}/stop` still answers 404.

## Links

- [[Pages/Chat|Chat]] and [[Pages/Serve|Serve]]
- [[Site Rebuild Results 2026-12-12]]
- [[Path Guard Known Issues]]
