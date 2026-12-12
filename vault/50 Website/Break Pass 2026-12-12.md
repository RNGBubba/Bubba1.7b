---
title: Break Pass 2026-12-12
tags: [website, break, tests, card]
status: partial
updated: 2026-12-12
path: TrainWebsite/tests/test_site_rebuild.py
---

# Break pass, 2026-12-12

The break pass ran on the card on 2026-12-12. The real trainer kill and both serve breaks have page proofs. The model-path pull is **open as a literal move**: Windows refused to rename the open memory-mapped weight, so the proof used the hard-link path removal described below. No run or model server is left.

| Case | State | Proof |
| --- | --- | --- |
| Broken dataset | **Done** | The Dataset tab shows `The data cannot be used: broken.jsonl: line 1 is not valid JSON: ...` inline; no run is created. |
| Low disk | **Done** | A real preflight on F: with **1.60 GB free** refused with its own text; the run list stayed at **0**; the scratch file was deleted. |
| Real trainer kill mid-run | **Done** | Run `20261212-143423-5b89` was killed at step 2. After the site restart the page says `the process is gone at step 2; last status: training`, keeps `step_000002`, and offers Resume. |
| Real model-file pull mid-run | **Open (literal move)** | The path-removal behaviour is proven: run `20261212-144253-c685` stopped `failed` at step 2 with `the model file F:\bubba-models\lfm3-break-file\model.safetensors is gone at step 2; the run stopped`. The model folder's weight entry was removed and restored with the same inode (`281474976811582`) and bytes; the next run `20261212-144352-722a` finished one step. Windows blocked a literal rename of the open memory-mapped file; that exact form remains open. |
| Serve killed mid-answer | **Proven, with a timing limit** | The shipped Q4 server was killed during an open Chat answer; **no visible token had arrived yet**. The Chat page says `The model server stopped while it was answering. Start it again on Serve, then send the message again.`; Serve says `The model server is down. Press Stop server, then Start server.` Both pages recovered. |
| Port already taken | **Done** | With 8090 held, the page said `Port 8090 already has a listener. Nothing was started.`; after the holder was closed, Start returned `server up`. |

**Count: 2 exact proofs (trainer kill, port taken), 1 limited proof (serve kill while the request was open with no visible token), 1 open (literal model-file move).** The path-removal behaviour for the model file and both serve recoveries are proven; the exact literal `mv` of the open weight is blocked by Windows.

## Real kill and restart

- Model: the real `lfm3` base under `F:/bubba-models/lfm3` (`F:/bubba-cache/lfm3`), dataset `lfm3-gate-b50dc`, context 4,096, six steps. `save_steps=1` was put in the run config after the API start so a checkpoint existed before the kill.
- Run: `20261212-143423-5b89`, job pid 12036, trainer child 6552.
- The trainer wrote `checkpoints/step_000001` and `step_000002`; it had just logged step 2 when the job tree was killed with `taskkill /PID 12036 /T /F`. The card returned to about 359 MiB used.
- The site was stopped and started again on 127.0.0.1:8798. The restarted API and page still read:
  - state `failed`
  - reason `the process is gone at step 2; last status: training`
  - terminal checkpoint `step_000002`
  - checkpoints `step_000002` and `step_000001`
  - Resume from `step_000002 - starts at step 2`
- Screenshot: `TrainWebsite/artifacts/break-final/01-kill-restart.png`. The Resume button was not clicked; the run stays failed and resumable.
- No run was left going.

## Real model-path pull and restore

- A hard-linked copy of the real base was made at `F:/bubba-models/lfm3-break-file`; its weight inode was the live base inode `281474976811582`, hash `61a3f541d65b03a2180d08964bf0d55e349463a2706032814d455ae046bc8b59`, size 3,457,635,448 bytes.
- Run `20261212-144253-c685` started on that folder. After step 1 the model folder's `model.safetensors` entry was removed. The trainer stopped before step 2 and wrote:
  `the model file F:\bubba-models\lfm3-break-file\model.safetensors is gone at step 2; the run stopped`.
- The site job went `failed`. The page shows the file and step; the log shows step 2 and the error. Screenshot: `TrainWebsite/artifacts/break-final/02-pull-failed.png`.
- The entry was restored with `os.link` from the target weight. Inode, size and hash match the live base; the file was put back at the same path.
- The next run `20261212-144352-722a` loaded the restored base, ran one step, wrote `step_000001`, and finished. Screenshot: `TrainWebsite/artifacts/break-final/03-next-run-starts.png`.
- **Windows limitation:** a literal `mv` of the open `model.safetensors` failed with `Device or resource busy`; a rename of its containing folder failed with `Permission denied`. Windows does not allow a file the trainer holds open to be renamed or moved, so a literal pull during a run is not physically possible without elevation. That is the real behaviour, not a claim. The proof removed the model folder's hard link instead, which made the exact path the trainer checks disappear while the bytes stayed on the live base; the restore used the same inode. The test copy was removed after the proof; the live base was never changed. **Proven instead:** a missing weight path stops the run with `failed`, names the file and the step, and the next run starts once the file is back.

## Serve breaks

- Shipped server: `F:/bubba-cache/gguf-speed/LFM3-1.7B-Q4_K_M.gguf`, `configs/serving-llamacpp.json`, context 8,192, q8_0 key and value cache, port 8090. Start was from the Serve page; no flag list was added.
- Kill while a Chat answer was open: server pid 5332 was killed during the answer. **The pending reply had no visible token when the kill landed**; the page showed the persistent plain error and an `Open serve` button. Screenshot: `TrainWebsite/artifacts/break-final/06-stream-killed.png`. The picture also shows the pre-cleanup sidebar note/Send state; the current code clears the note to "The model server is stopped. Start it on Serve." and disables Send when the health body is down.
  - The page-side health watch now reads `/serve/status` with `cache: no-store`; the cache had let the watchdog keep seeing the old `ok` body. The route also checks backend health at stream end and emits `model_down` instead of saving a partial answer when the server is gone.
  - Serve now shows `The model server is down. Press Stop server, then Start server.` with the `server down` badge. Screenshot: `07-serve-down.png`.
  - Stop cleared the dead job, and Start returned `server up` (`server_pid` 10656 on the final pass). Screenshot: `08-serve-recovered.png`.
  - A short Chat answer after the restart returned `Ready.`; screenshot: `09-chat-recovered.png`. The answer and its memory records are visible, not a loading page.
- Port taken: a local listener held 127.0.0.1:8090. The Serve page's Start returned `409 port_in_use` and showed `Port 8090 already has a listener. Nothing was started.` inline; screenshot: `10-port-taken.png`.
  - The holder was stopped; Start then returned `server up` (`server_pid` 2372); screenshot: `11-port-recovered.png`.
- The server was stopped after the proofs. Port 8090 is free and no `llama-server` process remains.
- **Serve-kill limit:** the kill landed before any visible token, so the stream fault is probed at the socket, not mid-token. The page error and the recovery are proven; the token-visible form is not.

## Code and tests

- `TrainWebsite/app/site_api.py`: the stream sends the plain model-down error, watches the backend health after headers, checks health once more at stream end, refuses a send to a down health body, and `serve/status` names a down health body instead of leaving the page to say "has not answered /health yet".
- `TrainWebsite/web/site/pages.js`: the Serve start error is inline and persistent; the Chat error is inline and persistent with `Open serve`; the Chat page polls `/serve/status` and aborts a stream when the model is down; a down health body disables Send and replaces the talking note; the Serve down block no longer shows a loading line under the error.
- `TrainWebsite/web/site/site.js`: page API reads use `cache: no-store`, so the health watch cannot keep a cached `ok` status.
- Focused run: `pytest TrainWebsite/tests/test_serve_llamacpp.py TrainWebsite/tests/test_serving_page.py TrainWebsite/tests/test_chat_page.py TrainWebsite/tests/test_chat_stop.py -q` -> **63 passed in 23.17 s**. `py_compile` on `site_api.py` and `node --check` on `pages.js` and `site.js` passed.
- The earlier focused pair remains `85 passed, 1 skipped`; the guard work is in [[Second Run Guard 2026-12-12]].

## Card state

- No training run is active; no serve job is active.
- No `llama-server` process; 8090 has no listener; `/api/v2/health` reports `active_jobs: 0` and no lease.
- The live base is still inode `281474976811582`, size 3,457,635,448 bytes, hash `61a3f541d65b03a2180d08964bf0d55e349463a2706032814d455ae046bc8b59`.
- The test copy `F:/bubba-models/lfm3-break-file`, its target `F:/bubba-cache/lfm3-break-target`, and the break trust records are removed after the proof. The live base and the two checkpoints from run `20261212-143423-5b89` remain.

## Browser proofs

The screenshots stay on this machine; `.gitignore` keeps the folder out of the public tree.

- `TrainWebsite/artifacts/break-final/01-kill-restart.png`
- `TrainWebsite/artifacts/break-final/02-pull-failed.png`
- `TrainWebsite/artifacts/break-final/03-next-run-starts.png`
- `TrainWebsite/artifacts/break-final/06-stream-killed.png`
- `TrainWebsite/artifacts/break-final/07-serve-down.png`
- `TrainWebsite/artifacts/break-final/08-serve-recovered.png`
- `TrainWebsite/artifacts/break-final/09-chat-recovered.png`
- `TrainWebsite/artifacts/break-final/10-port-taken.png`
- `TrainWebsite/artifacts/break-final/11-port-recovered.png`

The two earlier screenshots for the broken dataset and low disk remain in `TrainWebsite/artifacts/break-pass/`.

## Historical note

The earlier stand-in kill, broken-dataset and low-disk proofs were done before the card was available. The old CPU pull attempt `break-model-134200` was refused by the old second-run guard before step 1; that guard is fixed and proven in [[Second Run Guard 2026-12-12]]. This pass replaces the stand-in kill and the open pull with the real results above.
