# TrainWebsite internal contract

> **Historical note, 2026-12-12.** This contract describes the old 1.785B exports and the old model-name table. It is kept as the site's internal contract while the site is rebuilt. It is not a description of the LFM3 base, and `configs/model-names.json` is not in this repo.

Local-only trainer for `exports/bubba-1_785b-256k-non-moe` and
`exports/bubba-1_785b-256k-with-moe`. The two are called **Bubba 1.785B**
(`bubba-1_785b`) and **Bubba 1.785B MoE** (`bubba-1_785b-moe`); the folder names
above stay on disk and are accepted aliases. `configs/model-names.json` holds
the one copy of the table. No Unsloth, no TRL, no PEFT: plain
PyTorch + Transformers + bitsandbytes 4-bit, hand-rolled LoRA, native
`model.gradient_checkpointing`.

Server: `127.0.0.1:8765`. Static UI from `web/`. JSON API under `/api`.
State lives under `TrainWebsite/` and never inside `exports/`.

## Disk layout

```
runs/<run_id>/config.json       run config (see RunConfig)
runs/<run_id>/status.json       {state, message, pid, updated_at}
runs/<run_id>/metrics.jsonl     one JSON object per line (see Metrics)
runs/<run_id>/train.log         trainer stdout/stderr
runs/<run_id>/checkpoints/step_000100/{adapter.safetensors,optimizer.pt,state.json}
<datasets_root>/<slug>/manifest.json
<datasets_root>/<slug>/shards/*.parquet
data/jobs/<job_id>.json         download job progress
exports/<run_id>/...            merged HF and/or GGUF
doctor.json                     last doctor report
```

Run states: `queued | starting | running | stopping | stopped | completed | failed | interrupted`. The four recovery states and their page action are defined once in [Recovery States](../vault/20%20Trainer/Recovery%20States.md).
Download states: `queued | starting | running | cancelling | cancelled | completed | failed`.
Metrics `type`: `step | eval | status | note`.

Step metric fields (all optional except type/step):
`type, step, loss, lr, grad_norm, tok_s, samples_s, tokens, elapsed,
eta, vram_alloc_gb, vram_reserved_gb, gpu_util, gpu_temp, gpu_power,
token_acc, loss_avg`
`token_acc` is the measured top-1 next-token accuracy of that step's forward
pass. There is no `epoch` field: packed text does not map rows to steps, so the
old value was misleading. With `max_steps: 0`, the run length is an estimate
from the row count and the trainer logs a warning.
Eval metric fields: `type:"eval", step, eval_loss, ppl, token_acc, elapsed`.
Status: `type:"status", state, message, pid`; after the first eval it also carries
`best_eval` and `best_step` (the best held-out loss and the step that produced it).
The checkpoint `state.json` records the same pair.

## RunConfig

```json
{
  "name": "non-moe smoke",
  "model": "non-moe",
  "dataset_id": "roneneldan__TinyStories/default/train",
  "seq_len": 4096,
  "batch_size": 1,
  "grad_accum": 8,
  "max_steps": 100,
  "epochs": 1,
  "lr": 0.0002,
  "weight_decay": 0.01,
  "warmup_steps": 5,
  "lr_scheduler": "linear",
  "lora_r": 16,
  "lora_alpha": 32,
  "lora_dropout": 0.05,
  "max_grad_norm": 1.0,
  "eval_steps": 25,
  "save_steps": 25,
  "seed": 3407,
  "load_in_4bit": true,
  "gradient_checkpointing": true,
  "packing": true,
  "train_mode": "fast",
  "resume_from": null
}
```
`model` is `non-moe`, `moe`, or an export folder name. The backend resolves it
against `../exports` and rejects anything outside that directory.

The API also records dataset-only estimates (`dataset_estimated_tokens`,
`dataset_train_tokens`, `dataset_train_rows`, `dataset_eval_rows`) and
`model_untrained` in `config.json`. They preserve the budget context the run was
started with; training still reads the dataset itself.

`train_mode` is `fast` (default; skips the per-token liquid/recurrent sidecars),
`full` (all sidecars) or `core` (no bus at all). The trainer records the exact
list in `adapter.json` as `disabled_sidecars`; for `core` that is every module in
the architecture manifest. Merged and GGUF exports close exactly those gates and
write `disabled_sidecars` into the merged `config.json`, so the export matches the
trained graph.

## API

- `GET /api/health` → `{ok, cuda, gpu, version}`
- `GET /api/models` → `{items:[{id,label,path,params,sidecars,context,hash,training_stage,untrained,fine_tuned,usage}]}`; `untrained` is true for known random-init exports and README-marked development checkpoints. `usage` is `{tokens,steps,runs,last_trained_at}` summed across that model's runs (checkpoint `tokens_seen` plus post-checkpoint steps; zero-token failed runs are not counted as runs).
- `GET /api/gpu` → `{name, util, mem_used, mem_total, temp, power, ts}`
- `GET /api/doctor` → last `doctor.json` or `{available:false}`
- `POST /api/doctor` → `{started:true}`; runs trainer/doctor.py
- `GET /api/runs` → `{items:[RunSummary]}`
- `GET /api/run-form/defaults` → `{ram_percent_default, ram_percent_max, ram_total_gb, ram_limit_gb, batch_size, grad_accum, seq_len, effective, last_run, last_peak_vram_gb, note}`; the New Run form starts from the real RAM of this machine and the batch the last completed run used. `ram_percent` (0..60, 0 = no limit) is part of `RunConfig`, and the trainer applies it as a real process cap before it loads the model
- `GET /api/runs/{id}` → `{config, status, summary, checkpoints, usage, model_usage}`; `usage` is this run's cumulative tokens/steps and `model_usage` is the same aggregate as the model's `/api/models` item.
- `POST /api/runs` body `RunConfig` → `{id, status}` (409 if a run is active, or while another start is still preparing). It answers at once, with the run in state `starting`: the snapshot copy and the trainer start continue in a background thread, and every stage is written to the run status, both as `message` and as a `launch` block (`{stage, message, started_at, updated_at, done_bytes?, total_bytes?, percent?, error?}`). The stages are `start`, `copy` (with the bytes copied), `trainer`, then the trainer's own lines; `failed` and `stopped` end it. The run page draws those stages from `launch`, so a run that is still copying its 13.8 GB of weights says so, and a run whose launch never reached a trainer says `Nothing is running` with the reason. A snapshot that fails fails the run with the reason; it never leaves the page waiting on the request. A launch error is recorded even when the run was stopped first: a start never fails silently. A stop during the copy cancels the copy and removes the half-copied snapshot folder; the run then reads `stopped` with the reason and no trainer.
- `POST /api/runs/{id}/stop` → `{ok:true}`
- `GET /api/processes` → `{training:[{pid, run_id, step, state, started, command}], helpers:[...]}`; the console's own python children, so a person can see what is running instead of hunting in Task Manager. Two trainers on one card are refused by the trainer itself (exit 2) with the other run's pid, run id and step.
- `POST /api/processes/{pid}/stop` → `{stopped:pid}`; stops one listed process and nothing else (404 for any other pid).
- `GET /api/runs/{id}/metrics?since=0&offset=0&tail=true` → `{items:[Metrics], offset}`; `tail=true` (default) returns the newest records, `tail=false` pages from the byte `offset`. `offset` in the response is the byte offset the read started at; pass it to `/events` as `metrics_offset` so nothing written in between is lost
- `GET /api/runs/{id}/log?offset=0&tail=false` → `{text, offset}`; `offset` is a byte offset and `offset=0` means the start of the file. `tail=true` returns the last ~32 KB and its byte offset.
- `GET /api/runs/{id}/events?metrics_offset=&log_offset=` → SSE; events `metrics`, `log`, `status`, `gpu`, `ping`. `metrics_offset` and `log_offset` are the byte offsets the page already holds (from `/metrics` and `/log`); with no offset the stream starts at the current end. Pass them, or the bytes written between the page load and the stream opening are lost
- `GET /api/runs/{id}/checkpoints` → `{items:[{step,path,adapter,size}]}`
- `POST /api/runs/{id}/export` body `{kind:"merged"|"gguf", quant:"q4_k_m"|"q5_k_m"|"q8_0"|"bf16", checkpoint, overwrite}` → `{job_id}`; 409 while a run is active, and 409 while another export is running (one export at a time, across all runs)
- `GET /api/runs/{id}/export` → `{state, message, kind, quant, effective_quant, requested_quant, quant_fallback, files:[{name,path,size}], log}`; `effective_quant` is what the GGUF manifest records, so a BF16 fallback is visible
- `GET /api/exports/{id}/serve-command` → `{path, command, verified}`; the exact `python -m bubba.serving` command for the merged export, or 404 when there is none
- `GET /api/exports/{id}/{file_path}` → the export file itself (path-traversal guarded)
- `GET /api/datasets/search?q=&limit=20` → `{items:[{id,downloads,likes,license,gated,updated}]}`
- `GET /api/datasets/info?repo=` → `{id,license,gated,description,configs:[{name,splits:[{name,rows,bytes}]}]}`
- `POST /api/datasets/preview` `{repo,config,split,rows,text_field,format}` → `{columns,rows}`; same detection controls as download
- `POST /api/datasets/download` `{repo,config,split,rows,text_field,format,name,full,space_confirmed}` → `{job_id}`; 400 when it cannot fit on the dataset drive (the message names the drive and the shortfall), 409 when it fits with less than 10 GB left and `space_confirmed` is not `true`
- `GET /api/datasets/space?repo=&config=&split=&rows=&full=` → `{path,drive,free,need,leftover,fits,tight,source}`; `source` says where the size came from (the Hub split size, scaled to the rows asked, or a rough 2 KB a row), `tight` means less than 10 GB left after the download
- `GET /api/datasets/scan?path=` → `{path,name,exists,readable,ok,files,bytes,format,rows,rows_exact,preview,text_field,error}`; reads a folder already on disk and writes nothing. `format` is the file layout (`parquet`, `jsonl`, `json`, `csv`, `mixed`); a text file past 256 MB is counted from the bytes read, so `rows_exact` is `false`
- `POST /api/datasets/import` `{path,name?,text_field?}` → the dataset item; the folder stays where it is and nothing is copied. The id is `local-<folder>-<6 hex of the path>`, so the same path keeps the same id and a run keeps pointing at it. 400 for a missing folder, no row files, or no usable text/chat/instruction rows
- `GET /api/datasets` → `{items:[{id,name,repo,config,split,rows,bytes,chars,estimated_tokens,eval_rows,train_rows,train_tokens,format,text_field,path,imported,missing,created_at}]}`; token/row values are estimates used for the epoch warning. `path` is the folder a run reads; `imported` marks a folder the owner already had, `missing` marks one whose folder is gone
- `GET /api/datasets/jobs?include_stale=false` → `{items:[{id,repo,name,state,rows_done,rows_total,rows_target,skipped_rows,bytes_done,message,stale}]}`; `rows_total` is the source split count for full downloads. A finished record older than 24 h is `stale` and hidden unless `include_stale=true`
- `POST /api/datasets/jobs/{job_id}/cancel` → cancels a queued/running download at its next row
- `POST /api/datasets/download-all` `{mode:"full"|"slice", rows}` → `{jobs:[id]}`
- `DELETE /api/datasets/{id}` → `{ok:true,imported,path,freed}`; 409 if a run trains on it or a download for it runs, 400 for a drive root or a folder that holds the project. An imported folder is deleted like a download, with the same checks
- `GET /api/paths` → `{items:[{key,label,note,path,drive,exists,readable,files,bytes,free,error,extra_roots}],drives,project,file}`; one entry per setting in `configs/paths.json` (`model_roots`, `datasets_root`, `snapshots_root`, `gguf_root`, `token_cache_root`). `error` says in plain words when a folder is missing or cannot be read
- `POST /api/paths` `{key,path}` → the changed entry; writes `configs/paths.json` and uses it at once, with no restart. A missing folder is made when its parent allows it; 400 when it cannot be made or is a file
- `GET /api/serving/models` → `{models:[{folder,id,path,size_label,loaded,selected,untrained}], selected, port}`; every folder under `exports/` or `TrainWebsite/exports/` that holds `config.json` and `model.safetensors`. `id` is the project-relative path, `folder` the short name, `loaded` the model this console serves now
- `GET /api/serving/status` → `{running, state, port, model, model_name, folder, pid, started_at, uptime_s, uptime_label, kv_cache, health, probe_error, exit_code, base_url, snippets:{curl,python,client}}`; `state` is `stopped`, `starting` (process alive, `/health` silent), `running` (`/health` answered) or `failed` (the recorded child died on its own). `model_name` and `kv_cache` come from the live `/v1/models` and `/health`
- `GET /api/serving/log?lines=60` → `{lines, text, path, truncated, running}`; the tail of `logs/serving.log`, at most 400 lines
- `POST /api/serving/start` body `{folder, port, jspace?}` → `{status, stopped_previous}`; `jspace` adds `--jspace` and needs the memory store; 400 for a folder that is not a model, 409 when that model is already running or the port belongs to another program. One model at a time: a different model or port stops the running server first and says so in `stopped_previous`
- `POST /api/serving/stop` → `{status, stopped}`; `stopped:false` when nothing was running. The console stops this child at shutdown and clears a leftover one at startup, but a closed browser tab does not
- `POST /api/serving/engine` body `{engine}` → `{status}`; `pytorch` (the default) or `llamacpp`, saved as `engine` in `data/serving.json`. 400 for any other name, 409 while a server is running: the engine is chosen before a start, never silently under a live answer
- `POST /api/serving/gguf` body `{path}` → `{status}`; the derived GGUF the llama.cpp engine runs. 400 unless the path is an existing `.gguf` file outside `C:`. The GGUF never enters the model list, the name, the snapshots or the hash gate: a missing or stale one only turns that engine off
- `POST /api/serving/gguf/export` → `{state, log_tail}`; starts one background export of the weights folder (F16, then Q6_K) into the GGUF folder that Folders lists, 409 when one is already running. Nothing exports on its own: this button is the only caller
- `GET /api/serving/status` also reports `engine`, `engine_label` (`PyTorch, 4-bit from <name>` or `llama.cpp, Q6_K from <name>`), `gguf`, `gguf_exists`, `gguf_stale`, `gguf_stale_line`, `vram_used_mb`, `vram_total_mb` and `gguf_export`

- `GET /api/chat/state` → `{server:{running,state,port,model,base_url,memory,jspace,hint}, conversations:[{id,title,updated_at,turns}]}`; `memory` and `jspace` are what the running server reports in `/health`, `hint` is one plain line while no server runs
- `GET /api/chat/conversations/{id}` → `{id,title,created_at,updated_at,messages:[{role,content,memory?,jspace?,timings?,model?,created_at?,stopped?}]}`; 404 when it does not exist
- `POST /api/chat/conversations` body `{title?}` → `{id,title,created_at,updated_at,messages:[]}`
- `PUT /api/chat/conversations/{id}` body `{title?, messages}` → `{ok,id,title,updated_at,turns}`; the title falls back to the first user message, and the file is capped at 4 MB
- `DELETE /api/chat/conversations/{id}` → `{ok:true}`
- `POST /api/chat/stream` body `{messages,system?,temperature?,max_tokens?,use_memory?}` (the default `max_tokens` is 1024: the answer only, and the server's `prompt + max_tokens` must fit the model window) → `text/event-stream`; the console sends a normal `/v1/chat/completions` request with `stream: true` and copies the server's frames through unchanged, so the page sees the server's own `memory`, `jspace`, `timings` and `usage`. 409 while no server runs. A client that stops reading closes the upstream socket, and the server cancels the decode
- `GET /api/chat/turns/{id}/{index}` → `{jspace, memory}` for one saved answer, read back after a reload; `index` is the position in `messages`. Each half has `found`, `source` (`store`, `conversation` or `none`) and one plain `line` when nothing was found. `jspace` carries the readout file's values with long arrays cut to 8 plus a count, and the matching `memory_record`; `memory` carries the evidence pack (`query`, `tokens`, `confidence`, `sources`, `rendered`), the full text of each source record, and what the server sent at the time. 400 for an out-of-range index, 404 for an unknown conversation or a message that is not an answer
- `GET /api/chat/graph?project_id=&limit=200` → `{per_project:true, project_id, shared:true, line, counts:{nodes,edges,records}, nodes:[{id,type,name,confidence,degree}], edges:[{src,dst,relation,status,confidence}], meta}` from the memory snapshot. `project_id` is required and reads that project plus `shared`; no project returns 400 with `project_id is required; pass all_projects=true only for an explicit whole-store admin read`. `all_projects=true` alone is the explicit admin whole-store read and returns `per_project:false`, `all_projects:true`, `line:"All projects (admin view)."`. Both a project and `all_projects=true` returns 400. `limit` is 1 to 500.

- `GET /api/code/state?folder=` → `{server, tasks:{items:[...]}, defaults:{auto_safe,command_timeout_s,max_steps,max_minutes}, limits:{max_read_bytes,max_write_bytes,blocked,commands}, default_folder}`
- `GET /api/code/folders?path=` → `{path,parent,roots,entries:[{name,path}]}`; folders only, no files. 400 when the path is not a folder
- `GET /api/code/tasks?folder=` → `{items:[{id,folder,goal,state,end_reason,created_at,steps,files,commands}]}`, newest first. A stored record still marked `running` with no live task reads as `interrupted`
- `POST /api/code/tasks` body `{folder,goal,auto_safe?,command_timeout_s?,max_steps?,max_minutes?}` → the task record; 400 for a folder that is not a folder, an empty goal or an unknown field, 409 while no server runs or another task is still running. The caps are a ceiling: 25 steps, 8 minutes, 60 s per command
- `GET /api/code/tasks/{id}` → the task record: `{id,folder,goal,model,state,created_at,started_at,ended_at,end_reason,settings,steps,files,commands,snapshot,raw_text}`. `state` is `running`, `waiting`, `done`, `stopped`, `failed`, `step_cap`, `time_cap`, `bad_json` or `interrupted`. Every step is `{index,kind,state,args,started_at,ms,error?,path?,entries?,entries_total?,text?,bytes?,truncated?,argv?,safe?,approved?,exit_code?,timed_out?,output?,diff?,git_status?,summary?}`; `state` is `running`, `waiting`, `ok`, `refused`, `timeout` or `done`
- `POST /api/code/tasks/{id}/stop` → the record, already `stopped`; it also kills a command that is running
- `POST /api/code/tasks/{id}/approve` body `{index,approve}` → the record; 409 when that step is not waiting
- `POST /api/code/tasks/{id}/undo` → `{task,restored,created,git,note}`; restores the snapshot of the files the task wrote, lists files the task created without deleting them, and returns the git diff taken before the task

Errors: HTTP status + `{"error":{"message","type","code"}}`, with `detail` kept
as an alias for the dashboard. This is the same envelope the inference server
uses. No auth; server binds loopback only. Mutating requests require
`X-TrainWebsite: 1` and a same-origin `Origin` when present.

## Summary shape

```json
{"id":"20261208-120000-ab12","name":"...","state":"running","model":"non-moe",
 "dataset_id":"...","step":25,"max_steps":100,"loss":4.2,"eval_loss":4.0,
 "best_eval":4.0,"best_step":25,"token_acc":0.31,"ppl":54.6,"tok_s":820,"elapsed":120.5,"eta":360.0,
 "vram_gb":7.1,"created_at":"...","started_at":"...","finished_at":null,
 "error":null}
```

## Frontend

`web/index.html`, `web/app.js`, `web/styles.css`. No build step, no CDN at
runtime. Vanilla ES modules + hand-rolled canvas charts. Dark console style:
near-black background, thin borders, monospace numerals, one accent per run.
Sections: Overview, Datasets, Runs, Export, Doctor. The nav entry `07 Internals`
opens `web/internals.html`. Must stay usable at 1280×800 and degrade to one
column at 900 px.

## Internals viewer

`web/internals.html` + `web/internals.js` show what the model and the memory
store are doing. The page has three tabs:

| Tab | State |
|---|---|
| J-Space | Built (phases 3 and 4 of `TrainWebsiteExpansion.md`). Title: "J-Space — logit lens, Jacobian row, steering", with the note "logit lens plus one exact Jacobian row, not the corpus-averaged J-lens". |
| Graph | Built. Nodes, edges, contradictions and a node detail panel. |
| Graph RAG | Built (phase 2 of `TrainWebsiteExpansion.md`). Title: "Graph RAG trace", with seeds and hops on the left, the pack items with channel and confidence in the middle, and the rendered `prompt_block()` text with the timings on the right. |

The graph is drawn with Cytoscape.js 3.35.0 (MIT), vendored at
`web/vendor/cytoscape.min.js`. There is no CDN call and no build step, so the
page works offline.

### Endpoints

All reads are `GET` and serve the snapshot copy. Every `POST` needs
`X-TrainWebsite: 1` like every other mutation; the capture `POST` also starts a
job, which is described under J-Space below. The J-Space and Graph RAG tabs
share a Cancel button, a History list and a JSON export; they are described
under Cancel, history and export (phase 5).

| Method | Path | Query / body | Returns |
|---|---|---|---|
| GET | `/api/internals/status` | — | `{store, snapshot, graph, views, trainer, error}`; `views` says which tab is available and why not, `trainer.active` is the run that owns the GPU |
| POST | `/api/internals/snapshot` | — | `{ok, path, bytes, taken_at, method, source_bytes, source_modified_at}`: a new snapshot copy |
| GET | `/api/internals/graph` | `types` (comma list), `as_of` (ISO instant), `limit` (default 500, max 2000), `expired` (default true) | `{nodes, edges, meta}`; `meta` holds `node_count`, `edge_count`, `truncated`, `types`, `relations`, `snapshot_taken_at` |
| GET | `/api/internals/graph/node/{node_id}` | — | `{node, neighbours, records, assertions, meta}`; 404 for an unknown id |
| GET | `/api/internals/contradictions` | `status` (default `disputed`, `all` for every row), `limit` (default 200) | `{items, meta}`; each item carries both assertions |

`limit` is a ceiling on graph elements, not on nodes alone. When the view is
trimmed, `meta.truncated` is true and the page says so. `as_of` keeps only what
existed at that instant: an edge whose validity window does not contain the
instant is dropped. An expired edge is otherwise kept, and the page draws it
faded.

### J-Space capture (phases 3 and 4)

The J-Space tab runs a capture and draws it while it runs: type a prompt, pick
an export, press Run, and the layer x token grid fills one layer at a time. A
click on a cell picks that layer and position for the steering panel and shows
that cell's top-1, confidence, KL to the final layer, entropy and top-k token
ids; the bar chart always shows the Jacobian row the capture recorded, at its own
layer and position. The panel runs a second capture with `steer` set and shows
the baseline, the steered pass and the matched random control, with `restored`
and `changed` for each.

| Method | Path | Query / body | Returns |
|---|---|---|---|
| POST | `/api/internals/jspace/capture` | `{model, prompt, layers?, positions?, top_k?, target_token?, jacobian_layer?, steer?}`; `steer` is `{layer?, scale?, target_token?, seed?, direction?}` or `false`. `direction` must be `jacobian`: a random steer arm would draw the same vector as the control (same seed), so the comparison would be meaningless | `{job_id}`; 409 while a training run is active, 409 while another capture runs, 422 for a bad body |
| GET | `/api/internals/jspace/jobs` | — | `{items}`: recent captures, newest first, 20 at most |
| GET | `/api/internals/jspace/jobs/{job_id}` | — | the job state, and the finished result when there is one |
| GET | `/api/internals/jspace/jobs/{job_id}/events` | — | SSE: replays the events written so far, then tails them and closes after `done` or `error` |

`GET /api/internals/status` now reports `views.jspace` too: whether a capture is
possible, why not, and whether one is already running. The page reads the model
list from `GET /api/models`.

Event names on the stream, with the fields that matter to the page (a few are
sent for a later view and the page ignores them):

| Event | Fields |
|---|---|
| `status` | `stage`, `text`: loading, tokenizing, capturing, lens, jacobian, steering |
| `meta` | `model`, `model_hash`, `prompt_sha256`, `tokens`, `token_texts`, `layers`, `positions`, `top_k`, `precision`, `quantized`, `warning`, `note` |
| `layer` | `layer`, `top1`, `topk`, `top1_text`, `confidence`, `kl_to_final`, `entropy`, `positions` (one value per captured position) |
| `final` | `final_top1`, `final_top1_text`, `positions` |
| `jacobian` | `layer`, `position`, `target_token`, `target_logit`, `gradient_norm`, `top_dimensions` (`index`, `value`), `method` |
| `stage` | `stage` (baseline, steered, restored), `top1`, `top1_logit`, `target_token`, `target_logit`, `control` |
| `intervention` | `kind`, `layer`, `positions`, `scale`, `target_token`, `baseline_top1`, `intervened_top1`, `target_delta`, `delta_norm`, `changed`, `restored`, `control` |
| `control` | `comparison`: `steered_delta`, `control_delta`, `excess`, `ratio`, `matched` |
| `done` | `elapsed_s`, `events`, `result_path` |
| `error` | `message`, `type` |

The capture is one short process (`trainer/internals.py`): it loads the export
once, writes the events, writes `result.json` and exits. It is not a warm
worker; that is Phase 5. Because of that, moving the scale slider and pressing
Run steering starts a new capture, and so does a second prompt.

One GPU tenant, the same rule as `POST /api/doctor`, enforced in both
directions: a capture is refused with 409 while a training run is active, a
second capture is refused while one is running, and a **training run** started
during a capture is refused with 409 too, because the capture already holds a
loaded model. The graph and snapshot tabs are CPU-only and stay available during
a run.

The matched control takes both norms on the CPU. The Jacobian row that seeds a
steering run lives on the GPU, so a CPU norm on one side and a GPU norm on the
other mixed devices and failed on the owner's card. A regression test covers it.

### Capture safety

`trainer/internals.py` refuses to load a model unless `TRAINWEBSITE_JSPACE=1` is
in its environment. Only the console sets it. A normal training run never sets
it, never passes a lens callback and never starts this script, so training loss,
the model code and the inference server are unchanged. The new `progress`
callbacks on `logit_lens` and `intervene` default to `None` and are off unless a
caller asks for them.

Precision: the capture uses bf16 when the free VRAM covers the weights plus one
forward pass, and 4-bit with a warning when it does not. The page shows which
one was used. A lens on 4-bit weights is approximate: the numbers are close, not
exact.

Caps, so one capture cannot exhaust memory: 12 layers, 32 positions, 512 prompt
tokens, `top_k` at most 20, 512 MiB per lens readout, 2048 MiB for the whole
readout (`DEFAULT_MAX_TOTAL_LOGITS_BYTES` in `bubba/cognition/jspace/lens.py`),
and a steer scale within +/-16. A body over a route limit is a 422; a capture
that would exceed a runtime cap ends with an `error` event and no result.

The PEFT norm lookup is not a new fix: `bubba/cognition/jspace/hooks.py` already
resolves every path through `_LAYER_PATHS`, and `final_norm()` walks the
prefixes of `layer_prefix()`, so the lens finds the norm on a
`base_model.model.model` wrapper as well.

A capture writes only under `TrainWebsite/data/internals/jobs/<job_id>/`:
`request.json`, `events.jsonl`, `result.json` and `capture.log`. The last 20 jobs
are kept. It never reads or writes `store/`. `job.json` never holds the prompt
text or a hash of it: it records the prompt length (`prompt_chars`) only. The
prompt text and its `prompt_sha256` live in `request.json`, `events.jsonl` and
`result.json`, all of which are local to this machine.

### Store safety

The viewer never opens `store/memory.sqlite3` with SQLite. It reads
`memory.sqlite3` and `memory.sqlite3-wal` with a plain file copy into
`TrainWebsite/data/internals/shadow.sqlite3`, then reads that copy with
`mode=ro` and `PRAGMA query_only=ON`.

Why: the store is in WAL mode. A read-only SQLite open of a WAL database still
writes `memory.sqlite3-shm`, and on Windows that open failed outright. A plain
file copy touches no lock file and no shared-memory index.

A snapshot refreshes only on the "Refresh snapshot" button, and at most once
every 60 s. The page shows the time of the copy: "Snapshot taken at HH:MM:SS.
Nothing here writes to the live store." A copy taken during a trainer write can
miss the newest row; press the button again after the write.

### Graph RAG trace (phase 2)

The Graph RAG tab answers one question: why did an answer come out the way it
did. It runs the production retrieval path on a throwaway copy of the store and
returns every step of it: the seeds, the two-hop walk, the pack items and the
exact text the model receives. Nothing is re-implemented.

| Method | Path | Query / body | Returns |
|---|---|---|---|
| POST | `/api/internals/rag/trace` | `{query, budget="standard", max_tokens?, reason?, limit?}` | the trace payload below, or one of the errors in the next table |
| GET | `/api/internals/rag/latest` | — | `{trace}`: the newest trace record on disk, or `null` |

| Status | Cause |
|---|---|
| 403 | no `X-TrainWebsite: 1` header (the page sends it) |
| 422 | the body breaks a route limit: an empty query, more than 2000 characters, an unknown budget, `max_tokens` outside 256..262144, or `limit` outside 1..120 |
| 400 | a whitespace-only query, or `deep` without a reason of 12+ characters (the retriever's own rule) |
| 404 | there is no store to copy |
| 503 | the copy or the database fails, including a vector row that points past the end of a missing shard |

The trace is CPU only: no model, no GPU. It can run while a training run holds
the card. One trace at a time inside a process: a module lock serialises them.
Two processes can trace at once, each in its own sandbox, because the trace id
ends in a 4-hex random tail. The query is used exactly as the request sent it:
no part of it is trimmed, so the pack's `query=` attribute is the text you
typed. Only the empty check ignores surrounding spaces.
`GET /api/internals/status` reports `views.rag`; `rag_trace.availability()` also
gives the store size, its modified time and the number of kept traces.

**The copy.** `data/internals/traces/<trace_id>/store/` holds
`memory.sqlite3`, its `-wal`, `raw/` and `vectors/`, taken with plain file
copies. The WAL is folded into the copy with `PRAGMA journal_mode=DELETE` and
checked with `quick_check`, whose result is read: a damaged copy fails with a
503 before any retrieval runs. The live store is never opened by SQLite, for the
reason given under Store safety.

The whole `traces/<trace_id>/` directory is removed after a trace, not only
`store/` inside it: opening the memory fabric also creates `vault/`, `inbox/`
and `reports/` in that directory, so the sandbox goes as one piece. The caller
can set `keep_copy` to keep it for a look (tests and debugging only). A
`rag-<trace_id>.json` record is kept, and the newest 10 stay; pruning also
removes their sandboxes, and removes a sandbox older than 10 minutes that has no
record.

**Nothing persists.** `persisted: false` and `store_written: false` mean what
they say: nothing from the trace reaches the live store. The pack is built with
`build_evidence(persist=False)`, which skips the `evidence_pack` insert and the
`records.touch()` bump on up to 10 hits. That is the only difference from a real
query: no audit row and no access count. Hits, items, tokens and text cannot
change, so a trace shows what a real query returns.

**What the trace holds.**

| Part | Fields |
|---|---|
| `seeds` | every hit in fusion order: `record_id`, `kind`, `score`, `channels`, `confidence`, an excerpt, and `used`, which marks the first 12 as the graph seeds |
| `seed_nodes` | `id`, `name`, `type`, `confidence`, `hop` (0 at a seed), and `how`: `record` when the node's `source_record` is one of the seed records, `query` otherwise. The label is this module's reading, not the retriever's account |
| `walk` | `seed_count`, `nodes`, `edges`, `max_hops`, `items_produced`, `items_unplaced`, and `graph_items`: each emitted graph item with `hop`, `kind` (edge or node), quote, confidence and `source_ids`. An edge item also carries `edge_id`, `relation`, `src`, `dst`, `src_name` and `dst_name`; a node item has none of those |
| `items` | the pack in pack order: `index`, `record_id`, `kind`, `graph`, `channels`, `confidence`, quote, `summary`, `source_ids`, `truncated`; `items_total` and `items_truncated` sit beside the list |
| `pack` | `id`, `budget`, `tokens`, `max_tokens`, `items`, `graph_items`, `confidence`, `stopped_short`, `per_item_chars` |
| text | `plan` (the retriever's own plan), `rendered`, and `prompt_block()` |
| `timings_ms` | `search`, `graph` (seed nodes, walk and graph items), `pack`, `retrieve`, `copy`, `total` |

`hop` is 0 for a node at a seed and for an edge whose two ends are both seeds,
and 1 or 2 after that.

Item quotes in `items` and `walk.graph_items` are cut at 400 characters, seed
excerpts at 200 and item summaries at 300. `items` shows at most 60 rows, and
`items_truncated: true` with `items_total` says so instead of dropping rows
silently. The `prompt_block` is never cut, so the text the model gets is the text
on screen.

| Limit | Value | Where it is enforced |
|---|---|---|
| query | 2000 characters | `RagTrace.query`, and `rag_trace.MAX_QUERY` again in the recorder |
| `limit` | 1..120 hits | `RagTrace.limit` |
| `max_tokens` | 256..262144 | `RagTrace.max_tokens`, then `build_evidence` |
| budget | `cheap` (2048), `standard` (8192), `deep` (253,952) | `MemoryConfig.budgets`; `deep` needs a `reason` of 12+ characters, in `build_evidence` |
| hits | 25, or 120 for `deep`, or `limit` | `graphrag.DEFAULT_HIT_LIMIT` / `DEEP_HIT_LIMIT` |
| graph seeds | 12 | `graphrag.SEED_RECORDS` |
| graph items | 6 | `graphrag.DEFAULT_MAX_GRAPH_ITEMS` |
| hops | 2 | fixed in `trainer/rag_trace.py` |
| walk | 60 nodes, 100 edges | `graph.traverse`, inside `graph_evidence_items` |

The vector channel is reported, not hidden. Today the store's 49 vectors belong
to the retired `hashing-1024` embedder while the active embedder is
`hashing-1024-v3`, so the index reads no rows and the fusion is lexical only.
`channels` carries `embedder`, `dim`, `vector_rows`, `other_models` and a `note`,
and the page prints the note under the channel line. `warnings` does not repeat
it: it carries real problems only, such as an empty pack, graph items that did
not fit the budget, or a kept copy. The trace does not re-embed and does not
retire the old shard: `scripts/retire_embedder_shard.py` is untouched.

### Cancel, history and export (phase 5)

| Method | Path | Body | Returns |
|---|---|---|---|
| POST | `/api/internals/jspace/jobs/{job_id}/cancel` | — | `{job_id, state, removed, was_running}`; 404 for an unknown id; `was_running: false` and `removed: false` when the capture had already finished |
| POST | `/api/internals/rag/cancel` | — | `{cancelled}`: true when a trace was running and took the flag |
| GET | `/api/internals/history` | — | `{items, limit, note, restart_loses_it}`: the last 20 captures and traces, newest first |
| GET | `/api/internals/jspace/jobs/{job_id}/export` | — | the capture's `result.json` as a download; 404 when there is no result |
| GET | `/api/internals/rag/trace/{trace_id}` | — | `{trace}`: one record from memory or from `traces/<id>.json`; 404 when it is gone |
| GET | `/api/internals/rag/trace/{trace_id}/export` | — | the recorder's JSON as a download, or the same payload from the history row when the file is pruned; 404 when it is in neither memory nor `traces/` |

**Cancel a capture.** For a running capture the manager kills its process tree,
which frees the card, writes one `error` line into `events.jsonl` so a page that
is still streaming sees why its stream ended, writes `state: stopped` into
`job.json`, and then removes the job folder: no sandbox, no log and no
`result.json` are left behind. A capture that already finished is left alone,
because its folder is the record of what it did: the call returns 200 with
`was_running: false` and `removed: false` instead of an error, and its history
row keeps its final state (`completed`), because `stop()` returns before it
reaches any history update. A second cancel of a capture that was already
stopped is a 404 `capture not found`: the folder that `stop()` removed is what
the id is validated against, so the 200 with `was_running: false` applies only
to a capture that finished and still has its folder.

**Cancel a trace.** `POST /api/internals/rag/cancel` sets a flag that the
recorder checks between its steps: before and after the copy, after the search,
after the two-hop walk and before the pack. A cancelled trace raises, its
sandbox is removed by the same `finally` that removes a finished one, and no
JSON record is written, so a cancelled trace leaves nothing behind and never
appears in the history. **A trace takes about 150 milliseconds**, so the flag is
for a slow trace (a `deep` budget on a large store) and usually arrives after
the trace has already finished; the button is honest about that rather than
pretending to interrupt 10-millisecond steps.

**History.** `GET /api/internals/history` serves `app/history.py`, a list held in
the server process: at most 20 entries, newest first, and a repeat of the same
kind and id replaces its old row instead of adding a second one. A capture is
remembered when it starts and updated when it ends, including when it is
stopped. A trace row keeps its whole
payload in memory, so reopening a trace does not depend on the ten-file JSON
ring; a capture row keeps only its job id and the page replays its
`events.jsonl` through the SSE route. **The list is lost when the server
restarts.** The files under `data/internals/jobs` and `data/internals/traces`
stay, so a capture or trace can still be found there, but the list itself starts
empty and the page says so.

**Export.** The capture export serves the capture's `result.json` as a file. A
capture with no result does not export: a stopped capture has no folder left at
all (404 `capture not found`), and a failed capture keeps its folder but writes
no result (404 `this capture has no result to export`). The trace export serves
the `rag-<trace_id>.json` record, and when that record has already been pruned
out of the ten-file ring it serves the same payload rebuilt from the in-memory
history row. Both trace routes therefore read memory first: a pruned trace is
still readable and exportable until the server restarts, and only after a
restart, with the file gone as well, is it a 404 (`this trace is no longer on
disk`). The download name says what it is and when it ran, and holds only
`[A-Za-z0-9._-]`: `jspace-capture-<model>-<YYYYmmdd-HHmmss>.json` and
`rag-trace-<question>-<YYYYmmdd-HHmmss>.json`. `<model>` is the model id with
every run of characters outside `[A-Za-z0-9._-]` replaced by `-`, trimmed of
dashes and dots, cut at 60 characters, and `model` when nothing is left.
`<question>` is the first 40 characters of the question, lowercased, with every
run of characters outside `[a-z0-9]` replaced by `-` and the dashes trimmed, and
`question` when nothing is left, so a question with no ASCII letters or digits
at all gets the name `rag-trace-question-<stamp>.json`.

**One tenant at a time (unchanged).** A capture refuses with 409 while a
training run holds the GPU and while another capture runs; a training run
refuses with 409 while a capture holds the model. A trace needs no GPU and no
model, so it runs during a training run.

### Deviations from the plan

| Plan said | Built as | Why |
|---|---|---|
| Phase 3 proof: a capture on `exports/bubba-154m-hf` streams 8 `layer` events then `done` | Tests run the capture against a tiny in-process model, and the manager against a fake process. A capture on the 154M export is a manual check. | A test suite cannot load a real export on a machine without the GPU free, and a 154M load would put a minute and a few hundred MB into every run. |
| Copy the store with `Connection.backup()` from a `mode=ro` open | Copy `memory.sqlite3` and its `-wal` as files, then fold the WAL into the copy | The read-only open of a WAL store writes `memory.sqlite3-shm`, and Windows refused it |
| A warm capture worker that keeps the model loaded | One-shot subprocess per capture | Owner decision, twice: a warm process on a 12 GB card is extra risk for little gain, so it is not built at all (not even in phase 5). Each capture loads the model again |
| A `progress` callback only on the lens | Also on `intervene` and `random_direction_control`, with the stages baseline, steered and restored | The steering panel wants the baseline before the steered result |
| The phase 2 recorder runs "against the shadow copy" | Each trace takes its own fresh copy under `data/internals/traces/<trace_id>/store` | The shared `data/internals/shadow.sqlite3` has no `raw/` or `vectors/` beside it, so graph citations would resolve to nothing and the vector index would be empty; and a write-enabled store reused as a sandbox would race with the graph tab |
| The trace builds a pack "without `build_evidence()`'s insert" | `build_evidence(persist=False)` skips the insert and the access-count bump; the copy is still taken | `VectorIndex.__init__` creates its shard directory and writes `meta.json` on open, and `MemoryFabric` opens the database read-write, so even a no-insert call needs a copy to write into |
| The plan's middle column shows "seeds → hop 1 → hop 2" as the retriever reports them | The hop label is derived by a breadth-first walk over the same subgraph the retriever returned | The retriever returns no depth per item. The label is a display aid and is not part of the pack |
| Section 6.3 sketched `seeds[].rrf`, `hop1` and `hop2[].via_edge` | The payload reports `seeds[].score`, `seed_nodes[]` and `walk.graph_items[]`, each with a `hop` integer | The retriever returns RRF-fused scores, not separate channel ranks, and one flat walk, not per-hop buckets. Per-hop buckets would have to be invented |

## Snapshots and the current weights (piece C1b)

One folder per model name under one of the `model_roots` in
`../configs/paths.json` holds the weights the next run starts from. Its name
never changes, so the Server and Chat pages keep the same id (`bubba-1_785b-moe`,
`bubba-1_785b`). The roots are searched in order, first match wins, so a model
that moved to another disk is found under its own name without a second copy
being listed. `datasets_root` and `snapshots_root` come from the same file: no
path is written in two places.

**Before every run** the console copies that folder into
`<snapshots_root>/<folder>-<YYYYmmdd-HHmmss>/` and writes `snapshot.json` there:
`model`, `name`, `folder`, `kind`, `created_at`, `step`, `tokens_total`,
`bytes`, `size`, `note`. The copy is checked against the free space first. If
the copy fails, the run is marked `failed` with the reason and **no trainer is
launched**. The run config then carries `snapshot_id`, `base_tokens` and
`base_step`.

**After a run finishes** (state `completed`, not stopped) the trainer's exit is
followed by `trainer/export.py --kind merged --out-dir <staging>` and the result
is swapped into `exports/<folder>`: the old folder is renamed aside, the new one
renamed in, the old one removed. `lineage.json` is written there with `model`,
`name`, `folder`, `base`, `run_id`, `date`, `step`, `tokens_total`, `note`. The
status gets `merge` = `{state, message, model, tokens_total}`, and `tokens_total`
= `base_tokens` + this run's `tokens_seen`. A merge that fails leaves the run
`completed` with `merge.state = "failed"` and its reason; the current weights do
not change.

**Routes**

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/api/snapshots` | — | `items[]`, `models[]`, `count`, `disk`, `target_tokens`, `busy`, `low_warning` |
| POST | `/api/snapshots/{snapshot_id}/rollback` | — | `snapshot`, `model`, `guard_snapshot`, `tokens_total`, `message` |
| DELETE | `/api/snapshots/{snapshot_id}` | — | `snapshot`, `message` |

`POST /api/snapshots/{id}/rollback` first takes a new snapshot of the current
weights (note `taken before rolling back to <id>`), then copies the chosen
snapshot into the model folder and writes its lineage. `DELETE` removes that one
snapshot folder. Both refuse with 409 while a snapshot, merge or roll back is
running. `disk.low` is true below 20 GB free, and `low_warning` then carries the
sentence the page shows.

**Token count.** `tokens_total` adds this run's tokens to the base's total and
never restarts. The percent uses `target_tokens` from
`configs/training-target.json` (0 = not set), and is `null` until the owner sets
it.

**The merged base check.** `python trainer/checkbase.py --model <folder>` loads
the folder and compares `bus.disabled` with the exported `disabled_sidecars`
(`adapter.json` for a run, `config.json` for a merged folder). Exit 0 means the
graph matches. `trainer/export.py` also proves that a zero adapter changes no
weight.

## The context limit and its cost (piece C1c)

The Server page picks the context limit before the model goes live. The steps
are 4k, 8k, 16k, 32k, 64k, 100k, 128k, 176k and 256k, and the default is 32k
(piece C2b: 32k trains easily on the owner's machines; the top stays 256k).
The model's own window (`max_position_embeddings`, 262,144 for both 1.785B
exports) is the ceiling: the page never offers more, and the route refuses more
with 400. 1M is not possible with this model, and the page says so in one line.

The chosen limit is saved in `data/serving.json` as `context_limit` and passed
to the server as `--max-model-len`. A start with no limit keeps the saved one.

**The estimate is computed by the server** (`app/estimate.py`), never only in
the page:

- weights: the size of `model.safetensors` on disk. The sidecar weights live in
  that file, so one measured number covers weights and sidecars.
- cache: `2 x layers x kv_dim x bytes per value x limit`. The cache is paged
  (256-token pages) and grows as tokens arrive, so this is the size at the
  limit, not at start.
- attention: four blocks (query, key, value, output) of one layer,
  `4 x heads x limit x head_dim x bytes per value`. The model calls
  `scaled_dot_product_attention`, so the full score matrix is never held; its
  size is reported as `attention.full_bytes` and is not counted.
- logits: `vocab x bytes per value`, the last position only (piece C1d). The
  old path, one row per prompt token, is kept in `logits.full_bytes` and shown as
  a note.
- activations: `2 x limit x intermediate x bytes` for the MLP's gate and up
  tensors plus `2 x limit x hidden x bytes` for the hidden states. The whole
  prefix runs on every step of the non-cached path, so this is live too.
- card: `torch.cuda.get_device_properties(0).total_memory`, read from the
  machine. No number is hard-coded.
- verdict: total/card `<= 0.50` fits easily, `<= 0.80` fits, `<= 1.00` tight,
  above that will not fit. No CUDA gives `unknown`.

| Method | Path | Query / body | Returns |
|---|---|---|---|
| GET | `/api/serving/estimate` | `folder`, `limit` | the numbers above, `limits[]`, `window`, `formula`, `note`, `caveat` |
| POST | `/api/target` | `{target_tokens}` | `{target_tokens}` |

`POST /api/target` writes `configs/training-target.json`. Every percent on every
page reads that file, so one save changes the run metadata, the snapshots and
the model cards together. 0 clears the goal.

**The token goal** is 22,000,000,000,000 (22T), the LFM3 1.7B pre-training amount,
with both sources in `configs/training-target.json`. A percentage is the token
count below against this goal, and `POST /api/target` refuses a goal below that
count.

**Model cards.** `GET /api/serving/models` gives each local model `params`,
`tokens_total`, `goal_tokens`, `percent` and `token_line`, for example
`1.785B params, 6.06T / 22T tokens, 132 steps, 28%`, or `1.785B params, 0 tokens,
0 steps, goal not set`. A model that is not local has no percent and no token
line. The Chat page shows the same line for the model it is talking to.

**One token count.** `tokens_total` is base training plus every run of that
model, as one number. The base half comes from `base_tokens` in the model
folder's `lineage.json` (the OLMoE base states 5.133T: its paper's figure for
1.3 epochs), the own half from `metrics.model_usage()`, which sums every run
ever made for it. The split stays in `token_split()` for the maths and is never
printed beside the number: the pages say `6.06T tokens`, not `5.13T + 923M`.
The line reads `6.06T / 22T tokens`, one number and the goal.

## The last token's logits (piece C1d)

The serving path asks the model for the last position's logits only:
`_Session.prefill` passes `num_logits_to_keep=1` to the wrapper and
`logits_to_keep=1` to the core through `CachedDecoder.prefill`. Before this, the
answer built the logits of every position (13.1 GB at 100k) and the
`[:, -1, :]` slice kept the whole tensor alive for the whole answer.

Nothing else changed: the weights, the model code and the training path are
untouched, and the token ids are identical. `tests/test_logits_keep.py` proves it
on the small export (the new path and the old full-tensor path give the same
greedy ids), and on a fake model (one row, equal to the last row of the full
tensor).

The estimate follows the new path: `logits` is `vocab x bytes` (131 KB), and
`logits.full_bytes` keeps the old figure so the change is on the record. It also
counts `activations` (the MLP's gate and up tensors plus the hidden states),
which the earlier estimate left out. With a 12.9 GB card: 4k 4.1 GB fits easily,
32k 6.8 GB fits, 64k 9.6 GB fits, 100k 12.9 GB will not fit (4 MB over), 256k
27.7 GB will not fit. That table is the cost at each step, not the default; the
default moved to 32k in piece C2b.

**The token goal** is 22,000,000,000,000 (22T), the LFM3 1.7B pre-training amount,
with both sources in `configs/training-target.json`:
`https://huggingface.co/LiquidAI/LFM3-1.7B` and
`https://www.liquid.ai/blog/lfm3`.

## The Chat model picker (piece C1d)

The Chat page header has a model picker. `GET /api/chat/state` returns `models`:
every local model with the same `token_line` the Server page shows. Choosing a
model starts a new conversation, and the model is saved in the conversation file
(`model`), sent with every turn, and shown again on a reload.

The console still serves one model at a time, so a turn for a model that is not
on the port is refused with 409 and a sentence naming the running model.

## The KV cache store (piece C1e)

The Server page has a cache choice next to the context limit: **Normal (bf16)**,
the default, and **Half size (fp8)**. `GET /api/serving/estimate` takes
`cache=bf16|fp8` (an unknown value falls back to `bf16`) and the cache line
follows it: 36,864 bytes per token at bf16, 18,432 at fp8, so 3.7 GB becomes
1.8 GB at 100,000 tokens. Weights, attention, activations and logits are the
same on both. The payload reports `cache.store`, `bytes_per_value` and a `note`
that says the fp8 cache is not exact.

The choice is saved as `cache_dtype` in `data/serving.json`, reported by
`GET /api/serving/models`, and `POST /api/serving/start` sends `cache` down as
`--kv-cache fp8` on the server command line (no flag means bf16).
`health.kv_cache` reports `store`, and when it is fp8 the reason says the store
rounds K and V to 8 bits.

**It is not the default, and it is not made the default above 64k.** The check
on the 154M export (`tests/test_kv_precision.py`) gave the same greedy ids with
both stores; the logits moved by at most one bf16 step (0.03 on a logit of 7.3).
That is evidence from an untrained model on a short run, not proof that a
trained model keeps its ids, so the choice stays explicit.

The logits note under the estimate now describes the running path: one position,
131 KB at every limit. The old 13.1 GB figure stays in the API as
`logits.full_bytes` and in no page text.

## The Code page (piece C2)

The Code page is three panes: the file tree on the left, the viewer and editor
in the middle, and the AI panel on the right, always visible. Under them is the
change log. Below 900px the panes become three tabs (Files / Editor / AI), and
the tree pane is on by default.

**Routes.** `GET /api/code/tree` gives one folder level, folders first.
`GET /api/code/file` takes `start` and `count` and returns only that window of
lines plus the total, so a 5,000-line file costs 300 lines on the wire; the page
renders only the rows on screen and asks for the next window as you scroll.
`POST /api/code/save` writes one text file. `GET /api/code/changes` lists every
change in the folder, newest first; `GET /api/code/change` returns one change
with its diff hunks. `POST /api/code/revert` puts one change back and refuses
without `confirm: true`. `POST /api/code/propose` asks the model for a whole new
file and writes nothing; `POST /api/code/apply` is the only writer for a
proposal, and only the Apply button calls it.

**Guards.** Every path goes through `codeguard.resolve_inside`: no `..`, no
absolute path, no symlink, no blocked folder (`.git`, `.venv`, `store`, `vault`,
`runs`, `exports`, `audit` and the rest), no binary file. A file past 4 MB is
refused by the viewer, a text past 200,000 bytes is refused by the writer, and
the editor refuses to open more than 2,000 lines or 100 KB. Each refusal is a
sentence on the page, never a stack trace. A mutation needs the
`X-TrainWebsite` header like every other write.

**Line endings.** A save keeps the file's own line endings: a CRLF checkout
stays CRLF, so a one-line change shows as one line in the diff, not as the whole
file rewritten.

**The change log** merges two sources: the write steps of every agent task
(`data/code-log/<task>.json`) and the owner's own saves (`data/code-log/edits.json`).
Each row shows the path, the task's goal as the reason, added and removed line
counts, who did it and when; opening a row reads its diff. A revert restores the
text from the task snapshot, or from the stored copy for a save, and it is
logged as a change of its own. A change that created the file cannot be
reverted: that would be a delete, and this page does not delete.

**The AI panel** keeps the agent loop (`/api/code/tasks`, approvals, undo) and
adds the smaller path: propose a whole new version of the open file, see it as a
diff, and apply it on a click. A proposal that names another file is refused, so
the panel can only change the file you are looking at. When the file is past the
server's context limit the reason is plain: how many tokens it needs, what the
limit is, and what to do about it.

**The token budget of a proposal** is set by the file, not by the agent loop. The
loop answers with one small action and asks for 140 tokens; a whole file inside a
JSON string needs thousands, and the old shared budget cut every proposal before
its closing brace, which the page then showed as "the reply holds no complete
JSON object". `POST /api/code/propose` now asks for about one token per three
characters of the file, at most 3,072 and never past the server's own context
with 64 tokens to spare, and the reply comes back with `finish` and `budget`. A
reply cut at the limit says so in plain words and names the size it needed. The
agent loop still uses its small budget. A model that writes a short file where it
was asked for one small change is a model habit, not a page error: the diff on
the page is the guard, and only a click writes.

## The Eval page (piece C3)

The Eval page lives at `/eval`, a route in `app/main.py` rather than a static
file, because the static mount is last and would answer first. It has a back
link to `/` and the site's own theme. It carries two forms and one framed
dashboard:

- **Our eval** runs `scripts/evalscope_bench.py`: stage, model, datasets, limit,
  label, engine, context length, batch size and the dataset-args JSON.
- **EvalScope** runs `evalscope eval`: datasets, subsets, limit, model id,
  context length, engine, output folder name and label.

Every field is editable. The defaults come from `scripts/evalscope_bench.py`
itself (`DEFAULT_DATASETS`, `DEFAULT_LIMIT`, `DEFAULT_CTX`, `DEFAULT_DATASET_ARGS`),
so the form cannot drift from the script. Before a button is pressed the page
shows the exact command and the folder and file names the run will write.

**One card, one job.** An eval takes `runs/.active.lock`, the lock the trainer
uses. A card held by a run is refused in a plain sentence that names the run,
for example: "The card is busy: run 20261211-1716 is training. An eval needs the
whole card." The lock is taken before the job folder exists and released in a
`finally` in the watchdog, so a crash cannot leave the card held. The Server
page now checks the same lock before it starts a model server.

**Progress.** `GET /api/eval/status` reads the job's `run.log` tail and turns
the tqdm line into rows done out of rows total plus the dataset running now,
with the elapsed time and the last 40 log lines. The page polls it every 2 s, so
it is never a page that looks dead. When the job ends the page shows the scores
from `scores.json`, the state (done or failed) and the output folder.

**The dashboard.** `evalscope service --host 127.0.0.1 --port 8766 --outputs
<evalscope_root>/reports` runs as a child of this site, so the console's Windows
job ends it with the window. The page checks `/health` before it calls the
dashboard up, and the page frames it so the charts, the report detail and the
compare view are all in one place. Its chart HTML asks for Plotly; the copy at
`<evalscope_root>/static/plotly-2.35.2.min.js` is served by the dashboard itself
(`/static/plotly-2.35.2.min.js`), so the charts draw with no internet. The
dashboard listens on 127.0.0.1 only.

## The overview numbers (piece C4)

The Overview page shows what the console already measured: one tile row for
loss, accuracy, GPU and the run, a second row for the numbers that used to live
on other pages, and one panel of health and one of settings.

**`GET /api/overview`** returns, for one run or the newest:

- `tokens`: `total`, `label`, `goal`, `goal_label`, `percent`, `percent_label`.
  One number, base training plus every run (see "One token count" above).
- `steps`: `done`, `left`, `per_minute`, `eta_seconds`. The pace comes from the
  `step` and `elapsed` fields every step record already carries.
- `snapshot`: the newest snapshot's `created_at`, `size` and `step`.
- `settings`: the whole of the run's `config.json`, not the first seven keys.
- `backup`: the folder at `backup_root` in `configs/paths.json` against the
  owner's 400 GB budget (`config.BACKUP_LIMIT_BYTES`). `backup_root` is in
  `config.PATHS_KEYS`, so `/api/paths` and the settings page read it too. The
  folder is walked at most once a minute.
- `ram`: `used`, `total`, `percent`, `cap_percent` (60), from `psutil`.
- `experts`: the last expert-load record, summarised: `experts`, `counts`,
  `max_share`, `max_percent`, `max_ratio`, `near_zero`, `top[3]`.
- `stability`: `spikes`, `skipped`, `update_norm`, `update_changed`,
  `loss_by_area` and its note.

A value that is unknown is `null` and the page draws `—`. A zero is only ever a
measured zero.

**The expert load.** `trainer/expert_kernel.py` already built
`counts = torch.bincount(...)` for each routed layer and dropped it. It now adds
that tensor into a per-layer accumulator on the card (one elementwise add, no
synchronise), and `take_expert_counts()` makes one CPU read, normalises the 64
shares to sum to 1.0 and clears it. `trainer/train.py` writes `expert_counts`
into the step record every 50 steps. The page draws one bar per expert, marks the
ones below 2% of an even share in red, and states the busiest share, its ratio to
even, and how many are close to never firing.

**Stability.** A step whose loss or gradient is NaN or inf writes no record: it
bumps `skipped_steps` and says so in the status. A loss above twice the running
EMA of the last 50 is flagged `loss_spike: true` and counted in `spikes`. The
weight-update size (`update_norm`, `update_changed`) is the L2 norm of the
adapter change since the last 50-step boundary, not the gradient norm.

**Loss by area.** A batch may carry `area` (a string, or one per sequence). When
it does, the step record carries `loss_by_area` = `{area: {loss, tokens}}`. No row
has that label yet, so the field is absent and the page says so; the plumbing is
in place for the field to arrive.

## Hard rules

- Never write to `../exports/**`, except the one swap that makes a finished
  run's merged result the current weights of the same model name. That swap
  always follows a snapshot of the folder it replaces.
- Never delete an export, a checkpoint or a snapshot that a roll back needs:
  `DELETE /api/snapshots/{id}` removes only that snapshot folder.
- Never load an export whose `model.safetensors` hash does not match its
  `manifest.json`. `TRAINWEBSITE_ALLOW_UNVERIFIED=1` is the only exception, and
  only for a folder with no recorded hash.
- Never spawn a shell string; use argv lists.
- Only one training process at a time.
- Stop must set `runs/<id>/STOP` first, then terminate the process tree.
- The GGUF button produces a **core-only** GGUF (dense 36-block Llama layout)
  and says so in the UI. The faithful Bubba arch needs a llama.cpp C++ port and
  is not shipped here.

## Route index

Every route the app serves, from `app.routes`. `tests/test_contract.py` fails
when one is missing from this file, so this table cannot go stale.

| Method | Route | What it does |
| --- | --- | --- |
| POST | `/api/chat/conversations` | - |
| DELETE | `/api/chat/conversations/{conversation_id}` | - |
| GET | `/api/chat/conversations/{conversation_id}` | - |
| PUT | `/api/chat/conversations/{conversation_id}` | - |
| GET | `/api/chat/graph` | The graph as it is today, with one line saying it is not per project. |
| GET | `/api/chat/state` | - |
| POST | `/api/chat/stream` | - |
| GET | `/api/chat/turns/{conversation_id}/{index}` | What one saved answer used, read back from the store after a reload. |
| POST | `/api/code/apply` | Write a proposal the page has shown. Only a click sends this. |
| GET | `/api/code/change` | One change with its diff, read when the row is opened. |
| GET | `/api/code/changes` | Every change in this folder, newest first. |
| GET | `/api/code/file` | A window of lines, so a big file never arrives whole. |
| GET | `/api/code/folders` | The folder picker: folders only, one level at a time. |
| POST | `/api/code/propose` | The model's new whole file for the open file. Nothing is written. |
| POST | `/api/code/revert` | Put one change back. A real write, and a new entry in the log. |
| POST | `/api/code/save` | - |
| GET | `/api/code/state` | - |
| GET | `/api/code/tasks` | - |
| POST | `/api/code/tasks` | - |
| GET | `/api/code/tasks/{task_id}` | - |
| POST | `/api/code/tasks/{task_id}/approve` | - |
| POST | `/api/code/tasks/{task_id}/stop` | - |
| POST | `/api/code/tasks/{task_id}/undo` | - |
| GET | `/api/code/tree` | One folder level of the tree, folders first. |
| GET | `/api/datasets` | - |
| POST | `/api/datasets/download` | - |
| POST | `/api/datasets/download-all` | - |
| POST | `/api/datasets/import` | Register a folder the owner already has, in place (never copied). |
| GET | `/api/datasets/info` | - |
| GET | `/api/datasets/jobs` | - |
| POST | `/api/datasets/jobs/{job_id}/cancel` | - |
| POST | `/api/datasets/preview` | - |
| GET | `/api/datasets/scan` | What a folder holds, before it is registered. Writes nothing. |
| GET | `/api/datasets/search` | - |
| GET | `/api/datasets/space` | The size a download needs, against the free space on its drive. |
| DELETE | `/api/datasets/{dataset_id}` | - |
| GET | `/api/doctor` | - |
| POST | `/api/doctor` | - |
| GET | `/api/evalscope/reports` | The EvalScope reports on disk. Read only: a run is a command, not a button. |
| GET | `/api/fixed-eval/reports` | The fixed-eval reports: score, noise band, set size and seeds. Read only. |
| GET | `/api/exports/{run_id}/serve-command` | The exact command that serves this run's merged export (TW-25, TW-28). |
| GET | `/api/exports/{run_id}/{file_path:path}` | - |
| GET | `/api/gpu` | - |
| GET | `/api/health` | - |
| GET | `/api/internals/contradictions` | - |
| GET | `/api/internals/graph` | - |
| GET | `/api/internals/graph/node/{node_id}` | - |
| GET | `/api/internals/history` | The last 20 captures and traces, newest first. Lost on restart. |
| POST | `/api/internals/jspace/capture` | Start one capture. 409 while a run or another capture holds the GPU. |
| GET | `/api/internals/jspace/jobs` | - |
| GET | `/api/internals/jspace/jobs/{job_id}` | - |
| POST | `/api/internals/jspace/jobs/{job_id}/cancel` | Stop one capture now and remove its folder. A finished one is left alone. |
| GET | `/api/internals/jspace/jobs/{job_id}/events` | Replay a capture's events, then follow it until ``done`` or ``error``. |
| GET | `/api/internals/jspace/jobs/{job_id}/export` | Download a finished capture's ``result.json`` under a clear name. |
| POST | `/api/internals/rag/cancel` | Ask the running trace to stop. False when none was running. |
| GET | `/api/internals/rag/latest` | The newest trace record on disk, so a reload keeps the view. |
| POST | `/api/internals/rag/trace` | Trace one query: seeds, two hops, the pack and the prompt block. |
| GET | `/api/internals/rag/trace/{trace_id}` | One trace, from the in-memory history first, then from disk. |
| GET | `/api/internals/rag/trace/{trace_id}/export` | Download one trace's JSON under a name that names the question. |
| POST | `/api/internals/snapshot` | Copy the store again. The only write is the throwaway copy. |
| GET | `/api/internals/status` | - |
| GET | `/api/models` | - |
| GET | `/api/overview` | The Overview numbers: one token count, pace, snapshot, settings, backups, experts, stability, RAM. |
| GET | `/api/paths` | Every big folder, whether it is there, how much is in it and how much is free. |
| POST | `/api/paths` | - |
| GET | `/api/processes` | Our own python processes, so nobody has to hunt in Task Manager. |
| POST | `/api/processes/{pid}/stop` | Stop one of our python processes by pid, and nothing else. |
| GET | `/api/run-form/defaults` | The real RAM of this machine and the batch the last run used. |
| GET | `/api/runs` | - |
| POST | `/api/runs` | - |
| DELETE | `/api/runs/{run_id}` | Remove a run folder. An active run is refused with a 409. |
| GET | `/api/runs/{run_id}` | - |
| GET | `/api/runs/{run_id}/checkpoints` | - |
| GET | `/api/runs/{run_id}/events` | - |
| GET | `/api/runs/{run_id}/export` | - |
| POST | `/api/runs/{run_id}/export` | - |
| GET | `/api/runs/{run_id}/log` | - |
| GET | `/api/runs/{run_id}/metrics` | Metrics records. ``tail=false`` pages from ``offset`` (TW-33). |
| POST | `/api/runs/{run_id}/stop` | - |
| POST | `/api/serving/engine` | Save the engine the page starts next. Refused while a server runs. |
| GET | `/api/serving/estimate` | What the server needs in memory at one context limit. Computed here. |
| POST | `/api/serving/gguf` | Point the llama.cpp engine at an existing GGUF file. |
| POST | `/api/serving/gguf/export` | Export the GGUF from the weights folder. Only this button starts it. |
| GET | `/api/serving/log` | - |
| GET | `/api/serving/models` | - |
| POST | `/api/serving/start` | - |
| GET | `/api/serving/status` | - |
| POST | `/api/serving/stop` | - |
| GET | `/api/snapshots` | Every snapshot, the disk it sits on, and the token goal for the percent. |
| DELETE | `/api/snapshots/{snapshot_id}` | Delete one snapshot folder and nothing else. |
| POST | `/api/snapshots/{snapshot_id}/rollback` | Snapshot the current weights, then put the chosen snapshot back. |
| POST | `/api/target` | Save the token goal. Every page reads it from the same file. |
| GET | `/api/eval/defaults` | Both eval forms, filled from the script's own defaults. |
| POST | `/api/eval/preview` | The exact command and the files it will write. Nothing runs. |
| POST | `/api/eval/start` | Start one eval. It takes the card lock or refuses and names the holder. |
| GET | `/api/eval/status` | Rows done, dataset running now, log tail and scores. |
| POST | `/api/eval/stop` | Stop the running eval on this site. |
| GET | `/api/eval/dashboard` | Is the EvalScope dashboard up, and on which port. |
| POST | `/api/eval/dashboard/start` | Start `evalscope service` as a child of this site. |
| POST | `/api/eval/dashboard/stop` | Stop the dashboard this site started. |

## Rebuilt API (/api/v2)

The rebuilt pages use `/api/v2`. Setup is the first-run page; the other eight are the daily pages. The old `/api` table above is kept for the carried tests. This section lists every v2 route so `test_every_route_is_in_contract_md` covers the rebuilt surface too.

| Method | Path |
| --- | --- |
| GET | `/api/v2/health` |
| GET | `/api/v2/setup` |
| POST | `/api/v2/setup/select` |
| POST | `/api/v2/setup/run` |
| POST | `/api/v2/setup/complete` |
| GET | `/api/v2/doctor` |
| POST | `/api/v2/doctor` |
| GET | `/api/v2/processes` |
| POST | `/api/v2/processes/{pid}/stop` |
| GET | `/api/v2/settings` |
| PATCH | `/api/v2/settings` |
| PUT | `/api/v2/settings/folders/{key}` |
| GET | `/api/v2/models` |
| GET | `/api/v2/models/{model_id}` |
| POST | `/api/v2/models/rescan` |
| GET | `/api/v2/datasets` |
| GET | `/api/v2/datasets/search` |
| GET | `/api/v2/datasets/info` |
| POST | `/api/v2/datasets/preview` |
| POST | `/api/v2/datasets/download` |
| GET | `/api/v2/datasets/downloads/{job_id}` |
| POST | `/api/v2/datasets/downloads/{job_id}/cancel` |
| POST | `/api/v2/datasets/import` |
| DELETE | `/api/v2/datasets/{dataset_id}` |
| GET | `/api/v2/train/defaults` |
| POST | `/api/v2/train/preflight` |
| POST | `/api/v2/train/runs` |
| GET | `/api/v2/train/runs` |
| GET | `/api/v2/train/runs/{run_id}` |
| GET | `/api/v2/train/runs/{run_id}/checkpoints` |
| POST | `/api/v2/train/recover` |
| GET | `/api/v2/train/runs/{run_id}/status` |
| GET | `/api/v2/train/runs/{run_id}/metrics` |
| GET | `/api/v2/train/runs/{run_id}/logs` |
| POST | `/api/v2/train/runs/{run_id}/stop` |
| DELETE | `/api/v2/train/runs/{run_id}` |
| POST | `/api/v2/train/runs/{run_id}/export` |
| GET | `/api/v2/train/runs/{run_id}/export` |
| GET | `/api/v2/train/snapshots` |
| POST | `/api/v2/train/snapshots/{snapshot_id}/rollback` |
| DELETE | `/api/v2/train/snapshots/{snapshot_id}` |
| GET | `/api/v2/serve/engines` |
| GET | `/api/v2/serve/status` |
| GET | `/api/v2/serve/health` |
| GET | `/api/v2/serve/estimate` |
| POST | `/api/v2/serve/start` |
| POST | `/api/v2/serve/stop` |
| GET | `/api/v2/serve/logs` |
| POST | `/api/v2/serve/export-gguf` |
| GET | `/api/v2/serve/export-gguf/{job_id}` |
| PUT | `/api/v2/serve/gguf-path` |
| GET | `/api/v2/serve/fixed-eval-reports` |
| GET | `/api/v2/chat/sessions` |
| POST | `/api/v2/chat/sessions` |
| GET | `/api/v2/chat/sessions/{session_id}` |
| PATCH | `/api/v2/chat/sessions/{session_id}` |
| DELETE | `/api/v2/chat/sessions/{session_id}` |
| POST | `/api/v2/chat/sessions/{session_id}/messages` |
| GET | `/api/v2/chat/sessions/{session_id}/stream` |
| POST | `/api/v2/chat/sessions/{session_id}/stream` |
| POST | `/api/v2/chat/sessions/{session_id}/stop` |
| GET | `/api/v2/chat/memory` |
| GET | `/api/v2/chat/tools` |
| PUT | `/api/v2/chat/tools` |
| GET | `/api/v2/memory/status` |
| GET | `/api/v2/memory/projects` |
| GET | `/api/v2/memory/records` |
| DELETE | `/api/v2/memory/records/{record_id}` |
| GET | `/api/v2/memory/graph` |
| GET | `/api/v2/memory/graph/{node_id}` |
| GET | `/api/v2/memory/contradictions` |
| GET | `/api/v2/memory/history` |
| POST | `/api/v2/memory/snapshot` |
| POST | `/api/v2/memory/captures` |
| GET | `/api/v2/memory/captures/{job_id}` |
| GET | `/api/v2/memory/captures/{job_id}/export` |
| POST | `/api/v2/memory/captures/{job_id}/cancel` |
| POST | `/api/v2/memory/rag` |
| GET | `/api/v2/memory/rag/{trace_id}` |
| POST | `/api/v2/memory/rag/{trace_id}/cancel` |
| GET | `/api/v2/memory/rag/{trace_id}/export` |
| GET | `/api/v2/code/tree` |
| GET | `/api/v2/code/file` |
| PUT | `/api/v2/code/file` |
| GET | `/api/v2/code/changes` |
| GET | `/api/v2/code/changes/{change_id}` |
| POST | `/api/v2/code/revert` |
| POST | `/api/v2/code/propose` |
| POST | `/api/v2/code/apply` |
| POST | `/api/v2/code/tasks` |
| GET | `/api/v2/code/tasks/{task_id}` |
| POST | `/api/v2/code/tasks/{task_id}/approve` |
| POST | `/api/v2/code/tasks/{task_id}/stop` |
| POST | `/api/v2/code/tasks/{task_id}/undo` |
| GET | `/api/v2/code/folders` |
| GET | `/api/v2/eval/defaults` |
| POST | `/api/v2/eval/preview` |
| POST | `/api/v2/eval/jobs` |
| GET | `/api/v2/eval/jobs` |
| GET | `/api/v2/eval/jobs/{job_id}` |
| POST | `/api/v2/eval/jobs/{job_id}/stop` |
| GET | `/api/v2/eval/dashboard` |
| POST | `/api/v2/eval/dashboard` |
| DELETE | `/api/v2/eval/dashboard` |
