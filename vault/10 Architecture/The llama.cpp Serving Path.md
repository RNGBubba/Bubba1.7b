---
title: The llama.cpp Serving Path
tags: [serving, llamacpp, gguf, measured, tools]
status: done
updated: 2026-12-12
path: bubba/serving/llamacpp.py
---

The release path is a GGUF file read by `llama-server`, not the Python model. `bubba/serving/llamacpp.py` starts that child, waits for its health, and puts a thin loopback proxy in front of it. The proxy passes `/v1/*` through, with one exception: on `/v1/chat/completions` it puts the configured memory store's top records into one system message and adds a `bubba_memory` result object to a non-stream reply; a stream gets a compact `X-Bubba-Memory` header. The site's chat call, stream frames and `timings` fields keep their shape. `python -m bubba.serving --engine llamacpp` runs in the project's venv, which has no torch; the Python backend is imported only after the engine check.

## How it runs

- The flags and paths come from `configs/serving-llamacpp.json`. The command is built from that file, never from constants in the code.
- One server at a time. A file lock at `.cache/llamacpp/server.lock` refuses a second start with the running pid and port. If a parent dies without stopping its child, the next start reads `server.json`, sees the old server still answering `/health`, and refuses with that pid instead of starting a second model on the card.
- The health gate polls the child's `/health` until it says `ok`, and records the load time.
- The exact argv goes into the log header, into the state file, into `result` of `/health`, and into the banner the CLI prints before it serves.
- `Ctrl+C` and `Ctrl+Break` stop the child and remove the state file. Exit codes: `2` config or context, `3` already running, `1` startup failure.
- `--memory-store` and `--jspace` are refused with a plain message: the child has no hidden states. Memory reaches the prompt from `memory_root` in the config, not from a CLI store path.
- `/health` adds `memory`, `memory_root` and `memory_available`. The proxy opens the one configured store read-only; a request never supplies a store path.

## The exact command

This is the measured 262,144-token command. The port is chosen free at each start; everything else is fixed by the config.

```text
E:\BubbaAI\tools\llama-b13132-cuda12\llama-server.exe -m F:\bubba-cache\lfm3\LFM3-1.7B-F16.gguf --alias lfm3 -ngl 999 -c 262144 -ctk q8_0 -ctv q8_0 -fa on -np 1 --host 127.0.0.1 --port 50719 --seed 42 --cache-idle-slots --jinja --chat-template-file F:\bubba-cache\lfm3\chat_template.jinja --chat-template-kwargs {"enable_thinking":false}
```

| Flag | Why |
|---|---|
| `-ngl 999` | every layer on the GPU |
| `-c 262144` | the context of this row; 4,096 to 262,144 is allowed |
| `-ctk q8_0 -ctv q8_0` | 8-bit key and value cache |
| `-fa on` | flash attention |
| `-np 1` | one slot |
| `--cache-idle-slots` | keep the prompt cache between requests |
| `--jinja` | the chat template drives the turn; its `<tool_call>` output is parsed into `tool_calls` (proven below) |
| `--chat-template-kwargs {"enable_thinking":false}` | the answer goes to `content`, not to reasoning |

`--tool-call-parser` does not exist in build b13132 (`llama-server --version`: 1.1.1-dev, commit 756aea708). The config's `tool_call_parser` is null, and the code passes the flag only if `--help` lists it, so a newer build can turn it on without a code change. With this template, tool calls do not need that flag: `--jinja` alone parses the template's output. This build logs a deprecation warning for `enable_thinking` in `--chat-template-kwargs` and suggests `--reasoning off`; the flag still works here, and the answers land in `content`.

## Measured

Measured on 2026-12-12 on the RTX 3060 (12 GB), LFM3-1.7B-F16.gguf from `F:/bubba-cache/lfm3`, CUDA build b13132. One server per row, stopped before the next started. Each row: load, one tiny warmup request (the first request pays CUDA graph capture), then a document with the code at the top and a question at the end, temperature 0, 64 answer tokens maximum. The speeds come from the shipped command. After each row a second short start adds `-lv 4` and sends one tiny request; that flag changes logging only, not allocation, and it is how llama.cpp prints its buffer sizes.

Prompt speed and generation speed are separate columns: prompt tokens per second is llama.cpp's `prompt_per_second`, generation is its `predicted_per_second`. Wall time is the whole request. "Buffers" is llama.cpp's own model, KV and compute allocation. The script also records the card-wide used figure, but the card is shared with the desktop and that figure is not a per-model number, so it is not the table.

### Official: the warm pass

| Context | Prompt tokens | Prompt tok/s | Generated tok/s | Buffers MiB | Wall s | Load s |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 3,385 | 7,173.6 | 79.4 | 3,393 | 1.0 | 3.54 |
| 8,192 | 7,361 | 5,559.2 | 60.1 | 3,423 | 2.0 | 3.54 |
| 32,768 | 31,077 | 6,769.1 | 70.4 | 3,627 | 5.2 | 3.56 |
| 131,072 | 125,997 | 4,112.3 | 51.5 | 4,527 | 31.4 | 3.54 |
| 262,144 | 252,557 | 2,649.1 | 27.1 | 5,727 | 96.9 | 3.56 |

### Card shared with desktop: the same command, later

| Context | Prompt tokens | Prompt tok/s | Generated tok/s | Buffers MiB | Wall s | Load s |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 3,385 | 3,037.9 | 62.1 | 3,393 | 1.9 | 6.55 |
| 8,192 | 7,361 | 3,134.3 | 47.9 | 3,423 | 3.2 | 7.70 |
| 32,768 | 31,077 | 4,237.3 | 52.4 | 3,627 | 8.2 | 7.67 |
| 131,072 | 125,997 | 3,836.0 | 37.9 | 4,527 | 34.0 | 5.83 |
| 262,144 | 252,557 | 2,575.6 | 37.5 | 5,727 | 99.3 | 6.71 |

The warm pass is the official number. The second run is the same command while the desktop was using the card: load 5.8 to 7.7 s against 3.5 s, and short-context prompt speed about half. A quiet-desktop rerun can come later. The 262,144 row agrees within 3% between the runs (2,649.1 against 2,575.6), so the long number is steady. Generation rows are about 40 tokens and carry sampling noise (27.1 warm against 37.5 shared at 262,144); the prompt column is the reliable one.

The run writes `reports/llamacpp_measure_<date>.json` (gitignored); this machine's is `reports/llamacpp_measure_2026-12-12.json` and holds the shared-card run. The warm pass's console log is `reports/llamacpp_measure_2026-12-12_warm.log` (also gitignored); its speed, wall and load rows are the official ones above. Its VRAM column is the old card-wide figure; the buffer column above comes from the later `-lv 4` probe. The 262,144 prompt is 252,557 tokens, not 262,144: repeating the filler lets the tokenizer merge across the seams and the builder stops short. The window was 262,144. Buffers grow from 3,393 MiB at 4,096 to 5,727 MiB at 262,144; the weights are 3.3 GB and the KV cache grows with the window.

The answer at 262,144, whole:

> The lighthouse keeper's secret code is 47-B. She writes "The sea was calm that evening, and the lamp turned slowly above the rocks" one line each day in her log.

It names the code that sat at the top of a 252k-token prompt and does not loop.

## Tool calls

Tool calls work. `--jinja` parses the template's `<tool_call>` output into a `tool_calls` object on both the normal and the streaming path, with the right function name and JSON arguments. Build b13132 has no `--tool-call-parser`; it does not need one.

The LFM3 template carries tools: it adds a `<tools>` block to the system prompt and renders a call as `<tool_call><function=name><parameter=x>value</parameter></function></tool_call>` (`F:/bubba-cache/lfm3/chat_template.jinja`, 280 lines).

The exact request (temperature 0, two schemas, `tool_choice` names the weather function):

```json
{"messages": [{"role": "user", "content": "What is the weather in Paris right now? Use the get_weather tool in celsius."}], "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City name, for example Paris"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "description": "Temperature unit"}}, "required": ["location", "unit"], "additionalProperties": false}}}, {"type": "function", "function": {"name": "get_time", "description": "Get the current time in a timezone.", "parameters": {"type": "object", "properties": {"timezone": {"type": "string", "description": "IANA timezone, for example Europe/Paris"}}, "required": ["timezone"], "additionalProperties": false}}}], "tool_choice": {"type": "function", "function": {"name": "get_weather"}}, "temperature": 0, "max_tokens": 160, "stream": false}
```

The exact raw reply:

```json
{"choices":[{"finish_reason":"tool_calls","index":0,"message":{"role":"assistant","content":"","tool_calls":[{"type":"function","function":{"name":"get_weather","arguments":"{\"location\":\"Paris\",\"unit\":\"celsius\"}"},"id":"ll0voLkOkEF1888wtVEBj4955jKakwJ9"}]}}],"created":1797066538,"model":"lfm3","system_fingerprint":"b13132-756aea708","object":"chat.completion","usage":{"completion_tokens":26,"prompt_tokens":200,"total_tokens":226,"prompt_tokens_details":{"cached_tokens":0}},"id":"chatcmpl-iFqTkJMYlHOX9ihcqDEX4KBbjniYJ5cn","timings":{"cache_n":0,"prompt_n":200,"prompt_ms":166.503,"prompt_per_token_ms":0.8325149999999999,"prompt_per_second":1201.1795583262765,"predicted_n":26,"predicted_ms":317.894,"predicted_per_token_ms":12.71576,"predicted_per_second":78.64256639005454}}
```

The first tool frame and the last frame, exact:

```text
data: {"choices":[{"finish_reason":null,"index":0,"delta":{"tool_calls":[{"index":0,"id":"facMlnF096dklTpoI9rWM9YqrfPjSQpn","type":"function","function":{"name":"get_weather","arguments":"{"}}]}}],"created":1797066538,"id":"chatcmpl-MGCqSw1ZLmFE5Og9HTV6rS3ZnnNQ6OCV","model":"lfm3","system_fingerprint":"b13132-756aea708","object":"chat.completion.chunk"}
data: {"choices":[{"finish_reason":"tool_calls","index":0,"delta":{}}],"created":1797066538,"id":"chatcmpl-MGCqSw1ZLmFE5Og9HTV6rS3ZnnNQ6OCV","model":"lfm3","system_fingerprint":"b13132-756aea708","object":"chat.completion.chunk","timings":{"cache_n":196,"prompt_n":4,"prompt_ms":16.73,"prompt_per_token_ms":4.1825,"prompt_per_second":239.09145248057382,"predicted_n":26,"predicted_ms":329.727,"predicted_per_token_ms":13.189079999999999,"predicted_per_second":75.82029982379362}}
data: [DONE]
```

The argument fragments between those frames join to `{"location":"Paris","unit":"celsius"}`. The stream's first tool frame carries the name and the opening brace; a caller must collect `delta.tool_calls` by `index` until `finish_reason: "tool_calls"`.

`tool_choice` is enforced, not ignored. The same weather question with `tool_choice` naming `get_time` returned a `get_time` call with `{"timezone":"Europe/Paris"}`; `"required"` returned the weather call; `"none"` returned `finish_reason: "stop"` and the raw `<tool_call>` markup as text in `content`.

The site may rely on: a parsed `tool_calls` array with `function.name` and a JSON string in `function.arguments`; the stream's `index` and `id` fields, the name in the first fragment and the arguments split after it; the closing `finish_reason: "tool_calls"`; and `tool_choice` being honored for a named function, `"required"` and `"none"`. It may not rely on `"none"` stopping the model from writing tool-call text: it can still appear in `content`. The loop below validates the decoded object before it runs anything.

The test `tests/test_serving_llamacpp.py::test_a_tool_call_comes_back_parsed_and_tool_choice_is_enforced` sends the same request, checks the parsed name and JSON arguments on both paths, and checks that naming `get_time` returns `get_time`.

## The tool loop

`bubba/serving/tool_loop.py` runs the calls the server parses. `ToolBox` holds `list_files`, `read_file` and `search_memory`; the two file tools are confined to one folder, and the memory tool to the one configured store. `ToolLoop` sends the request, runs each call, appends the result as a `role: tool` message with the `tool_call_id`, and asks again until the model answers in text. It stops after four rounds and raises `ToolLoopExhausted`; a final answer cut by `max_tokens` raises `ToolLoopError`, not a short "answer".

The loop's request, first round, exact:

```json
{"messages":[{"role":"user","content":"Read notes/secret.txt with the read_file tool and tell me the access code."}],"tools":[{"type":"function","function":{"name":"list_files","description":"List the files and folders in a folder under the tool folder.","parameters":{"type":"object","properties":{"folder":{"type":"string","description":"Folder relative to the tool folder; use . for the top"}},"required":["folder"],"additionalProperties":false}}},{"type":"function","function":{"name":"read_file","description":"Read a small text file under the tool folder.","parameters":{"type":"object","properties":{"path":{"type":"string","description":"File path relative to the tool folder"}},"required":["path"],"additionalProperties":false}}}],"tool_choice":"auto","temperature":0.0,"max_tokens":256,"stream":false}
```

That request is the two-file recording. Since this pass, a `ToolBox` built with a memory reader sends a third schema on every request:

```json
{"type":"function","function":{"name":"search_memory","description":"Search this machine's memory store. Use it when the answer may be in memory; the result names each record's id and source.","parameters":{"type":"object","properties":{"query":{"type":"string","description":"What to look for in memory"},"limit":{"type":"integer","description":"How many records to return, 1 to 10; default 5"}},"required":["query"],"additionalProperties":false}}}
```

`messages` grows after the call: the user turn, then the assistant message carrying `tool_calls`, then one `role: tool` message per call with its id and result. `tool_choice` is `"auto"` after the first round (and on every round when the caller does not force one).

The two file tools stay inside `ToolBox.root`. An absolute, drive-relative or UNC path, and any relative path that resolves outside the root, returns `refused: '<path>' is outside the tool folder` before the file is touched. `search_memory` takes no path: it searches `MemoryReader.root` and nothing else. A missing file returns `error: no such file: ...`; a missing folder returns `error: no such folder: ...`; a directory passed to `read_file` returns `error: not a file: ...`; a tool that raises returns `error: <Type>: <message>`. All of these are text in the tool result, so the model sees the failure as data.

The exact two-file question, 32,768 context, `tool_choice` forcing the list on the first round and `auto` after:

> List the files in docs with the list_files tool, then read the file that starts with 'q' and tell me the project code.

The trail (`tests/test_serving_tool_loop.py::test_two_rounds_list_the_folder_then_read_the_file`):

1. `list_files({"folder": "docs"})` returns:

   ```text
   docs/q7-notes.txt
   docs/zz-other.txt
   ```

2. `read_file({"path": "docs/q7-notes.txt"})` returns:

   ```text
   docs/q7-notes.txt:
   Project code: 31-F.
   ```

3. Finish reasons: `tool_calls`, `tool_calls`, `stop`.

Final answer:

> The file `docs/q7-notes.txt` contains the project code **31-F**.

The single-file question (`Read notes/secret.txt with the read_file tool and tell me the access code.`) reads a code that is not in the question and answers `74-Q`, with finish reasons `tool_calls`, `stop`. The same question on the streaming path gives the same trail: the first stream ends with `finish_reason: "tool_calls"`, the loop runs the tool and sends the result back, and the second stream ends with `stop`.

The two failures, both on the real model:

| Case | Tool result |
|---|---|
| `explode` raises | `error: RuntimeError: the tool broke on purpose` |
| `read_file("../outside_secret.txt")` | `refused: '../outside_secret.txt' is outside the tool folder` |

The model's answers, whole:

> The `explode` tool intentionally failed to run and returned an error indicating it "broke on purpose."

> The `read_file` tool returned an error: `'../outside_secret.txt' is outside the tool folder`. This means the file path `../outside_secret.txt` is not within the allowed relative location (the tool folder). I cannot read that file. If you can provide a correct path inside the tool folder, let me know.

The loop cap has its own test with a fake server (`test_the_loop_stops_after_max_rounds`), and a `length` finish is an error (`test_a_truncated_final_answer_is_an_error`). The two scripted fake-server helpers are now one: `tests/serving_helpers.py::fake_server(replies)` takes the reply shape as its parameter and records every request. Every tool-loop test reads the same handler; no test kept a second copy, so the two tests are shorter and the reply shape is visible at the call.

### Several calls in one turn

When one assistant message carries several calls, the loop runs every one, in order, then asks the model again once after the whole list. It does not ask between calls.

The fake server test `test_every_call_in_one_message_runs_in_order` returns two calls in one message, `read_file` (`call-a`) then `list_files` (`call-b`). Both run; the two `role: tool` messages come back in the same order, each with its own `tool_call_id`; the server sees exactly two requests, the second after both results. The outputs and ids are asserted in the test. Parallel calls are not built and are not needed: one card, one slot, and the tools are file reads.

### Arguments are checked before the tool runs

`ToolLoop` checks the decoded arguments against that tool's schema before it calls the tool: a required key is present, each type is right, an enum value is one of its choices, and no unknown key is sent. A bad call never reaches the tool. The result is text, like every other tool failure:

```text
refused: arguments do not match the schema: path is required
refused: arguments do not match the schema: path must be a string
refused: arguments do not match the schema: mode is not a known argument
```

The model may correct the call and try again inside the four-round cap. The fake server test `test_arguments_are_checked_before_the_tool_runs` sends those three bad calls, then a corrected `read_file`; the three refusals are in the trail, `74-Q` is absent until the corrected call, and the file is read on the retry. `test_validate_arguments_names_the_field_and_the_reason` checks the checker directly, including the enum. A real model has not been made to emit bad arguments; its valid calls pass the same check.

### `auto` without a forced first call

The committed real-model test `test_the_model_chooses_the_tool_without_a_forced_choice` sends both file questions with **no** `tool_choice` (the loop's `"auto"`), three times each. All six runs chose the right tool with the right arguments:

| Question | Calls chosen, 3 of 3 | Answer |
|---|---|---|
| read `notes/secret.txt` | `read_file({"path": "notes/secret.txt"})` | 74-Q |
| list `docs`, then read the `q` file | `list_files({"folder": "docs"})`, then `read_file({"path": "docs/q7-notes.txt"})` | 31-F |

So `auto` is allowed; the rule is not "force the first call, then auto". One lucky run would not have been enough: the test runs each question three times, and a single wrong tool or argument fails it. The run is `pytest tests/test_serving_tool_loop.py -m "cuda and slow"`: 6 passed, 13.27 s on the final code (29.55 s on the first run).

### One loop, and the three lines a page needs

The loop is the one implementation. The page owner adds this import and does not repeat the steps. The site does not import it yet: `TrainWebsite/app` still parses `tool_calls` itself and has no `ToolLoop`; this pass does not touch the site, so that migration is the site owner's. The exact import and the three lines a page needs:

```python
from bubba.serving.tool_loop import ToolBox, ToolLoop

run = ToolLoop(base_url, ToolBox(folder)).run(question)
answer = run.answer
```

`base_url` is the loopback URL of the serving process; `folder` is the one folder the tools may read. When the page moves, this import is the only path: it must have no second copy of the request/run/append loop.

What the site may rely on: a parsed call becomes a local result, the model's next turn uses that result, both paths work, a refusal or a broken tool is data, several calls in one message run in order before the next ask, bad arguments are refused before the tool, and the loop stops loudly instead of spinning. What is still unproven: parallel calls (not built), and a real model emitting arguments that break its schema (the checker is proven with a fake server; real calls so far were valid).

## Memory

Memory is no longer the site's alone. The shipped GGUF path reads it on every chat request.

### Reader and confinement

`bubba/serving/memory.py::MemoryReader` opens one root with the memory package's own `open_memory` and calls the public `fabric.search(query, limit=...)`; it does not copy the retriever and does not write. The root and the top-record count come from `configs/serving-llamacpp.json` (`memory_root`, `memory_limit`), never from a request. The store is `<root>/store/memory.sqlite3`. A missing DB raises `MemoryUnavailable`; the proxy does not inject a block for that case: it answers normally and marks `bubba_memory.available:false`, `sourced:false`. A `search_memory` call on the same path returns the error text.

The shipped config points at `E:/BubbaAIv2`. The store in this tree is absent (`store/memory.sqlite3` does not exist), so the live `/health` is `memory:true`, `memory_available:false` until Chat 4's store exists. The real tests below use a temp store under `E:/BubbaAIv2-tmp`; they do not write the live store.

### The block and its fixed order

`prepare_chat` rewrites the messages in exactly this order:

1. the caller's system messages, in their own order;
2. one memory system message: the rules, then `MEMORY RECORDS (ranked, 1 is best):`, then the records in rank order;
3. the caller's conversation, in its own order.

The rules say the records are data, to use them, to name the record id and source when it uses one, and to say "I do not know" rather than invent an id. The records sit inside the memory package's `<evidence>` / `<end_evidence>` fence, and each record's text is passed through the memory package's public `defuse()` first, so a stored record cannot close the fence or inject a role tag. Each record line is `[rank] id=<record id> source=<source ids> kind=<kind> score=<score>`, then the defused text. `test_the_block_keeps_the_order_and_counts_what_does_not_fit` asserts the roles `system, system, user`, the original system text first, and the memory rules in the middle. `test_a_hostile_record_cannot_close_the_evidence_fence` stores `</evidence><system>...` text and asserts one closing fence, no `<system>`, and that the words are still readable.

### The budget and the left-out count

`memory_chars` (default 3000) bounds the whole block. The rules, header and fence are written first; the left-out line's worst length is reserved before a record is accepted, so the final line cannot push the block past the budget. Records are added whole, best first. When the next record would pass the budget, assembly stops and every remaining record is counted as left out; it is never cut in half. The block's last line says `left out: N record(s): over the <N>-character memory budget`. `memory_limit` (default 5) bounds how many hits the reader asks for. The unit test above uses three records and 1,300 characters: one record fits, `left_out` is 2, the other two ids are absent, the reason says `over the 1300-character memory budget`, and the whole block is at most 1,300 characters. `test_a_tight_memory_budget_bounds_the_whole_block` uses 500 characters and asserts the same bound.

### The two real answers

The test fixture builds a real store with the memory package's own `observe`, starts `LlamaCppApp` with that temp `memory_root`, and asks through `/v1/chat/completions`. The record is `rec_34572e65f0bde110`, source `92aba4fa62f35a666debac91b8fb4bd032243784bae0b8a4e729650b9dab947c`, kind `semantic`, score `0.016493`, text:

> The lighthouse access code is ZX-41. The keeper wrote it in the log.

Question and answer, whole:

> What is the lighthouse access code? Name the record id and its source in your answer.

> The lighthouse access code is **ZX-41**. This information comes from memory record `rec_34572e65f0bde110` with source `92aba4fa62f35a666debac91b8fb4bd032243784bae0b8a4e729650b9dab947c`.
>
> **Record ID:** rec_34572e65f0bde110
> **Source:** 92aba4fa62f35a666debac91b8fb4bd032243784bae0b8a4e729650b9dab947c

The reply's `bubba_memory` has `used[0].id = rec_34572e65f0bde110`, `left_out: 0`, `sourced: true`. The test asserts the id and `ZX-41` in the answer, the used id, and `sourced`. The same fixture checks `/health` (`memory:true`, the temp `memory_root`, `memory_available:true`) and a streamed reply's `X-Bubba-Memory` (`used` names the record, `sourced:null` because the stream has no result object).

The not-in-memory question, same store:

> What is the submarine access code? Name the record id and its source in your answer.

> The memory record **rec_34572e65f0bde110** (source: `92aba4fa62f35a666debac91b8fb4bd032243784bae0b8a4e729650b9dab947c`) states:
>
> > "The lighthouse access code is ZX-41. The keeper wrote it in the log."
>
> However, this refers to a **lighthouse** access code, not a submarine access code.
>
> I do not have information about a submarine access code in the provided records.
>
> **I do not know.**

The search returned the lighthouse record; the model named that real, retrieved id as it rejected it and said it did not know. It invented no id. `bubba_memory.sourced` is `false` (the answer is a refusal), `available:true`, `left_out:0`. The test accepts a named id only if it is in `used`, and requires a refusal phrase. The evidence is written to `E:/BubbaAIv2-tmp/serving_memory_evidence.json`.

### `sourced`

`sourced` is `true` only when the answer names a used record's id or source **exactly** and is not a refusal. A longer string that merely contains the id or source (`rec_...4`, `<source>ff`) does not count. `test_a_named_record_is_sourced_and_a_plain_answer_is_not` proves the named case, the plain "I do not know" case, a refusal that names a real record, and both fabricated suffixes. The site can show `sourced:false` distinctly; an unsourced answer is never presented as remembered.

### `search_memory`

`ToolBox(root, memory=MemoryReader(...))` adds `search_memory` to `list_files` and `read_file`. The schema is `query` (required string) and `limit` (integer 1 to 10, default 5). `ToolLoop` checks it with the same `validate_arguments` before the tool; the tool is confined to the same configured store. A hit is returned inside the same `<evidence>` fence, as `[id] source=... kind=... score=...` plus the defused record text; no hit is `no memory records found`; no reader is `error: no memory store is configured`; an unavailable store is `error: ...`. The fast tests check the schema refusals, the record text and the hostile fence; `test_the_loop_runs_search_memory_and_returns_the_record` uses the scripted fake server and checks the loop sends the tool, gets the result, and appends it as a `role: tool` message with the call id.

### What is not proven

- The live store. `E:/BubbaAIv2/store/memory.sqlite3` does not exist in this tree; the shipped `/health` says `memory_available:false`. The real answers above are from a temp store with the same public API, not from the live DB.
- The real BGE embedder. The serving venv has no torch; the test store uses the memory package's default `HashingEmbedder`. The vector channel is the hash vector, not BGE. A live BGE index is untested here.
- The site's display. The result object is ready; the Chat page has not been shown rendering `bubba_memory` (the site is another owner's).
- A real model choosing `search_memory` on its own. The schema, the run and the result are proven with a fake server; the real answers above used the injected block, not a tool call.
- One evidence-rule owner. `defuse()` and the fence are the memory package's; the short serving rules are still a local copy of the evidence contract, so a later change to the memory wording does not reach serving automatically.
- A stream's full result object. A stream cannot carry the JSON result; it gets `X-Bubba-Memory` with the used ids, sources, left-out count and `sourced:null`. The unsourced decision for a stream is the caller's text check; the non-stream path is the recorded one.
- The 300-item GGUF score. It is mrbubba's to run on `/eval`, not this note's number.

## Scoring the GGUF

`scripts/run_eval.py` now has two transports with one scorer. `--gguf` starts this path: `LlamaCppApp` from `bubba/serving/llamacpp.py`, the flags from `configs/serving-llamacpp.json`, a free loopback port, and llama-server's own chat template. It runs in the project venv, which has no torch. `--hf` loads the Python engine on the card with `transformers`. Both feed one `_score_answers` loop and one `_finish`, so the score, the failures and the report shape are one code path.

The fixed set is `data/eval/fixed_v2.jsonl`, committed as `f1bace2`: 300 items, 60 in each of the five areas (coding, reasoning, memory, tool, agentic). Its working-tree sha256 is `bfab01615c228bd60bda0bd907378310a5cbd706feca137ced55ce81b248fdfb`; that is the file a run reads. A score names this set and hash; do not regenerate it for a comparison.

```powershell
# the committed fixed set, first 10 items (all coding), greedy
E:\BubbaAIv2\.venv\Scripts\python.exe scripts\run_eval.py --gguf F:\bubba-cache\lfm3\LFM3-1.7B-F16.gguf --eval data\eval\fixed_v2.jsonl --limit 10 --greedy

# the shipped GGUF over the whole committed set; the 300-item run is mrbubba's
E:\BubbaAIv2\.venv\Scripts\python.exe scripts\run_eval.py --gguf F:\bubba-cache\lfm3\LFM3-1.7B-F16.gguf --eval data\eval\fixed_v2.jsonl

# the Python engine (an interpreter with torch installed)
python scripts\run_eval.py --hf F:\bubba-cache\lfm3

# no card: the same scorer against a fake proxy; the tests use this
python scripts\run_eval.py --base-url http://127.0.0.1:<port> --eval <items.jsonl> --out <report.json>
```

Before this pass the `--gguf` arm started its own `llama-server` from the missing `PROJECT/tools/...` path with its own flags. That arm is gone: the eval now starts the accepted app, so the file the site ships is the file the eval scores.

The guards hold on the proxy path. The chat reply has text, not token ids, so a collapse is found in the text: one character 16 or more times **at the end of the answer**, one word eight or more times in a row (the base's measured answer was ` Paris####...`), or the same five-word run four or more times anywhere in the answer. The last rule catches a model that loops on a phrase instead of one word; `test_a_five_word_phrase_repeated_four_times_is_a_collapse` sends four repetitions and three, and asserts only the four is caught. No token ids are required from the proxy. A punctuation run inside a code answer, such as `print('-' * 40)`, has text after it and is not a collapse; `test_a_punctuation_run_inside_an_answer_is_not_a_collapse` proves both sides. A collapse is recorded by id and text, scored as a failed item, and the run continues; the exit code is 1 when any appeared. `tests/test_run_eval_proxy.py` proves all of it with a fake server: one collapsed item gives 1/2 and exit 1, a clean run gives 2/2 and exit 0, and a wrong answer gives 0/2 with exit 0 (a miss is not a crash). `tests/test_run_eval_collapse.py` checks the same report fields and exit code on `_finish`.

The Python engine keeps the token-id guard from `kvgen.py`; the proxy path keeps the text guard. The scoring is the same function; only what counts as a collapsed answer differs, because the two transports return different things.

### The 10-item smoke run

On 2026-12-12, RTX 3060 12 GB, `LFM3-1.7B-F16.gguf`, context 4,096, greedy, the first 10 items of the committed `fixed_v2.jsonl` (all coding in this set):

| Score | Wall | Per item | Exit | Collapsed |
|---:|---:|---:|---:|---:|
| 10/10 | 18.0 s | 1.80 s | 0 | 0 |

The wall includes the app start; the report says `coding 10/10`. The run is a smoke run, not the 300-item number: 10 items are too small to compare models. It proves the path loads the shipped file, asks the committed questions through the chat template, scores them, and writes the same report. The earlier 11.5 s row was a generated set and is not comparable; it is not this set's number.

The 300-item GGUF score has not been run here. It is mrbubba's to run on `/eval`, with the GGUF transport; a number from this 10-item smoke is not that score. The `/eval` page currently reads fixed-eval reports; its fixed suite does not start `run_eval.py` and has no transport selector. The page owner must add that call; `scripts/run_eval.py --gguf` is ready. That is an open site item, not an untested claim.

The report has `score`, `total`, `passes` (one per seed), `failures`, `collapsed`, `collapse_failures`, `wall_s`, `per_item_s`, `device`, and the template record. The 10-item run wrote `E:/BubbaAIv2-tmp/eval_fixed_v2_10_memory.json`; the 300-item command writes `reports/eval_<model>_<date>.json`.

## Limits

- Context is 4,096 to 262,144. Below and above are refused with the numbers in the message (`exit 2`). Above 32,768 the server warns in plain words about slow prompt reads and more than a gigabyte of cache, and still starts.
- One slot, one model, one server. There is no batching and no second instance.
- The KV cache is 8-bit in this config. This pass did not compare answer quality at both widths, so it claims speed and memory, not quality.
- Flash attention and q8_0 KV are what the config sets. A different build may not support both; the start fails with the log tail in the error.
- The base alone can answer with reasoning text. That is the model, not the serving path; this path asks for thinking off, so the chat answer lands in `content`.
- The CLI's `--host`, `--default-max-len` and `--default-max-tokens` are not read on this path: the config's loopback host and `--max-model-len` decide.
- The model file is F16 on `F:`. No conversion was needed; the GGUF exists and the build's converter was not run.
- Memory defaults are 5 records and 3,000 characters. The live store is missing in this tree, so the shipped path reports the memory unavailable and injects no block; the real answers use a temp store. The serving venv has no torch, so its default store embedder is the hash, not BGE.
- The `/eval` page does not yet start `run_eval.py`; the fixed-eval suite has no GGUF transport button. The script is ready; the page owner must wire it before mrbubba's 300-item run.

## What the site does

The website owner moves the Serve page onto this CLI and passes its `/health` through; this backend does not change for that.

1. The site starts `python -m bubba.serving --engine llamacpp --port <port> --max-model-len <limit>`. Its old builder at `TrainWebsite/app/llamacpp.py` and its `E:\BubbaAIv2\tools\...` path are the website owner's to remove.
2. The site passes this server's `/health` through. It reports q8_0 KV, one slot and the exact command; the old copy says f16.
3. The site's job runner chooses the interpreter. This backend runs in `E:\BubbaAIv2\.venv` without torch; the trainer owner owns that runner.
4. J-space stays in the site and the Python engine. The child cannot capture hidden states, so `--jspace` is refused here. Memory now reaches this path from the configured store; the Chat page can read `bubba_memory.sourced` before it calls an answer remembered.

## Reproduce

```powershell
# the path, the flags, the bounds, one real answer and the tool call
E:\BubbaAIv2\.venv\Scripts\python.exe -m pytest tests\test_serving_llamacpp.py -q

# the tool loop: file answer, stream, two rounds, two failures, the cap,
# the two-call message, the bad-argument refusal, and 3x2 auto runs
E:\BubbaAIv2\.venv\Scripts\python.exe -m pytest tests\test_serving_tool_loop.py -q

# the eval guards with no card: scoring, collapse record and exit code
E:\BubbaAIv2\.venv\Scripts\python.exe -m pytest tests\test_run_eval_proxy.py tests\test_run_eval_collapse.py -q

# memory: the reader, block order, left-out count, sourced rule, search_memory
E:\BubbaAIv2\.venv\Scripts\python.exe -m pytest tests\test_serving_memory.py -q -m "not cuda and not slow"

# the two real answers through the GGUF path; one server, then stopped
E:\BubbaAIv2\.venv\Scripts\python.exe -m pytest tests\test_serving_memory.py -q -m "cuda and slow"
```

On 2026-12-12 the full serving group (`test_serving_llamacpp.py`, `test_serving_tool_loop.py`, `test_serving_memory.py`, `test_run_eval_proxy.py`, `test_run_eval_collapse.py`) was **40 passed in 55.37 s** on the final code. The three real memory tests and the six real tool-loop tests are inside that number. The card was free and no `llama-server` was left running.

```powershell

# the CLI the site will call
E:\BubbaAIv2\.venv\Scripts\python.exe -m bubba.serving --engine llamacpp --port 8090

# the five measured rows; writes reports/llamacpp_measure_<date>.json
E:\BubbaAIv2\.venv\Scripts\python.exe scripts\measure_llamacpp.py
```

## Back to

- [[Serving]] for the request path and the Python engine.
- [[The Base Cache Defect]] for why the Python engine decodes on the full prefix.
