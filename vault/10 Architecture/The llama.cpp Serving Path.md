---
title: The llama.cpp Serving Path
tags: [serving, llamacpp, gguf, measured, tools]
status: done
updated: 2026-12-12
path: bubba/serving/llamacpp.py
---

The release path is a GGUF file read by `llama-server`, not the Python model. `bubba/serving/llamacpp.py` starts that child, waits for its health, and puts a thin loopback proxy in front of it. The proxy passes `/v1/*` through raw, so the site's chat call, its stream frames and its `timings` fields do not change. `python -m bubba.serving --engine llamacpp` runs in the project's venv, which has no torch; the Python backend is imported only after the engine check.

## How it runs

- The flags and paths come from `configs/serving-llamacpp.json`. The command is built from that file, never from constants in the code.
- One server at a time. A file lock at `.cache/llamacpp/server.lock` refuses a second start with the running pid and port. If a parent dies without stopping its child, the next start reads `server.json`, sees the old server still answering `/health`, and refuses with that pid instead of starting a second model on the card.
- The health gate polls the child's `/health` until it says `ok`, and records the load time.
- The exact argv goes into the log header, into the state file, into `result` of `/health`, and into the banner the CLI prints before it serves.
- `Ctrl+C` and `Ctrl+Break` stop the child and remove the state file. Exit codes: `2` config or context, `3` already running, `1` startup failure.
- `--memory-store` and `--jspace` are refused with a plain message: the child has no hidden states, and memory stays around this server in the site.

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

The site may rely on: a parsed `tool_calls` array with `function.name` and a JSON string in `function.arguments`; the stream's `index` and `id` fields, the name in the first fragment and the arguments split after it; the closing `finish_reason: "tool_calls"`; and `tool_choice` being honored for a named function, `"required"` and `"none"`. It may not rely on `"none"` stopping the model from writing tool-call text: it can still appear in `content`. This pass did not test arguments that break the schema, so the caller must validate the decoded object before it runs anything.

The test `tests/test_serving_llamacpp.py::test_a_tool_call_comes_back_parsed_and_tool_choice_is_enforced` sends the same request, checks the parsed name and JSON arguments on both paths, and checks that naming `get_time` returns `get_time`.

## The tool loop

`bubba/serving/tool_loop.py` runs the calls the server parses. `ToolBox` holds `list_files` and `read_file`, both confined to one folder. `ToolLoop` sends the request, runs each call, appends the result as a `role: tool` message with the `tool_call_id`, and asks again until the model answers in text. It stops after four rounds and raises `ToolLoopExhausted`; a final answer cut by `max_tokens` raises `ToolLoopError`, not a short "answer".

The two file tools stay inside `ToolBox.root`. An absolute, drive-relative or UNC path, and any relative path that resolves outside the root, returns `refused: '<path>' is outside the tool folder` before the file is touched. A missing file returns `error: no such file: ...`; a missing folder returns `error: no such folder: ...`; a directory passed to `read_file` returns `error: not a file: ...`; a tool that raises returns `error: <Type>: <message>`. All of these are text in the tool result, so the model sees the failure as data.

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

The loop cap has its own test with a fake server (`test_the_loop_stops_after_max_rounds`), and a `length` finish is an error (`test_a_truncated_final_answer_is_an_error`).

What the site may rely on: a parsed call becomes a local result, the model's next turn uses that result, both paths work, a refusal or a broken tool is data, and the loop stops loudly instead of spinning. What is still unproven: several tool calls in one turn (the loop runs them in order, but the model was not made to emit two at once), parallel calls, the server validating arguments against the schema, and the model choosing a tool without `tool_choice` (every test forces the first call).

The site can call `ToolLoop` directly, or repeat the same three steps: send `tools`, run the named call, append the assistant message with `tool_calls` and a `role: tool` message with the `tool_call_id` and the result.

## Limits

- Context is 4,096 to 262,144. Below and above are refused with the numbers in the message (`exit 2`). Above 32,768 the server warns in plain words about slow prompt reads and more than a gigabyte of cache, and still starts.
- One slot, one model, one server. There is no batching and no second instance.
- The KV cache is 8-bit in this config. This pass did not compare answer quality at both widths, so it claims speed and memory, not quality.
- Flash attention and q8_0 KV are what the config sets. A different build may not support both; the start fails with the log tail in the error.
- The base alone can answer with reasoning text. That is the model, not the serving path; this path asks for thinking off, so the chat answer lands in `content`.
- The CLI's `--host`, `--default-max-len` and `--default-max-tokens` are not read on this path: the config's loopback host and `--max-model-len` decide.
- The model file is F16 on `F:`. No conversion was needed; the GGUF exists and the build's converter was not run.

## What the site does

The website owner moves the Serve page onto this CLI and passes its `/health` through; this backend does not change for that.

1. The site starts `python -m bubba.serving --engine llamacpp --port <port> --max-model-len <limit>`. Its old builder at `TrainWebsite/app/llamacpp.py` and its `E:\BubbaAIv2\tools\...` path are the website owner's to remove.
2. The site passes this server's `/health` through. It reports q8_0 KV, one slot and the exact command; the old copy says f16.
3. The site's job runner chooses the interpreter. This backend runs in `E:\BubbaAIv2\.venv` without torch; the trainer owner owns that runner.
4. Memory and J-space stay in the site and the Python engine. The child cannot capture hidden states, so `--jspace` is refused here.

## Reproduce

```powershell
# the path, the flags, the bounds, one real answer and the tool call
E:\BubbaAIv2\.venv\Scripts\python.exe -m pytest tests\test_serving_llamacpp.py -q

# the tool loop: file answer, stream, two rounds, two failures, the cap
E:\BubbaAIv2\.venv\Scripts\python.exe -m pytest tests\test_serving_tool_loop.py -q

# the CLI the site will call
E:\BubbaAIv2\.venv\Scripts\python.exe -m bubba.serving --engine llamacpp --port 8090

# the five measured rows; writes reports/llamacpp_measure_<date>.json
E:\BubbaAIv2\.venv\Scripts\python.exe scripts\measure_llamacpp.py
```

## Back to

- [[Serving]] for the request path and the Python engine.
- [[The Base Cache Defect]] for why the Python engine decodes on the full prefix.
