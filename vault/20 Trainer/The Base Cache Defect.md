---
title: The Base Cache Defect
tags: [serving, trainer, cache, defect]
status: done
updated: 2026-12-12
path: bubba/serving/backend.py
---

With the base's own key/value cache on, LFM3-1.7B-Base writes the first answer token correctly and then repeats one token until the limit. The text looks like ` Paris#######################`. The trainer and the server both keep that cache off, and both refuse to hand over an answer that collapses.

The rule lives in one file, `TrainWebsite/trainer/kvgen.py`. The server loads that file instead of copying it, so a fix in one place reaches the other on the same day. [[The Adapter Path]] has the training side of the same finding.

## What it looks like

Measured on 2026-12-12 on the copy at `F:/bubba-cache/lfm3`, greedy, 24 new tokens, prompt `The capital of France is`:

| Path | Answer | Decode |
|---|---|---|
| Cache off (`kvgen.generate_ids(use_cache=False)`) | ` Paris. The capital of Germany is Berlin. The capital of Italy is Rome. The capital of Japan is Tokyo. The` | 17.2 tokens/s |
| Cache on (`kvgen.generate_ids(use_cache=True, allow_unverified_cache=True)`) | ` Paris#######################` | 20.4 tokens/s |
| `model.generate()` with its config default (`use_cache: true`) | ` Paris#######################` | 20.4 tokens/s |
| The serving backend's old Hugging Face cache branch (`cache=DynamicCache`, `use_cache=True`) | ` Paris#######################` (24 tokens, the same loop) | 1.11 s wall for 24 tokens |

The cached arm is about 19% quicker and unusable: 20.4 against 17.2 tokens a second, with one word of a sentence and then noise.

## Why

Two faults, both in the base's own code.

1. transformers 5.26 passes the generation cache under the name `cache`. This base's `forward` still reads `past_key_values` and accepts `**kwargs`, so `cache` is swallowed and never read. Every decode step then runs on one token with no history: that is the `###` loop.
2. When the cache is handed over under the old name by hand, the model produces a sentence but the cached answer still differs from the uncached one at the fourth token, and the cache length stops growing. The cache math is not the plain math. A one-name shim fixed fault 1 and left fault 2, so it was not shipped.

The failure does not depend on the prompt. It starts at the second token, which is why a real answer cannot be rescued by sampling or by a longer limit.

## The safe path

- `TrainWebsite/trainer/kvgen.py` is the only generation helper for training. It defaults to `use_cache=False`, refuses `use_cache=True` unless the caller measured the cache (`allow_unverified_cache=True`), and `collapse_reason` names a loop instead of reporting it as a short answer.
- `bubba/serving/safe_gen.py` loads `kvgen.py` by path. It is a loader, not a second rule. The server's guard is the trainer's `collapse_reason`, with `min_tail=5` because a chat answer is shorter than a training answer.
- `bubba/serving/backend.py` decodes on the full prefix: every step passes the prompt plus the tokens so far, which always matches a plain forward. Every forward also passes `use_cache=False`; without it the model code builds a cache from `config.use_cache: true` for one forward and throws it away, which is exact but slower. Measured on the same answer: 26.82 tokens/s explicit against 22.33 implicit, about 20% for no quality change. The model's Hugging Face cache branch is deleted. `allow_cache=True` is the only way to use the project's own `kv.py` cache, and no server path passes it.
- `TransformersBackend.generate` and `generate_stream` raise `kvgen.RepeatLoop` when an answer collapses. The HTTP server answers `500` with code `degenerate_answer`; a stream ends with an error frame, not a success frame. A broken answer can no longer leave the server looking like a real one.
- `scripts/run_eval.py` passes `use_cache=False` to `model.generate` and treats a collapsed answer as a failed item, never a scored answer: it keeps the item id and the collapsed text, scores the item failed, continues the run, prints a `COLLAPSED:` count at the end, and exits 1. One bad answer does not kill a 300-item run, and a collapse cannot pass. Its previous call enabled the cache by default and would have scored noise.

On this base the default serving path already ran the full prefix before this pass, because the config has no `kv_dim`, so `cache_support` refused the cache. The broken branch was the Hugging Face one, and it turns on for any model whose `forward` takes `cache`. It is now gone. `run_eval.py` was broken today through `model.generate()` and is fixed.

## What the server answered

One request through the HTTP server, the path the Chat page uses: `What is the capital of France? Answer in one sentence.`, 64 tokens, temperature 0, on the RTX 3060.

> The user is asking for the capital of France.
> The constraint is to answer in one sentence.
>
> 1.  Identify the capital of France: Paris.
> 2.  Formulate a one-sentence answer: "The capital of France is Paris."
>
> Check constraints:
> - Answer the question? Yes.
> - One sentence?

64 completion tokens, 22 prompt tokens, prefill 352.2 ms, decode 2,386.5 ms, **26.82 decode tokens/s**, 3.193 s wall. `/health` reports `kv_cache.enabled: false` and the reason above. The answer is reasoning text, not a polished sentence: it is the base alone, with no adapter. Before `use_cache=False` was passed explicitly, the same answer ran at 22.33 tokens/s; the text was identical.

The test `tests/test_serving_truth.py::test_a_real_question_through_the_server_is_a_real_answer` starts the same server and fails when the answer repeats one token more than three times in a row. `tests/test_serving_truth.py` also checks the guard with a scripted model, so the rule runs without a GPU.

## When the base or transformers is updated

1. Run `kvgen.cached_decode_is_safe(model, tokenizer, "The capital of France is")`. It must report `safe: true` with both arms identical. A `first_diff` is a failure even if the text looks fine.
2. Run `tests/test_trainer_build.py::test_the_base_cache_still_loops_and_the_safe_path_does_not`. It fails on purpose when the cache is fixed. Change the default and this note together; do not flip the default because a new release "should" be faster.
3. Run `tests/test_serving_truth.py::test_a_real_question_through_the_server_is_a_real_answer`. The answer must be a real sentence with no token repeated more than three times in a row.
4. Only then pass `allow_cache=True` somewhere, and record the measurement that allowed it in this note.

Do not turn the cache on to make a number look better. The measured cost of the safe path is about 27 tokens a second on this card; a wrong answer costs the whole answer.

## Reproduce

```powershell
# the real-model tests, including the cached-versus-plain measurement
E:\BubbaAI\.venv\Scripts\python.exe -m pytest tests\test_trainer_build.py -q -m cuda
# the server answer, the way the Chat page asks it
E:\BubbaAI\.venv\Scripts\python.exe -m pytest tests\test_serving_truth.py -q
```

The real-model tests need `BUBBA_LFM3_MODEL` (default `F:/bubba-cache/lfm3`) and a CUDA card. They skip without one, so a skip is not a pass. The tests above ran on the torch environment at `E:\BubbaAI\.venv`; the project `.venv` has no torch and cannot run them.

## Back to

- [[The Adapter Path]] for the training side and the gate run.
- [[Serving]] for the server's request path.
- [[90 Log]] for the date this was measured.
