---
title: 2026-12-12 Overnight Safety
tags: [trainer, resume, checkpoints, preflight, recovery, proof]
status: done
updated: 2026-12-12
---

# 2026-12-12 Overnight Safety

A run mrbubba starts before bed must not fail silently at hour four. This pass
makes resume exact, checkpoint writes atomic, the preflight loud, and a dead run
visible. Every number below comes from a command or a test recorded in this
note; the proof files are under `F:/bubba-cache/scratch/overnight*`.

## Resume is exact

Commands: `E:/BubbaAI/.venv/Scripts/python.exe scripts/overnight_proof.py`
(40 steps on the chain dataset, not a real run). Run A trains 40 steps straight.
Run B trains 20, a `STOP` file ends it after step 20, and a second process
resumes from B's `step_000020` with the same config and `max_steps: 40`.

| Step | Straight A | Resumed B | Difference |
|---:|---:|---:|---:|
| 1 | 6.86609 | 6.86609 | 0.000000 |
| 2 | 5.68792 | 5.68792 | 0.000000 |
| 18 | 0.50989 | 0.50989 | 0.000000 |
| 19 | 0.66910 | 0.66910 | 0.000000 |
| 20 | 0.61760 | 0.61760 | 0.000000 |
| 21 | 0.56159 | 0.56159 | 0.000000 |
| 22 | 0.52231 | 0.52231 | 0.000000 |
| 39 | 0.44352 | 0.44352 | 0.000000 |
| 40 | 0.43249 | 0.43249 | 0.000000 |

All 40 losses match to five decimals: max |difference| **0.000000**, mean
**0.000000**, **0 of 40** steps over 1e-4. The final adapter file has the same
sha256 for A and the resumed run (`hash.equal: true` in `proof.json`). Wall
times: A 55.7 s, B1 31.0 s, B2 39.8 s; `F:/bubba-cache/scratch/overnight/proof.json`.

Why it is exact: `save_checkpoint` stores the adapter, `optimizer.pt`,
`scheduler.pt` (`last_epoch`), `rng.pt` (Python, torch, CUDA) and `state.json`.
On resume the trainer loads the adapter, the optimizer state, steps the
scheduler to the saved epoch, restores the random state, and **skips**
`start_step * grad_accum` batches of the seeded stream. Without the skip the
first 20 batches would be trained twice; without the random state the dropout
would differ. A unit test also round-trips the three states
(`test_resume_restores_optimizer_scheduler_and_random_state`).

## A checkpoint is never read half-written

`save_checkpoint` writes into `checkpoints/.step_000NNN.tmp-<pid>`, flushes each
file, then `os.replace` renames it to `step_000NNN`. An incomplete folder with a
final name is moved aside to `.broken-<time>`, never deleted. Stale temp folders
are removed at the next start. The last N complete checkpoints are kept
(`keep_checkpoints`, default 5); the oldest above N is deleted by the same rule,
and an incomplete folder is never counted.

Proof:

- Failure test: the adapter write raises "the disk is full"; the previous
  `step_000001` keeps its bytes, no `step_000002` exists, no temp folder is
  left (`test_atomic_save_leaves_the_previous_checkpoint_when_the_write_fails`).
- Real kill: `scripts/overnight_kill.py` killed the whole trainer tree while it
  was writing a checkpoint (at least 2 MB written). The previous
  `step_000005` still parsed and its adapter bytes were unchanged;
  `clean_stale_temps` removed one temp folder and left the checkpoint.
- Prune test: four complete checkpoints with `keep=2` leave the two newest; an
  incomplete folder is untouched; `keep=0` deletes nothing. On the real kill
  run, checkpoints after the finish were `[20, 25, 30, 35, 40]` (five kept;
  5, 10 and 15 pruned).
- Save interval: a config with no `save_steps` now saves every 50 steps and the
  log says so; before this pass it saved only at the end, so a crash lost all.

## Preflight reports numbers and refuses early

The checks run after the tokenizer loads and before the 3.5 GB base loads. The
real report for run A/B (`result.json`, `preflight`):

| Check | Measured |
|---|---|
| Dataset rows | 360 |
| Training tokens | 8,448 (measured over the 288 training rows) |
| Free space | 59.87 GB at run A and 58.69 GB at the resume; need 1.51 GB (197.9 MB checkpoint × 5 + 0.5 GB) |
| Base hash | `61a3f541…` matches the record `TrainWebsite/data/site/models.d/lfm3.json` |
| Context | 4,096 tokens → 5,480 MiB estimated; card 12,287 MiB (limit 11,673) |
| Rate | 55.2 tokens/s median, 28.2 tokens/step → 0.3 min for 40 steps |

The estimate uses tokens per step **measured on this base**, not
`seq_len × batch`: short chat rows see 28 tokens a step at 4,096, and a
4,096-token guess would overstate the time by about 100×.

A real refusal: a config with `context: 65536` exited 2 before loading the base,
with status `failed` and the message "65536 tokens needs about 50400 MiB; the
card has 12287 MiB, so the run would not fit (limit 11673 MiB). Lower the
context." The tests also refuse a changed base, a missing record, a full disk
and a resume checkpoint already at `max_steps`.

## A dead run says what happened

`scripts/overnight_kill.py` killed the trainer at status step 6 while
`step_000005` was complete. `status.json` still said `running` with the pid of
the killed process (13152 on this run); it keeps saying that until a human or
the site runs the command. Automatic detection is the site supervisor's job.
`trainer/recover.py --run-dir <run>` then printed:

```
run run: the process is gone; it stopped at step 6.
last checkpoint: F:...\checkpoints\step_000005
resume with: E:\BubbaAI\.venv\Scripts\python.exe ...\train.py --config ...\config.json
```

`--write` put the checkpoint into the config as `resume_from`; the trainer
resumed and finished step 40 in 51.5 s with checkpoints `[20, 25, 30, 35, 40]`
(`F:/bubba-cache/scratch/overnight-kill/kill.json`). The tests cover a dead pid,
a live pid (left alone), a stop file, and the `--write` path.

## The rate line

`status.json` and each metrics row carry `tok_s` and `eta`. Both come from
`preflight.live_rate`: `tok_s` is the tokens of the step that just finished over
that step's seconds, and `eta` is the smoothed step time times the steps left.
The unit test pins the arithmetic (4,096 tokens in 2.0 s → 2,048 tok/s; ten
steps at 2.0 s → 20.0 s left).

## Converter copy and pin

The llama.cpp checkout is copied to `tools/llama.cpp` (211 MB). `.git` is left
out; `tools/llama.cpp/PIN.json` records commit
`aa16847d7c49c1094d076dc8e1cdd2413b485a98`, date `2026-12-07T14:27:27-08:00`,
and the subject. The code was not modified. The copy is local, not in git (the
pin is); a fresh clone restores it with one copy from the old tree at that
commit.

The chain reads `llama_cpp_path` = `E:/BubbaAIv2/tools/llama.cpp` and stops with
a plain error if the converter is missing. The copy converted the existing
merged folder: `n_tensors = 287`, file 3,466,625,440 bytes, exit 0.

## The base is named

`configs/paths.json` now has `base_model: F:/bubba-cache/lfm3`, the real weight
folder. The junction `F:/bubba-models/lfm3` stays in `model_roots` for the
site's scan only. The chain uses the key first and the model roots only as a
fallback; the trainer records both the configured and the resolved path in the
preflight report. `base_model` is absolute and is never inferred from a scan.

## Re-recording a base hash

`TrainWebsite/trainer/recordbase.py` is the one trainer-side way to change a
trust record:

```
python trainer/recordbase.py --model-path <base> --confirm-updated --reason "..."
```

Without `--confirm-updated` it exits 2 and writes nothing, printing the old and
new hash. With it, it writes `model_sha256`, `model_file`, `recorded_at`,
`recorded_by`, `previous_sha256` and the reason into the record, and appends a
JSON line to `models.d/record-base.log` with the old hash, the new hash, who ran
it and why. A second run with no change writes nothing. Tests cover the refusal,
the first record, the second with the previous hash, and the no-op.

## Tests

- `tests/test_overnight.py`: **15 passed** (rate, VRAM points, atomic failure,
  rename, prune, real kill, resume states, preflight refusals, recover,
  recordbase, pin).
## Audit fixes after the first commit

The review agent found edges beyond the training loop. All are fixed and
covered by tests (`tests/test_overnight.py`, now 19 tests):

- The trust record and the disk are checked by `check_gate` **before** the
  tokenizer loads the base's own Python (`trust_remote_code`). The log line is
  `preflight gate: trust ok, ...` and it precedes `loading tokenizer`.
- A sharded base is accepted when the record holds the index hash; the trainer
  hashes `model.safetensors.index.json`. A test builds a two-shard folder.
- `base_model` is the real folder `F:/bubba-cache/lfm3`, not the junction.
- A resumed run's segment no longer skews the rate estimate: runs with
  `resumed_from` are skipped for tokens per step.
- A checkpoint without `optimizer.pt`, `rng.pt` or `scheduler.pt` is refused
  unless `allow_partial_resume` is true; the resume is then not claimed exact.
- `recover.py` exits 1 when the process is still alive, prints the interpreter
  from `configs/paths.json`, and its docstring matches both.
- The proof harness now fails unless all three runs exit 0, the steps add to
  40, the final adapters match and the max delta is at most 1e-4. The rerun
  passed with `problems: []`.
- `save_checkpoint` prunes even when it finds the requested step already
  complete.
- The chain was rerun end to end on the copied converter: 139.2 s, answer
  `7391`, base refuses.

- Full suite after the audit fixes: **1,195 passed, 35 skipped, 9 failed** in
  419.5 s. All 9 failures are outside this pass's files: 2 in
  `tests/test_store_guard.py` (`python -m bubba` cannot run because
  `bubba/__main__.py` is missing from the serving/memory owner's tree), and 7
  in `TrainWebsite/tests` while another owner's `llama-server` held the card
  (PID 11300, base GGUF, port 58215, 3,744 MiB) and a new chat stream route was
  not yet in `CONTRACT.md`. No trainer, overnight or path-guard test failed.
  Logs: `full_suite_final_overnight.log`; the earlier run was
  `full_suite_overnight.log` (1,202 passed, 2 failed, same missing module).
- Trainer set before this pass: 45 passed (34 build, 7 signals, 4 chain seams);
  the trainer build and seam files plus this pass's tests were 52 passed in the
  scoped run.
- Path guard: **2 passed**. The new scripts read every drive from
  `configs/paths.json`, `recordbase.py` names no drive in its help text, and the
  memory owner's two scripts no longer hold fixed `E:` paths.
