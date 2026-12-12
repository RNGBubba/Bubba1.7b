---
title: Second Run Guard 2026-12-12
tags: [website, trainer, guard, run, tests]
status: live
updated: 2026-12-12
path: TrainWebsite/tests/test_train_guard.py
---

# Second run guard, 2026-12-12

The trainer's old second-run guard counted any process whose command line contained `train.py` and a run-style `--config`, then read the run's status. It did not check for a run lock, a heartbeat or the process identity. That is how two old pids (7084 and 11092) refused a real CPU attempt with no proof that either one was a live trainer. Both pids are gone now. The earlier message named them as the trainer for run `tf32_off-3408`, but no run folder with that name remains, so there is no more to say about them.

The rule is now: **a run is alive only when all three hold**, and its status is not terminal.

1. Its `run.lock` is held.
2. Its `heartbeat.json` is fresh: the trainer writes it every 5 s, and the guard accepts an age of 30 s or less.
3. Its `owner.json` names a pid that is still the same process (`pid_create_time` matches), whose command line runs `train.py` with this run's `config.json`.

A dead pid, a pid reused by another command, a stale heartbeat, a free lock or a finished run does not block. A live run blocks with its name and start time: `run held-run has been training since 2026-12-12T20:06:37+00:00 (pid 6812, step 12, running)`.

The guard scans the current run's parent folder, not a hard-coded `TrainWebsite/runs`. That makes the `BUBBA_RUNS` proof roots real.

## Files

- `TrainWebsite/trainer/train.py`:
  - `_run_locked` takes `run.lock` and holds it for the whole run; it writes `owner.json`, starts the 5 s heartbeat thread, and releases the lock and stops the thread on every exit.
  - `training_processes` reads the run folders and applies the three checks.
  - `_run_lock_is_held` probes the OS lock without creating a lock file.
  - `_heartbeat_is_fresh` reads the heartbeat `epoch`.
  - `_owner_is_our_trainer` checks pid, process create time, `Python + train.py + --config` and the run's config path.
  - `_trainer_config_arg` rejects a command that merely mentions `train.py` (an editor or a shell is not a trainer).
  - `refuse_second_trainer` names the run, start time, pid, step and state.
- `TrainWebsite/tests/test_train_guard.py`: the eight tests.
The two screenshots stay on this machine; they are not in git.

- `TrainWebsite/artifacts/guard-proof/01-live-refusal.png` and `02-stale-passes.png`: the browser proof.

## Tests

`E:/BubbaAI/.venv/Scripts/python.exe -m pytest tests/test_train_guard.py -q` gives **8 passed** on the working tree.

The tests and the files they use:

- `test_a_dead_owner_pid_does_not_block` uses `owner.json`, `heartbeat.json`, a real lock held by a helper process, and a different live process with a trainer command line; it expects no block.
- `test_a_pid_reused_by_a_different_command_does_not_block` uses the same files and a `notepad.exe train.py --config ...` command; it expects no block.
- `test_a_stale_heartbeat_with_a_held_lock_does_not_block` uses a valid trainer owner and a real held lock, with a 300 s old heartbeat; it expects no block.
- `test_a_free_lock_with_a_fresh_heartbeat_does_not_block` uses a valid owner and fresh heartbeat, with no lock; it expects no block.
- `test_a_finished_run_does_not_block` uses a terminal `completed` status with a held lock and fresh heartbeat; it expects no block.
- `test_this_process_is_not_counted_as_another_run` uses this process's pid as the owner; it expects no block.
- `test_a_live_run_in_another_root_still_blocks` puts a live run under a second `runs` root and starts the current run under the first; it expects the other root's run to be found by its process command line and to pass the same three checks.
- `test_a_live_run_blocks_and_names_the_run_and_start_time` uses a real held lock, a valid live owner command and a fresh heartbeat; it expects one hit with `started_at`, and `refuse_second_trainer` to exit 2 and write the reason with the run and `since 2026-12-12T10:00:00+00:00`.

The real OS lock in the tests is held by a separate Python helper, not mocked.

## Fail first

The same test file was copied into a clean `git worktree` at `bbd4731` and run before the fix. **5 failed, 2 passed**:

- dead owner pid: old guard returned the unrelated pid;
- reused pid: old guard returned the `notepad.exe` process;
- stale heartbeat: old guard returned the run;
- free lock: old guard returned the run;
- live run: old guard had no `started_at` and no `since ...` wording.

The two that passed were the finished run and this process; those were already handled. The cross-root test came with the fix; it fails on the old function's signature.

## Browser proof, no card

A temporary site used `BUBBA_RUNS=E:/BubbaAIv2/.cache/guard-proof/runs`, a small test base, one imported dataset and a fake live run. The fake live run had a real OS lock held by a helper process (pid 6812) whose command line was `python ... train.py --config .../held-run/config.json`; it wrote its own `owner.json` and a 5 s heartbeat, with status `running`, step 12.

1. The site started run `20261212-140652-21e3`. After 4.4 s the trainer refused it:
   `another training run is active, so this run did not start: run held-run has been training since 2026-12-12T20:06:37+00:00 (pid 6812, step 12, running)`.
   The job is `failed`; the page shows the message. Screenshot: `TrainWebsite/artifacts/guard-proof/01-live-refusal.png`.
2. The helper was stopped. Its `owner.json` and fresh heartbeat were left in place; the kernel released its lock. The site started run `20261212-140733-3c8d` on the same test base, and the base weight file was removed right after the job record was made. The trainer passed the guard and failed on the test base's config: `ModelMismatch: model_type is 'test'; this trainer wraps lfm3 only.` It did not say `another training run is active`. The page header said `no usable model`, which is the removed base. Screenshot: `TrainWebsite/artifacts/guard-proof/02-stale-passes.png`.

This is a real dead-pid and free-lock pass-through, not a mock. No model loaded and no card was used.

The focused run over the site rebuild, trainer signals and guard files is **93 passed, 1 skipped**. An intermediate run failed the memory graph test because the live store briefly had **45 nodes**, not 41; that live data changed and the rerun passed. It was not this guard. The guard file alone is **8 passed**.

## What is still open

The card is free. The real trainer kill and both serve breaks ran on 2026-12-12; the trainer kill and port-taken are exact, the serve kill is limited to an open request with no visible token, and the literal model-file move remains open (Windows locks the open weight). The path-removal behaviour and restore are proven. This guard proof does not close those cases itself. The two old pids are gone, so they no longer block anything.

Links: [[Break Pass 2026-12-12]], [[Site Rebuild Results 2026-12-12]], [[Running the Site]], [[Pages/Train]].
