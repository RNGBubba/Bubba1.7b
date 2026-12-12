"""Report a run that died, and offer to continue it.

A run must never sit marked as "running" with no process. This command reads
``status.json``, checks the recorded pid, and when the process is gone it says
what happened, at which step, with which checkpoint, and how to resume. With
``--write`` it puts the newest complete checkpoint into the run's
``config.json`` as ``resume_from``; it never starts the trainer.

    python trainer/recover.py --run-dir <runs>/<run_id>
    python trainer/recover.py --run-dir <runs>/<run_id> --write

Exit 0 when the run was recovered (or was already terminal), 1 when another
process still owns it, 2 when there is nothing to read.

The four recovery states, their writers and the page's action are defined once
in ``vault/20 Trainer/Recovery States.md``.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for entry in (HERE, ROOT):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from app.atomicio import atomic_write_json  # noqa: E402

ACTIVE = {"queued", "starting", "running", "stopping"}


def _iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")  # noqa: UP017


def trainer_python() -> str:
    """The interpreter that has torch, from configs/paths.json."""

    path = ROOT.parent / "configs" / "paths.json"
    try:
        shared = json.loads(path.read_text(encoding="utf-8"))
        value = str(shared.get("trainer_python") or "")
    except (OSError, ValueError):
        value = ""
    return value or sys.executable


def process_alive(pid: object) -> bool:
    try:
        number = int(pid)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    if number <= 0:
        return False
    try:
        import psutil

        return psutil.pid_exists(number)
    except ImportError:  # pragma: no cover - psutil is a trainer dependency
        return False


def latest_checkpoint(run_dir: Path) -> Path | None:
    root = Path(run_dir) / "checkpoints"
    complete = [
        path
        for path in root.glob("step_*")
        if path.is_dir()
        and (path / "adapter.safetensors").is_file()
        and (path / "state.json").is_file()
    ]
    if not complete:
        return None
    return max(complete, key=lambda path: path.name)


def inspect(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    try:
        status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        status = {}
    stop = (run_dir / "STOP").exists()
    checkpoint = latest_checkpoint(run_dir)
    state = str(status.get("state") or "unknown")
    alive = process_alive(status.get("pid"))
    dead = state in ACTIVE and not alive and not stop
    command = (
        f"{trainer_python()} {HERE / 'train.py'} --config {run_dir / 'config.json'}"
        if checkpoint
        else None
    )
    prepare = f"{trainer_python()} {HERE / 'recover.py'} --run-dir {run_dir} --write"
    try:
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        ready = bool(checkpoint) and str(config.get("resume_from") or "") == str(checkpoint)
    except (OSError, ValueError):
        ready = False
    return {
        "run_dir": str(run_dir),
        "state": state,
        "verdict": (
            "dead"
            if dead
            else "running"
            if alive
            else "stopped"
            if stop
            else "interrupted"
            if state in ACTIVE or state == "interrupted"
            else state
        ),
        "message": status.get("message"),
        "step": status.get("step"),
        "pid": status.get("pid"),
        "alive": alive,
        "stop": stop,
        "checkpoint": str(checkpoint) if checkpoint else None,
        "resume_command": command,
        "resume_ready": ready,
        "prepare_command": prepare,
        # A dead run is one whose status says it is running and whose process
        # is gone. That verdict needs only this run's own status file.
        "dead": dead,
        # An interrupted run stays recoverable: a second call can still write
        # the resume path into config.json.
        "needs_recovery": state in ACTIVE | {"interrupted", "failed"} and not alive and not stop,
    }


def recover(run_dir: Path, write: bool = False) -> tuple[int, dict]:
    run_dir = Path(run_dir)
    info = inspect(run_dir)
    if not (run_dir / "status.json").is_file():
        print(f"nothing to read: {run_dir / 'status.json'} is missing")
        return 2, info
    if not info["needs_recovery"]:
        if info["state"] not in ACTIVE:
            print(f"run {run_dir.name}: state is {info['state']}; nothing to recover")
        elif info["stop"]:
            print(f"run {run_dir.name}: stop was requested; nothing to recover")
        else:
            print(f"run {run_dir.name}: process {info['pid']} is alive; nothing to recover")
            return 1, info
        return 0, info

    if info["state"] == "failed":
        # failed is the trainer's own verdict. Keep its reason; a dead process
        # with a verdict is not the same as a process that reached no verdict.
        checkpoint = info["checkpoint"]
        if write and checkpoint:
            config_path = run_dir / "config.json"
            try:
                config = json.loads(config_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                config = {}
            config["resume_from"] = checkpoint
            atomic_write_json(config_path, config)
            print(f"run {run_dir.name}: state is failed; its reason is kept.")
            print(f"resume from {checkpoint}")
        else:
            print(f"run {run_dir.name}: state is failed; its reason is kept.")
        return 0, info

    step = info["step"]
    checkpoint = info["checkpoint"]
    message = (
        f"process {info['pid']} is gone at step {step}; last complete checkpoint "
        f"{Path(checkpoint).name if checkpoint else 'none'}"
    )
    status_path = run_dir / "status.json"
    try:
        status = json.loads(status_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        status = {}
    # A dead process is not a failed run. The run never reached a verdict of
    # its own, and the site offers Resume for "interrupted"; writing "failed"
    # hid the checkpoint behind a state the resume path does not expect.
    status.update(state="interrupted", message=message, updated_at=_iso(), finished_at=_iso())
    if checkpoint:
        status["resume_from"] = checkpoint
        status["last_checkpoint"] = checkpoint
    atomic_write_json(status_path, status)

    config_path = run_dir / "config.json"
    if write:
        if not checkpoint:
            print("no complete checkpoint to resume from; start a new run")
            return 0, info
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            config = {}
        config["resume_from"] = checkpoint
        atomic_write_json(config_path, config)

    print(f"run {run_dir.name}: the process is gone; it stopped at step {step}.")
    print(f"last checkpoint: {checkpoint or 'none'}")
    if checkpoint:
        print(f"resume with: {trainer_python()} {HERE / 'train.py'} --config {config_path}")
        if not write:
            print(f"prepare it first: {trainer_python()} {HERE / 'recover.py'} --run-dir {run_dir} --write")
    else:
        print("no complete checkpoint: this run must start again from step 0")
    return 0, info


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--write", action="store_true", help="put the newest checkpoint in config.json")
    parser.add_argument("--json", action="store_true", help="print the state as JSON for a page or a script")
    args = parser.parse_args()
    if args.json:
        info = inspect(Path(args.run_dir))
        print(json.dumps(info, indent=2))
        return 2 if not (Path(args.run_dir) / "status.json").is_file() else 0
    code, _ = recover(Path(args.run_dir), write=args.write)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
