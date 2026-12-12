"""The ``result.json`` the website reads when a run ends.

One file, written once, at the end of every run: a clean finish, a failure, an
out-of-memory stop or a Ctrl-C. It repeats the numbers the site shows in one
place, so the page does not have to join ``status.json`` and ``metrics.jsonl``
itself, and a failed run still says why in plain words.

The tokens-a-second figure is the sustained one: tokens of steps 2..N over the
time from the end of step 1 to the end of step N. The first step carries the
data warm-up and would flatter every run that it is part of.
"""

from __future__ import annotations

import datetime
import json
import os
import time
from pathlib import Path
from typing import Any

from app.atomicio import atomic_write_json

SCHEMA = "bubba.trainer.result/1"
TERMINAL = {"completed", "failed", "stopped"}


def _iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")  # noqa: UP017


def _metrics(run_dir: Path) -> list[dict[str, Any]]:
    path = Path(run_dir) / "metrics.jsonl"
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def summarise_metrics(run_dir: Path, start_step: int = 0) -> dict[str, Any]:
    """Steps, losses, sustained speed and peak card memory from the run's records.

    ``start_step`` makes a resumed segment's result describe this segment: the
    run keeps one ``metrics.jsonl``, so a whole-file sum would count the earlier
    segment's tokens a second time.
    """

    first_step = max(0, int(start_step or 0))
    steps = [
        row
        for row in _metrics(run_dir)
        if row.get("type") == "step"
        and _number(row.get("loss")) is not None
        and int(row.get("step") or 0) > first_step
    ]
    out: dict[str, Any] = {
        "start_step": first_step,
        "steps_done": 0,
        "loss_first": None,
        "loss_last": None,
        "loss_drop": None,
        "tokens_per_second": None,
        "peak_vram_gib": None,
        "peak_allocated_gib": None,
        "peak_rss_gib": None,
        "tokens_seen": 0,
    }
    if not steps:
        return out

    losses = [_number(row["loss"]) for row in steps]
    out["steps_done"] = int(steps[-1].get("step") or len(steps))
    out["loss_first"] = round(losses[0], 5) if losses[0] is not None else None
    out["loss_last"] = round(losses[-1], 5) if losses[-1] is not None else None
    if losses[0] is not None and losses[-1] is not None:
        out["loss_drop"] = round(losses[0] - losses[-1], 5)
    out["tokens_seen"] = int(sum(_number(row.get("tokens")) or 0.0 for row in steps))

    window = steps[1:] if len(steps) > 1 else []
    if window:
        tokens = sum(_number(row.get("tokens")) or 0.0 for row in window)
        first_elapsed = _number(steps[0].get("elapsed"))
        last_elapsed = _number(window[-1].get("elapsed"))
        if tokens > 0 and first_elapsed is not None and last_elapsed is not None:
            span = last_elapsed - first_elapsed
            if span > 0:
                out["tokens_per_second"] = round(tokens / span, 1)

    peak_mb = max((_number(row.get("gpu_mem_used_mb")) or 0.0) for row in steps)
    if peak_mb > 0:
        out["peak_vram_gib"] = round(peak_mb / 1024, 3)
    peak_alloc = max((_number(row.get("vram_reserved_gb")) or 0.0) for row in steps)
    if peak_alloc > 0:
        out["peak_allocated_gib"] = round(peak_alloc, 3)
    peak_rss = max((_number(row.get("rss_gb")) or 0.0) for row in steps)
    if peak_rss > 0:
        out["peak_rss_gib"] = round(peak_rss, 3)
    return out


class RunResult:
    """Collect what the trainer knows, then write it once at the end."""

    def __init__(self, run_dir: Path, config_path: Path | None = None) -> None:
        self.run_dir = Path(run_dir)
        self.config_path = Path(config_path) if config_path else None
        self.started_at = _iso()
        self.facts: dict[str, Any] = {}

    def note(self, **fields: Any) -> None:
        self.facts.update({key: value for key, value in fields.items() if value is not None})

    def write(self, exit_code: int = 0) -> Path:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        status: dict[str, Any] = {}
        status_path = self.run_dir / "status.json"
        if status_path.is_file():
            try:
                status = json.loads(status_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                status = {}

        numbers = summarise_metrics(self.run_dir, int(self.facts.get("start_step") or 0))
        state = str(status.get("state") or "")
        if state in TERMINAL:
            status_word = state
        elif exit_code == 0:
            status_word = "completed"
        elif exit_code in (130, -2):
            status_word = "stopped"
        else:
            status_word = "failed"

        error = None
        if status_word == "failed":
            error = str(status.get("error") or status.get("message") or "the run stopped without a reason")
        elif status_word == "stopped":
            error = str(status.get("message") or "interrupted")

        total = self.facts.get("total_steps") or status.get("max_steps")
        payload: dict[str, Any] = {
            "schema": SCHEMA,
            "status": status_word,
            "message": status.get("message"),
            "error": error,
            "run_id": self.facts.get("run_id") or status.get("run_id") or self.run_dir.name,
            "exit_code": int(exit_code),
            "pid": os.getpid(),
            "started_at": status.get("started_at") or self.started_at,
            "ended_at": _iso(),
            "wall_seconds": round(time.time() - _started_at_epoch(self.started_at), 1),
            "start_step": numbers["start_step"],
            "steps_done": numbers["steps_done"],
            "total_steps": int(total) if total else None,
            "loss_first": numbers["loss_first"],
            "loss_last": numbers["loss_last"],
            "loss_drop": numbers["loss_drop"],
            "tokens_per_second": numbers["tokens_per_second"],
            "peak_vram_gib": numbers["peak_vram_gib"],
            "peak_allocated_gib": numbers["peak_allocated_gib"],
            "peak_rss_gib": numbers["peak_rss_gib"],
            "tokens_seen": numbers["tokens_seen"],
            "save_seconds": self.facts.get("save_seconds"),
            "torch_compile": self.facts.get("torch_compile"),
            "compile_seconds": self.facts.get("compile_seconds"),
            "adapter_path": self.facts.get("adapter_path"),
            "resumed_from": self.facts.get("resumed_from"),
            "preflight": self.facts.get("preflight"),
            "base_hash": self.facts.get("base_hash"),
            "base_hash_files": self.facts.get("base_hash_files"),
            "continued_from": self.facts.get("continued_from"),
            "merged_from": self.facts.get("merged_from"),
            "continued_from_merged": self.facts.get("continued_from_merged"),
            "base_step": self.facts.get("base_step"),
            "base_tokens": self.facts.get("base_tokens"),
            "rolled_back_to": self.facts.get("rolled_back_to"),
            "learning_rates": self.facts.get("learning_rates"),
            "layer_types": self.facts.get("layer_types"),
            "layer_counts": self.facts.get("layer_counts"),
            "adapter_modules": self.facts.get("adapter_modules"),
            "adapter_by_type": self.facts.get("adapter_by_type"),
            "adapter_missing_types": self.facts.get("adapter_missing_types"),
            "answers": self.facts.get("answers"),
            "config_path": str(self.config_path) if self.config_path else None,
            "model_path": self.facts.get("model_path"),
            "seq_len": self.facts.get("seq_len"),
            "batch_size": self.facts.get("batch_size"),
            "grad_accum": self.facts.get("grad_accum"),
        }
        if error:
            payload["log_tail"] = _log_tail(self.run_dir)
        path = self.run_dir / "result.json"
        atomic_write_json(path, payload)
        return path


def _started_at_epoch(stamp: str) -> float:
    try:
        return datetime.datetime.fromisoformat(stamp).timestamp()
    except (TypeError, ValueError):
        return time.time()


def _log_tail(run_dir: Path, lines: int = 20) -> list[str]:
    """The last lines of the run log, cut short so the result stays small."""

    path = Path(run_dir) / "train.log"
    if not path.is_file():
        return []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return [line[:400] for line in text.splitlines()[-int(lines) :]]
