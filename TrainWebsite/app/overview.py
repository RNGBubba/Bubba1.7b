"""The overview numbers: one token count, the goal, the pace, and the rest.

Everything here is already measured somewhere. This module reads it in one
place so the Overview page can show it without asking five endpoints:

- ``tokens``: base training plus every run of this model, as one number.
- ``steps``: done, left, and per minute, from the step records.
- ``snapshot``: the newest snapshot's time and size.
- ``settings``: the full run config, not the first seven keys.
- ``backup``: the backup folder against the owner's 400 GB budget.
- ``experts``: the last expert-load record, summarised.
- ``stability``: loss spikes, skipped steps, the last weight-update size.
- ``ram``: this machine's memory against the 60% cap on the New Run form.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import psutil

from . import config, metrics, serving, snapshots

RAM_CAP_PERCENT = 60.0
BACKUP_CACHE_SECONDS = 60.0

_BACKUP_LOCK = threading.Lock()
_BACKUP_CACHE: tuple[float, int] = (0.0, 0)


def _folder_bytes(path: Path) -> int:
    """Bytes under ``path``, cached for a minute: a scan of 400 GB is not free."""

    global _BACKUP_CACHE
    with _BACKUP_LOCK:
        age = time.monotonic() - _BACKUP_CACHE[0]
        if age < BACKUP_CACHE_SECONDS:
            return _BACKUP_CACHE[1]
        total = 0
        if path.is_dir():
            try:
                for item in path.rglob("*"):
                    try:
                        if item.is_file():
                            total += item.stat().st_size
                    except OSError:
                        continue
            except OSError:
                total = 0
        _BACKUP_CACHE = (time.monotonic(), total)
        return total


def backup() -> dict[str, Any]:
    """The backup folder against the 400 GB budget. Unknown is None, never 0."""

    path = config.BACKUP
    exists = path.is_dir()
    used = _folder_bytes(path) if exists else 0
    limit = int(config.BACKUP_LIMIT_BYTES)
    return {
        "root": str(path),
        "exists": exists,
        "used": used if exists else None,
        "used_label": snapshots.readable_size(used) if exists else None,
        "limit": limit,
        "limit_label": snapshots.readable_size(limit),
        "percent": round(used / limit * 100, 1) if exists and limit else None,
    }


def ram() -> dict[str, Any]:
    memory = psutil.virtual_memory()
    return {
        "used": int(memory.used),
        "total": int(memory.total),
        "percent": round(float(memory.percent), 1),
        "cap_percent": RAM_CAP_PERCENT,
        "used_label": snapshots.readable_size(memory.used),
        "total_label": snapshots.readable_size(memory.total),
    }


def _step_records(run_id: str) -> list[dict[str, Any]]:
    return [item for item in metrics.read_metrics(run_id, limit=5000) if item.get("type") == "step"]


def _pace(records: list[dict[str, Any]], steps_done: int, max_steps: int) -> dict[str, Any]:
    """Steps per minute, from the step and elapsed numbers in the records."""

    timed = [
        (int(item["step"]), float(item["elapsed"]))
        for item in records
        if isinstance(item.get("step"), (int, float))
        and isinstance(item.get("elapsed"), (int, float))
    ]
    per_minute: float | None = None
    if len(timed) >= 2:
        first_step, first_elapsed = timed[0]
        last_step, last_elapsed = timed[-1]
        minutes = (last_elapsed - first_elapsed) / 60.0
        if minutes > 0 and last_step > first_step:
            per_minute = round((last_step - first_step) / minutes, 1)
    left = max(0, int(max_steps) - int(steps_done)) if max_steps else None
    eta_seconds = None
    if left is not None and per_minute:
        eta_seconds = round(left / per_minute * 60)
    return {
        "done": int(steps_done),
        "left": left,
        "per_minute": per_minute,
        "eta_seconds": eta_seconds,
    }


def expert_block(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The newest expert-load record, summarised. None when none was written."""

    counts = None
    for item in reversed(records):
        value = item.get("expert_counts")
        if isinstance(value, list) and value:
            counts = [float(number) for number in value if isinstance(number, (int, float))]
            break
    if not counts:
        return None
    total = sum(counts) or 1.0
    shares = [number / total for number in counts]
    experts = len(shares)
    even = 1.0 / experts if experts else 0.0
    biggest = max(shares) if shares else 0.0
    near_zero = sum(1 for share in shares if share < even * 0.02)
    top = sorted(range(experts), key=lambda index: shares[index], reverse=True)[:3]
    return {
        "experts": experts,
        "counts": [round(share, 5) for share in shares],
        "max_share": round(biggest, 4),
        "max_percent": round(biggest * 100, 1),
        "even_share": round(even, 4),
        "max_ratio": round(biggest / even, 2) if even else None,
        "near_zero": int(near_zero),
        "top": [{"expert": int(index), "percent": round(shares[index] * 100, 1)} for index in top],
    }


def stability_block(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Spikes, skipped steps and the last weight-update size."""

    spikes = 0
    skipped = 0
    update = None
    update_changed = None
    by_area: dict[str, Any] = {}
    for item in records:
        if isinstance(item.get("spikes"), (int, float)):
            spikes = max(spikes, int(item["spikes"]))
        if isinstance(item.get("skipped_steps"), (int, float)):
            skipped = max(skipped, int(item["skipped_steps"]))
        if isinstance(item.get("update_norm"), (int, float)):
            update = float(item["update_norm"])
            if isinstance(item.get("update_changed"), (int, float)):
                update_changed = int(item["update_changed"])
        if isinstance(item.get("loss_by_area"), dict) and item["loss_by_area"]:
            by_area = item["loss_by_area"]
    return {
        "spikes": spikes,
        "skipped": skipped,
        "update_norm": update,
        "update_changed": update_changed,
        "loss_by_area": by_area,
        "loss_by_area_note": None
        if by_area
        else "no area label on the rows yet, so this stays empty",
    }


def data(run_id: str | None = None) -> dict[str, Any]:
    """Everything the Overview page needs, for one run or the newest one."""

    runs = metrics.list_runs()
    chosen = run_id or (runs[0]["id"] if runs else None)
    payload: dict[str, Any] = {
        "run_id": chosen,
        "tokens": None,
        "steps": None,
        "snapshot": None,
        "settings": {},
        "backup": backup(),
        "ram": ram(),
        "experts": None,
        "stability": None,
        "run_count": len(runs),
    }
    if not chosen:
        return payload
    cfg = metrics.read_config(chosen)
    model = str(cfg.get("model") or "").strip()
    if model:
        try:
            folder = config.model_folder(model)
        except Exception:  # noqa: BLE001 - a model that moved is still a number
            folder = Path(model)
        facts = serving.training_facts(folder)
        payload["tokens"] = {
            "total": facts["tokens_total"],
            "label": facts["tokens_label"],
            "goal": facts["goal_tokens"],
            "goal_label": facts["goal_label"],
            "percent": facts["percent"],
            "percent_label": facts["percent_label"],
            "line": facts["token_line"],
        }
    records = _step_records(chosen)
    steps_done = int(metrics.summary(chosen).get("step") or 0)
    payload["steps"] = _pace(
        records, steps_done, int(metrics.summary(chosen).get("max_steps") or 0)
    )
    payload["settings"] = cfg
    payload["experts"] = expert_block(records)
    payload["stability"] = stability_block(records)
    items = snapshots.list_all()
    if items:
        newest = items[0]
        payload["snapshot"] = {
            "id": newest.get("id"),
            "created_at": newest.get("created_at"),
            "size": newest.get("size"),
            "bytes": newest.get("bytes"),
            "step": newest.get("step"),
        }
    return payload
