"""Defaults and arithmetic for the New Run form.

The console shows the real memory of this machine and the batch the last
successful run used, so the form starts from measured facts rather than
constants that drift away from the hardware.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import psutil

from . import config

RAM_PERCENT_MAX = 60
RAM_PERCENT_DEFAULT = 60
BATCH_DEFAULT = 1
ACCUM_DEFAULT = 1
SEQ_DEFAULT = 512

PARALLEL_NOTE = (
    "More parallel workers on one card do not make it faster. "
    "The gain comes from a bigger batch and from accumulation."
)


def total_ram_bytes() -> int:
    return int(psutil.virtual_memory().total)


def ram_gb(percent: int, total_bytes: int | None = None) -> float:
    """The GB the slider allows, from the real total of this machine."""

    total = int(total_bytes if total_bytes is not None else total_ram_bytes())
    share = max(0, min(RAM_PERCENT_MAX, int(percent or 0)))
    return round(total * share / 100 / 1e9, 1)


def effective_batch(batch_size: int, grad_accum: int, seq_len: int) -> dict[str, int]:
    """One step sees ``batch x accumulation`` sequences of ``seq_len`` tokens."""

    batch = max(1, int(batch_size or 1))
    accum = max(1, int(grad_accum or 1))
    seq = max(1, int(seq_len or 1))
    samples = batch * accum
    return {
        "batch_size": batch,
        "grad_accum": accum,
        "samples": samples,
        "seq_len": seq,
        "tokens": samples * seq,
    }


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _peak_vram_gb(node: Any) -> float | None:
    """The first believable peak-memory number in a status or metrics blob."""

    if isinstance(node, dict):
        for key, value in node.items():
            name = str(key).lower()
            if ("vram" in name or "peak_mem" in name or "peak_gb" in name) and isinstance(
                value, (int, float)
            ):
                number = float(value)
                if 0 < number < 200:
                    return round(number, 2)
            found = _peak_vram_gb(value)
            if found is not None:
                return found
    elif isinstance(node, list):
        for item in node:
            found = _peak_vram_gb(item)
            if found is not None:
                return found
    return None


def last_completed_run() -> dict[str, Any] | None:
    """The newest run whose status says it completed, with its config."""

    try:
        folders = [p for p in config.RUNS.iterdir() if p.is_dir()]
    except OSError:
        return None
    for folder in sorted(folders, key=lambda p: p.name, reverse=True):
        cfg = _read_json(folder / "config.json")
        if not cfg:
            continue
        status = _read_json(folder / "status.json")
        state = str(status.get("state") or "").lower()
        if state and state != "completed":
            continue
        return {
            "id": folder.name,
            "config": cfg,
            "peak_vram_gb": _peak_vram_gb(status)
            or _peak_vram_gb(_read_json(folder / "metrics.json")),
        }
    return None


def defaults() -> dict[str, Any]:
    """Everything the form needs to start from its last real run."""

    total = total_ram_bytes()
    run = last_completed_run()
    cfg = run["config"] if run else {}
    batch = int(cfg.get("batch_size") or BATCH_DEFAULT)
    accum = int(cfg.get("grad_accum") or ACCUM_DEFAULT)
    seq = int(cfg.get("seq_len") or SEQ_DEFAULT)
    return {
        "ram_percent_default": RAM_PERCENT_DEFAULT,
        "ram_percent_max": RAM_PERCENT_MAX,
        "ram_total_gb": round(total / 1e9, 1),
        "ram_limit_gb": ram_gb(RAM_PERCENT_DEFAULT, total),
        "batch_size": batch,
        "grad_accum": accum,
        "seq_len": seq,
        "effective": effective_batch(batch, accum, seq),
        "last_run": run["id"] if run else None,
        "last_peak_vram_gb": run["peak_vram_gb"] if run else None,
        "note": PARALLEL_NOTE,
    }
