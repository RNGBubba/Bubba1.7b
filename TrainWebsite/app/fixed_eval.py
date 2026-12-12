"""The fixed-eval reports, read only.

The page shows what ``scripts/run_eval.py`` wrote: the score, the noise band, the
set size and the seeds. A bare percentage is never shown, because at 60 items one
item is 1.7 points and a two-point move cannot be told from noise.

This module never starts a run and never loads a model.
"""

from __future__ import annotations

import json
from datetime import date
from typing import Any

from . import config

PROJECT = config.PROJECT


def _read(path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _entry(path) -> dict[str, Any]:
    payload = _read(path)
    # A report from before the two-seed harness has content/brevity, not a score.
    # Showing it as 0/60 would be worse than leaving it out.
    if not isinstance(payload.get("score"), int) or not payload.get("total"):
        return {}
    total = int(payload.get("total") or 0)
    score = int(payload["score"])
    noise = payload.get("noise") or {}
    band = noise.get("band_points")
    return {
        "file": path.name,
        "model": payload.get("model") or path.stem,
        "eval": str(payload.get("eval") or "").split("\\")[-1].split("/")[-1],
        "date": payload.get("date"),
        "score": score,
        "total": total,
        "percent": round(100 * score / total, 1) if total else None,
        "band_points": band,
        "seeds": payload.get("seeds") or ([payload["seed"]] if payload.get("seed") else []),
        "temperature": payload.get("temperature"),
        "per_area": {
            name: bucket
            for name, bucket in (payload.get("passes") or [{}])[0].get("per_area", {}).items()
        }
        if payload.get("passes")
        else {},
        "summary": payload.get("summary"),
        "raw_prompt": bool((payload.get("prompt") or {}).get("raw_prompt")),
        "has_band": isinstance(band, (int, float)),
    }


def reports(limit: int = 12) -> dict[str, Any]:
    """The newest report for each model, newest first."""

    root = PROJECT / "reports"
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    if root.is_dir():
        paths = sorted(
            (path for path in root.glob("eval_*.json") if path.is_file()),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        for path in paths:
            entry = _entry(path)
            if not entry:
                continue
            key = str(entry["model"])
            if key in seen:
                continue
            seen.add(key)
            items.append(entry)
            if len(items) >= limit:
                break
    compare = root / "bench_compare.json"
    return {
        "root": str(root),
        "exists": root.is_dir(),
        "today": date.today().isoformat(),
        "items": items,
        "compare": _read(compare) if compare.is_file() else None,
    }
