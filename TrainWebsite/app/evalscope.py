"""The EvalScope benchmark reports, read only.

The page shows what ``scripts/evalscope_bench.py`` wrote. It never starts a
benchmark and never loads a model: a run is a command the owner types, so the
site cannot put a second model on the card by accident.
"""

from __future__ import annotations

import json
from typing import Any

from . import config


def _scores(folder) -> dict[str, Any]:
    try:
        payload = json.loads((folder / "scores.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def reports(limit: int = 20) -> dict[str, Any]:
    """Every report folder, newest first, with the score of each dataset."""

    root = config.EVALSCOPE / "reports"
    items: list[dict[str, Any]] = []
    if root.is_dir():
        folders = [item for item in root.iterdir() if item.is_dir()]
        # Newest first: the report the owner just made is the one he wants.
        try:
            folders.sort(key=lambda item: item.stat().st_mtime, reverse=True)
        except OSError:
            folders.sort(reverse=True)
        for folder in folders:
            payload = _scores(folder)
            scores = {}
            for name, item in (payload.get("scores") or {}).items():
                if not isinstance(item, dict):
                    continue
                scores[name] = {
                    "pretty": item.get("pretty") or name,
                    "score": item.get("score"),
                    "metric": item.get("metric"),
                    "num": item.get("num"),
                }
            items.append(
                {
                    "name": folder.name,
                    "model": payload.get("model"),
                    "stage": payload.get("stage"),
                    "steps": payload.get("steps"),
                    "scores": scores,
                    "has_scores": bool(scores),
                }
            )
            if len(items) >= limit:
                break
    compare = root / "compare.md"
    return {
        "root": str(root),
        "exists": root.is_dir(),
        "items": items,
        "compare": str(compare) if compare.is_file() else None,
    }
