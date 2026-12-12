"""What a run must know when its starting weights are already ours.

A merged export is a full model folder, not an adapter checkpoint. The next run
loads it exactly like any other base, but four records must agree that it did:

* the run config (``continued_from``, ``base_step``, ``base_tokens``),
* the result file (the same fields, from ``RunResult``),
* the model folder's ``lineage.json`` (the merge writes it), and
* a rollback (it must keep the merged run's id, not replace it with ``None``).

This module reads the model folder's own lineage. It never guesses from a
folder name, and it never overrides a value the site already wrote unless the
value is absent.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

LINEAGE = "lineage.json"
# A CLI merge writes ``export.json`` and not the console's ``lineage.json``.
# Both describe the same checkpoint; the reader must accept either.
EXPORT = "export.json"


def _read(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _whole(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def facts(model_path: Path | str, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """The continuation record for a model folder, without changing anything."""

    config = config or {}
    folder = Path(model_path)
    lineage = _read(folder / LINEAGE)
    source = "lineage.json" if lineage else "export.json"
    record = lineage or _read(folder / EXPORT)
    previously_merged = str(record.get("run_id") or "").strip() or None
    configured = str(config.get("continued_from") or "").strip() or None
    # The site writes the run id from ``snapshots.lineage``. A CLI config may
    # only name the folder, so the folder's own record is the fallback.
    continued_from = configured or previously_merged
    merged = (
        bool(record.get("merged"))
        or bool(previously_merged)
        or str(record.get("kind") or "") == "merged"
    )
    base_step = _whole(config.get("base_step")) or _whole(
        record.get("steps_total") or record.get("step")
    )
    base_tokens = _whole(config.get("base_tokens")) or _whole(record.get("tokens_total"))
    return {
        "continued": bool(continued_from),
        "continued_from": continued_from,
        "merged_from": previously_merged if merged else None,
        "continued_from_merged": bool(merged or config.get("continued_from_merged")),
        "base_step": base_step,
        "base_tokens": base_tokens,
        "base_model": config.get("base_model") or record.get("base_model"),
        "rolled_back_to": record.get("rolled_back_to"),
        "source": source,
        "lineage": record,
    }


def apply(
    config: dict[str, Any],
    model_path: Path | str,
    *,
    run_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Put the facts into ``config``, and write the effective config once.

    The trainer edits the file the site wrote, not a copy: the site, the
    trainer and a later reader all see the same values in ``config.json``.
    """

    found = facts(model_path, config)
    changed = False
    for key in ("continued_from", "base_step", "base_tokens"):
        value = found.get(key)
        if value and config.get(key) != value:
            config[key] = value
            changed = True
    if found["continued_from_merged"]:
        if config.get("continued_from_merged") is not True:
            config["continued_from_merged"] = True
            changed = True
    if run_dir is not None and changed:
        from app.atomicio import atomic_write_json

        atomic_write_json(Path(run_dir) / "config.json", config)
    return found
