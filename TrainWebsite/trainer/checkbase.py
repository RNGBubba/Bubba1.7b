#!/usr/bin/env python
"""Check that a merged folder loads with its sidecars closed, as it was exported.

The adapter records ``train_mode`` and ``disabled_sidecars``. A merged export
must run the same graph: a sidecar that was closed during training but answers
open afterwards gives different output. This loads the folder and compares.

    python trainer/checkbase.py --model exports/bubba-1_785b-256k-with-moe
    python trainer/checkbase.py --model <folder> --run-dir runs/<run_id>

Exit code 0 means the graph matches; 1 means it does not; 2 means the check
could not run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
PROJECT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import require_verified_export  # noqa: E402
from export import check_base_sidecars  # noqa: E402


def _expected_from_run(run_dir: Path) -> list[str] | None:
    """``disabled_sidecars`` from this run's newest checkpoint adapter."""

    root = run_dir / "checkpoints"
    try:
        folders = sorted(path for path in root.iterdir() if path.is_dir())
    except OSError:
        return None
    for folder in reversed(folders):
        meta_path = folder / "adapter.json"
        if not meta_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        return [str(name) for name in (meta.get("disabled_sidecars") or [])]
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check a merged model's closed sidecars.")
    parser.add_argument("--model", required=True, help="a merged export folder")
    parser.add_argument(
        "--run-dir",
        default=None,
        help="read the expected sidecars from this run's newest adapter.json",
    )
    args = parser.parse_args(argv)

    folder = Path(args.model).expanduser()
    if not folder.is_absolute():
        folder = (PROJECT / folder).resolve()
    if not (folder / "config.json").is_file():
        print(f"error: {folder} is not a model folder", file=sys.stderr)
        return 2
    expected = _expected_from_run(Path(args.run_dir)) if args.run_dir else None
    try:
        require_verified_export(folder, allow_unverified=True)
        report: dict[str, Any] = check_base_sidecars(folder, expected)
    except Exception as exc:  # noqa: BLE001 - the check must report, not crash
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    if report.get("ok"):
        print("sidecars closed as exported", file=sys.stderr)
        return 0
    print(
        f"mismatch: {', '.join(report.get('open') or []) or 'bus state'} still open",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
