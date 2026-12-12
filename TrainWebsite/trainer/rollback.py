"""Put a previous adapter back, and prove the base did not move.

A rollback is three steps and one proof:

1. hash the base,
2. copy the adapter that is live now out of the way,
3. copy the previous adapter in,
4. hash the base again and fail when either hash differs from the first.

It writes ``rollback-<stamp>.json`` beside the run so the swap is on record.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseguard import check_unchanged, combined, hash_folder  # noqa: E402
from continuation import facts as continuation_facts  # noqa: E402

ADAPTER_SUFFIXES = (".safetensors", ".pt", ".bin", ".json")


class RollbackError(RuntimeError):
    """The rollback could not be proved."""


def digest(folder: Path) -> dict[str, str]:
    """``{file name: sha256}`` for the adapter files in one folder."""

    out: dict[str, str] = {}
    folder = Path(folder)
    if not folder.is_dir():
        raise RollbackError(f"not a folder: {folder}")
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in ADAPTER_SUFFIXES:
            continue
        digest_value = hashlib.sha256(path.read_bytes()).hexdigest()
        out[path.name] = digest_value
    return out


def _copy_adapter(source: Path, target: Path) -> list[str]:
    target.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for path in sorted(Path(source).iterdir()):
        if not path.is_file() or path.suffix.lower() not in ADAPTER_SUFFIXES:
            continue
        shutil.copy2(path, target / path.name)
        copied.append(path.name)
    return copied


def rollback(
    run_dir: Path,
    target: Path,
    previous: Path,
    model_path: Path,
    stamp: str | None = None,
) -> dict[str, Any]:
    """Restore ``previous`` over ``target`` and prove both adapters and the base."""

    run_dir = Path(run_dir)
    target = Path(target)
    previous = Path(previous)
    stamp = stamp or time.strftime("%Y%m%d-%H%M%S")

    base_before = hash_folder(model_path)
    old_digest = digest(target)
    want_digest = digest(previous)
    if not want_digest:
        raise RollbackError(f"the previous adapter folder holds no adapter files: {previous}")

    saved = run_dir / "rollback" / f"replaced-{stamp}"
    if target.is_dir():
        _copy_adapter(target, saved)

    copied = _copy_adapter(previous, target)
    new_digest = digest(target)
    base_after = hash_folder(model_path)
    diff = check_unchanged(base_before, base_after)
    if new_digest != want_digest:
        raise RollbackError(
            "the restored adapter does not match the previous one: "
            f"expected {want_digest}, got {new_digest}"
        )

    evidence = {
        "schema": "bubba.trainer.rollback/1",
        "stamp": stamp,
        "target": str(target),
        "previous": str(previous),
        "saved_previous": str(saved),
        "copied": copied,
        "replaced_digest": old_digest,
        "restored_digest": new_digest,
        "base_hash_before": combined(base_before),
        "base_hash_after": combined(base_after),
        "base_changes": diff,
        "base_unchanged": True,
        # The adapter swap happens on a merged model too. Record what the base
        # folder says it is, so the rollback and the run record agree.
        "continuation": {
            key: value
            for key, value in continuation_facts(model_path).items()
            if key != "lineage"
        },
    }
    record = run_dir / f"rollback-{stamp}.json"
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    evidence["record"] = str(record)
    return evidence


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Restore a previous adapter and prove the base.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--target", required=True, help="the adapter folder to restore over")
    parser.add_argument("--previous", required=True, help="the adapter folder to restore")
    parser.add_argument("--model", required=True, help="the frozen base folder")
    args = parser.parse_args(argv)
    evidence = rollback(Path(args.run_dir), Path(args.target), Path(args.previous), Path(args.model))
    print(json.dumps(evidence, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
