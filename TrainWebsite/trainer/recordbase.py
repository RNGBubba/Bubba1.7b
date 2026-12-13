"""Re-record the hash of a base model after a deliberate update.

The trust record is a promise: the site refuses a base whose weight file no
longer matches it. This command is the one trainer-side way to make a new
promise. It refuses unless it is told the base was updated on purpose, and it
writes the old and new hash, who did it, when, and why into the record and a
log beside it.

    python trainer/recordbase.py --model-path <the base folder> \
        --confirm-updated --reason "Bubba1.7b vendor refresh"

Without ``--confirm-updated`` nothing is written. If the record already
matches the weights, nothing is written either.
"""

from __future__ import annotations

import argparse
import datetime
import getpass
import json
import os
import socket
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for entry in (HERE, ROOT):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from app.atomicio import atomic_write_json  # noqa: E402
from baseguard import hash_folder  # noqa: E402

LOG_NAME = "record-base.log"


def _iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")  # noqa: UP017


def _who() -> str:
    user = os.environ.get("USERNAME") or getpass.getuser()
    try:
        host = socket.gethostname()
    except OSError:  # pragma: no cover - a host name is not a reason to fail
        host = "?"
    return f"{user}@{host}"


def weight_sha(folder: Path, preferred: str = "") -> tuple[str, str]:
    """(file name, sha256) of the base's weight file, read in full."""

    hashes = hash_folder(Path(folder))
    if not hashes:
        raise SystemExit(f"no weight file in {folder}; nothing to record")
    if preferred and preferred in hashes:
        return preferred, str(hashes[preferred]["sha256"])
    for name in ("model.safetensors", "model.safetensors.index.json"):
        if name in hashes:
            return name, str(hashes[name]["sha256"])
    name = sorted(hashes)[0]
    return name, str(hashes[name]["sha256"])


def record_path(data_root: Path, model_id: str) -> Path:
    return Path(data_root) / "site" / "models.d" / f"{model_id}.json"


def read_record(path: Path) -> dict:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def re_record(
    *,
    model_path: Path,
    data_root: Path,
    model_id: str,
    confirm_updated: bool,
    reason: str,
    dry_run: bool = False,
) -> tuple[int, dict]:
    """Record the hash; returns (exit code, what happened)."""

    model_path = Path(model_path).resolve()
    if not (model_path / "config.json").is_file():
        print(f"not a model folder (no config.json): {model_path}")
        return 2, {"ok": False, "reason": "no config.json"}
    path = record_path(Path(data_root), model_id)
    record = read_record(path)
    old = str(record.get("model_sha256") or "")
    file_name, new = weight_sha(model_path, str(record.get("model_file") or ""))
    out = {
        "model_id": model_id,
        "model_path": str(model_path),
        "record": str(path),
        "file": file_name,
        "old_sha256": old,
        "new_sha256": new,
    }
    if old == new:
        print(f"{model_id}: the record already matches {file_name} ({new}); nothing written")
        return 0, {**out, "changed": False}
    if not confirm_updated:
        print(f"{model_id}: the base changed, and no one said it was on purpose.")
        print(f"  old: {old or '(no record)'}")
        print(f"  new: {new}  ({file_name})")
        print("Refused; nothing written. Add --confirm-updated only after you check the new weights.")
        return 2, {**out, "changed": True, "refused": True}
    if dry_run:
        print(f"{model_id}: would record {new} for {file_name} (old {old or '(none)'}); dry run, nothing written")
        return 0, {**out, "changed": True, "dry_run": True}

    payload = {
        **record,
        "trusted": True,
        "model_sha256": new,
        "model_file": file_name,
        "recorded_at": _iso(),
        "recorded_by": _who(),
        "previous_sha256": old,
        "reason": reason or "base updated on purpose",
    }
    atomic_write_json(path, payload)
    line = {
        "at": _iso(),
        "action": "record-base",
        "model_id": model_id,
        "model_path": str(model_path),
        "file": file_name,
        "old_sha256": old,
        "new_sha256": new,
        "by": _who(),
        "reason": reason or "base updated on purpose",
    }
    with (Path(data_root) / "site" / "models.d" / LOG_NAME).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(line, sort_keys=True) + "\n")
        handle.flush()
    print(f"{model_id}: recorded {new} for {file_name}")
    print(f"  old: {old or '(no record)'}")
    print(f"  log: {Path(data_root) / 'site' / 'models.d' / LOG_NAME}")
    return 0, {**out, "changed": True, "recorded": True}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-id", default="")
    parser.add_argument("--data-root", default=str(ROOT / "data"))
    parser.add_argument("--confirm-updated", action="store_true")
    parser.add_argument("--reason", default="")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    model_path = Path(args.model_path)
    code, _ = re_record(
        model_path=model_path,
        data_root=Path(args.data_root),
        model_id=args.model_id or model_path.name,
        confirm_updated=args.confirm_updated,
        reason=args.reason,
        dry_run=args.dry_run,
    )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
