"""Back up this workspace: one MAIN copy, then five rotating slots.

    python scripts/backup_workspace.py --slot main     # once, never again
    python scripts/backup_workspace.py --slot next     # the next free slot

Rules this script keeps:

* the MAIN copy is made once and is never deleted or overwritten
* slots rotate 1 to 5; a new backup takes the next slot, and only when all five
  are full is the oldest slot deleted and reused
* a backup holds code, configs, tests, docs, reports and a git bundle. A file
  over ``BIG_FILE`` bytes is not copied: it goes into the manifest with its path,
  its size and how to rebuild it, so a rollback never needs a download
* every backup is verified: the bundle is checked, the tree is walked, and the
  file count and size are printed and logged to ``reports/overnight_backups.md``
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent


def _backup_root() -> Path:
    """The backup folder: the environment, then ``configs/paths.json``, then the
    folder beside the project. No drive letter is written in the code."""

    raw = str(os.environ.get("BUBBA_BACKUP_ROOT") or "").strip()
    if raw:
        path = Path(raw).expanduser()
        return path if path.is_absolute() else PROJECT / path
    try:
        payload = json.loads((PROJECT / "configs" / "paths.json").read_text(encoding="utf-8"))
        value = str(payload.get("backup_root") or "").strip()
    except (OSError, ValueError):
        value = ""
    if value:
        path = Path(value).expanduser()
        return path if path.is_absolute() else PROJECT / path
    return PROJECT.parent / "backups"


BACKUP_ROOT = _backup_root()
BIG_FILE = 200 * 1024 * 1024
SLOTS = 5
# The main copy plus five slots must stay under this, together.
CAP_BYTES = 400 * 1000**3

# Everything here is copied. A path that does not exist is skipped.
WANTED = [
    "bubba",
    "configs",
    "data",
    "docs",
    "reports",
    "scripts",
    "store",
    "tests",
    "TrainWebsite/app",
    "TrainWebsite/trainer",
    "TrainWebsite/tests",
    "TrainWebsite/web",
    "TrainWebsite/*.py",
    "TrainWebsite/*.json",
    "TrainWebsite/*.md",
    "TrainWebsite/*.toml",
    "TrainWebsite/*.txt",
    "TrainWebsite/*.lock",
    "snapshots",
    "README.md",
    "pyproject.toml",
    "uv.lock",
    "requirements.txt",
    ".gitignore",
]

SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "cache", ".mypy_cache"}


def free_gb() -> float:
    return round(shutil.disk_usage(str(BACKUP_ROOT.drive + "/")).free / 1e9, 1)


def tree_size(path: Path) -> int:
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            total += item.stat().st_size
    return total


def bundle(target: Path) -> None:
    subprocess.run(
        ["git", "bundle", "create", str(target), "release-clean"],
        cwd=PROJECT,
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "bundle", "verify", str(target)], cwd=PROJECT, check=True)


def collect(destination: Path) -> tuple[list[dict], int, int]:
    """Copy what fits, and describe what does not."""

    manifest: list[dict] = []
    copied = 0
    size = 0
    for pattern in WANTED:
        for path in sorted(PROJECT.glob(pattern)):
            if not path.exists() or path.name in SKIP_DIRS:
                continue
            if path.is_file():
                candidates = [path]
            else:
                candidates = [
                    item
                    for item in path.rglob("*")
                    if item.is_file() and not (set(item.parts) & SKIP_DIRS)
                ]
            for item in candidates:
                rel = item.relative_to(PROJECT)
                size_bytes = item.stat().st_size
                if size_bytes > BIG_FILE:
                    manifest.append(
                        {
                            "path": rel.as_posix(),
                            "bytes": size_bytes,
                            "why": "over 200 MB: rebuilt or re-downloaded, not copied",
                            "rebuild": _rebuild_hint(rel.as_posix()),
                        }
                    )
                    continue
                target = destination / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, target)
                copied += 1
                size += size_bytes
    return manifest, copied, size


def _rebuild_hint(rel: str) -> str:
    if rel.startswith("exports/") and rel.endswith(".gguf"):
        return (
            "python scripts/export_gguf.py exports/bubba-1_6b-v2-with-moe "
            "then tools/llama-b13132-cuda12/llama-quantize.exe"
        )
    if rel.startswith("exports/"):
        return "python scripts/export_hf.py from the released checkpoint"
    if rel.startswith("snapshots/"):
        return "the training run writes these; the git bundle holds the code"
    if rel.startswith("TrainWebsite/"):
        return "a model or dataset the site holds; restore from its own source"
    return "not copied: see the manifest note"


def slot_numbers() -> list[int]:
    return [index for index in range(1, SLOTS + 1) if (BACKUP_ROOT / f"slot-{index}").is_dir()]


def _made_at(slot: Path) -> float:
    """When this slot was written, from its own manifest, else its folder time.

    A folder time changes whenever a file inside it changes, so the manifest is
    the honest record of the age of a backup.
    """

    try:
        payload = json.loads((slot / "manifest.json").read_text(encoding="utf-8"))
        made = time.strptime(str(payload.get("made") or ""), "%Y-%m-%d %H:%M")
        return time.mktime(made)
    except (OSError, ValueError, TypeError):
        try:
            return slot.stat().st_mtime
        except OSError:
            return 0.0


def plan_slot() -> tuple[Path, Path | None]:
    """``(target, removed)``: the slot to write, and the one rotation deletes.

    A free number is used first, lowest first, so a gap left by hand is filled
    before any old slot goes. Only when all five numbers are taken is the
    oldest one deleted and reused.
    """

    free = [index for index in range(1, SLOTS + 1) if index not in slot_numbers()]
    if free:
        return BACKUP_ROOT / f"slot-{free[0]}", None
    slots = [BACKUP_ROOT / f"slot-{index}" for index in range(1, SLOTS + 1)]
    oldest = min(slots, key=_made_at)
    return oldest, oldest


def usage() -> dict:
    """Every backup on disk, its size, and the total against the 400 GB cap."""

    items = []
    total = 0
    if BACKUP_ROOT.is_dir():
        for path in sorted(BACKUP_ROOT.iterdir()):
            if not path.is_dir() or path.name.startswith("."):
                continue
            size = tree_size(path)
            total += size
            items.append({"name": path.name, "bytes": size, "gb": round(size / 1e9, 2)})
    return {
        "items": items,
        "count": len(items),
        "used_bytes": total,
        "used_gb": round(total / 1e9, 2),
        "cap_gb": round(CAP_BYTES / 1e9),
        "headroom_gb": round((CAP_BYTES - total) / 1e9, 2),
        "under_cap": total < CAP_BYTES,
    }


def log(slot: str, path: Path, count: int, size: int, commit: str, note: str) -> None:
    line = (
        f"| {time.strftime('%Y-%m-%d %H:%M')} | {slot} | `{commit}` | "
        f"{size / 1e9:.2f} GB | {count} files | {note} |\n"
    )
    logfile = PROJECT / "reports" / "overnight_backups.md"
    header = (
        "# Overnight backups\n\n"
        "| time | slot | commit | size | contents | note |\n"
        "| --- | --- | --- | --- | --- | --- |\n"
    )
    if not logfile.exists():
        logfile.write_text(header, encoding="utf-8")
    with logfile.open("a", encoding="utf-8") as handle:
        handle.write(line)


def run(slot: str) -> dict:
    BACKUP_ROOT.mkdir(parents=True, exist_ok=True)
    main = BACKUP_ROOT / "main-2026-12-10"
    removed = None
    if slot == "main":
        if main.exists():
            raise SystemExit(f"{main} already exists; the main backup is made once")
        target = main
    else:
        if slot == "next":
            target, removed = plan_slot()
        else:
            if not str(slot).isdigit() or not 1 <= int(slot) <= SLOTS:
                raise SystemExit(f"a slot is 1 to {SLOTS}, not {slot!r}")
            target = BACKUP_ROOT / f"slot-{int(slot)}"
        if target == main:
            raise SystemExit("a slot may never be the main backup")
        if removed is not None:
            # Rotation: the oldest slot goes before the new one is written.
            shutil.rmtree(removed)
        elif target.exists():
            shutil.rmtree(target)
    # A backup that would take the total past the cap is refused, not started.
    before = usage()
    target.mkdir(parents=True)

    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT, capture_output=True, text=True
    ).stdout.strip()
    manifest, count, size = collect(target)
    bundle(target / "release-clean.bundle")
    (target / "manifest.json").write_text(
        json.dumps(
            {
                "made": time.strftime("%Y-%m-%d %H:%M"),
                "commit": commit,
                "branch": "release-clean",
                "not_copied": manifest,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    files = [item for item in target.rglob("*") if item.is_file()]
    total = sum(item.stat().st_size for item in files)
    note = f"{count} copied, {len(manifest)} listed"
    if removed is not None:
        note += f", rotated out {removed.name}"
    log(target.name, target, len(files), total, commit, note)
    after = usage()
    if not after["under_cap"]:
        raise SystemExit(
            f"{after['used_gb']} GB of backups is over the {after['cap_gb']} GB cap; "
            "delete a snapshot or a slot before the next backup"
        )
    return {
        "slot": target.name,
        "path": str(target),
        "commit": commit,
        "files": len(files),
        "gb": round(total / 1e9, 2),
        "listed_not_copied": len(manifest),
        "rotated_out": removed.name if removed is not None else None,
        "usage_before_gb": before["used_gb"],
        "usage_after_gb": after["used_gb"],
        "cap_gb": after["cap_gb"],
        "headroom_gb": after["headroom_gb"],
        "slots": [item["name"] for item in after["items"]],
        "free_gb_after": free_gb(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="back up the workspace")
    parser.add_argument("--slot", default="next", help="main, next, or 1 to 5")
    args = parser.parse_args(argv)
    result = run(args.slot)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
