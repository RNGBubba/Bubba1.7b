#!/usr/bin/env python3
"""Download the public base model named by the one model_source setting.

The helper reads ``configs/paths.json``.  If the base folder already holds a
config, a tokenizer and a weight file, it does nothing.  It never writes a repo
id: the only copy is the ``model_source`` setting.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATHS_FILE = ROOT / "configs" / "paths.json"


def read_paths() -> dict[str, object]:
    try:
        value = json.loads(PATHS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"cannot read {PATHS_FILE}: {exc}") from exc
    if not isinstance(value, dict):
        raise SystemExit(f"{PATHS_FILE} must hold an object")
    return value


def base_path(value: object) -> Path | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    return path if path.is_absolute() else ROOT / path


def has_model(path: Path | None) -> bool:
    if path is None or not path.is_dir():
        return False
    config = (path / "config.json").is_file()
    tokenizer = any(
        (path / name).is_file()
        for name in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json")
    )
    weights = any(path.glob("*.safetensors")) or any(path.glob("*.bin")) or any(
        path.glob("*.gguf")
    )
    return config and tokenizer and weights


def main() -> int:
    paths = read_paths()
    source = str(paths.get("model_source") or "").strip()
    target = base_path(paths.get("base_model"))
    if not source:
        raise SystemExit("set model_source in configs/paths.json")
    if target is None:
        raise SystemExit("set base_model in configs/paths.json")
    if has_model(target):
        print(f"Model already present at {target}; skipping the download.")
        return 0

    hf = shutil.which("hf")
    if not hf:
        candidate = ROOT / ".venv" / "Scripts" / "hf.exe"
        hf = str(candidate) if candidate.is_file() else ""
    if not hf:
        raise SystemExit("hf is not installed; run Start-TrainWebsite.cmd first")
    target.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {source} to {target}")
    result = subprocess.run(
        [hf, "download", source, "--local-dir", str(target)],
        check=False,
    )
    if result.returncode != 0:
        raise SystemExit(f"download failed with status {result.returncode}")
    print("Download complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
