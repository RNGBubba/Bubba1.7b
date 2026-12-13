#!/usr/bin/env python3
"""Assemble the 14 files that a Bubba1.7b weight release carries.

The package contains the ten base model files from the verified base folder and
four documents: the base licence, ``NOTICE.md``, the derivative statement and the
Hugging Face model card. It never writes weights into git. A missing source file
or a changed base licence stops the run.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE = Path("F:/bubba-cache/lfm3")
BASE_FILES = (
    "config.json",
    "configuration_lfm3.py",
    "generation_config.json",
    "lfm3_conv.py",
    "model.safetensors",
    "modeling_lfm3.py",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
)
DOCUMENTS = (
    ("NOTICE.md", "NOTICE.md"),
    ("release/DERIVATIVE_STATEMENT.md", "DERIVATIVE_STATEMENT.md"),
    ("release/HF_MODEL_CARD.md", "README.md"),
)
EXPECTED_LICENCE_SIZE = 10_574
EXPECTED_LICENCE_SHA256 = (
    "4d28ca14dedc0b3d0fcc2b3339f0e79931faa33874f3d24f522183a8fc70068c"
)
EXPECTED_NAMES = frozenset(
    {"LICENSE", "NOTICE.md", "DERIVATIVE_STATEMENT.md", "README.md", *BASE_FILES}
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root")
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE, help="base model folder")
    parser.add_argument("--out", type=Path, required=True, help="empty package output folder")
    args = parser.parse_args()
    root = args.root.resolve()
    base = args.base.resolve()
    out = args.out.resolve()

    missing = []
    for source, _ in DOCUMENTS:
        if not (root / source).is_file():
            missing.append(f"{source} (document)")
    for name in BASE_FILES:
        if not (base / name).is_file():
            missing.append(f"{base / name} (base model)")
    base_licence = base / "LICENSE"
    if not base_licence.is_file():
        missing.append(f"{base_licence} (base licence)")
    if missing:
        print("PACKAGE: FAIL")
        for item in missing:
            print(f"- missing: {item}")
        return 1

    notice = (root / "NOTICE.md").read_text(encoding="utf-8")
    if "Copyright (c) Liquid AI, Inc." not in notice:
        print("PACKAGE: FAIL")
        print("- NOTICE.md has no base copyright line")
        return 1

    licence = base_licence.read_bytes()
    if (
        len(licence) != EXPECTED_LICENCE_SIZE
        or sha256(licence) != EXPECTED_LICENCE_SHA256
    ):
        print("PACKAGE: FAIL")
        print(f"- base licence mismatch: {base_licence}")
        print(
            f"  expected {EXPECTED_LICENCE_SIZE} bytes / "
            f"{EXPECTED_LICENCE_SHA256}"
        )
        print(f"  found    {len(licence)} bytes / {sha256(licence)}")
        return 1

    if out.exists() and any(out.iterdir()):
        print("PACKAGE: FAIL")
        print(f"- output folder is not empty: {out}")
        return 1
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(base_licence, out / "LICENSE")
    for source, name in DOCUMENTS:
        shutil.copyfile(root / source, out / name)
    for name in BASE_FILES:
        shutil.copyfile(base / name, out / name)

    names = {path.name for path in out.iterdir() if path.is_file()}
    if names != EXPECTED_NAMES:
        print("PACKAGE: FAIL")
        print(f"- expected {len(EXPECTED_NAMES)} files; found {len(names)}")
        for name in sorted(EXPECTED_NAMES - names):
            print(f"- missing output: {name}")
        for name in sorted(names - EXPECTED_NAMES):
            print(f"- extra output: {name}")
        return 1

    copied = (out / "LICENSE").read_bytes()
    if len(copied) != EXPECTED_LICENCE_SIZE or sha256(copied) != EXPECTED_LICENCE_SHA256:
        print("PACKAGE: FAIL")
        print(f"- copied licence did not verify: {out / 'LICENSE'}")
        return 1

    print("PACKAGE: PASS")
    print(f"- {len(names)} files")
    print(f"- licence: {EXPECTED_LICENCE_SIZE} bytes; sha256 {EXPECTED_LICENCE_SHA256}")
    print(f"- output: {out}")
    for name in sorted(names):
        print(f"- {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
