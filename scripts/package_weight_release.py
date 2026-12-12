#!/usr/bin/env python3
"""Assemble the files a weight release must carry.

The package carries the base licence, NOTICE.md, MODEL_CARD.md and the
derivative statement. It does not carry weights. The base licence must match
the verified LFM3-1.7B blob; a missing or changed file is refused.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE = Path("F:/bubba-cache/lfm3")
LICENCE_NAME = "LICENSE-LFM3-1.7B"
EXPECTED_SIZE = 10_574
EXPECTED_BLOB = "25e731c697c4fe4c52ee654cedf7106a827748d2"
REQUIRED = (
    ("NOTICE.md", "NOTICE.md"),
    ("MODEL_CARD.md", "MODEL_CARD.md"),
    ("release/DERIVATIVE_STATEMENT.md", "DERIVATIVE_STATEMENT.md"),
)


def git_blob_sha(data: bytes) -> str:
    header = f"blob {len(data)}\0".encode("ascii")
    return hashlib.sha1(header + data).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root")
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE, help="base model folder")
    parser.add_argument("--out", type=Path, required=True, help="package output folder")
    args = parser.parse_args()
    root = args.root.resolve()
    base = args.base.resolve()
    out = args.out.resolve()

    missing = [f"{source} (source)" for source, _ in REQUIRED if not (root / source).is_file()]
    base_licence = base / "LICENSE"
    if not base_licence.is_file():
        missing.append(f"{base_licence} (base licence)")
    if missing:
        print("PACKAGE: FAIL")
        for item in missing:
            print(f"- missing: {item}")
        return 1

    notice_text = (root / "NOTICE.md").read_text(encoding="utf-8")
    if "Copyright (c) Liquid AI, Inc." not in notice_text:
        print("PACKAGE: FAIL")
        print("- NOTICE.md has no base copyright line")
        return 1

    data = base_licence.read_bytes()
    if len(data) != EXPECTED_SIZE or git_blob_sha(data) != EXPECTED_BLOB:
        print("PACKAGE: FAIL")
        print(f"- base licence mismatch: {base_licence}")
        print(f"  expected {EXPECTED_SIZE} bytes / {EXPECTED_BLOB}")
        print(f"  found    {len(data)} bytes / {git_blob_sha(data)}")
        return 1

    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(base_licence, out / LICENCE_NAME)
    for source, name in REQUIRED:
        shutil.copyfile(root / source, out / name)

    copied = (out / LICENCE_NAME).read_bytes()
    if len(copied) != EXPECTED_SIZE or git_blob_sha(copied) != EXPECTED_BLOB:
        print("PACKAGE: FAIL")
        print(f"- copied licence did not verify: {out / LICENCE_NAME}")
        return 1

    print("PACKAGE: PASS")
    print(f"- {LICENCE_NAME} ({EXPECTED_SIZE} bytes; blob {EXPECTED_BLOB})")
    for _, name in REQUIRED:
        print(f"- {name}")
    print(f"- output: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
