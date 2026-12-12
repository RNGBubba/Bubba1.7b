"""Validate the S10 arm results and write the no-adoption decision.

Run after every arm has been measured against the current frozen file:

    <S1 venv>/Scripts/python.exe scripts/finalize_paraphrase_arms.py

The script refuses a stale frozen hash, a missing arm, a missing split, or a
latency record with the wrong count. It does not change any measured number.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "data" / "eval" / "memory" / "real_questions_frozen_2026-12-12.json"
ARMS = ROOT / "data" / "eval" / "memory" / "paraphrase_arms.json"
EXPECTED = {
    "baseline",
    "bge-instruction",
    "bge-union",
    "safe",
    "conditional",
    "weighted",
    "score-fusion",
    "stem",
    "synonym",
    "prf",
    "rerank",
    "rerank10",
    "rerank-tiny",
    "rerank-tiny10",
}
REJECTIONS = {
    "bge-instruction": "different R@5 fell 5 points and same R@5 fell 5 points",
    "bge-union": "same R@5 fell 5 points; different R@5 did not rise; median over",
    "safe": "both R@5 fell",
    "conditional": "both R@5 fell",
    "weighted": "same R@5 fell 10 points; different R@5 did not rise",
    "score-fusion": "same R@5 fell 10 points; different R@5 did not rise",
    "stem": "both R@5 fell",
    "synonym": "same R@5 fell 10 points; different R@5 did not rise",
    "prf": "both R@5 fell; p95 over",
    "rerank10": "no R@5 gain; median and p95 over",
    "rerank-tiny": "quality passed; median and p95 over",
    "rerank-tiny10": "quality passed; 247.0 ms median and 337.4 ms p95 over the gate (an earlier run was 191.3/248.9; median still over)",
    "rerank": "quality passed; 2952.5 ms median and 4510.6 ms p95, far over",
}
NOT_RUN = {
    "chunk-96-16": "S7 measured same 90/95, different 45/60; different R@5 fell 10 points",
    "chunk-512-64": "S7 measured same 80/90, different 50/70; same R@5 fell 15 points",
    "chunk-256-32-no-heading": "S7 measured same 35/70, different 55/70; same R@5 fell 60 points",
    "small-model-rewrite": "no generator in the CPU path; published rewriting is mixed and costs seconds or drops evidence anchors",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_arm(name: str, arm: dict[str, Any], frozen_hash: str, store_hash: str) -> None:
    if arm.get("frozen_sha256") != frozen_hash:
        raise SystemExit(f"{name}: frozen hash is stale")
    if arm.get("store_sha256") != store_hash:
        raise SystemExit(f"{name}: store hash is stale")
    rows = arm.get("questions") or []
    if len(rows) != 40:
        raise SystemExit(f"{name}: expected 40 rows, got {len(rows)}")
    splits = [row.get("split") for row in rows]
    if splits.count("same_words") != 20 or splits.count("different_words") != 20:
        raise SystemExit(f"{name}: expected 20/20 split")
    latency = arm.get("latency_ms") or {}
    if latency.get("count") != 40 or "median" not in latency or "p95" not in latency:
        raise SystemExit(f"{name}: missing 40-query latency record")


def main() -> int:
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    payload = json.loads(ARMS.read_text(encoding="utf-8"))
    frozen_hash = _sha256(FROZEN)
    store_hash = frozen["store_sha256"]
    if payload.get("frozen", {}).get("sha256") != frozen_hash:
        raise SystemExit("arms file frozen hash is stale")
    arms = payload.get("arms") or {}
    if set(arms) != EXPECTED:
        missing = EXPECTED - set(arms)
        extra = set(arms) - EXPECTED
        raise SystemExit(f"arm set mismatch: missing={sorted(missing)} extra={sorted(extra)}")
    for name, arm in arms.items():
        _check_arm(name, arm, frozen_hash, store_hash)
    payload["gate"] = {
        "median_ms": 150.0,
        "p95_ms": 250.0,
        "quality": "different R@5 rises; same R@5 does not fall; both R@20 do not fall",
    }
    payload["adopted"] = None
    payload["adopted_reason"] = (
        "No arm cleared both recall and the fixed latency gate. "
        "The baseline vector_first path stays."
    )
    payload["rejections"] = REJECTIONS
    payload["not_run"] = NOT_RUN
    ARMS.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "validated_arms": len(arms),
                "frozen_sha256": frozen_hash,
                "adopted": None,
                "out": str(ARMS),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
