"""Validate the S11 100-question arms and write the final decision.

The index stage is adopted. The TinyBERT top-10 arm is rejected because its
quality gain is stable but its p95 latency fails the pre-registered 250 ms gate
in 4 of 7 runs. No measured number is changed by this script.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MEM = ROOT / "data" / "eval" / "memory"
FROZEN = MEM / "real_questions_frozen_2026-12-12_100.json"
GATE = MEM / "s11_gate.json"
STAGE = MEM / "vector_stage_100.json"
OUT = MEM / "paraphrase_arms_100.json"
EXACT = MEM / "paraphrase_arms_100_exact.json"
FAST = MEM / "paraphrase_arms_100_fast.json"
PRIMARY = MEM / "paraphrase_arms_100_tiny10_threads2.json"
RUNS = (
    ("paraphrase_arms_100_tiny10.json", "default"),
    ("paraphrase_arms_100_tiny10_repeat2.json", "default"),
    ("paraphrase_arms_100_tiny10_repeat3.json", "default"),
    ("paraphrase_arms_100_tiny10_threads2.json", 2),
    ("paraphrase_arms_100_tiny10_threads2_repeat2.json", 2),
    ("paraphrase_arms_100_tiny10_threads1.json", 1),
    ("paraphrase_arms_100_tiny10_threads1_repeat2.json", 1),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_arm(path: Path, frozen_hash: str) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    arm = next(iter(payload["arms"].values()))
    if payload["frozen"]["sha256"] != frozen_hash:
        raise SystemExit(f"{path.name}: frozen hash is stale")
    rows = arm["questions"]
    if len(rows) != 100:
        raise SystemExit(f"{path.name}: expected 100 rows, got {len(rows)}")
    if sum(row["split"] == "same_words" for row in rows) != 50:
        raise SystemExit(f"{path.name}: expected 50 same rows")
    if sum(row["split"] == "different_words" for row in rows) != 50:
        raise SystemExit(f"{path.name}: expected 50 different rows")
    if arm["latency_ms"]["count"] != 100:
        raise SystemExit(f"{path.name}: expected 100 latency samples")
    return arm


def _run(path: Path, frozen_hash: str, threads: object) -> dict[str, Any]:
    arm = _load_arm(path, frozen_hash)
    return {
        "source": str(path.relative_to(ROOT)),
        "threads": threads,
        "median_ms": arm["latency_ms"]["median"],
        "p95_ms": arm["latency_ms"]["p95"],
        "same_r5": arm["same_words"]["recall_at_5"],
        "same_r20": arm["same_words"]["recall_at_20"],
        "different_r5": arm["different_words"]["recall_at_5"],
        "different_r20": arm["different_words"]["recall_at_20"],
        "passes_gate": (
            arm["latency_ms"]["median"] <= 150.0
            and arm["latency_ms"]["p95"] <= 250.0
        ),
    }


def main() -> int:
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    gate = json.loads(GATE.read_text(encoding="utf-8"))
    stage = json.loads(STAGE.read_text(encoding="utf-8"))
    frozen_hash = _sha256(FROZEN)
    if frozen["store_sha256"] != _sha256(ROOT / "real-store" / "store" / "memory.sqlite3"):
        raise SystemExit("the store changed since the set was frozen")
    if gate["set_sha256"] != frozen_hash:
        raise SystemExit("the pre-registered gate is for another frozen set")
    if len(frozen["questions"]) != 100:
        raise SystemExit("the frozen set is not 100 questions")
    exact = _load_arm(EXACT, frozen_hash)
    fast = _load_arm(FAST, frozen_hash)
    primary = _load_arm(PRIMARY, frozen_hash)
    runs = [_run(MEM / name, frozen_hash, threads) for name, threads in RUNS]
    for arm in (exact, fast, primary):
        for split in ("same_words", "different_words"):
            assert arm[split]["questions"] == 50
    if stage["counts"]["questions"] != 100:
        raise SystemExit("the vector stage result is not for 100 questions")
    if stage["cached_matrix"]["top20_recall_vs_shard"] != 1.0:
        raise SystemExit("the cached stage lost an exact top-20 neighbour")
    if stage["ivf"]["probes"]["16"]["top20_recall"] >= 1.0:
        raise SystemExit("the rejected IVF stage unexpectedly has full recall")
    if len(runs) != 7:
        raise SystemExit("expected seven reranker repeats")
    passing = sum(run["passes_gate"] for run in runs)
    payload = {
        "ok": True,
        "when": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "set": {
            "path": str(FROZEN),
            "sha256": frozen_hash,
            "questions": 100,
            "same_words": 50,
            "different_words": 50,
            "length": {
                bucket: sum(row["length"] == bucket for row in frozen["questions"])
                for bucket in ("short", "medium", "long")
            },
            "multi_gold": sum(row["multi_gold"] for row in frozen["questions"]),
            "exactly_two_gold": sum(
                len(row["gold_ids"]) == 2 for row in frozen["questions"]
            ),
            "store_sha256": frozen["store_sha256"],
        },
        "gate": {
            "median_ms": 150.0,
            "p95_ms": 250.0,
            "quality": gate["quality_gate"],
            "pre_registered": str(GATE.relative_to(ROOT)),
        },
        "stage": {
            "choice": "cached exact matrix",
            "kind": "exact scan over a resident matrix; not an approximate candidate cut",
            "recall_vs_exact": stage["cached_matrix"]["top20_recall_vs_shard"],
            "questions_with_all_20": stage["cached_matrix"]["questions_with_all_20"],
            "exact_shard_ms": stage["exact_shard"]["latency_ms"],
            "cached_matrix_ms": stage["cached_matrix"]["latency_ms"],
            "ivf_16_probe_recall": stage["ivf"]["probes"]["16"]["top20_recall"],
            "ivf_32_probe_recall": stage["ivf"]["probes"]["32"]["top20_recall"],
            "ivf_32_probe_ms": stage["ivf"]["probes"]["32"]["latency_ms"],
        },
        "arms": {
            "baseline_exact": exact,
            "baseline": fast,
            "rerank-tiny10": primary,
        },
        "rerank_runs": runs,
        "passing_rerank_runs": passing,
        "adopted_stage": "cached exact matrix",
        "adopted_arm": None,
        "decision": (
            "No reranker arm is adopted. The 100-question quality gain is stable, "
            "but the TinyBERT top-10 p95 fails the fixed 250 ms gate in 4 of 7 runs; "
            "the best 2-thread p95 is 232.4 ms and the worst is 286.3 ms."
        ),
        "rejection": {
            "arm": "rerank-tiny10",
            "quality": "lifts different R@5 0.52 -> 0.58 and same R@5 0.88 -> 0.94; both R@20 equal",
            "latency": "p95 fails 4/7; 2-thread best 232.4 ms, worst 286.3 ms (+36.3 over)",
            "index": "the fast candidate stage saves 51.2 ms median and 85.0 ms p95 on the control, but not enough to make the reranker stable",
            "reason": "do not adopt an arm that misses the pre-registered p95 gate on repeats",
        },
        "not_run": {
            "other_arms": "S10's other 12 arms are unchanged; S11 re-tested only the near-winner on the larger set",
            "small_model_rewrite": "no CPU generator was loaded; not measured",
        },
    }
    if passing == len(runs):
        raise SystemExit("the reranker unexpectedly passed every repeat; re-check the gate")
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "out": str(OUT),
                "questions": 100,
                "stage_recall": payload["stage"]["recall_vs_exact"],
                "passing_rerank_runs": f"{passing}/7",
                "adopted_arm": None,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
