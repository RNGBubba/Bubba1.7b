"""Long-run edges: a resumed result, a data worker that dies, and export disk."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TRAINER = ROOT / "TrainWebsite" / "trainer"
if str(TRAINER) not in sys.path:
    sys.path.insert(0, str(TRAINER))

import data  # noqa: E402
import nightplan  # noqa: E402
import runresult  # noqa: E402


def _row(step: int, tokens: int, loss: float, elapsed: float) -> dict:
    return {"type": "step", "step": step, "tokens": tokens, "loss": loss, "elapsed": elapsed}


def test_a_resumed_result_counts_only_this_segments_tokens(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    rows = [_row(1, 100, 4.0, 1.0), _row(2, 100, 3.0, 2.0), _row(3, 20, 2.0, 3.0), _row(4, 20, 1.0, 4.0)]
    (run / "metrics.jsonl").write_text("\n".join(__import__("json").dumps(row) for row in rows) + "\n")

    summary = runresult.summarise_metrics(run, start_step=2)
    assert summary["start_step"] == 2
    assert summary["steps_done"] == 4
    assert summary["tokens_seen"] == 40
    assert summary["loss_first"] == 2.0
    assert summary["loss_last"] == 1.0

    result = runresult.RunResult(run)
    result.note(start_step=2, total_steps=4)
    payload = __import__("json").loads(result.write(0).read_text(encoding="utf-8"))
    assert payload["start_step"] == 2
    assert payload["tokens_seen"] == 40


def test_a_data_worker_failure_reaches_the_step_loop() -> None:
    import torch

    def stream():
        yield {"input_ids": torch.zeros(1), "labels": torch.zeros(1), "tokens": 1}
        raise RuntimeError("bad shard at row 900")

    # Repeat the two-worker interleaving: the clean-stream sentinel must not
    # overtake the error and make the reader look finished.
    for _ in range(5):
        with pytest.raises(RuntimeError, match="bad shard"):
            list(data.prefetched(stream(), workers=2))


def test_a_resumed_packed_stream_skips_fast(tmp_path: Path) -> None:
    import numpy as np
    import torch

    folder = tmp_path / "cache"
    folder.mkdir()
    tokens = np.arange(40, dtype=np.int64)
    np.save(folder / "part-00.npy", tokens)
    config = {"seq_len": 3, "batch_size": 1, "token_cache": True, "token_cache_path": str(folder)}

    straight = list(__import__("itertools").islice(data.packed_batches(folder, config, "train"), 4))
    first = next(data.packed_batches(folder, config, "train", skip_batches=2))
    assert torch.equal(first["input_ids"], straight[2]["input_ids"])


def test_the_plan_reserves_the_merged_export() -> None:
    plan = nightplan.plan_for_steps(
        100,
        tok_s=1000.0,
        tokens_per_step=4096,
        save_steps=50,
        keep=5,
        checkpoint_bytes=200_000_000,
        export_bytes=3_000_000_000,
    )
    assert plan["export_bytes"] == 3_000_000_000
    assert plan["disk_total_bytes"] == plan["disk_bytes"] + 3_000_000_000
    line = nightplan.format_line(plan)
    assert "3.00 GB for the merged export" in line
