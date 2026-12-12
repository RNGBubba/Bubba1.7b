"""A merged checkpoint is a base a run can continue from.

These tests are CPU-only: they read and write the records, and they check the
trust gate against a merged folder's own manifest. Loading 4-bit weights on the
card is the part only a real run can prove.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
TRAINER = PROJECT / "TrainWebsite" / "trainer"
for entry in (TRAINER, PROJECT / "TrainWebsite"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import continuation  # noqa: E402
import export as exporter  # noqa: E402
import preflight  # noqa: E402
from runresult import RunResult  # noqa: E402


def _merged_model(root: Path, *, run_id: str = "run-2", previous: str = "run-1") -> Path:
    folder = root / "model"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"model_type": "bubba"}), encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"merged weights")
    (folder / "lineage.json").write_text(
        json.dumps(
            {
                "model": "lfm3",
                "run_id": run_id,
                "merged": True,
                "continued_from": previous,
                "step": 200,
                "steps_total": 420,
                "tokens_total": 1_720_320,
                "base_model": "lfm3",
            }
        ),
        encoding="utf-8",
    )
    digest = hashlib.sha256((folder / "model.safetensors").read_bytes()).hexdigest()
    (folder / "manifest.json").write_text(
        json.dumps({"files": {"model.safetensors": digest}}), encoding="utf-8"
    )
    return folder


def test_facts_read_the_merge_chain_and_fill_the_config(tmp_path: Path) -> None:
    folder = _merged_model(tmp_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config = {"max_steps": 50}
    (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")

    facts = continuation.apply(config, folder, run_dir=run_dir)

    assert facts["continued"] is True
    assert facts["continued_from"] == "run-2"
    assert facts["merged_from"] == "run-2"
    assert facts["continued_from_merged"] is True
    assert facts["base_step"] == 420
    assert facts["base_tokens"] == 1_720_320
    assert config["continued_from"] == "run-2"
    assert config["base_step"] == 420
    assert config["base_tokens"] == 1_720_320
    saved = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert saved["continued_from"] == "run-2"
    assert saved["base_tokens"] == 1_720_320


def test_a_cli_merged_export_is_self_verifying_and_continued(tmp_path: Path) -> None:
    """The real LFM3 base has no bubba_export.json; a merge must still record."""

    folder = tmp_path / "cli-merged"
    folder.mkdir()
    (folder / "config.json").write_text("{\"model_type\": \"lfm3\"}", encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"merged weights")
    (folder / "export.json").write_text(
        json.dumps(
            {
                "kind": "merged",
                "run_id": "run-9",
                "base_tokens": 1000,
                "own_tokens": 8000,
                "tokens_total": 9000,
                "steps_total": 42,
            }
        ),
        encoding="utf-8",
    )

    exporter._write_manifest(folder)

    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(b"merged weights").hexdigest()
    assert manifest["files"]["model.safetensors"] == digest
    config: dict = {}
    facts = continuation.apply(config, folder)
    assert facts["continued_from"] == "run-9"
    assert facts["continued_from_merged"] is True
    assert facts["base_step"] == 42
    assert facts["base_tokens"] == 9000
    assert config["base_tokens"] == 9000


def test_a_fresh_base_has_nothing_to_continue(tmp_path: Path) -> None:
    folder = tmp_path / "fresh"
    folder.mkdir()
    (folder / "config.json").write_text("{}", encoding="utf-8")
    config: dict = {}

    facts = continuation.apply(config, folder)

    assert facts["continued"] is False
    assert facts["continued_from_merged"] is False
    assert "continued_from" not in config


def test_the_site_value_wins_over_the_lineage(tmp_path: Path) -> None:
    folder = _merged_model(tmp_path, run_id="run-2")
    config = {"continued_from": "run-2", "base_step": 100, "base_tokens": 409_600}

    facts = continuation.facts(folder, config)

    assert facts["continued_from"] == "run-2"
    assert facts["base_step"] == 100
    assert facts["base_tokens"] == 409_600


def test_run_result_carries_the_same_continuation_fields(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "status.json").write_text(json.dumps({"state": "running"}), encoding="utf-8")
    result = RunResult(run_dir, run_dir / "config.json")
    result.note(
        run_id="run-3",
        continued_from="run-2",
        merged_from="run-2",
        continued_from_merged=True,
        base_step=420,
        base_tokens=1_720_320,
    )

    path = result.write(0)
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert payload["status"] == "completed"
    assert payload["continued_from"] == "run-2"
    assert payload["merged_from"] == "run-2"
    assert payload["continued_from_merged"] is True
    assert payload["base_step"] == 420
    assert payload["base_tokens"] == 1_720_320


def test_trust_gate_accepts_the_merged_manifest_when_the_vendor_record_is_stale(
    tmp_path: Path,
) -> None:
    folder = _merged_model(tmp_path)
    digest = hashlib.sha256((folder / "model.safetensors").read_bytes()).hexdigest()
    stale = tmp_path / "models.d" / "lfm3.json"
    stale.parent.mkdir()
    stale.write_text(
        json.dumps({"trusted": True, "model_sha256": "0" * 64, "model_file": "model.safetensors"}),
        encoding="utf-8",
    )
    hashes = {
        "model.safetensors": {
            "sha256": digest,
            "size": (folder / "model.safetensors").stat().st_size,
        }
    }

    trust = preflight._trust_record({"trust_record": str(stale)}, folder, hashes)

    assert trust["ok"] is True
    assert trust["source"] == "manifest.json"
    assert trust["record_stale"] is True


def test_trust_gate_refuses_a_manifest_that_does_not_match_the_weights(
    tmp_path: Path,
) -> None:
    folder = _merged_model(tmp_path)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    manifest["files"]["model.safetensors"] = "1" * 64
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    digest = hashlib.sha256((folder / "model.safetensors").read_bytes()).hexdigest()
    stale = tmp_path / "models.d" / "lfm3.json"
    stale.parent.mkdir()
    stale.write_text(json.dumps({"model_sha256": "0" * 64}), encoding="utf-8")
    hashes = {"model.safetensors": {"sha256": digest, "size": 14}}

    trust = preflight._trust_record({"trust_record": str(stale)}, folder, hashes)

    assert trust["ok"] is False
    assert "does not match" in trust["reason"]
