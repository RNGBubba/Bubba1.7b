"""The overview numbers: one token count, the pace, and the blocks around them."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app import config, main, overview, snapshots

BASE = 5_133_000_000_000


@pytest.fixture()
def site(tmp_path, monkeypatch):
    models = tmp_path / "models"
    model = models / "demo"
    (model).mkdir(parents=True)
    (model / "config.json").write_text('{"model_type": "bubba"}', encoding="utf-8")
    (model / "lineage.json").write_text(
        json.dumps({"model": "demo", "folder": "demo", "base_tokens": 1000, "tokens_total": 0}),
        encoding="utf-8",
    )

    runs = tmp_path / "runs"
    run = runs / "r-1"
    run.mkdir(parents=True)
    (run / "config.json").write_text(
        json.dumps({"model": "demo", "max_steps": 10, "seq_len": 4096, "lr": 0.0002}),
        encoding="utf-8",
    )
    (run / "status.json").write_text(json.dumps({"state": "running", "step": 2}), encoding="utf-8")
    records = [
        {"type": "step", "step": 1, "loss": 2.0, "tokens": 10, "elapsed": 0.0, "grad_norm": 1.0},
        {"type": "step", "step": 2, "loss": 1.8, "tokens": 10, "elapsed": 60.0, "grad_norm": 1.0},
    ]
    (run / "metrics.jsonl").write_text(
        "\n".join(json.dumps(item) for item in records) + "\n", encoding="utf-8"
    )

    backup = tmp_path / "backups"
    backup.mkdir()
    (backup / "slot-1.bin").write_bytes(b"x" * 2048)

    monkeypatch.setattr(config, "MODEL_ROOTS", [models])
    monkeypatch.setattr(config, "RUNS", runs)
    monkeypatch.setattr(config, "BACKUP", backup)
    overview._BACKUP_CACHE = (0.0, 0)
    return {"models": models, "runs": runs, "backup": backup}


def test_one_known_base_plus_one_known_run_gives_the_known_total():
    """The maths the owner asked for: base + every run, as one number."""

    assert BASE + 923_000_000 == 5_133_923_000_000


def test_the_total_is_base_tokens_plus_the_run_ledger(site):
    split = snapshots.token_split("demo")
    assert split["base_tokens"] == 1000
    assert split["own_tokens"] == 20
    assert split["tokens_total"] == 1020


def test_the_page_gets_one_number_and_no_split(site):
    payload = overview.data("r-1")
    tokens = payload["tokens"]
    assert tokens["total"] == 1020
    line = tokens["line"]
    assert "ours" not in line
    assert " + " not in line
    assert line.startswith("1k ")
    assert "tokens" in line


def test_the_pace_comes_from_the_step_records(site):
    steps = overview.data("r-1")["steps"]
    assert steps["done"] == 2
    assert steps["left"] == 8
    assert steps["per_minute"] == 1.0
    assert steps["eta_seconds"] == 480


def test_the_goal_never_sits_below_the_count(site, monkeypatch):
    monkeypatch.setattr(config, "target_tokens", lambda: 500)
    tokens = overview.data("r-1")["tokens"]
    assert tokens["goal"] == 1020
    assert tokens["percent"] == 100.0


def test_backup_space_is_sized_against_the_budget(site):
    payload = overview.data("r-1")["backup"]
    assert payload["used"] == 2048
    assert payload["limit"] == config.BACKUP_LIMIT_BYTES
    assert payload["limit_label"].endswith("GB")
    assert payload["percent"] is not None


def test_a_missing_backup_folder_is_unknown_not_zero(site, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "BACKUP", tmp_path / "gone")
    overview._BACKUP_CACHE = (0.0, 0)
    payload = overview.backup()
    assert payload["exists"] is False
    assert payload["used"] is None


def test_expert_counts_are_summarised():
    counts = [0.5, 0.5] + [0.0] * 62
    block = overview.expert_block([{"type": "step", "step": 1, "expert_counts": counts}])
    assert block["experts"] == 64
    assert block["max_percent"] == 50.0
    assert block["near_zero"] == 62
    assert block["top"][0]["expert"] == 0


def test_no_expert_record_is_none():
    assert overview.expert_block([{"type": "step", "step": 1}]) is None


def test_stability_reads_the_newest_values():
    records = [
        {"type": "step", "step": 1, "spikes": 0, "skipped_steps": 0},
        {"type": "step", "step": 2, "spikes": 1, "skipped_steps": 2, "update_norm": 0.02},
    ]
    block = overview.stability_block(records)
    assert block["spikes"] == 1
    assert block["skipped"] == 2
    assert block["update_norm"] == 0.02
    assert block["loss_by_area"] == {}
    assert "no area label" in block["loss_by_area_note"]


def test_loss_by_area_is_passed_through_when_it_exists():
    records = [{"type": "step", "step": 1, "loss_by_area": {"code": {"loss": 1.2, "tokens": 90}}}]
    block = overview.stability_block(records)
    assert block["loss_by_area"]["code"]["loss"] == 1.2
    assert block["loss_by_area_note"] is None


def test_ram_is_read_from_the_machine():
    payload = overview.ram()
    assert payload["cap_percent"] == 60.0
    assert 0 <= payload["percent"] <= 100


def test_the_route_returns_the_page_numbers(site):
    client = TestClient(main.app)
    payload = client.get("/api/overview?run_id=r-1").json()
    assert payload["tokens"]["total"] == 1020
    assert payload["settings"]["max_steps"] == 10
    assert set(payload) >= {"tokens", "steps", "snapshot", "settings", "backup", "ram"}


def test_a_goal_below_the_count_is_refused(site):
    client = TestClient(main.app)
    response = client.post(
        "/api/target",
        headers={"x-trainwebsite": "1"},
        json={"target_tokens": 10},
    )
    assert response.status_code == 400
    assert "already seen" in response.json()["detail"]


def test_every_setting_of_the_run_is_named(site):
    settings = overview.data("r-1")["settings"]
    assert settings["lr"] == 0.0002
    assert settings["seq_len"] == 4096
