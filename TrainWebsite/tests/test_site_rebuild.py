"""The rebuilt site's closure tests, one function per contract defect.

Every test uses a temporary tree on E:.  Nothing reads or writes the owner's
live memory store, ``data/eval`` or the old folder.  The job tests use the
test-only stand-in child; no real trainer is started.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest
from fastapi.testclient import TestClient

from app import config, site_api, site_jobs, site_llamacpp, site_models, snapshots as snapshot_store
from app.main import app

TEST_ROOT = Path("E:/BubbaAIv2-test-tmp/pytest-site")
TEST_ROOT.mkdir(parents=True, exist_ok=True)
HEADERS = {"X-TrainWebsite": "1"}
_CURRENT_ENV = None


def _write_model(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(
        json.dumps(
            {
                "model_type": "test",
                "max_position_embeddings": 32768,
                "num_hidden_layers": 4,
                "hidden_size": 128,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "vocab_size": 1000,
                "torch_dtype": "bfloat16",
            }
        ),
        encoding="utf-8",
    )
    (folder / "tokenizer.json").write_text('{"version":"1.0"}\n', encoding="utf-8")
    (folder / "model.safetensors").write_text("weights\n", encoding="utf-8")


@pytest.fixture()
def site_env(monkeypatch):
    root = Path(tempfile.mkdtemp(prefix="site-", dir=TEST_ROOT))
    monkeypatch.setenv("BUBBA_SITE_DATA", str(root / "site"))
    monkeypatch.setenv("BUBBA_SITE_STANDIN", "1")
    config.RUNS = root / "runs"
    config.RUNS.mkdir()
    config.MODEL_ROOTS = [root / "models"]
    config.DATASETS = root / "datasets"
    config.DATASETS.mkdir()
    config.SNAPSHOTS = root / "snapshots"
    config.SNAPSHOTS.mkdir()
    config.GGUF = root / "gguf"
    config.GGUF.mkdir()
    config.TOKEN_CACHE = root / "tokens"
    config.TOKEN_CACHE.mkdir()
    config.EVALSCOPE = root / "evalscope"
    config.EVALSCOPE.mkdir()
    config.BACKUP = root / "backups"
    config.BACKUP.mkdir()
    _write_model(root / "models" / "m1")
    dataset = root / "dataset.jsonl"
    dataset.write_text('{"text":"hello from the test dataset"}\n{"text":"second row"}\n', encoding="utf-8")
    global _CURRENT_ENV
    _CURRENT_ENV = SimpleNamespace(root=root, model=root / "models" / "m1", dataset=dataset)
    yield _CURRENT_ENV
    _CURRENT_ENV = None
    shutil.rmtree(root, ignore_errors=True)


@pytest.fixture()
def client(site_env):
    with TestClient(app) as api:
        yield api


def _dataset_id(api: TestClient) -> str:
    response = api.get("/api/v2/datasets")
    items = response.json()["items"]
    if items:
        return items[0]["id"]
    response = api.post(
        "/api/v2/datasets/import",
        headers=HEADERS,
        json={"path": str(site_env_dataset()), "mode": "reference"},
    )
    assert response.status_code == 201, response.text
    return response.json()["id"]


def site_env_dataset() -> Path:
    assert _CURRENT_ENV is not None
    return _CURRENT_ENV.dataset


def _start(api: TestClient) -> dict:
    dataset_id = _dataset_id(api)
    response = api.post(
        "/api/v2/train/runs",
        headers=HEADERS,
        json={"model_id": "m1", "dataset_id": dataset_id, "context": 8192, "stand_in": True},
    )
    assert response.status_code == 202, response.text
    return response.json()


def _wait(api: TestClient, run_id: str, wanted: set[str], timeout: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout
    last = {}
    while time.monotonic() < deadline:
        last = api.get(f"/api/v2/train/runs/{run_id}").json()
        if last.get("state") in wanted:
            return last
        time.sleep(0.15)
    raise AssertionError(
        f"{run_id} stayed in {last.get('state')}; wanted {sorted(wanted)}; "
        f"terminal={last.get('terminal')}; error={last.get('error')}"
    )


# The page surface itself is not a defect; it is the gate for every page.
def test_the_eight_pages_and_health_surface_are_live():
    with TestClient(app) as api:
        for path in ("/", "/train", "/serve", "/chat", "/code", "/memory", "/eval", "/settings"):
            response = api.get(path)
            assert response.status_code == 200, path
            assert "site.js" in response.text and "BubbaAI" in response.text
        health = api.get("/api/v2/health")
        assert health.status_code == 200
        body = health.json()
        assert body["ok"] is True and "gpu" in body and "legacy_runs" in body


def test_d01_the_guard_refuses_project_paths_and_reference_delete_only_forgets(client, site_env):
    if True:
        api = client
        refused = api.post(
            "/api/v2/datasets/import",
            headers=HEADERS,
            json={"path": str(config.ROOT / "web"), "mode": "reference"},
        )
        assert refused.status_code == 403
        assert refused.json()["error"]["code"] == "unsafe_path"
        assert api.get("/api/v2/datasets").json()["items"] == []

        imported = api.post(
            "/api/v2/datasets/import",
            headers=HEADERS,
            json={"path": str(site_env_dataset()), "mode": "reference"},
        )
        assert imported.status_code == 201, imported.text
        item = imported.json()
        assert Path(item["path"]).exists()
        delete_with_files = api.delete(
            f"/api/v2/datasets/{item['id']}?confirm=true&delete_files=true", headers=HEADERS
        )
        assert delete_with_files.status_code == 409
        assert delete_with_files.json()["error"]["code"] == "delete_requires_managed"
        assert Path(item["path"]).exists()
        forgotten = api.delete(f"/api/v2/datasets/{item['id']}?confirm=true", headers=HEADERS)
        assert forgotten.status_code == 200
        assert forgotten.json()["files_deleted"] is False
        assert Path(item["path"]).exists()


def test_d03_a_run_is_adopted_after_a_console_restart_and_finishes_honestly(site_env):
    with TestClient(app) as first:
        job = _start(first)
        time.sleep(0.35)
    with TestClient(app) as second:
        seen = second.get(f"/api/v2/train/runs/{job['id']}").json()
        assert seen["state"] in {"adopted", "running", "finished"}, seen
        final = _wait(second, job["id"], {"finished", "failed", "stopped"}, timeout=10)
        assert final["state"] == "finished", final
        assert final["terminal"]["exit_code"] == 0
        result = Path(final["folder"]) / "result.json"
        assert result.is_file()


def test_d04_the_registry_id_is_the_chat_and_serve_identity(client):
    if True:
        api = client
        rows = api.get("/api/v2/models").json()["items"]
        assert rows and rows[0]["id"] == "m1"
        assert rows[0]["folder_ref"]["relative_path"] == "m1"
        assert api.get("/api/v2/serve/status").json()["model_id"] is None


def test_d05_the_budget_trims_every_request_to_the_model_window(monkeypatch):
    server = {
        "running": True,
        "engine": "llamacpp",
        "model_id": "m1",
        "port": 8000,
        "context": 8192,
        "health": {"status": "ok", "memory_available": False, "memory_reason": "off in this test"},
    }
    monkeypatch.setattr(site_api, "serve_status", lambda: server)
    history = [
        {"role": "user" if index % 2 == 0 else "assistant", "content": "x" * 1000}
        for index in range(100)
    ]
    prepared = site_api._chat_prepare(
        {"messages": history, "model_id": "m1"},
        {"content": "the newest question", "max_tokens": 512, "memory": False},
    )
    assert prepared["context"]["window"] == 8192
    assert prepared["context"]["trimmed"] > 0
    assert prepared["messages"][-1] == {"role": "user", "content": "the newest question"}
    assert prepared["context"]["total_tokens"] <= 8192
    assert len(prepared["messages"]) < len(history) + 1

    short = site_api._chat_prepare(
        {"messages": [], "model_id": "m1"},
        {"content": "short question", "max_tokens": 512, "memory": False},
    )
    assert short["context"]["trimmed"] == 0


def test_d06_the_process_list_uses_the_registry_only():
    with TestClient(app) as api:
        assert api.get("/api/v2/processes").json()["items"] == []
        stopped = api.post("/api/v2/processes/999999/stop", headers=HEADERS)
        assert stopped.status_code == 404
        assert stopped.json()["error"]["code"] == "unknown_process"


def test_d07_a_stale_pid_is_failed_without_a_signal(site_env):
    job = site_jobs.create(
        "doctor",
        state="running",
        extra={"pid": os.getpid(), "pid_fingerprint": {"create_time_ns": 1}},
    )
    site_jobs.recover()
    after = site_jobs.load(job["id"])
    assert after["state"] == "failed"
    assert "stale_pid" in str((after.get("terminal") or {}).get("reason") or "")
    assert psutil.pid_exists(os.getpid()), "the unrelated live process must not be killed"


def test_d08_a_train_lease_blocks_a_second_serve(client):
    fingerprint = site_jobs._fingerprint(os.getpid())
    try:
        site_jobs.acquire("train", "train-a", pid=os.getpid(), fingerprint=fingerprint)
        refused = client.post(
            "/api/v2/serve/start",
            headers=HEADERS,
            json={"model_id": "m1", "context": 8192},
        )
        assert refused.status_code == 409
        assert refused.json()["error"]["code"] == "card_busy"
        assert client.get("/api/v2/serve/status").json()["running"] is False
    finally:
        site_jobs.release("train-a")


def test_d09_a_capture_refuses_while_serve_holds_the_card():
    fingerprint = site_jobs._fingerprint(os.getpid())
    try:
        site_jobs.acquire("serve", "serve-b", pid=os.getpid(), fingerprint=fingerprint)
        with pytest.raises(Exception) as caught:
            site_jobs.acquire("capture", "capture-b", pid=os.getpid(), fingerprint=fingerprint)
        assert getattr(caught.value, "code", "") == "card_busy"
    finally:
        site_jobs.release("serve-b")


def test_d10_the_site_starts_the_backends_own_cli():
    """No second flag list: the site runs bubba.serving with the engine config."""

    if not site_llamacpp.config_path().is_file():
        pytest.skip("no llama.cpp engine config on this machine")
    command = site_llamacpp.command(8192, 8123)
    text = " ".join(command)
    assert "-m bubba.serving" in text
    assert "--engine llamacpp" in text
    assert f"--config {site_llamacpp.config_path()}" in text
    assert "--max-model-len 8192" in text
    assert "--port 8123" in text
    for flag in ("-ctk", "-ctv", "--jinja", "-ngl", "llama-server.exe"):
        assert flag not in text, flag
    source = (config.ROOT / "app" / "site_api.py").read_text(encoding="utf-8")
    assert "site_llamacpp.command(" in source
    assert "llama_cpp.server" not in source


def test_d11_a_missing_engine_config_is_a_plain_refusal(client, monkeypatch, tmp_path):
    """The llama.cpp engine reads one config file; a missing one is named."""

    monkeypatch.delenv("BUBBA_SITE_STANDIN", raising=False)
    broken = tmp_path / "serving.json"
    broken.write_text(
        json.dumps({"exe": str(tmp_path / "missing.exe"), "gguf": str(tmp_path / "missing.gguf")}),
        encoding="utf-8",
    )
    monkeypatch.setenv("BUBBA_SITE_SERVING_CONFIG", str(broken))
    response = client.post(
        "/api/v2/serve/start",
        headers=HEADERS,
        json={"engine": "llamacpp", "context": 8192},
    )
    assert response.status_code == 503
    body = response.json()["error"]
    assert body["code"] == "llama_not_ready"
    assert "serving.json" in body["action"]
    assert "llama-server is not at" in body["message"]
    assert client.get("/api/v2/serve/status").json()["running"] is False


def test_d12_export_temp_file_cleanup(monkeypatch, tmp_path):
    """A failed GGUF conversion removes its llama-core-* working directory."""

    import trainer.export as exporter

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    base = tmp_path / "base"
    base.mkdir()
    merged = tmp_path / "merged"
    merged.mkdir()
    monkeypatch.setattr(exporter, "EXPORTS", tmp_path / "exports")
    created: list[Path] = []

    def broken_build(merged_dir, work, base_dir):
        created.append(Path(work))
        (Path(work) / "partial.bin").write_text("partial", encoding="utf-8")
        raise exporter.ExportError("conversion stopped for the test")

    monkeypatch.setattr(exporter, "build_llama_dir", broken_build)
    with pytest.raises(exporter.ExportError):
        exporter.export_gguf(run_dir, run_dir / "step_0000010", base, merged, {"step": 10}, "q4_k_m", False)
    assert created and not created[0].exists(), "the temp directory was left on disk"
    assert not list((tmp_path / "exports").glob("*/llama-core-*"))


def test_d13_a_corrupt_memory_store_is_never_served_as_memory(client, site_env, monkeypatch):
    path = site_env.root / "broken.sqlite3"
    path.write_bytes(b"this is not a sqlite database")
    monkeypatch.setattr(site_api, "_memory_path", lambda: path)
    status = client.get("/api/v2/memory/status")
    assert status.status_code == 200
    assert status.json()["available"] is False
    assert status.json()["integrity"] == "corrupt"
    assert status.json()["counts"] == {}
    graph = client.get("/api/v2/memory/graph?project_id=default")
    assert graph.status_code == 503
    assert graph.json()["error"]["code"] == "memory_corrupt"


def test_d14_a_busy_port_is_refused_before_a_start(client):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen(1)
        port = occupied.getsockname()[1]
        response = client.post(
            "/api/v2/serve/start",
            headers=HEADERS,
            json={"model_id": "m1", "context": 8192, "port": port, "cache": "bf16"},
        )
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "port_in_use"
        assert client.get("/api/v2/serve/status").json()["running"] is False


def test_d15_the_run_and_registry_use_the_registry_id(client):
    models = client.get("/api/v2/models").json()["items"]
    assert models[0]["id"] == "m1"
    assert "non-moe" not in json.dumps(models)
    defaults = client.get("/api/v2/train/defaults").json()
    assert defaults["models"][0]["id"] == "m1"


def test_d16_the_estimate_uses_model_weight_bytes_and_a_real_cache(client, site_env):
    response = client.get("/api/v2/serve/estimate?model_id=m1&context=4096&cache=bf16")
    assert response.status_code == 200, response.text
    body = response.json()
    weight_bytes = (site_env.model / "model.safetensors").stat().st_size
    assert body["weights_bytes"] == weight_bytes
    assert body["cache_bytes"] == 4096 * 1024
    assert body["total_bytes"] == weight_bytes + 4096 * 1024
    assert "1.1 GB" not in json.dumps(body)


@pytest.mark.skip(reason="Open: the EvalScope dashboard worker is not built in this pass.")
def test_d17_dashboard_fingerprint_and_recovery():
    pass


@pytest.mark.parametrize(
    ("state", "reason", "words"),
    [
        ("queued", "run_not_finished", "waits until the run finishes"),
        ("starting", "run_not_finished", "waits until the run finishes"),
        ("running", "run_not_finished", "waits until the run finishes"),
        ("stopping", "run_not_finished", "waits until the run finishes"),
        ("adopted", "run_not_finished", "waits until the run finishes"),
        ("stopped", "run_stopped", "stopped at step 7"),
        ("interrupted", "run_interrupted", "was interrupted at step 7"),
        ("failed", "run_failed", "failed at step 7"),
    ],
)
def test_export_refuses_an_unfinished_run_with_a_plain_reason(client, site_env, state, reason, words):
    run_id = f"export-{state}"
    site_jobs.create("train", job_id=run_id, state=state, command=[])
    (config.RUNS / run_id / "status.json").write_text(
        json.dumps({"state": state, "step": 7, "message": "the run is not finished"}),
        encoding="utf-8",
    )
    response = client.post(
        f"/api/v2/train/runs/{run_id}/export",
        headers=HEADERS,
        json={"kind": "merged"},
    )
    assert response.status_code == 409, response.text
    error = response.json()["error"]
    assert error["reason"] == reason
    assert words in error["message"]
    advice = client.get(f"/api/v2/train/runs/{run_id}").json()["export"]
    assert advice["reason"] == reason
    assert advice["disabled"] is True
    assert words in advice["hint"]


def test_export_uses_the_checkpoint_step_when_status_has_no_step(client, site_env):
    site_jobs.create("train", job_id="export-step", state="stopped", command=[])
    (config.RUNS / "export-step" / "status.json").write_text(
        json.dumps({"state": "stopped", "last_checkpoint": "step_000012"}),
        encoding="utf-8",
    )
    response = client.post(
        "/api/v2/train/runs/export-step/export",
        headers=HEADERS,
        json={"kind": "merged"},
    )
    assert response.status_code == 409, response.text
    assert "stopped at step 12" in response.json()["error"]["message"]
    advice = client.get("/api/v2/train/runs/export-step").json()["export"]
    assert advice["step"] == 12
    assert "stopped at step 12" in advice["hint"]


def test_an_export_job_reports_the_path_it_wrote(client, site_env, monkeypatch):
    monkeypatch.setattr(config, "OUT_EXPORTS", site_env.root / "exports")
    site_jobs.create("train", job_id="run-path", state="finished", command=[])
    site_jobs.create(
        "export",
        job_id="export-path",
        command=[],
        extra={"run_id": "run-path", "export_kind": "merged"},
    )
    merged = config.OUT_EXPORTS / "run-path" / "merged"
    merged.mkdir(parents=True)
    (merged / "config.json").write_text("{}\n", encoding="utf-8")
    view = client.get("/api/v2/train/runs/run-path/export").json()
    assert view["export_path"] == str(merged)
    advice = client.get("/api/v2/train/runs/run-path").json()["export"]
    assert advice["path"] == str(merged)
    assert advice["disabled"] is True
    assert str(merged) in advice["hint"]


def test_a_gguf_export_reports_its_file(client, site_env, monkeypatch):
    monkeypatch.setattr(config, "OUT_EXPORTS", site_env.root / "exports")
    site_jobs.create("train", job_id="run-gguf", state="finished", command=[])
    site_jobs.create(
        "export",
        job_id="export-gguf",
        command=[],
        extra={"run_id": "run-gguf", "export_kind": "gguf"},
    )
    gguf = config.OUT_EXPORTS / "run-gguf" / "gguf" / "run-gguf-core-q4_k_m.gguf"
    gguf.parent.mkdir(parents=True)
    gguf.write_bytes(b"gguf")
    advice = client.get("/api/v2/train/runs/run-gguf").json()["export"]
    assert advice["path"] == str(gguf)
    assert str(gguf) in advice["hint"]


def test_a_finished_run_can_retry_a_failed_export(client, site_env):
    site_jobs.create("train", job_id="run-retry", state="finished", command=[])
    site_jobs.create(
        "export",
        job_id="export-retry",
        state="failed",
        command=[],
        extra={"run_id": "run-retry", "export_kind": "merged"},
    )
    advice = client.get("/api/v2/train/runs/run-retry").json()["export"]
    assert advice["reason"] == "export_retry"
    assert advice["disabled"] is False
    assert "export again" in advice["hint"]


def test_the_run_page_uses_the_export_advice_from_the_run_record():
    page = (config.WEB / "site" / "site.js").read_text(encoding="utf-8")
    assert "const exportAdvice = job.export" in page
    assert "exportAdvice.disabled" in page
    assert "exportAdvice.hint" in page
    assert "data-export-note" in page


def test_d18_a_finished_run_starts_a_real_export_job(client, site_env, monkeypatch):
    job = site_jobs.create("train", job_id="run-export-test", state="finished", command=[])
    seen: dict = {}

    def fake_start(job_id):
        seen["job"] = site_jobs.load(job_id)
        return site_jobs.load(job_id)

    monkeypatch.setattr(site_jobs, "start", fake_start)
    response = client.post(
        "/api/v2/train/runs/run-export-test/export",
        headers=HEADERS,
        json={"kind": "gguf", "quant": "q4_k_m"},
    )
    assert response.status_code == 202, response.text
    body = response.json()
    assert body["kind"] == "export"
    assert body["run_id"] == "run-export-test"
    command = " ".join(seen["job"]["command"])
    assert "export.py" in command and "--kind gguf" in command and "--quant q4_k_m" in command
    assert (site_jobs._folder(seen["job"]["id"], "export") / "config.json").is_file()


def test_d18_a_gguf_folder_is_accepted_from_settings(client, site_env, monkeypatch):
    monkeypatch.setattr(config, "PATHS_FILE", site_env.root / "paths.json")
    target = site_env.root / "new-gguf"
    target.mkdir()
    response = client.put("/api/v2/serve/gguf-path", headers=HEADERS, json={"path": str(target)})
    assert response.status_code == 200, response.text
    assert Path(response.json()["paths"]["gguf_root"]) == target


def test_d19_an_unrelated_trainer_process_is_not_ours(client):
    unrelated = psutil.Process(os.getpid())
    assert unrelated.is_running()
    pids = {item["pid"] for item in client.get("/api/v2/processes").json()["items"]}
    assert os.getpid() not in pids


def test_d20_one_unreadable_model_is_a_row_not_a_500(client, monkeypatch):
    monkeypatch.setattr(site_models, "_read_config", lambda folder: (_ for _ in ()).throw(OSError("denied")))
    response = client.get("/api/v2/models")
    assert response.status_code == 200
    rows = response.json()["items"]
    assert len(rows) == 1
    assert rows[0]["status"] == "unreadable"
    assert rows[0]["issues"]


def test_d21_dataset_download_checks_space_first(client, monkeypatch):
    monkeypatch.setattr(site_api, "_free", lambda path: 1)
    response = client.post(
        "/api/v2/datasets/download",
        headers=HEADERS,
        json={"repo": "owner/name", "limit_rows": 1000},
    )
    assert response.status_code == 507
    assert response.json()["error"]["code"] == "not_enough_space"


def test_d22_training_space_failure_is_507_with_a_plain_code(client, monkeypatch):
    monkeypatch.setattr(config, "free_bytes", lambda path: 1)
    response = client.post(
        "/api/v2/train/runs",
        headers=HEADERS,
        json={"model_id": "m1", "dataset_id": _dataset_id(client), "context": 8192, "stand_in": True},
    )
    assert response.status_code == 507
    assert response.json()["error"]["code"] == "not_enough_space"


def test_d23_a_bad_preview_limit_is_a_400_with_a_field(client):
    response = client.post(
        "/api/v2/datasets/preview",
        json={"dataset_id": _dataset_id(client), "limit": "abc"},
    )
    assert response.status_code == 400
    assert response.json()["error"]["field"] == "limit"


def test_d24_eval_rows_have_correct_and_total(client, site_env):
    job = site_jobs.create(
        "eval",
        config_payload={"transport": "llamacpp", "suite": "fixed"},
        command=["python", "-c", "pass"],
        state="finished",
    )
    folder = Path(site_jobs.job_view(job)["folder"])
    report = folder / "report.json"
    report.write_text(json.dumps({"score": 2, "total": 3}), encoding="utf-8")
    site_api._eval_finalize(str(job["id"]), folder, report, "llamacpp", "m1", "x.gguf")
    view = client.get(f"/api/v2/eval/jobs/{job['id']}").json()
    assert view["result"]["score"] == 2
    assert view["result"]["total"] == 3
    assert view["config"]["transport"] == "llamacpp"


def test_d25_eval_default_is_the_first_servable_registry_model(client):
    body = client.get("/api/v2/eval/defaults").json()
    assert body["default_model"] == "m1"
    assert "bubba-7b-a1b" not in json.dumps(body)


def test_d26_eval_refuses_without_a_matching_server(client):
    response = client.post(
        "/api/v2/eval/jobs",
        headers=HEADERS,
        json={"model_id": "m1", "suite": "fixed", "limit": 10, "ctx": 8192},
    )
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "server_required"
    assert client.get("/api/v2/eval/jobs").json()["items"] == []


def test_d27_a_bad_dataset_is_400_not_502(client, site_env):
    bad = site_env.root / "bad.jsonl"
    bad.write_text('{"foo":"bar"}\n', encoding="utf-8")
    response = client.post("/api/v2/datasets/preview", json={"source": {"path": str(bad)}, "limit": 5})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "dataset_format"


def test_d28_models_and_eval_read_one_registry(client):
    models = client.get("/api/v2/models").json()["items"]
    defaults = client.get("/api/v2/eval/defaults").json()["models"]
    assert [item["id"] for item in models] == [item["id"] for item in defaults]
    assert not any(item.get("source") == "old" for item in models)


def test_d29_missing_quantizer_finishes_with_bf16_and_a_warning(monkeypatch, tmp_path):
    """No llama-quantize must keep the BF16 file and say so, never label it Q4."""

    import trainer.export as exporter

    monkeypatch.setattr(exporter, "find_quantizer", lambda: None)
    source = tmp_path / "model-bf16.gguf"
    source.write_text("bf16 weights", encoding="utf-8")
    target = tmp_path / "model-q4.gguf"
    path, quantized, note = exporter.quantize_gguf(source, target, "q4_k_m")
    assert path == target and target.is_file()
    assert quantized is False
    assert "kept BF16" in note
    assert "Q4_K_M" in note
    assert not source.exists()


def test_train_preflight_returns_the_trainers_plan_line(client, site_env, monkeypatch):
    seen: dict = {}
    line = (
        "About 0.04 h: 40 steps, 0.2M tokens (19.39 passes over the mix); "
        "a checkpoint every 50 steps (1 made, 1 kept, 0.20 GB on disk); 1,555.1 GB free."
    )

    def fake_run(command, **kwargs):
        seen["command"] = command
        seen["config"] = json.loads(Path(command[command.index("--config") + 1]).read_text(encoding="utf-8"))
        return SimpleNamespace(returncode=0, stdout=json.dumps({"ok": True, "plan_line": line, "preflight": {"rows": 2}}), stderr="")

    monkeypatch.setattr(site_api.subprocess, "run", fake_run)
    response = client.post(
        "/api/v2/train/preflight",
        headers=HEADERS,
        json={"model_id": "m1", "dataset_id": _dataset_id(client), "context": 4096, "max_steps": 40},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["ok"] is True
    assert body["plan_line"] == line
    assert Path(seen["command"][1]).name == "preflight_report.py"
    assert seen["config"]["max_steps"] == 40
    assert seen["config"]["seq_len"] == 4096
    page = (config.WEB / "site" / "site.js").read_text(encoding="utf-8")
    assert "data-check-plan" in page
    assert "/train/preflight" in page
    assert "Plan before start." in page
    assert "B.trainPlanKey" in page
    assert "!B.trainPlan || B.trainPlan.key !== B.trainPlanKey(values)" in page
    assert "form.addEventListener('input', clearOnChange)" in page
    assert "starts only after the trainer returns a plan line" in page


def test_train_preflight_shows_the_refusal_text_unchanged(client, monkeypatch):
    reason = "0.20 GB is free on E:, but the plan needs 2.50 GB: no checkpoint exists yet."

    def fake_run(command, **kwargs):
        return SimpleNamespace(returncode=2, stdout=json.dumps({"ok": False, "reason": reason}), stderr="")

    monkeypatch.setattr(site_api.subprocess, "run", fake_run)
    response = client.post(
        "/api/v2/train/preflight",
        headers=HEADERS,
        json={"model_id": "m1", "dataset_id": _dataset_id(client), "context": 4096, "max_steps": 40},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["ok"] is False
    assert body["plan_line"] is None
    assert body["reason"] == reason
    page = (config.WEB / "site" / "site.js").read_text(encoding="utf-8")
    assert "The preflight refused this run." in page


def test_d30_the_merge_policy_is_finished_only_everywhere(client):
    body = client.get("/api/v2/settings").json()
    assert body["training"]["merge_policy"] == "finished_only"
    defaults = client.get("/api/v2/train/defaults").json()
    assert defaults["merge_policy"] == "finished_only"
    readme = (config.PROJECT / "README.md").read_text(encoding="utf-8")
    assert "finished_only" in readme
    assert "A stopped or failed checkpoint is never merged automatically" in readme


def test_d31_a_large_file_is_read_only_and_save_is_refused(client, site_env, monkeypatch):
    code_root = site_env.root / "code"
    code_root.mkdir()
    big = code_root / "big.txt"
    big.write_text("x" * 300_000, encoding="utf-8")
    monkeypatch.setattr(site_api, "_code_root", lambda: code_root)
    read = client.get("/api/v2/code/file?root_id=project&path=big.txt")
    assert read.status_code == 200
    assert read.json()["editable"] is False
    save = client.put(
        "/api/v2/code/file",
        headers=HEADERS,
        json={"root_id": "project", "path": "big.txt", "text": "small", "expected_sha256": read.json()["sha256"]},
    )
    assert save.status_code == 413
    assert save.json()["error"]["code"] == "too_large"


def test_d32_the_estimate_names_the_card_and_the_time(client, monkeypatch):
    monkeypatch.setattr(site_api, "_gpu", lambda: {"name": "Test Card"})
    body = client.get("/api/v2/serve/estimate?model_id=m1&context=4096").json()
    assert body["measured"]["gpu"] == "Test Card"
    assert body["measured"]["taken_at"]
    assert "3060" not in json.dumps(body)


def test_d33_a_chat_session_exists_before_any_stream_and_survives_a_failed_send(client):
    created = client.post("/api/v2/chat/sessions", headers=HEADERS, json={"title": "First turn"})
    assert created.status_code == 201
    session_id = created.json()["id"]
    assert client.get(f"/api/v2/chat/sessions/{session_id}").status_code == 200
    failed = client.post(
        f"/api/v2/chat/sessions/{session_id}/messages",
        headers=HEADERS,
        json={"content": "hello"},
    )
    assert failed.status_code == 409
    assert client.get(f"/api/v2/chat/sessions/{session_id}").status_code == 200


def test_d34_eval_stop_refuses_a_mismatched_job(client):
    job = site_jobs.create("dashboard", command=["python", "-c", "pass"], state="running")
    response = client.post(f"/api/v2/eval/jobs/{job['id']}/stop", headers=HEADERS)
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "unknown_eval"


def test_d35_fp8_and_bf16_change_the_estimate(client):
    bf16 = client.get("/api/v2/serve/estimate?model_id=m1&context=32768&cache=bf16").json()
    fp8 = client.get("/api/v2/serve/estimate?model_id=m1&context=32768&cache=fp8").json()
    assert bf16["cache_bytes"] == fp8["cache_bytes"] * 2
    assert bf16["total_bytes"] > fp8["total_bytes"]


def test_d36_the_training_default_comes_from_one_setting(client):
    defaults = client.get("/api/v2/train/defaults").json()
    assert defaults["context"] == 8192
    assert defaults["context_min"] == 4096
    assert defaults["context_max"] == 32768
    assert "512" not in str(defaults["context"])
    assert defaults["context_warning_above"] == 8192


def test_d36b_the_context_warning_carries_the_measured_cost(client):
    """The page must say what happens above 8,192, in the numbers we measured."""

    defaults = client.get("/api/v2/train/defaults").json()
    text = defaults["context_warning"]
    for number in ("8.3 GiB", "954", "12,012 MiB", "19.0 GB", "380.8 s", "86"):
        assert number in text, number
    assert "2026-12-12" in text
    assert "45,532" in text
    assert "does not block" in text
    # The JS shows that sentence; it does not keep its own older copy.
    script = (config.WEB / "site" / "site.js").read_text(encoding="utf-8")
    # Both render points (the first paint and the input handler) show the API's
    # sentence. A source check cannot prove the DOM renders it; it proves the two
    # places that write the note use the measured string and not an old copy.
    assert script.count("B.esc(defaults.context_warning)") == 2
    assert "Context is above 8,192 tokens. On a 12 GB card" not in script


def test_d36c_the_schema_takes_32k_and_stops_there():
    from app.schemas import RunConfig

    base = {"model": "m1", "dataset_id": "d1", "max_steps": 1}
    assert RunConfig(**base).seq_len == 8192
    assert RunConfig(**base, seq_len=32768).seq_len == 32768
    with pytest.raises(ValueError):
        RunConfig(**base, seq_len=32769)


def test_d36g_a_vendor_base_needs_a_trust_record(client, monkeypatch, tmp_path):
    """No manifest means no run, until the owner marks that one folder trusted."""

    monkeypatch.setattr(config, "DATA", tmp_path)
    dataset_id = _dataset_id(client)
    body = {"model_id": "m1", "dataset_id": dataset_id, "context": 8192}
    refused = client.post("/api/v2/train/runs", headers=HEADERS, json=body)
    assert refused.status_code == 409, refused.text
    assert refused.json()["error"]["code"] == "unverified_model"
    model = next(item for item in site_models.scan() if item["id"] == "m1")
    weights = Path(model["path"]) / "model.safetensors"
    marker = tmp_path / "site" / "models.d" / "m1.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(
        json.dumps(
            {
                "trusted": True,
                "trust_reason": "the test trust record",
                "model_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
            }
        ),
        encoding="utf-8",
    )
    started = client.post("/api/v2/train/runs", headers=HEADERS, json={**body, "stand_in": True})
    assert started.status_code == 202, started.text
    job = site_jobs.load(started.json()["id"])
    assert job["env"] == {"TRAINWEBSITE_ALLOW_UNVERIFIED": "1"}
    assert any("trusted by record" in text for text in job["warnings"])
    stopped = client.post(f"/api/v2/train/runs/{job['id']}/stop", headers=HEADERS)
    assert stopped.status_code == 200, stopped.text


def test_d36h_a_changed_base_is_refused_by_the_trust_record(client, monkeypatch, tmp_path):
    """A trust record is a gate: flip one byte and the run is refused by name."""

    monkeypatch.setattr(config, "DATA", tmp_path)
    model = next(item for item in site_models.scan() if item["id"] == "m1")
    weights = Path(model["path"]) / "model.safetensors"
    original = weights.read_bytes()
    record = tmp_path / "site" / "models.d" / "m1.json"
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(
        json.dumps(
            {
                "trusted": True,
                "trust_reason": "the test trust record",
                "model_sha256": hashlib.sha256(original).hexdigest(),
            }
        ),
        encoding="utf-8",
    )
    try:
        config._SHA_CACHE.clear()
        ok, reason = config.verify_trusted_model(model["path"], json.loads(record.read_text())["model_sha256"])
        assert ok is True, reason
        tampered = bytearray(original)
        tampered[0] ^= 0x01
        weights.write_bytes(bytes(tampered))
        config._SHA_CACHE.clear()
        refused = client.post(
            "/api/v2/train/runs",
            headers=HEADERS,
            json={"model_id": "m1", "dataset_id": _dataset_id(client), "context": 8192},
        )
        assert refused.status_code == 409, refused.text
        error = refused.json()["error"]
        assert error["code"] == "trusted_model_changed"
        assert "model.safetensors" in error["message"]
    finally:
        weights.write_bytes(original)


def test_d36j_a_record_with_a_wrong_hash_refuses_after_a_good_check(
    client, monkeypatch, tmp_path
):
    """The digest may be cached; the comparison may not. A later wrong hash refuses."""

    monkeypatch.setattr(config, "DATA", tmp_path)
    model = next(item for item in site_models.scan() if item["id"] == "m1")
    weights = Path(model["path"]) / "model.safetensors"
    good = hashlib.sha256(weights.read_bytes()).hexdigest()
    assert config.verify_trusted_model(model["path"], good)[0] is True
    # A cached "true" for the good hash must not answer for another hash.
    assert config.verify_trusted_model(model["path"], "0" * 64)[0] is False
    record = tmp_path / "site" / "models.d" / "m1.json"
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(
        json.dumps({"trusted": True, "trust_reason": "wrong hash", "model_sha256": "0" * 64}),
        encoding="utf-8",
    )
    refused = client.post(
        "/api/v2/train/runs",
        headers=HEADERS,
        json={"model_id": "m1", "dataset_id": _dataset_id(client), "context": 8192},
    )
    assert refused.status_code == 409, refused.text
    error = refused.json()["error"]
    assert error["code"] == "trusted_model_changed"
    assert "model.safetensors" in error["message"]


def test_d36i_a_trust_record_with_no_hash_refuses(client, monkeypatch, tmp_path):
    """A promise with no hash behind it is not a gate."""

    monkeypatch.setattr(config, "DATA", tmp_path)
    record = tmp_path / "site" / "models.d" / "m1.json"
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(
        json.dumps({"trusted": True, "trust_reason": "no hash here"}), encoding="utf-8"
    )
    refused = client.post(
        "/api/v2/train/runs",
        headers=HEADERS,
        json={"model_id": "m1", "dataset_id": _dataset_id(client), "context": 8192},
    )
    assert refused.status_code == 409, refused.text
    error = refused.json()["error"]
    assert error["code"] == "trusted_model_changed"
    assert "sha256" in error["message"]


def test_d36e_the_supervisor_keeps_the_trainer_result(site_env):
    """The trainer's base hash and loss curve must survive the final job write."""

    run_id = "20261212-000000-keepme"
    folder = config.RUNS / run_id
    folder.mkdir(parents=True, exist_ok=True)
    trainer = {
        "schema": "bubba.trainer.result/1",
        "status": "completed",
        "steps_done": 2,
        "loss_first": 3.97,
        "base_hash": "abc123",
    }
    (folder / "result.json").write_text(json.dumps(trainer), encoding="utf-8")
    site_jobs._write_result({"id": run_id, "kind": "train"}, "finished", 0, "completed")
    payload = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    assert payload["state"] == "finished"
    assert payload["trainer"]["base_hash"] == "abc123"
    assert payload["trainer"]["steps_done"] == 2
    # A second write must not nest the site file into itself.
    site_jobs._write_result({"id": run_id, "kind": "train"}, "finished", 0, "completed")
    again = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    assert again["trainer"]["base_hash"] == "abc123"
    assert "trainer" not in again["trainer"]


def test_d36d_the_job_runner_reads_the_interpreter_from_config(monkeypatch, tmp_path):
    fake = tmp_path / "python.exe"
    fake.write_text("", encoding="utf-8")
    monkeypatch.setitem(config._PATHS, "trainer_python", str(fake))
    assert config.trainer_python() == str(fake)
    monkeypatch.setitem(config._PATHS, "trainer_python", str(tmp_path / "gone.exe"))
    assert config.trainer_python() == sys.executable
    source = (config.WEB.parent / "app" / "site_api.py").read_text(encoding="utf-8")
    assert "config.trainer_python()" in source
    assert '[sys.executable, "-u", "trainer/train.py"' not in source


def test_d37_the_empty_note_names_the_real_model_roots(client):
    defaults = client.get("/api/v2/train/defaults").json()
    assert defaults["model_roots"] == [str(config.MODEL_ROOTS[0])]
    script = (config.WEB / "site" / "site.js").read_text(encoding="utf-8")
    assert "defaults.model_roots" in script


def test_d38_legacy_folders_are_counted_but_never_rows(client, site_env):
    legacy = config.RUNS / "20261212-000000-legacy"
    legacy.mkdir()
    (legacy / "status.json").write_text('{"state":"completed"}\n', encoding="utf-8")
    body = client.get("/api/v2/train/runs").json()
    assert all(item["id"] != legacy.name for item in body["items"])
    assert body["legacy_hidden"] >= 1


def test_the_free_space_label_names_the_run_drive(client):
    defaults = client.get("/api/v2/train/defaults").json()
    assert defaults["free_drive"] == (config.RUNS.drive or "the run drive")
    page = (config.WEB / "site" / "site.js").read_text(encoding="utf-8")
    assert "Free on ${B.esc(defaults.free_drive || 'the run drive')}" in page
    assert "Free on E:" not in page


def test_d39_model_training_runs_is_present(client):
    model = client.get("/api/v2/models").json()["items"][0]
    assert "training" in model
    assert "runs" in model["training"]
    assert isinstance(model["training"]["runs"], int)


# ---------------------------------------------------------------- break pass
def test_break_kill_mid_run_keeps_a_checkpoint_and_names_the_step(client):
    job = _start(client)
    pid = job["pid"]
    deadline = time.monotonic() + 2.0
    kept = []
    while time.monotonic() < deadline:
        kept = client.get(f"/api/v2/train/runs/{job['id']}/checkpoints").json()["items"]
        if kept:
            break
        time.sleep(0.05)
    assert kept, "the stand-in wrote no complete checkpoint before the kill"
    psutil.Process(pid).kill()
    final = _wait(client, job["id"], {"failed", "stopped", "finished"}, timeout=8)
    assert final["state"] == "failed", final
    assert final["error"]["code"] == "failed"
    assert "step" in final["terminal"]["reason"]
    assert final["terminal"]["checkpoint"]
    after = client.get(f"/api/v2/train/runs/{job['id']}/checkpoints").json()["items"]
    assert after and after[0]["step"] >= 1
    page = (config.WEB / "site" / "site.js").read_text(encoding="utf-8")
    assert "data-resume-run" in page and "Resume from this checkpoint" in page


def test_a_trainer_failure_reason_reaches_the_job(client, site_env):
    job = site_jobs.create("doctor", state="running")
    folder = site_jobs._folder(job["id"], "doctor")
    message = "the model file F:/models/m1/model.safetensors is gone at step 1; the run stopped"
    (folder / "status.json").write_text(
        json.dumps({"state": "failed", "step": 1, "message": message}), encoding="utf-8"
    )
    site_jobs._finish(job, 2)
    after = site_jobs.load(job["id"])
    assert after["state"] == "failed"
    assert after["terminal"]["reason"] == message


def test_a_non_train_job_keeps_its_exit_code_reason(client, site_env):
    job = site_jobs.create("doctor", state="running")
    folder = site_jobs._folder(job["id"], "doctor")
    (folder / "status.json").write_text(
        json.dumps({"state": "running", "step": 3, "message": "doctor running"}), encoding="utf-8"
    )
    site_jobs._finish(job, 2)
    after = site_jobs.load(job["id"])
    assert "is gone at step" not in after["terminal"]["reason"]
    assert "exited with code 2" in after["terminal"]["reason"]


def test_a_stand_in_checkpoint_is_hidden_from_a_real_job(client, site_env):
    job = site_jobs.create("train", state="failed")
    root = config.RUNS / job["id"] / "checkpoints" / "step_000001"
    root.mkdir(parents=True)
    (root / "adapter.safetensors").write_bytes(b"fake")
    (root / "state.json").write_text('{"step":1}\n', encoding="utf-8")
    (root / ".stand-in").write_text("test-only\n", encoding="utf-8")
    body = client.get(f"/api/v2/train/runs/{job['id']}/checkpoints").json()
    assert body["items"] == []


def test_break_broken_dataset_names_the_file_and_the_parse_line(client, site_env):
    bad = site_env.root / "broken.jsonl"
    bad.write_text('{"broken":\n', encoding="utf-8")
    response = client.post(
        "/api/v2/datasets/preview", json={"source": {"path": str(bad)}, "limit": 5}
    )
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "dataset_format"
    assert "broken.jsonl" in error["message"]
    assert "data line 1 is not valid JSON" in error["message"]
    assert client.get("/api/v2/train/runs").json()["items"] == []
    page = (config.WEB / "site" / "site.js").read_text(encoding="utf-8")
    assert "import-error" in page and "B.errorHtml(error)" in page


def test_the_supervisor_survives_a_locked_job_record_and_reaches_terminal(client, monkeypatch):
    job = site_jobs.create(
        "doctor",
        command=[sys.executable, "-c", "import time; time.sleep(0.8)"],
    )
    real_write = site_jobs.write_json
    failures = {"left": 2}

    def flaky_write(path, payload):
        if Path(path).name == "job.json" and failures["left"] > 0:
            failures["left"] -= 1
            raise PermissionError(13, "Access is denied", str(path))
        return real_write(path, payload)

    site_jobs.start(job["id"])
    monkeypatch.setattr(site_jobs, "write_json", flaky_write)
    deadline = time.monotonic() + 10
    state = ""
    while time.monotonic() < deadline:
        state = site_jobs.load(job["id"])["state"]
        if state in site_jobs.TERMINAL:
            break
        time.sleep(0.05)

    assert failures["left"] == 0
    # The child writes no completed status, so the honest terminal state is
    # failed; the point is that the locked record did not freeze it as running.
    assert state in site_jobs.TERMINAL


def test_the_run_root_can_be_moved_for_a_small_disk_proof(tmp_path):
    target = tmp_path / "runs"
    env = {**os.environ, "BUBBA_RUNS": str(target)}
    result = subprocess.run(
        [sys.executable, "-c", "from app import config; print(config.RUNS)"],
        cwd=str(config.ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert Path(result.stdout.strip()).resolve() == target.resolve()


def test_break_removed_model_file_is_incomplete_and_refused(client, site_env):
    (site_env.model / "model.safetensors").unlink()
    rows = client.get("/api/v2/models").json()["items"]
    assert rows[0]["status"] == "incomplete"
    response = client.post(
        "/api/v2/serve/start",
        headers=HEADERS,
        json={"model_id": "m1", "context": 8192},
    )
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "incomplete"


def test_boundary_256k_counts_the_answer_and_keeps_one_error_shape(client):
    session = client.post("/api/v2/chat/sessions", headers=HEADERS, json={"title": "boundary"}).json()
    too_big = client.post(
        f"/api/v2/chat/sessions/{session['id']}/messages",
        headers=HEADERS,
        json={"content": "hello", "max_tokens": 262144},
    )
    assert too_big.status_code == 400
    assert too_big.json()["error"]["code"] == "context_too_large"
    combined = client.post(
        f"/api/v2/chat/sessions/{session['id']}/messages",
        headers=HEADERS,
        json={"content": "hello", "max_tokens": 256000},
    )
    assert combined.status_code == 400
    assert combined.json()["error"]["code"] == "context_too_large"
    accepted = client.post(
        f"/api/v2/chat/sessions/{session['id']}/messages",
        headers=HEADERS,
        json={"content": "hello", "max_tokens": 1024},
    )
    assert accepted.status_code == 409
    assert accepted.json()["error"]["code"] == "model_not_running"


def test_v2_query_validation_keeps_the_new_error_shape_and_400(client):
    response = client.get("/api/v2/serve/estimate?model_id=m1&context=1")
    assert response.status_code == 400
    body = response.json()
    assert body["error"]["code"] == "validation_error"
    assert body["error"]["field"] == "context"
    assert "request_id" in body


def test_dead_completed_run_is_finished_and_writes_a_result(site_env):
    job = site_jobs.create(
        "doctor",
        state="running",
        extra={"pid": 999999, "pid_fingerprint": {"create_time_ns": 1}},
    )
    folder = site_jobs._folder(job["id"], "doctor")
    (folder / "status.json").write_text('{"state":"completed"}\n', encoding="utf-8")
    site_jobs.recover()
    after = site_jobs.load(job["id"])
    assert after["state"] == "finished"
    assert (folder / "result.json").is_file()
    assert after["merge"]["state"] == "pending"


def test_a_finished_state_without_exit_zero_is_not_finished(site_env):
    job = site_jobs.create("doctor", state="running")
    folder = site_jobs._folder(job["id"], "doctor")
    (folder / "status.json").write_text('{"state":"completed"}\n', encoding="utf-8")
    site_jobs._finish(job, None, "")
    after = site_jobs.load(job["id"])
    assert after["state"] == "failed"
    assert after["terminal"]["exit_code"] is None


def test_managed_delete_refuses_a_foreign_folder(client, site_env):
    first = client.post(
        "/api/v2/datasets/import",
        headers=HEADERS,
        json={"path": str(site_env.dataset), "mode": "copy", "name": "first"},
    )
    assert first.status_code == 201, first.text
    second = client.post(
        "/api/v2/datasets/import",
        headers=HEADERS,
        json={"path": str(site_env.dataset), "mode": "copy", "name": "second"},
    )
    assert second.status_code == 201, second.text
    from app.site_store import read_json, site_root, write_json

    registry = site_root() / "datasets.json"
    payload = read_json(registry)
    for item in payload["items"]:
        if item["id"] == second.json()["id"]:
            item["path"] = first.json()["path"]
    write_json(registry, payload)
    refused = client.delete(
        f"/api/v2/datasets/{second.json()['id']}?confirm=true&delete_files=true", headers=HEADERS
    )
    assert refused.status_code == 403
    assert refused.json()["error"]["code"] == "not_own_folder"
    assert Path(first.json()["path"]).is_dir()


def test_the_page_fixes_are_present_in_the_browser_code():
    source = (config.WEB / "site" / "site.js").read_text(encoding="utf-8")
    assert "mem_total" in source
    assert 'step="any"' in source
    assert "kind === 'serve'" in source and "'/serve/stop'" in source
    chat = (config.WEB / "site" / "pages.js").read_text(encoding="utf-8")
    assert 'id="chat-max"' in chat and 'max="256000"' in chat
    assert "/chat/memory" in chat and "renderMemoryUsed" in chat
    assert "memory: !!(B.chatMemory" in chat
    assert "B.$('#chat-memory').checked" in chat
    assert "/memory/records/" in chat and "memory-confirm" in chat
    assert "/train/recover" in source
    assert "resume_from" in source and "resume-checkpoint" in source
    assert "graph_node" in chat


def _memory_copy(site_env, monkeypatch) -> Path:
    """A private copy of the real store; every delete test writes only here."""

    store = site_env.root / "store"
    store.mkdir(parents=True, exist_ok=True)
    target = store / "memory.sqlite3"
    source = config.PROJECT / "store" / "memory.sqlite3"
    src = sqlite3.connect(f"file:{source.as_posix()}?mode=ro", uri=True)
    dst = sqlite3.connect(target)
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()
    monkeypatch.setattr(site_api, "_memory_path", lambda: target)
    return target


def test_the_memory_page_split_comes_from_the_store_not_a_constant(client, site_env, monkeypatch):
    """The page's active/tombstone/procedure numbers must follow the store."""

    path = site_env.root / "split.sqlite3"
    schema = (config.PROJECT / "bubba" / "cognition" / "memory" / "schema.sql").read_text(encoding="utf-8")
    connection = sqlite3.connect(path)
    connection.executescript(schema)
    connection.execute("PRAGMA journal_mode=DELETE")
    now = "2026-12-12T00:00:00Z"
    for record_id, tombstoned, status in (
        ("rec_split_a", 0, "active"),
        ("rec_split_b", 0, "active"),
        ("rec_split_old", 0, "superseded"),
        ("rec_split_dead", 1, "tombstoned"),
    ):
        connection.execute(
            "INSERT INTO memory_record (id, kind, created_at, updated_at, status, content,"
            " content_hash, tombstoned) VALUES (?,?,?,?,?,?,?,?)",
            (record_id, "semantic", now, now, status, "text " + record_id, record_id, tombstoned),
        )
    connection.execute(
        "INSERT INTO procedure (id, name, updated_at) VALUES (?,?,?)",
        ("prc_split_current", "Current", now),
    )
    connection.execute(
        "INSERT INTO procedure (id, name, updated_at, stale) VALUES (?,?,?,1)",
        ("prc_split_stale", "Stale", now),
    )
    connection.commit()
    connection.close()
    monkeypatch.setattr(site_api, "_memory_path", lambda: path)

    body = client.get("/api/v2/memory/status").json()
    assert body["counts"] == {
        "active_records": 2,
        "superseded_records": 1,
        "tombstones": 1,
        "live_records": 3,
        "procedures": 2,
        "current_procedures": 1,
    }
    assert client.get("/api/v2/memory/records").json()["total"] == body["counts"]["live_records"] == 3

    # One more live row changes the number the page reads. A constant would not.
    with sqlite3.connect(path) as connection:
        connection.execute(
            "INSERT INTO memory_record (id, kind, created_at, updated_at, status, content,"
            " content_hash, tombstoned) VALUES (?,?,?,?,?,?,?,?)",
            ("rec_split_c", "semantic", now, now, "active", "text c", "rec_split_c", 0),
        )
        connection.commit()
    body = client.get("/api/v2/memory/status").json()
    assert body["counts"]["active_records"] == 3
    assert body["counts"]["live_records"] == 4
    assert client.get("/api/v2/memory/records").json()["total"] == 4

    monkeypatch.setattr(site_api, "_memory_path", lambda: site_env.root / "absent.sqlite3")
    missing = client.get("/api/v2/memory/status").json()
    assert missing["available"] is False
    assert missing["counts"] == {}

    page = (config.WEB / "site" / "pages.js").read_text(encoding="utf-8")
    assert "B.memoryCountText(status.counts)" in page
    assert "${counts.active}" in page
    assert "${counts.superseded}" in page
    assert "${counts.tombstones}" in page
    assert "${counts.procedures}" in page
    assert "shown of ${B.num(records.total)} live in" in page
    assert "The store is not readable, so no rows are shown." in page


def test_a_chat_refuses_when_the_server_health_is_down(monkeypatch):
    monkeypatch.setattr(site_api, "serve_status", lambda: {
        "running": True,
        "engine": "llamacpp",
        "model_id": "m1",
        "port": 8000,
        "health": {"status": "down"},
    })
    with pytest.raises(site_api.SiteError) as refused:
        site_api._chat_prepare({"messages": []}, {"content": "hello", "memory": False})
    assert refused.value.status == 503
    assert refused.value.code == "model_down"


def test_chat_memory_is_on_only_when_the_store_and_the_serving_probe_both_agree(client, site_env, monkeypatch):
    _memory_copy(site_env, monkeypatch)
    server = {
        "running": True,
        "engine": "llamacpp",
        "model_id": "m1",
        "port": 8000,
        "health": {"status": "ok", "memory_available": True, "memory_reason": ""},
    }
    monkeypatch.setattr(site_api, "serve_status", lambda: server)
    live = client.get("/api/v2/chat/memory")
    assert live.status_code == 200
    assert live.json()["available"] is True
    prepared = site_api._chat_prepare({"messages": []}, {"content": "hello", "memory": True})
    assert prepared["memory"] is True

    server["health"] = {
        "status": "ok",
        "memory_available": False,
        "memory_reason": "memory search failed: ModuleNotFoundError: fastembed",
    }
    off = client.get("/api/v2/chat/memory").json()
    assert off["available"] is False
    assert "fastembed" in off["reason"]
    with pytest.raises(site_api.SiteError) as refused:
        site_api._chat_prepare({"messages": []}, {"content": "hello", "memory": True})
    assert refused.value.code == "memory_unavailable"
    assert "fastembed" in refused.value.message


def test_a_stream_saves_serving_memory_ids_and_the_page_marks_when_none_are_cited(client, site_env, monkeypatch):
    _memory_copy(site_env, monkeypatch)
    monkeypatch.setattr(site_api, "serve_status", lambda: {
        "running": True, "engine": "llamacpp", "model_id": "m1", "port": 8000,
        "health": {"status": "ok", "memory_available": True, "memory_reason": ""},
    })
    monkeypatch.setattr(site_api.site_tools, "ready", lambda server: None)
    record_id = "mem-test-4f2a"

    def events(question, *, server, max_tokens, temperature, stop=None, project_id="default"):
        yield "token", f"The answer cites {record_id}. "
        yield "done", {
            "answer": f"The answer cites {record_id}. ",
            "steps": [],
            "finish_reasons": ["stop"],
            "memory": {
                "available": True,
                "used": [{"id": record_id, "source": "raw-src", "kind": "semantic"}],
                "reason": "",
                "sourced": None,
            },
        }

    monkeypatch.setattr(site_api.site_tools, "stream_events", events)
    created = client.post("/api/v2/chat/sessions", headers=HEADERS, json={"title": "memory"})
    session = created.json()["id"]
    with client.stream(
        "POST", f"/api/v2/chat/sessions/{session}/stream", headers=HEADERS,
        json={"content": "what is remembered?", "memory": True, "tools": True},
    ) as reply:
        assert reply.status_code == 200, reply.text
        body = "".join(reply.iter_text())
    assert record_id in body
    saved = client.get(f"/api/v2/chat/sessions/{session}").json()
    answer = saved["messages"][-1]
    assert answer["memory"]["used"][0]["id"] == record_id
    assert answer["memory"]["used"][0]["source"] == "raw-src"
    assert answer["memory"]["used"][0]["kind"] == "semantic"
    page = (config.WEB / "site" / "pages.js").read_text(encoding="utf-8")
    assert "Unsourced.</strong> This answer used no memory record id." in page
    assert "The answer names none of these record ids" in page
    assert "record.source && text.includes" not in page


def test_the_graph_reader_uses_graph_node_and_reports_41_nodes_and_36_edges(client, site_env, monkeypatch):
    _memory_copy(site_env, monkeypatch)
    graph = client.get("/api/v2/memory/graph?project_id=default&limit=200")
    assert graph.status_code == 200, graph.text
    body = graph.json()
    assert body["per_project"] is True and body["project_id"] == "default"
    assert body["counts"]["nodes"] == 41
    assert body["counts"]["edges"] == 36
    assert len(body["nodes"]) == 41
    assert body["line"] == "Project default plus the shared scope."


def test_delete_needs_the_exact_id_and_removes_lexical_and_vector_arms(client, site_env, monkeypatch):
    path = _memory_copy(site_env, monkeypatch)
    connection = sqlite3.connect(path)
    row = connection.execute(
        "SELECT r.id, r.kind FROM memory_record r JOIN doc d ON d.record_id = r.id "
        "JOIN vector_entry v ON v.record_id = r.id WHERE r.tombstoned = 0 LIMIT 1"
    ).fetchone()
    assert row, "the real store has no record with both arms"
    record_id, kind = row
    before_doc = connection.execute("SELECT COUNT(*) FROM doc WHERE record_id = ?", (record_id,)).fetchone()[0]
    before_vec = connection.execute("SELECT COUNT(*) FROM vector_entry WHERE record_id = ?", (record_id,)).fetchone()[0]
    connection.close()
    assert before_doc == 1 and before_vec > 0

    wrong = client.request(
        "DELETE", f"/api/v2/memory/records/{record_id}", headers=HEADERS, json={"confirm": "not-the-id"}
    )
    assert wrong.status_code == 400
    assert wrong.json()["error"]["code"] == "confirm_required"
    still = sqlite3.connect(path)
    assert still.execute("SELECT tombstoned FROM memory_record WHERE id = ?", (record_id,)).fetchone()[0] == 0
    still.close()

    removed = client.request(
        "DELETE", f"/api/v2/memory/records/{record_id}", headers=HEADERS, json={"confirm": record_id}
    )
    assert removed.status_code == 200, removed.text
    result = removed.json()
    assert result["removed"]["id"] == record_id
    assert result["removed"]["kind"] == kind
    assert result["after"]["lexical_rows"] == 0
    assert result["after"]["vector_rows"] == 0
    assert record_id in result["message"]
    after = sqlite3.connect(path)
    assert after.execute("SELECT tombstoned FROM memory_record WHERE id = ?", (record_id,)).fetchone()[0] == 1
    assert after.execute("SELECT COUNT(*) FROM doc WHERE record_id = ?", (record_id,)).fetchone()[0] == 0
    assert after.execute("SELECT COUNT(*) FROM vector_entry WHERE record_id = ?", (record_id,)).fetchone()[0] == 0
    after.close()


def test_train_resume_passes_the_checkpoint_and_step_through_train_create(client, site_env):
    checkpoint = config.RUNS / "old-run" / "checkpoints" / "step_0000007"
    checkpoint.mkdir(parents=True)
    (checkpoint / "adapter.safetensors").write_bytes(b"adapter")
    (checkpoint / "state.json").write_text(json.dumps({"step": 7}), encoding="utf-8")
    dataset_id = _dataset_id(client)
    response = client.post(
        "/api/v2/train/runs",
        headers=HEADERS,
        json={
            "model_id": "m1", "dataset_id": dataset_id, "context": 8192,
            "max_steps": 20, "resume_from": str(checkpoint), "stand_in": True,
        },
    )
    assert response.status_code == 202, response.text
    job = response.json()
    payload = json.loads((config.RUNS / job["id"] / "config.json").read_text(encoding="utf-8"))
    assert payload["resume_from"] == str(checkpoint.resolve())
    assert payload["resume_step"] == 7
    listed = client.get(f"/api/v2/train/runs/{job['id']}/checkpoints")
    assert listed.status_code == 200
    assert listed.json()["items"] == []
    assert "step 7" in " ".join(job.get("warnings") or [])

    outside = site_env.root / "outside-checkpoint"
    outside.mkdir()
    (outside / "adapter.safetensors").write_bytes(b"x")
    (outside / "state.json").write_text('{"step": 3}', encoding="utf-8")
    refused = client.post(
        "/api/v2/train/runs",
        headers=HEADERS,
        json={"model_id": "m1", "dataset_id": dataset_id, "context": 8192, "resume_from": str(outside)},
    )
    assert refused.status_code == 400
    assert refused.json()["error"]["code"] == "resume_outside_runs"


def test_recover_marks_a_dead_run_interrupted_with_its_last_checkpoint_and_never_a_live_one(site_env):
    script = config.ROOT / "trainer" / "recover.py"
    dead = site_env.root / "dead-run"
    checkpoint = dead / "checkpoints" / "step_0000025"
    checkpoint.mkdir(parents=True)
    (checkpoint / "adapter.safetensors").write_bytes(b"adapter")
    (checkpoint / "state.json").write_text('{"step": 25}', encoding="utf-8")
    (dead / "status.json").write_text(json.dumps({"state": "running", "pid": 999999, "step": 31}), encoding="utf-8")
    (dead / "config.json").write_text('{"run_id":"dead-run"}', encoding="utf-8")
    done = subprocess.run(
        [config.trainer_python(), str(script), "--run-dir", str(dead), "--write"],
        capture_output=True, text=True, timeout=30,
    )
    assert done.returncode == 0, done.stderr
    status = json.loads((dead / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "interrupted"
    assert "step_0000025" in status["message"]
    assert status["resume_from"] == str(checkpoint)
    assert json.loads((dead / "config.json").read_text(encoding="utf-8"))["resume_from"] == str(checkpoint)

    live = site_env.root / "live-run"
    live.mkdir()
    (live / "status.json").write_text(json.dumps({"state": "running", "pid": os.getpid(), "step": 4}), encoding="utf-8")
    (live / "config.json").write_text('{"run_id":"live-run"}', encoding="utf-8")
    stayed = subprocess.run(
        [config.trainer_python(), str(script), "--run-dir", str(live), "--write"],
        capture_output=True, text=True, timeout=30,
    )
    assert stayed.returncode == 1, stayed.stdout + stayed.stderr
    assert json.loads((live / "status.json").read_text(encoding="utf-8"))["state"] == "running"
    assert "alive" in stayed.stdout


def test_the_page_recover_route_marks_an_already_closed_job_interrupted(client, site_env):
    run_id = f"recover-{time.strftime('%H%M%S')}"
    run = config.RUNS / run_id
    checkpoint = run / "checkpoints" / "step_0000025"
    checkpoint.mkdir(parents=True)
    (checkpoint / "adapter.safetensors").write_bytes(b"adapter")
    (checkpoint / "state.json").write_text('{"step": 25}', encoding="utf-8")
    site_jobs.create("train", job_id=run_id, state="failed", config_payload={"run_id": run_id}, command=[])
    (run / "status.json").write_text(json.dumps({"state": "running", "pid": 999999, "step": 31}), encoding="utf-8")
    (run / "config.json").write_text(json.dumps({"run_id": run_id}), encoding="utf-8")
    response = client.post("/api/v2/train/recover", headers=HEADERS)
    assert response.status_code == 200, response.text
    body = response.json()
    assert any(item["id"] == run_id for item in body["dead"]), body
    after = client.get(f"/api/v2/train/runs/{run_id}").json()
    assert after["state"] == "interrupted"
    assert "step 31" in str((after.get("terminal") or {}).get("reason") or "")
    assert str((after.get("terminal") or {}).get("checkpoint") or "").endswith("step_0000025")
    assert json.loads((run / "status.json").read_text(encoding="utf-8"))["state"] == "interrupted"


def test_the_page_recover_route_reconciles_an_interrupted_status_on_a_failed_job(client, site_env):
    run_id = f"recover-mixed-{time.strftime('%H%M%S')}"
    run = config.RUNS / run_id
    checkpoint = run / "checkpoints" / "step_0000025"
    checkpoint.mkdir(parents=True)
    (checkpoint / "adapter.safetensors").write_bytes(b"adapter")
    (checkpoint / "state.json").write_text('{"step": 25}', encoding="utf-8")
    site_jobs.create("train", job_id=run_id, state="failed", config_payload={"run_id": run_id}, command=[])
    (run / "status.json").write_text(
        json.dumps({"state": "interrupted", "pid": 999999, "step": 31, "message": "the process is gone at step 31"}),
        encoding="utf-8",
    )
    (run / "config.json").write_text(json.dumps({"run_id": run_id}), encoding="utf-8")
    response = client.post("/api/v2/train/recover", headers=HEADERS)
    assert response.status_code == 200, response.text
    after = client.get(f"/api/v2/train/runs/{run_id}").json()
    assert after["state"] == "interrupted"
    assert "step 31" in str((after.get("terminal") or {}).get("reason") or "")
    assert str((after.get("terminal") or {}).get("checkpoint") or "").endswith("step_0000025")


def _snapshot_for_route(site_env, run_id: str = "run-1") -> dict:
    (site_env.model / "lineage.json").write_text(
        json.dumps({"model": "m1", "run_id": run_id, "merged": True, "tokens_total": 1200, "step": 4}),
        encoding="utf-8",
    )
    return snapshot_store.snapshot_model("m1", note=f"before {run_id}")


def test_the_snapshot_rollback_route_calls_the_proven_app_rollback(client, site_env):
    snap = _snapshot_for_route(site_env)
    (site_env.model / "model.safetensors").write_text("later weights\n", encoding="utf-8")
    (site_env.model / "lineage.json").write_text(
        json.dumps({"model": "m1", "run_id": "run-2", "tokens_total": 2400}),
        encoding="utf-8",
    )

    reply = client.post(
        f"/api/v2/train/snapshots/{snap['id']}/rollback",
        headers=HEADERS,
        json={"confirm": True},
    )

    assert reply.status_code == 200, reply.text
    body = reply.json()
    assert body["snapshot"] == snap["id"]
    assert body["guard_snapshot"]
    assert "now holds snapshot" in body["message"]
    assert (site_env.model / "model.safetensors").read_text(encoding="utf-8") == "weights\n"
    assert snapshot_store.lineage("m1")["run_id"] == "run-1"
    assert Path(config.SNAPSHOTS / snap["id"]).is_dir()


def test_the_snapshot_delete_route_removes_one_snapshot_after_confirmation(client, site_env):
    one = _snapshot_for_route(site_env, "run-1")
    two = _snapshot_for_route(site_env, "run-2")

    missing_confirm = client.delete(f"/api/v2/train/snapshots/{one['id']}", headers=HEADERS)
    assert missing_confirm.status_code == 400
    assert missing_confirm.json()["error"]["code"] == "confirm_required"

    reply = client.delete(f"/api/v2/train/snapshots/{one['id']}?confirm=true", headers=HEADERS)

    assert reply.status_code == 200, reply.text
    assert reply.json()["snapshot"] == one["id"]
    assert not Path(config.SNAPSHOTS / one["id"]).exists()
    assert Path(config.SNAPSHOTS / two["id"]).is_dir()


def test_the_snapshot_delete_route_names_the_run_that_depends_on_the_base(client, site_env):
    snap = _snapshot_for_route(site_env)
    rolled = client.post(
        f"/api/v2/train/snapshots/{snap['id']}/rollback",
        headers=HEADERS,
        json={"confirm": True},
    )
    assert rolled.status_code == 200, rolled.text

    items = client.get("/api/v2/train/snapshots").json()["items"]
    listed = next(item for item in items if item["id"] == snap["id"])
    assert listed["run_id"] == "run-1"
    assert listed["delete_blocked"] is True
    assert listed["dependent_run_id"] == "run-1"

    refused = client.delete(f"/api/v2/train/snapshots/{snap['id']}?confirm=true", headers=HEADERS)

    assert refused.status_code == 409, refused.text
    error = refused.json()["error"]
    assert error["code"] == "snapshot_in_use"
    assert error["details"]["run_id"] == "run-1"
    assert "run-1" in error["message"]
    assert Path(config.SNAPSHOTS / snap["id"]).is_dir()


def test_the_snapshot_page_shows_the_rollback_and_delete_text_before_a_change():
    page = (config.WEB / "site" / "site.js").read_text(encoding="utf-8")
    assert "B.snapshotRollbackPrompt" in page
    assert "Runs made after this snapshot stay on disk and in Runs, but they stop being the current lineage." in page
    assert "The current weights are saved as a new before-rollback snapshot first." in page
    assert "B.snapshotDeletePrompt" in page
    assert "This removes only its folder at" in page
    assert "Model weights, runs, checkpoints and the other snapshots stay." in page
    assert "data-delete-snapshot" in page and "delete refused" in page


def test_the_serving_interpreter_prefers_the_venv_that_has_fastembed(monkeypatch):
    chosen = config.PROJECT.parent / f"{config.PROJECT.name}-s1-venv" / "Scripts" / "python.exe"
    if not chosen.is_file():
        pytest.skip("the S1 venv is not on this machine")
    monkeypatch.setattr(site_llamacpp, "_PYTHON", None)
    original = site_llamacpp._can_import
    monkeypatch.setattr(site_llamacpp, "_can_import", lambda path: path == chosen)
    assert Path(site_llamacpp.python_exe()) == chosen
    captured = {}
    monkeypatch.setattr(site_llamacpp, "_can_import", original)

    def fake_run(command, **kwargs):
        captured["command"] = command
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(site_llamacpp.subprocess, "run", fake_run)
    assert site_llamacpp._can_import(chosen) is False
    assert "import fastembed" in captured["command"][-1]


def test_eval_defaults_names_the_fixed_set_size_and_the_gguf_fixed_limit(client):
    defaults = client.get("/api/v2/eval/defaults").json()
    assert defaults["fixed"]["items"] == 300
    assert defaults["fixed"]["path"].endswith("fixed_v2.jsonl")
    page = (config.WEB / "site" / "pages.js").read_text(encoding="utf-8")
    assert "fixed set:" in page and "fixed set has" in page


def test_plain_events_stops_a_stream_that_never_sends_a_token_in_under_three_seconds():
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    done = threading.Event()

    def serve() -> None:
        conn, _ = listener.accept()
        try:
            conn.recv(65536)
            conn.sendall(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                b"X-Bubba-Memory: {\"used\": [{\"id\": \"rec_marker\", \"kind\": \"semantic\"}]}\r\n"
                b"Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
            )
            done.wait(6)
        finally:
            conn.close()
            listener.close()

    threading.Thread(target=serve, daemon=True).start()
    stop = threading.Event()
    timer = threading.Timer(0.4, stop.set)
    timer.start()
    started = time.monotonic()
    events = list(site_api._plain_events(
        [{"role": "user", "content": "never answer"}],
        {"running": True, "engine": "llamacpp", "model_id": "m1", "port": port},
        max_tokens=8,
        temperature=0.0,
        stop=stop,
    ))
    elapsed = time.monotonic() - started
    done.set()
    timer.cancel()
    assert events and events[0][0] == "memory"
    assert events[0][1]["used"][0]["id"] == "rec_marker"
    assert events[-1][0] == "stopped"
    assert elapsed < 3.0, f"stop took {elapsed:.2f}s"
