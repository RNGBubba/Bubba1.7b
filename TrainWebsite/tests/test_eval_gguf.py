"""The Eval page's GGUF transport: the same served model, and the record.

The page used to offer only the PyTorch registry.  These tests prove the
preview asks for llama.cpp, the GGUF file and engine are on the form, and the
result file carries the transport next to the score.  The real GGUF run is a
recorded command in the proof, not this unit test.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

import pytest

from app import config, site_api, site_jobs

PAGE = Path(__file__).resolve().parents[1] / "web" / "site" / "pages.js"
TEST_ROOT = Path("E:/BubbaAIv2-test-tmp/pytest-eval-gguf")
TEST_ROOT.mkdir(parents=True, exist_ok=True)
GGUF = "F:/bubba-cache/lfm3/LFM3-1.7B-F16.gguf"


@pytest.fixture()
def data(monkeypatch):
    root = Path(tempfile.mkdtemp(prefix="eval-gguf-", dir=TEST_ROOT))
    monkeypatch.setenv("BUBBA_SITE_DATA", str(root / "site"))
    yield root
    shutil.rmtree(root, ignore_errors=True)


def _server() -> dict:
    return {
        "running": True,
        "state": "running",
        "engine": "llamacpp",
        "model_id": "bubba",
        "port": 8090,
        "proxy_url": "http://127.0.0.1:8090",
        "gguf": GGUF,
        "context": 8192,
    }


def _facts() -> dict:
    return {
        "engine": "llamacpp",
        "ready": True,
        "gguf": GGUF,
        "gguf_exists": True,
        "alias": "bubba",
        "model_name": "Bubba 1.7B",
    }


def test_the_gguf_transport_is_first_class_on_the_form(data, monkeypatch) -> None:
    monkeypatch.setattr(site_api, "serve_status", _server)
    monkeypatch.setattr(site_api.site_llamacpp, "facts", _facts)
    defaults = site_api.eval_defaults()
    assert defaults["transport"] == "llamacpp"
    assert defaults["gguf_model"]["gguf"] == GGUF
    assert defaults["transports"][0]["id"] == "llamacpp"
    assert defaults["models"] == site_api._model_list()
    plan = site_api.eval_preview(
        {"transport": "llamacpp", "model_id": "bubba", "suite": "fixed", "limit": 1}
    )
    assert plan["transport"] == "llamacpp"
    assert plan["transport_label"] == "llama.cpp (GGUF)"
    assert plan["gguf"] == GGUF
    assert plan["model_ready"] is True
    assert plan["same_model"] is True
    assert plan["can_start"] is True


def test_the_gguf_transport_refuses_a_pytorch_server(data, monkeypatch) -> None:
    server = _server()
    server["engine"] = "pytorch"
    server["model_id"] = "m1"
    monkeypatch.setattr(site_api, "serve_status", lambda: server)
    monkeypatch.setattr(site_api.site_llamacpp, "facts", _facts)
    plan = site_api.eval_preview(
        {"transport": "llamacpp", "model_id": "bubba", "suite": "fixed", "limit": 1}
    )
    assert plan["can_start"] is False
    assert "not llama.cpp" in " ".join(plan["blocking"])


def test_the_job_view_carries_its_config_and_the_page_reads_the_result(data) -> None:
    job = site_jobs.create(
        "eval",
        config_payload={"transport": "llamacpp", "suite": "fixed", "limit": 1},
        command=["python", "-c", "pass"],
        state="running",
    )
    view = site_api._eval_view(job)
    assert view["config"]["transport"] == "llamacpp"
    assert view["config"]["suite"] == "fixed"
    source = PAGE.read_text(encoding="utf-8")
    assert 'id="eval-transport"' in source
    assert "transport: B.$('#eval-transport').value" in source
    assert "B.evalTransport = event.target.value" in source
    assert "job.config" in source
    assert "job.result.score" in source


def test_an_eval_that_exits_zero_with_a_report_is_finished(data) -> None:
    job = site_jobs.create(
        "eval",
        config_payload={"transport": "llamacpp", "suite": "fixed", "limit": 1},
        command=["python", "-c", "pass"],
        state="running",
    )
    folder = Path(site_jobs.job_view(job)["folder"])
    (folder / "report.json").write_text(
        json.dumps({"score": 1, "total": 1}), encoding="utf-8"
    )
    finished = site_jobs._finish(job, 0, "")
    assert finished["state"] == "finished"
    assert finished["terminal"]["exit_code"] == 0


def test_the_result_file_has_the_score_and_the_transport(data, monkeypatch) -> None:
    job = site_jobs.create(
        "eval",
        config_payload={"transport": "llamacpp", "limit": 1},
        command=["python", "-c", "pass"],
        state="finished",
    )
    folder = Path(site_jobs.job_view(job)["folder"])
    report = folder / "report.json"
    report.write_text(
        json.dumps({"score": 1, "total": 1, "summary": "score 1/1"}),
        encoding="utf-8",
    )
    site_api._eval_finalize(str(job["id"]), folder, report, "llamacpp", "bubba", GGUF)
    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    assert result["transport"] == "llamacpp"
    assert result["model_id"] == "bubba"
    assert result["gguf"] == GGUF
    assert result["score"] == 1
    assert result["total"] == 1
    assert result["report"] == str(report)
