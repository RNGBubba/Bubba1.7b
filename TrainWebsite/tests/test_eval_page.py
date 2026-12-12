"""The Eval page: defaults, command preview, the card lock and the dashboard."""

from __future__ import annotations

import json
import os
import time

import pytest
from app import config, evalpage, main
from fastapi.testclient import TestClient


@pytest.fixture()
def runs(tmp_path, monkeypatch):
    folder = tmp_path / "runs"
    folder.mkdir()
    monkeypatch.setattr(config, "RUNS", folder)
    return folder


@pytest.fixture()
def evalscope_root(tmp_path, monkeypatch):
    folder = tmp_path / "evalscope"
    (folder / "reports").mkdir(parents=True)
    monkeypatch.setattr(config, "EVALSCOPE", folder)
    return folder


@pytest.fixture()
def client(runs, evalscope_root):
    return TestClient(main.app)


def test_defaults_come_from_the_script():
    """The form must not drift from the script it runs."""

    bench = evalpage._bench_module()
    values = evalpage.defaults()["our"]
    assert values["datasets"] == bench.DEFAULT_DATASETS
    assert values["limit"] == bench.DEFAULT_LIMIT
    assert values["ctx"] == bench.DEFAULT_CTX
    assert values["dataset_args"] == bench.DEFAULT_DATASET_ARGS


def test_preview_names_the_command_and_the_files(evalscope_root):
    plan = evalpage.preview(
        {
            "kind": "our",
            "stage": "before",
            "model": "bubba-7b-a1b",
            "datasets": "humaneval,gsm8k",
            "limit": 50,
            "label": "before mix-v2",
            "engine": "pytorch",
            "ctx": 4096,
            "batch_size": 1,
        }
    )
    assert "evalscope_bench.py" in plan["command"]
    assert "--limit 50" in plan["command"]
    assert "--label" in plan["command"]
    assert plan["outputs"]["files"] == ["scores.json", "summary.md"]
    assert plan["outputs"]["folder"].startswith(str(evalscope_root))
    assert "8011" in " ".join(plan["notes"])


def test_evalscope_preview_writes_a_named_folder(evalscope_root):
    plan = evalpage.preview(
        {
            "kind": "evalscope",
            "datasets": "humaneval",
            "subsets": "",
            "limit": 20,
            "model": "bubba-7b-a1b",
            "engine": "pytorch",
            "output": "site-run",
        }
    )
    assert plan["outputs"]["folder"] == str(evalscope_root / "reports" / "site-run")
    assert "evalscope.exe" in plan["command"]
    assert "--work-dir" in plan["command"]


def test_a_busy_card_is_refused_with_the_run_name(runs):
    (runs / ".active.lock").write_text(
        json.dumps({"run_id": "20261211-1716", "pid": os.getpid(), "kind": "training"}),
        encoding="utf-8",
    )
    availability = evalpage.manager.availability()
    assert availability["available"] is False
    assert "20261211-1716" in availability["reason"]
    assert "needs the whole card" in availability["reason"]


def test_start_refuses_while_training_holds_the_card(runs, evalscope_root):
    (runs / ".active.lock").write_text(
        json.dumps({"run_id": "20261211-1716", "pid": os.getpid(), "kind": "training"}),
        encoding="utf-8",
    )
    with pytest.raises(Exception) as caught:
        evalpage.manager.start({"kind": "our", "datasets": "humaneval", "limit": 1})
    assert "20261211-1716" in str(caught.value)


def test_a_stale_lock_is_cleared(runs):
    (runs / ".active.lock").write_text(
        json.dumps({"run_id": "gone", "pid": 999_999, "kind": "training"}), encoding="utf-8"
    )
    assert evalpage.card_holder() == {}
    assert evalpage.manager.availability()["available"] is True


def test_progress_reads_rows_and_the_dataset():
    log = (
        "Running[eval]:   0%|          | 0/1 [00:00<?, ?benchmark/s]\n"
        "Evaluating[humaneval]:  28%|██▊       | 14/50 [04:38<12:06, 20.19s/it]\n"
    )
    progress = evalpage.progress_from_log(log)
    assert progress["dataset"] == "humaneval"
    assert progress["done"] == 14
    assert progress["total"] == 50


def test_status_with_no_job_says_so(runs, evalscope_root):
    payload = evalpage.manager.status()
    assert payload["job"] is None
    assert payload["running"] is False


def test_dashboard_status_when_stopped():
    payload = evalpage.dashboard.status()
    assert payload["port"] == evalpage.DASHBOARD_PORT
    assert payload["url"].startswith("http://127.0.0.1:")


def test_the_page_route_serves_the_rebuilt_page(client):
    response = client.get("/eval")
    assert response.status_code == 200
    # The old eval.html is retired from the route.  The rebuilt shell is the
    # page contract now; its content is built by site.js/pages.js.
    assert "BubbaAI" in response.text
    assert "site.js" in response.text
    assert 'href="/"' in response.text
    assert "Our eval" not in response.text


def test_defaults_route_returns_both_forms(client):
    payload = client.get("/api/eval/defaults").json()
    assert set(payload["defaults"]) >= {"our", "evalscope", "dashboard"}
    assert "availability" in payload


def test_preview_route_needs_no_mutation_header(client):
    response = client.post("/api/eval/preview", json={"kind": "our", "datasets": "humaneval"})
    assert response.status_code == 200
    assert "evalscope_bench.py" in response.json()["command"]


def test_start_route_refuses_without_the_ui_header(client):
    response = client.post("/api/eval/start", json={"kind": "our"})
    assert response.status_code == 403


def test_plotly_route_serves_the_local_copy(client):
    if not evalpage.plotly_file().is_file():
        pytest.skip("no local Plotly copy on this machine")
    response = client.get("/eval/plotly.min.js")
    assert response.status_code == 200
    assert "plotly" in response.text[:200].lower()


def test_a_dashboard_that_dies_on_start_is_reported_at_once(tmp_path, monkeypatch):
    """A child that exits before binding the port must not cost the 25 s wait."""

    data = tmp_path / "data"
    log = data / "eval" / "dashboard.log"
    log.parent.mkdir(parents=True)
    log.write_text(
        "starting the service\n"
        "UnicodeEncodeError: 'charmap' codec can't encode character '\U0001f310'\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "DATA", data)
    evalscope = tmp_path / "evalscope"
    exe = evalscope / ".venv" / "Scripts" / "evalscope.exe"
    exe.parent.mkdir(parents=True)
    exe.write_text("", encoding="utf-8")
    monkeypatch.setattr(config, "EVALSCOPE", evalscope)

    page = evalpage.Dashboard()
    monkeypatch.setattr(page, "_health", lambda: False)

    class Dead:
        pid = 4321

        def poll(self):
            return 1

    seen: dict[str, dict] = {}

    def fake_popen(argv, **kwargs):
        seen["env"] = kwargs.get("env") or {}
        seen["argv"] = argv
        return Dead()

    monkeypatch.setattr(evalpage.subprocess, "Popen", fake_popen)

    started = time.monotonic()
    result = page.start()
    elapsed = time.monotonic() - started

    assert result["ok"] is False
    assert result["exit_code"] == 1
    assert "UnicodeEncodeError" in result["message"]
    assert result["log_tail"].startswith("starting the service")
    assert elapsed < 5
    # The child must get the same UTF-8 env as an eval run, or it dies on print.
    assert seen["env"]["PYTHONIOENCODING"] == "utf-8"
    assert seen["env"]["PYTHONUTF8"] == "1"
    assert seen["env"]["PYTHONUNBUFFERED"] == "1"
