"""The Serve page against the real llama.cpp backend.

The tests call the same API the page calls: the engine and its flags come from
``configs/serving-llamacpp.json``, the site starts the backend's own CLI, and the
health body is the backend's own ``/health``.  A real start loads the model on
the card, so those tests need the GGUF, the llama-server build and a CUDA card;
without them they skip and say which part is missing.  The pure tests still run.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import psutil
import pytest
from fastapi.testclient import TestClient

from app import config, site_api, site_jobs, site_llamacpp
from app.main import app

HEADERS = {"X-TrainWebsite": "1"}
TEST_ROOT = Path("E:/BubbaAIv2-test-tmp/pytest-serve")
TEST_ROOT.mkdir(parents=True, exist_ok=True)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind(("127.0.0.1", int(port)))
        except OSError:
            return False
    return True


def _missing_reason() -> str:
    """Name the part that is missing, so a skip is not a mystery."""

    path = site_llamacpp.config_path()
    if not path.is_file():
        return f"no serving config at {path}"
    try:
        facts = site_llamacpp.facts()
    except Exception as exc:  # noqa: BLE001 - a broken config means skip, not fail
        return f"the serving config at {path} cannot be read: {type(exc).__name__}"
    if not facts.get("ready"):
        issues = "; ".join(facts.get("issues") or []) or "the config is not ready"
        return f"the serving config at {path} is not ready: {issues}"
    if not facts.get("exe_exists"):
        return f"no llama-server at {facts.get('exe') or path}"
    if not facts.get("gguf_exists"):
        return f"no GGUF at {facts.get('gguf') or path}"
    if not shutil.which("nvidia-smi"):
        return "no NVIDIA card (nvidia-smi not found)"
    return ""


_SKIP_REASON = _missing_reason()


@pytest.fixture()
def serve_env(monkeypatch):
    root = Path(tempfile.mkdtemp(prefix="serve-", dir=TEST_ROOT))
    (TEST_ROOT / "temp").mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("BUBBA_SITE_DATA", str(root / "site"))
    monkeypatch.setenv("TMP", str(TEST_ROOT / "temp"))
    monkeypatch.setenv("TEMP", str(TEST_ROOT / "temp"))
    monkeypatch.delenv("BUBBA_SITE_STANDIN", raising=False)
    monkeypatch.delenv("BUBBA_SITE_SERVING_CONFIG", raising=False)
    config.RUNS = root / "runs"
    config.RUNS.mkdir()
    config.MODEL_ROOTS = [root / "models"]
    config.MODEL_ROOTS[0].mkdir()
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
    yield root
    shutil.rmtree(root, ignore_errors=True)


def _wait(api: TestClient, wanted, *, timeout: float = 180.0) -> dict:
    deadline = time.monotonic() + timeout
    last: dict = {}
    while time.monotonic() < deadline:
        last = api.get("/api/v2/serve/status").json()
        if wanted(last):
            return last
        if last.get("state") == "failed":
            raise AssertionError(f"the server failed: {last.get('last_error')}")
        time.sleep(0.5)
    raise AssertionError(f"the server stayed in {last.get('state')}; wanted the next state")


@pytest.mark.cuda
@pytest.mark.slow
@pytest.mark.skipif(_SKIP_REASON != "", reason=_SKIP_REASON or "engine present")
def test_the_page_starts_and_stops_the_real_backend(serve_env):
    if site_llamacpp._state_file():
        pytest.skip("a llama-server from an earlier start is still recorded; stop it first")
    port = _free_port()
    llama_pid: int | None = None
    with TestClient(app) as api:
        try:
            started = api.post(
                "/api/v2/serve/start",
                headers=HEADERS,
                json={"engine": "llamacpp", "context": 4096, "port": port},
            )
            assert started.status_code == 202, started.text
            job = started.json()
            site_pid = job.get("pid")
            assert site_pid
            status = _wait(api, lambda row: (row.get("health") or {}).get("status") == "ok")

            # The state the page shows comes from the backend, not the config.
            assert status["running"] is True
            assert status["engine"] == "llamacpp"
            assert status["alias"] == "bubba"
            assert str(status["gguf"]).endswith(".gguf")
            assert status["context"] == 4096
            assert status["cache"] == {"k": "q8_0", "v": "q8_0"}
            assert isinstance(status["server_pid"], int) and status["server_pid"] > 0
            assert isinstance(status["server_port"], int) and status["server_port"] > 0
            assert status["port"] == port
            assert status["health_url"] == f"http://127.0.0.1:{port}/health"
            llama_pid = int(status["server_pid"])

            # /health is passed through unchanged: the site adds no field.
            with urllib.request.urlopen(status["health_url"], timeout=10) as reply:
                direct = json.loads(reply.read().decode("utf-8"))
            assert status["health"] == direct
            site_health = api.get("/api/v2/serve/health")
            assert site_health.status_code == 200
            assert site_health.json()["health"] == direct
            assert site_health.json()["status_code"] == 200

            # The exact command is the server's own record of its argv.
            assert status["command"] == direct["result"]["command_line"]
            assert status["command"] == " ".join(direct["result"]["command"])
            assert "-c 4096" in status["command"]
            assert "-ctk q8_0" in status["command"]
            assert "-ctv q8_0" in status["command"]
            assert "llama-server" in status["command"]

            # A second start is refused with a clear message.
            second = api.post(
                "/api/v2/serve/start",
                headers=HEADERS,
                json={"engine": "llamacpp", "context": 4096, "port": _free_port()},
            )
            assert second.status_code == 409
            refused = second.json()["error"]
            assert refused["code"] == "already_running"
            assert "already running" in refused["message"]
            assert str(site_pid) in refused["message"]

            # The backend refuses a second model on its own lock, with pid and port.
            cli = subprocess.run(
                [
                    site_llamacpp.python_exe(),
                    "-m",
                    "bubba.serving",
                    "--engine",
                    "llamacpp",
                    "--config",
                    str(site_llamacpp.config_path()),
                    "--port",
                    str(_free_port()),
                ],
                cwd=str(config.PROJECT),
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
                env={
                    **os.environ,
                    "TMP": str(TEST_ROOT / "temp"),
                    "TEMP": str(TEST_ROOT / "temp"),
                },
            )
            assert cli.returncode == 3, (cli.returncode, cli.stdout, cli.stderr)
            assert "already running" in cli.stderr
            assert str(llama_pid) in cli.stderr

            # The site's Chat page reaches the same model through this port.
            session = api.post(
                "/api/v2/chat/sessions", headers=HEADERS, json={"title": "real turn"}
            ).json()
            turn = api.post(
                f"/api/v2/chat/sessions/{session['id']}/messages",
                headers=HEADERS,
                json={
                    "content": "What is the capital of France? Answer in one sentence.",
                    "max_tokens": 48,
                },
            )
            assert turn.status_code in {200, 201}, turn.text
            answer = turn.json()["message"]["content"]
            assert "Paris" in answer, answer

            # A real stop: the backend's own cleanup stops llama-server.
            stopped = api.post("/api/v2/serve/stop", headers=HEADERS)
            assert stopped.status_code == 200, stopped.text
            result = stopped.json()
            assert result["state"] == "stopped", result
            assert result["forced"] is False, result
            assert result["leftover_stopped"] is None, result
            assert api.get("/api/v2/serve/status").json()["health"] is None

            deadline = time.monotonic() + 20
            while time.monotonic() < deadline and not _port_free(port):
                time.sleep(0.2)
            assert _port_free(port), "the proxy port is still open after stop"
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline and psutil.pid_exists(llama_pid):
                time.sleep(0.2)
            assert not psutil.pid_exists(llama_pid), "llama-server is still alive after stop"
            assert site_llamacpp._state_file() == {}, "the backend left its state file behind"
        finally:
            if site_api._serve_record():
                try:
                    api.post("/api/v2/serve/stop", headers=HEADERS)
                except Exception:  # noqa: BLE001 - cleanup must not hide the real failure
                    pass


def test_health_is_the_servers_body_unchanged(serve_env, monkeypatch):
    fingerprint = site_jobs._fingerprint(os.getpid())
    job = site_jobs.create(
        "serve",
        state="running",
        command=["the backend"],
        extra={"pid": os.getpid(), "pid_fingerprint": fingerprint},
    )
    site_api._save_serve(
        {
            "job_id": job["id"],
            "engine": "llamacpp",
            "model_id": "bubba",
            "context": 8192,
            "port": 8099,
            "gguf": "F:/bubba-cache/lfm3/model.gguf",
        }
    )
    fake = {
        "status": "ok",
        "engine": "llamacpp",
        "model": "bubba",
        "result": {
            "cache_type_k": "q8_0",
            "cache_type_v": "q8_0",
            "pid": 1234,
            "port": 4567,
            "command_line": "llama-server -c 8192",
            "context": 8192,
            "gguf": "F:/bubba-cache/lfm3/model.gguf",
            "alias": "bubba",
            "started_at": "2026-12-12T00:00:00Z",
            "load_seconds": 1.5,
        },
        "upstream": {"status": "ok", "some_field_the_site_does_not_know": [1, 2]},
    }
    monkeypatch.setattr(site_llamacpp, "proxy_health", lambda port: (fake, 200, None))
    with TestClient(app) as api:
        status = api.get("/api/v2/serve/status").json()
        assert status["health"] == fake
        assert set(status["health"]) == set(fake), "the site added or dropped a health field"
        assert status["cache"] == {"k": "q8_0", "v": "q8_0"}
        assert status["command"] == "llama-server -c 8192"
        health = api.get("/api/v2/serve/health").json()
        assert health["health"] == fake
        assert set(health["health"]) == set(fake)
        assert health["status_code"] == 200
    site_api._save_serve(None)


@pytest.mark.cuda
@pytest.mark.slow
@pytest.mark.skipif(_SKIP_REASON != "", reason=_SKIP_REASON or "engine present")
def test_a_failed_start_shows_the_last_error(serve_env, tmp_path):
    if site_llamacpp._state_file():
        pytest.skip("a llama-server from an earlier start is still recorded; stop it first")
    raw = json.loads(site_llamacpp.config_path().read_text(encoding="utf-8"))
    # A real executable that is not llama-server: it exits before /health.
    raw["exe"] = site_llamacpp.python_exe()
    broken = tmp_path / "serving-broken.json"
    broken.write_text(json.dumps(raw), encoding="utf-8")
    os.environ["BUBBA_SITE_SERVING_CONFIG"] = str(broken)
    try:
        with TestClient(app) as api:
            started = api.post(
                "/api/v2/serve/start",
                headers=HEADERS,
                json={"engine": "llamacpp", "context": 4096, "port": _free_port()},
            )
            assert started.status_code == 202, started.text
            status = _wait(api, lambda row: row.get("state") == "failed", timeout=90)
            assert status["running"] is False
            assert status["last_error"]
            assert "llama-server exited with" in status["last_error"]
            assert "Log tail" in status["last_error"]
            assert status["health"] is None
            logs = api.get("/api/v2/serve/logs?lines=60").json()
            assert "llama.cpp:" in logs["text"]
            assert logs["last_error"] == status["last_error"]
            assert api.get("/api/v2/serve/status").json()["running"] is False
    finally:
        os.environ.pop("BUBBA_SITE_SERVING_CONFIG", None)


@pytest.mark.cuda
@pytest.mark.slow
@pytest.mark.skipif(_SKIP_REASON != "", reason=_SKIP_REASON or "engine present")
@pytest.mark.cuda
@pytest.mark.slow
@pytest.mark.skipif(_SKIP_REASON != "", reason=_SKIP_REASON or "engine present")
def test_a_long_context_starts_and_warns(serve_env):
    """Above 32,768 the start is allowed and the page has a plain warning."""

    if site_llamacpp._state_file():
        pytest.skip("a llama-server from an earlier start is still recorded; stop it first")
    page = (config.WEB / "site" / "pages.js").read_text(encoding="utf-8")
    assert "warnAbove" in page
    assert "This context is above" in page and "It is allowed." in page
    port = _free_port()
    with TestClient(app) as api:
        try:
            started = api.post(
                "/api/v2/serve/start",
                headers=HEADERS,
                json={"engine": "llamacpp", "context": 40960, "port": port},
            )
            assert started.status_code == 202, started.text
            status = _wait(api, lambda row: (row.get("health") or {}).get("status") == "ok")
            assert status["context"] == 40960
            assert status["health"]["result"]["context"] == 40960
            warning = str(status.get("warning") or "")
            assert "40,960" in warning and "long context" in warning
        finally:
            if site_api._serve_record():
                try:
                    api.post("/api/v2/serve/stop", headers=HEADERS)
                except Exception:  # noqa: BLE001 - cleanup must not hide the real failure
                    pass


@pytest.mark.cuda
@pytest.mark.slow
@pytest.mark.skipif(_SKIP_REASON != "", reason=_SKIP_REASON or "engine present")
def test_context_bounds_are_the_engine_configs(serve_env):
    with TestClient(app) as api:
        low = api.post(
            "/api/v2/serve/start",
            headers=HEADERS,
            json={"engine": "llamacpp", "context": 2048, "port": _free_port()},
        )
        assert low.status_code == 400, low.text
        assert low.json()["error"]["code"] == "invalid_context"
        assert "4,096" in low.json()["error"]["message"]
        assert "2,048" in low.json()["error"]["message"]

        high = api.post(
            "/api/v2/serve/start",
            headers=HEADERS,
            json={"engine": "llamacpp", "context": 262145, "port": _free_port()},
        )
        assert high.status_code == 400, high.text
        assert "262,144" in high.json()["error"]["message"]

        warning = site_llamacpp.context_warnings(33000)
        assert warning and "33,000" in warning[0] and "long context" in warning[0]
        top = site_llamacpp.context_warnings(262144)
        assert top, "the top of the range must be allowed with a warning"
        engines = api.get("/api/v2/serve/engines").json()
        assert engines["llamacpp"]["min_context"] == 4096
        assert engines["llamacpp"]["max_context"] == 262144
        assert engines["llamacpp"]["warn_above"] == 32768
        assert engines["tool_calls"]["proved"] is True


def test_the_serve_page_reads_the_server_and_builds_no_flags():
    pages = (config.WEB / "site" / "pages.js").read_text(encoding="utf-8")
    serve = pages.split("// ---------------------------------------------------------------------- Chat")[0]
    assert "health.result" in serve
    assert "server.cache_type_k" in serve
    assert "server.cache_type_v" in serve
    assert "status.command" in serve
    assert "The exact command the server ran" in serve
    # A running server fills the form, so a reload cannot show a default that lies.
    assert "running && status.engine === 'pytorch'" in serve
    assert "(running && status.context)" in serve
    assert "status.cache_setting" in serve
    assert "engines.tool_calls" in serve and "Tool calls" not in serve
    assert 'type="checkbox" disabled' not in serve
    assert "status.vram" in serve and "not reported" in serve
    assert '"tools"' not in serve and "enable_thinking" not in serve
    for flag in ("-ctk", "-ctv", "--jinja", "-ngl", "llama-server.exe"):
        assert flag not in serve, flag
    # bf16 is the PyTorch choice; the llama.cpp page must never claim f16.
    assert '"f16"' not in serve and "'f16'" not in serve and ": f16" not in serve
    api_source = (config.ROOT / "app" / "site_api.py").read_text(encoding="utf-8")
    assert "site_llamacpp.command(" in api_source
    assert 'server.get("command_line")' in api_source
    assert "llama_cpp.server" not in api_source
    assert "app/llamacpp" not in api_source
