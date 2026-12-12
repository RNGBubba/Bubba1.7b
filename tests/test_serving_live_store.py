"""Read the shipped memory store, with no code change, once it exists.

The store is another owner's data. This test copies the live ``store`` folder
to a temp root, points the shipped CLI at the copy with a temp config, and
never opens the owner's live database. The copy is the same file and the same
path shape, so the serving code needs no change; the memory package's guard
correctly refuses the live path from pytest.

The live store's BGE vectors need ``fastembed``; the project's Python 3.15 venv
cannot install its ONNX Runtime. When the 3.15 venv runs this test, it re-runs
this one test under the existing ``E:/BubbaAIv2-s1-venv`` (Python 3.12) and
fails if the S1 run does not pass. It never passes as a silent skip.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from serving_helpers import (
    chat,
    engine_present,
    get_json,
    pid_alive,
    port_free,
    require_free_card,
)

from bubba.serving.llamacpp import (
    DEFAULT_CONFIG,
    RUNTIME,
    LlamaCppConfig,
    LlamaServer,
    free_port,
    wait_for_proxy,
)

PROJECT = Path(__file__).resolve().parents[1]
TEMP_ROOT = Path("E:/BubbaAIv2-tmp")
EVIDENCE = TEMP_ROOT / "live_store_evidence.json"
S1_PYTHON = Path("E:/BubbaAIv2-s1-venv/Scripts/python.exe")
TEST_NAME = "test_the_shipped_store_is_read_when_it_appears"


@pytest.mark.cuda
@pytest.mark.slow
def test_the_shipped_store_is_read_when_it_appears() -> None:
    if not engine_present():
        pytest.skip("no llama-server, GGUF or CUDA")
    try:
        import fastembed  # noqa: F401
    except ImportError:
        if not S1_PYTHON.is_file():
            pytest.skip("the live BGE store needs fastembed; the S1 venv is absent")
        report_dir = Path(tempfile.mkdtemp(prefix="s1_live_", dir=str(TEMP_ROOT)))
        report = report_dir / "report.xml"
        try:
            result = subprocess.run(
                [
                    str(S1_PYTHON),
                    "-m",
                    "pytest",
                    f"{Path(__file__).resolve()}::{TEST_NAME}",
                    "-q",
                    "-rs",
                    "-p",
                    "no:cacheprovider",
                    "--junitxml",
                    str(report),
                ],
                cwd=str(PROJECT),
                text=True,
                capture_output=True,
                timeout=600,
            )
            output = result.stdout + result.stderr
            if result.returncode != 0:
                pytest.fail(f"the S1 live-store run did not pass:\n{output}", pytrace=False)
            try:
                root = ET.parse(report).getroot()
            except (OSError, ET.ParseError) as exc:
                pytest.fail(
                    f"the S1 live-store run wrote no readable report: {exc}\n{output}",
                    pytrace=False,
                )
            suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
            tests = sum(int(suite.get("tests") or 0) for suite in suites)
            bad = sum(
                int(suite.get("failures") or 0)
                + int(suite.get("errors") or 0)
                + int(suite.get("skipped") or 0)
                for suite in suites
            )
            if tests != 1 or bad:
                pytest.fail(
                    f"the S1 live-store run did not pass ({tests} test, {bad} not run):\n{output}",
                    pytrace=False,
                )
            return
        finally:
            shutil.rmtree(report_dir, ignore_errors=True)
    require_free_card()
    config = LlamaCppConfig.load(DEFAULT_CONFIG)
    if config.memory_root is None:
        pytest.skip("no memory_root in the shipped config")
    live_db = config.memory_root / "store" / "memory.sqlite3"
    if not live_db.is_file():
        pytest.skip("the live memory store is not written yet")
    port = free_port(config.host)
    log_dir = Path(tempfile.mkdtemp(prefix="serving_live_", dir=str(TEMP_ROOT)))
    log_path = log_dir / "cli.log"
    copy_root = log_dir / "memory"
    shutil.copytree(config.memory_root / "store", copy_root / "store")
    settings = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    settings["memory_root"] = str(copy_root)
    temp_config = log_dir / "serving-llamacpp.json"
    temp_config.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    env = os.environ.copy()
    env["TMP"] = str(TEMP_ROOT / "temp")
    env["TEMP"] = str(TEMP_ROOT / "temp")
    proc: subprocess.Popen | None = None
    child_pid = 0
    child_port = 0
    evidence: dict = {}
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "bubba.serving",
                "--engine",
                "llamacpp",
                "--config",
                str(temp_config),
                "--port",
                str(port),
                "--max-model-len",
                "4096",
            ],
            cwd=str(PROJECT),
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    base_url = f"http://{config.host}:{port}"
    try:
        wait_for_proxy(base_url, timeout=90)
        state = LlamaServer.current() or {}
        child_pid = int(state.get("pid") or 0)
        child_port = int(state.get("port") or 0)
        status, health = get_json(base_url, "/health")
        assert status == 200
        assert health["memory_available"] is True
        assert health["memory_reason"] == ""
        assert health["memory_db"] == str(copy_root / "store" / "memory.sqlite3")
        status, data = chat(
            base_url,
            "What is my project code name? Name the record id and its source.",
        )
        assert status == 200, data
        meta = data["bubba_memory"]
        print(json.dumps({"health": health, "meta": meta}, indent=2))
        assert meta["available"] is True, meta
        assert meta["error"] == "", meta
        assert meta["used"], meta
        assert meta["sourced"] is True, meta
        assert meta["block_chars"] <= meta["budget_chars"], meta
        evidence = {
            "store": str(live_db),
            "copy": str(copy_root / "store" / "memory.sqlite3"),
            "memory_db": health["memory_db"],
            "memory_available": health["memory_available"],
            "answer": data["choices"][0]["message"]["content"],
            "used": meta.get("used") or [],
            "left_out": meta.get("left_out"),
            "sourced": meta.get("sourced"),
            "block_chars": meta.get("block_chars"),
            "budget_chars": meta.get("budget_chars"),
            "child_pid": child_pid,
            "child_port": child_port,
        }
        EVIDENCE.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
        proc.terminate()
        proc.wait(timeout=20)
        deadline = time.time() + 15
        while time.time() < deadline and pid_alive(child_pid):
            time.sleep(0.2)
        assert child_pid and pid_alive(child_pid) is False
        assert port_free(config.host, child_port) is True
        evidence["child_alive_after_stop"] = False
        evidence["child_port_free_after_stop"] = True
        EVIDENCE.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
        if child_pid and pid_alive(child_pid):
            subprocess.run(
                ["taskkill", "/PID", str(child_pid), "/T", "/F"],
                check=False,
                capture_output=True,
                timeout=20,
            )
        state_path = RUNTIME / "server.json"
        if child_pid and (LlamaServer.current() or {}).get("pid") == child_pid:
            try:
                state_path.unlink()
            except OSError:
                pass
        shutil.rmtree(log_dir, ignore_errors=True)
    assert LlamaServer.current() is None
