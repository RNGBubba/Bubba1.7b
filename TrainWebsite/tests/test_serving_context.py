"""Piece C1c: the context limit, its cost estimate and the token goal.

``subprocess.Popen`` is a fake, the port is free and ``/health`` says nothing, so
no model is loaded. The numbers are checked against the arithmetic the model's
own config gives: 36 layers, 2 KV heads x 128, bfloat16, so 36,864 bytes of
cache for every token.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

TRAINWEBSITE = Path(__file__).resolve().parent.parent
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))

from app import config, estimate, serving  # noqa: E402
from app.main import app  # noqa: E402

HEADERS = {"X-TrainWebsite": "1"}
# A 14 GB card with the real geometry and the small logits of the new path:
# 4k is easy, 100k fits, 256k does not.
CARD = 14_000_000_000
GEOMETRY = {
    "num_hidden_layers": 36,
    "num_attention_heads": 12,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "hidden_size": 1536,
    "intermediate_size": 8960,
    "vocab_size": 65536,
    "dtype": "bfloat16",
    # Our own cache class: the fp8 store is only offered for these models.
    "architectures": ["BubbaForCausalLM"],
    "max_position_embeddings": 262144,
}
PER_TOKEN = 2 * 36 * 256 * 2


class FakeProcess:
    def __init__(self, pid: int) -> None:
        self.pid = pid
        self.returncode: int | None = None

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        self.returncode = 0
        return 0


@pytest.fixture()
def site(tmp_path, monkeypatch):
    exports = tmp_path / "exports"
    out = tmp_path / "TrainWebsite" / "exports"
    folder = exports / "bubba-test"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps(GEOMETRY), encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"x" * 4096)
    (folder / "bubba_export.json").write_text(
        json.dumps({"parameters": 1_785_000_000}), encoding="utf-8"
    )
    out.mkdir(parents=True)

    monkeypatch.setattr(config, "PROJECT", tmp_path)
    monkeypatch.setattr(config, "ROOT", tmp_path / "TrainWebsite")
    monkeypatch.setattr(config, "MODEL_ROOTS", [exports])
    monkeypatch.setattr(config, "OUT_EXPORTS", out)
    monkeypatch.setattr(config, "DATA", tmp_path / "TrainWebsite" / "data")
    monkeypatch.setattr(config, "LOGS", tmp_path / "TrainWebsite" / "logs")
    monkeypatch.setattr(config, "TARGET_FILE", tmp_path / "configs" / "training-target.json")
    monkeypatch.setattr(serving, "STATE_PATH", config.DATA / "serving.json")
    monkeypatch.setattr(serving, "LOG_PATH", config.LOGS / "serving.log")
    monkeypatch.setattr(estimate, "card_bytes", lambda: CARD)
    config.DATA.mkdir(parents=True, exist_ok=True)
    config.LOGS.mkdir(parents=True, exist_ok=True)
    config.TARGET_FILE.parent.mkdir(parents=True, exist_ok=True)

    started: list[list[str]] = []
    processes: list[FakeProcess] = []
    listeners: dict[int, int] = {}

    def fake_popen(command, **kwargs):
        started.append(list(command))
        process = FakeProcess(5000 + len(processes))
        processes.append(process)
        listeners[process.pid] = int(command[command.index("--port") + 1])
        return process

    monkeypatch.setattr(serving.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(serving, "_port_free", lambda port: port not in listeners.values())
    monkeypatch.setattr(serving, "_probe", lambda port, path: None)
    monkeypatch.setattr(config, "kill_tree", lambda pid: listeners.pop(int(pid), None))
    monkeypatch.setattr(
        config,
        "pid_alive",
        lambda pid: any(p.pid == int(pid) and p.returncode is None for p in processes),
    )
    monkeypatch.setattr(
        serving, "_pid_is_our_server", lambda pid: any(p.pid == int(pid) for p in processes)
    )

    manager = serving.ServingManager()
    monkeypatch.setattr(serving, "manager", manager)
    client = TestClient(app)
    return {
        "manager": manager,
        "client": client,
        "folder": folder,
        "started": started,
        "model_id": "exports/bubba-test",
        "tmp": tmp_path,
    }


# ------------------------------------------------------------------ estimate
def test_estimate_route_counts_three_limits(site):
    client = site["client"]
    seen = {}
    for limit in (4096, 100_000, 262_144):
        response = client.get(
            "/api/serving/estimate", params={"folder": site["model_id"], "limit": limit}
        )
        assert response.status_code == 200, response.text
        body = response.json()
        seen[limit] = body
        assert body["cache"]["bytes"] == PER_TOKEN * limit
        assert body["cache"]["per_token"] == PER_TOKEN
        assert body["weights"]["bytes"] == 4096
        assert body["weights"]["measured"] is True
        assert body["card"]["bytes"] == CARD
        assert body["limit"] == limit
        assert body["window"] == 262_144

    # The cache grows with the limit, so the verdict gets worse.
    assert seen[4096]["verdict"] == "fits easily"
    assert seen[100_000]["verdict"] == "fits"
    assert seen[262_144]["verdict"] == "will not fit"
    assert seen[262_144]["headroom"]["over"] is True
    # The note names the largest limit the card holds, and 256k is offered.
    assert "largest limit that fits this card" in seen[100_000]["note"]
    assert "256k is offered" in seen[100_000]["note"]
    assert seen[100_000]["max_limit"] == 262_144
    assert seen[100_000]["fit_limit"] >= 100_000
    assert "36 layers" in seen[100_000]["formula"]
    assert "100,000" in seen[100_000]["formula"]


def test_estimate_route_refuses_more_than_the_window(site):
    response = site["client"].get(
        "/api/serving/estimate", params={"folder": site["model_id"], "limit": 1_048_576}
    )
    assert response.status_code == 400
    assert "too many" in response.json()["detail"]


def test_estimate_route_uses_the_saved_limit_when_none_is_given(site):
    site["manager"].start(site["model_id"], 8123, context_limit=32_768)
    body = site["client"].get("/api/serving/estimate", params={"folder": site["model_id"]}).json()
    assert body["limit"] == 32_768


# --------------------------------------------------------------------- start
def test_start_passes_the_limit_and_saves_it(site):
    response = site["client"].post(
        "/api/serving/start",
        headers=HEADERS,
        json={"folder": site["model_id"], "port": 8123, "context_limit": 65_536},
    )
    assert response.status_code == 200, response.text
    command = site["started"][-1]
    assert command[command.index("--max-model-len") + 1] == "65536"
    saved = json.loads((config.DATA / "serving.json").read_text(encoding="utf-8"))
    assert saved["context_limit"] == 65_536
    assert response.json()["status"]["context_limit"] == 65_536


def test_start_keeps_the_saved_limit_when_the_page_sends_none(site):
    site["manager"].start(site["model_id"], 8123, context_limit=131_072)
    site["manager"].stop()
    site["manager"].start(site["model_id"], 8123)
    command = site["started"][-1]
    assert command[command.index("--max-model-len") + 1] == "131072"


def test_start_refuses_a_limit_above_the_window(site):
    response = site["client"].post(
        "/api/serving/start",
        headers=HEADERS,
        json={"folder": site["model_id"], "port": 8123, "context_limit": 2_000_000},
    )
    assert response.status_code == 422  # the schema caps it before the route runs
    response = site["client"].post(
        "/api/serving/start",
        headers=HEADERS,
        json={"folder": site["model_id"], "port": 8123, "context_limit": 300_000},
    )
    assert response.status_code == 400
    # The reason names the largest limit the page offers, which is 256k.
    assert "too many" in response.json()["detail"]
    assert "largest context limit offered" in response.json()["detail"]


def test_start_allows_256k_and_saves_it_without_a_clamp(site):
    """Allow the setting, state the cost, warn, do not block."""

    response = site["client"].post(
        "/api/serving/start",
        headers=HEADERS,
        json={"folder": site["model_id"], "port": 8126, "context_limit": 262_144},
    )
    assert response.status_code == 200, response.text
    # What he asked for is what is saved and what the server is told.
    command = site["started"][-1]
    assert command[command.index("--max-model-len") + 1] == "262144"
    saved = json.loads((config.DATA / "serving.json").read_text(encoding="utf-8"))
    assert saved["context_limit"] == 262_144
    assert response.json()["status"]["context_limit"] == 262_144
    # The estimate at 256k still warns, with the cache number.
    body = (
        site["client"]
        .get("/api/serving/estimate", params={"folder": site["model_id"], "limit": 262_144})
        .json()
    )
    assert body["fits"] is False
    assert "this will not fit and start will fail" in body["warning"]


# --------------------------------------------------------------------- cache
def test_the_half_size_cache_halves_the_cache_line(site):
    client = site["client"]
    plain = client.get(
        "/api/serving/estimate",
        params={"folder": site["model_id"], "limit": 100_000, "cache": "bf16"},
    ).json()
    half = client.get(
        "/api/serving/estimate",
        params={"folder": site["model_id"], "limit": 100_000, "cache": "fp8"},
    ).json()

    assert plain["cache"]["bytes"] == PER_TOKEN * 100_000
    assert half["cache"]["bytes"] == PER_TOKEN * 100_000 // 2
    assert half["cache"]["store"] == "fp8"
    assert half["cache"]["bytes_per_value"] == 1
    assert half["total"]["bytes"] < plain["total"]["bytes"]
    assert half["headroom"]["bytes"] > plain["headroom"]["bytes"]
    # Everything but the cache is the same on both.
    assert half["weights"]["bytes"] == plain["weights"]["bytes"]
    assert half["activations"]["bytes"] == plain["activations"]["bytes"]
    assert "no longer exact" in half["cache"]["note"]


def test_an_unknown_cache_choice_falls_back_to_normal(site):
    body = (
        site["client"]
        .get(
            "/api/serving/estimate",
            params={"folder": site["model_id"], "limit": 8192, "cache": "nonsense"},
        )
        .json()
    )
    assert body["cache"]["store"] == "bf16"


def test_the_half_size_cache_is_saved_and_passed_to_the_server(site):
    response = site["client"].post(
        "/api/serving/start",
        headers=HEADERS,
        json={"folder": site["model_id"], "port": 8124, "cache": "fp8", "context_limit": 65_536},
    )
    assert response.status_code == 200, response.text
    command = site["started"][-1]
    assert command[command.index("--kv-cache") + 1] == "fp8"
    saved = json.loads((config.DATA / "serving.json").read_text(encoding="utf-8"))
    assert saved["cache_dtype"] == "fp8"
    assert response.json()["status"]["cache_dtype"] == "fp8"
    listed = site["client"].get("/api/serving/models").json()
    assert listed["cache_dtype"] == "fp8"
    assert listed["cache_modes"] == ["bf16", "fp8"]


def test_normal_cache_is_the_default_and_sends_no_flag(site):
    response = site["client"].post(
        "/api/serving/start",
        headers=HEADERS,
        json={"folder": site["model_id"], "port": 8125},
    )
    assert response.status_code == 200, response.text
    assert "--kv-cache" not in site["started"][-1]
    assert response.json()["status"]["cache_dtype"] == "bf16"


# ---------------------------------------------------------------------- goal
def _write_lineage(folder: Path, tokens: int) -> None:
    (folder / "lineage.json").write_text(
        json.dumps({"tokens_total": tokens, "step": 100, "run_id": "r1"}), encoding="utf-8"
    )


def test_saved_goal_changes_the_percent_on_the_model_card(site):
    _write_lineage(site["folder"], 420_000_000)
    before = site["client"].get("/api/serving/models").json()["models"][0]
    assert before["percent"] is None
    assert before["token_line"] == "1.785B params, 420M tokens, 100 steps, goal not set"

    response = site["client"].post(
        "/api/target", headers=HEADERS, json={"target_tokens": 1_000_000_000}
    )
    assert response.status_code == 200
    assert response.json()["target_tokens"] == 1_000_000_000

    after = site["client"].get("/api/serving/models").json()["models"][0]
    assert after["percent"] == 42.0
    assert after["percent_label"] == "42%"
    assert after["token_line"] == "1.785B params, 420M / 1B tokens, 100 steps, 42%"
    assert after["steps_total"] == 100
    assert after["goal_tokens"] == 1_000_000_000


def test_goal_zero_clears_it_everywhere(site):
    _write_lineage(site["folder"], 420_000_000)
    site["client"].post("/api/target", headers=HEADERS, json={"target_tokens": 1_000_000_000})
    site["client"].post("/api/target", headers=HEADERS, json={"target_tokens": 0})
    body = site["client"].get("/api/serving/models").json()
    assert body["target_tokens"] == 0
    assert body["models"][0]["percent"] is None
    assert body["models"][0]["token_line"].endswith("goal not set")


def test_goal_save_needs_the_console_header(site):
    response = site["client"].post("/api/target", json={"target_tokens": 5})
    assert response.status_code == 403


def test_goal_is_written_to_the_config_file(site):
    site["client"].post("/api/target", headers=HEADERS, json={"target_tokens": 22_000_000_000_000})
    payload = json.loads(config.TARGET_FILE.read_text(encoding="utf-8"))
    assert payload["target_tokens"] == 22_000_000_000_000
    assert config.target_tokens() == 22_000_000_000_000


# --------------------------------------------------------------- model cards
def test_model_card_line_has_the_exact_commas(site):
    _write_lineage(site["folder"], 4_200_000_000)
    site["client"].post("/api/target", headers=HEADERS, json={"target_tokens": 100_000_000_000})
    model = site["client"].get("/api/serving/models").json()["models"][0]
    assert model["token_line"] == "1.785B params, 4.2B / 100B tokens, 100 steps, 4%"
    assert model["local"] is True
    assert model["window"] == 262_144


def test_status_carries_the_token_line_for_the_chat_page(site):
    _write_lineage(site["folder"], 4_200_000_000)
    site["client"].post("/api/target", headers=HEADERS, json={"target_tokens": 100_000_000_000})
    site["manager"].start(site["model_id"], 8123, context_limit=100_000)
    status = site["manager"].status()
    assert status["token_line"] == "1.785B params, 4.2B / 100B tokens, 100 steps, 4%"
    assert status["context_limit"] == 100_000


# ------------------------------------------------------- new run model cards
def test_the_new_run_card_shows_the_same_tokens_and_steps_as_the_server(site):
    """One source of truth: both pages read the same lineage numbers."""

    _write_lineage(site["folder"], 4_200_000_000)
    site["client"].post("/api/target", headers=HEADERS, json={"target_tokens": 100_000_000_000})

    run_page = site["client"].get("/api/models").json()["items"][0]
    server_page = site["client"].get("/api/serving/models").json()["models"][0]

    assert run_page["folder"] == server_page["folder"]
    assert run_page["training"]["tokens_total"] == server_page["tokens_total"] == 4_200_000_000
    assert run_page["training"]["steps_total"] == server_page["steps_total"] == 100
    assert run_page["training"]["percent"] == server_page["percent"] == 4.2
    assert run_page["training"]["token_line"] == server_page["token_line"]


def test_a_model_with_no_lineage_shows_zero_tokens_and_zero_steps(site):
    run_page = site["client"].get("/api/models").json()["items"][0]
    training = run_page["training"]
    assert training["tokens_total"] == 0
    assert training["steps_total"] == 0
    assert training["token_line"] == "1.785B params, 0 tokens, 0 steps, goal not set"


# ------------------------------------------------- the 32k default (piece C2b)
def test_the_saved_state_and_the_page_default_are_both_32k(site):
    """Piece C2b: 32k is the default, and 256k is still the top of the slider."""

    # A model with a long window gets the owner's 32k; the page's own default
    # for a fresh open is 4096, the window the 7B was trained at.
    assert estimate.DEFAULT_LIMIT == 32_768
    html = (TRAINWEBSITE / "web" / "index.html").read_text(encoding="utf-8")
    assert 'id="srv-limit-num"' in html
    assert 'value="4096"' in html
    assert 'max="262144"' in html
    js = (TRAINWEBSITE / "web" / "app.js").read_text(encoding="utf-8")
    assert "const DEFAULT_LIMIT = 4096;" in js

    # No limit saved yet: the manager answers with the new default.
    body = site["client"].get("/api/serving/models").json()
    assert body["default_limit"] == 32_768
    assert body["context_limit"] == 32_768
    assert body["cache_dtype"] == "bf16"

    # A saved state that holds 32k is read back as 32k.
    config.write_json(serving.STATE_PATH, {"context_limit": 32_768, "cache_dtype": "bf16"})
    fresh = serving.ServingManager()
    assert fresh.models()["context_limit"] == 32_768

    # The owner's own file holds a real step, and the normal cache.
    real = TRAINWEBSITE / "data" / "serving.json"
    if real.is_file():
        saved = json.loads(real.read_text(encoding="utf-8"))
        assert saved.get("context_limit") in estimate.LIMITS
        assert saved.get("cache_dtype") == "bf16"
