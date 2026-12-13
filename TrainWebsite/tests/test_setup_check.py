"""First-run checks without a card, a real model or the owner's live store."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import pytest

from app import setup_check


def _machine(tmp_path: Path) -> tuple[Path, Path, Path]:
    venv = tmp_path / ".venv" / "Scripts" / "python.exe"
    venv.parent.mkdir(parents=True, exist_ok=True)
    venv.write_text("stub python", encoding="utf-8")
    base = tmp_path / "base"
    base.mkdir(exist_ok=True)
    (base / "config.json").write_text("{}", encoding="utf-8")
    (base / "tokenizer.json").write_text("{}", encoding="utf-8")
    (base / "model.safetensors").write_text("weights", encoding="utf-8")
    (base / "LFM3-1.7B-Q4_K_M.gguf").write_bytes(b"q" * 2_000_000)
    store = tmp_path / "store" / "memory.sqlite3"
    store.parent.mkdir(exist_ok=True)
    connection = sqlite3.connect(store)
    connection.execute("PRAGMA user_version=4")
    connection.close()
    return venv, base, store


def _run(
    tmp_path: Path,
    *,
    cuda: bool = True,
    free: int | None = 100_000_000_000,
    paths: dict[str, str] | None = None,
    free_mib: int = 4096,
    total_mib: int = 8192,
    quant: str = "Q4_K_M",
    context: int = 8192,
    **overrides: object,
) -> dict[str, object]:
    venv, base, store = _machine(tmp_path)
    kwargs: dict[str, object] = {
        "root": tmp_path,
        "paths": paths or {"base_model": str(base)},
        "platform_name": "Windows",
        "python_version": (3, 15, 2),
        "site_python": venv,
        "site_prefix": tmp_path / ".venv",
        "site_base_prefix": tmp_path,
        "store_path": store,
        "port": 8765,
        "torch_probe": lambda _python: (
            {
                "ok": True,
                "detail": "NVIDIA test card; CUDA ready.",
                "action": "",
                "name": "Test card",
                "total_mib": total_mib,
                "free_mib": free_mib,
            }
            if cuda
            else {
                "ok": False,
                "detail": "PyTorch is installed, but it cannot see a CUDA card.",
                "action": "Install the CUDA build of PyTorch and update the NVIDIA driver.",
            }
        ),
        "quant_files": [base / "LFM3-1.7B-Q4_K_M.gguf"],
        "quant": quant,
        "context": context,
        "free_bytes": lambda _path: free if free is not None else 100_000_000_000,
        "port_probe": lambda _port: {"free": True, "detail": "Port 8765 is free.", "action": ""},
    }
    kwargs.update(overrides)
    return setup_check.diagnose(**kwargs)  # type: ignore[arg-type]


def test_a_ready_machine_passes_every_check_without_a_card(tmp_path) -> None:
    result = _run(tmp_path)
    assert result["ready"] is True
    assert result["first_failure"] is None
    assert [item["key"] for item in result["checks"]] == list(setup_check.CHECK_ORDER)
    assert all(item["ok"] for item in result["checks"])
    assert result["summary"] == "This PC is ready."


def test_a_bare_dot_venv_file_is_not_a_working_environment(tmp_path) -> None:
    venv, base, store = _machine(tmp_path)
    result = _run(
        tmp_path,
        paths={"base_model": str(base)},
        site_python=venv,
        site_prefix=tmp_path,
        site_base_prefix=tmp_path,
    )
    check = next(item for item in result["checks"] if item["key"] == "venv")
    assert check["ok"] is False
    assert "not running from a local virtual environment" in check["detail"]
    assert check["action"].strip()


def test_a_missing_base_folder_is_named_with_an_action(tmp_path) -> None:
    missing = tmp_path / "not-there"
    result = _run(tmp_path, paths={"base_model": str(missing)})
    assert result["ready"] is False
    first = result["first_failure"]
    assert first is not None and first["key"] == "base"
    assert str(missing) in first["detail"]
    assert first["action"].strip()
    assert "base_model" in first["action"]


def test_too_little_space_on_the_model_drive_stops_the_check(tmp_path) -> None:
    _venv, base, _store = _machine(tmp_path)
    result = _run(
        tmp_path,
        free=1_000,
        paths={"base_model": str(base)},
        free_bytes=lambda path: 100_000_000_000
        if Path(path).resolve() == tmp_path.resolve()
        else 1_000,
    )
    assert result["ready"] is False
    disk = next(item for item in result["checks"] if item["key"] == "disk_model")
    assert disk["ok"] is False
    assert "needed" in disk["detail"]
    assert disk["action"].strip()


def test_no_cuda_is_a_named_failure_not_a_blank_error(tmp_path) -> None:
    result = _run(tmp_path, cuda=False)
    assert result["ready"] is False
    torch = next(item for item in result["checks"] if item["key"] == "torch")
    assert torch["ok"] is False
    assert torch["detail"] == "PyTorch is installed, but it cannot see a CUDA card."
    assert "CUDA" in torch["action"]


def test_the_choice_is_saved_for_the_checks_and_the_next_run(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("BUBBA_SITE_DATA", str(tmp_path / "site"))
    _venv, base, _store = _machine(tmp_path)
    files = [base / "LFM3-1.7B-Q4_K_M.gguf"]
    saved = setup_check.select("Q4_K_M", 4096, base=base, project=tmp_path, options=setup_check.quant_options(base, tmp_path, files))
    assert saved["quant"] == "Q4_K_M"
    assert saved["context"] == 4096
    assert setup_check.site_store.settings()["setup"]["chosen"] is True
    assert setup_check.selection(base=base, project=tmp_path, options=setup_check.quant_options(base, tmp_path, files))["context"] == 4096


def test_a_small_card_passes_at_a_smaller_context(tmp_path) -> None:
    result = _run(tmp_path, total_mib=64, free_mib=32, context=4096)
    fit = next(item for item in result["checks"] if item["key"] == "fit")
    assert fit["ok"] is True
    assert "2,000,000" not in fit["detail"]
    assert "Fits" in fit["detail"]


def test_a_card_too_small_for_anything_fails_with_the_shortfall(tmp_path) -> None:
    result = _run(tmp_path, total_mib=1024, free_mib=1, context=4096)
    fit = next(item for item in result["checks"] if item["key"] == "fit")
    assert fit["ok"] is False
    assert "short by" in fit["detail"]
    assert "No built quant fits" in fit["action"]
    assert "Use a card with more free memory" in fit["action"]


def test_run_stops_at_the_first_missing_step(tmp_path) -> None:
    venv, base, store = _machine(tmp_path)
    result = setup_check.run(
        root=tmp_path,
        paths={"base_model": str(tmp_path / "missing-base")},
        platform_name="Windows",
        python_version=(3, 15, 2),
        site_python=venv,
        site_prefix=tmp_path / ".venv",
        site_base_prefix=tmp_path,
        store_path=store,
        port=8765,
        torch_probe=lambda _python: {"ok": True, "detail": "CUDA ready.", "action": "", "name": "Test card", "total_mib": 8192, "free_mib": 4096},
        quant_files=[base / "LFM3-1.7B-Q4_K_M.gguf"],
        quant="Q4_K_M",
        context=8192,
        free_bytes=lambda _path: 100_000_000_000,
        port_probe=lambda _port: {"free": True, "detail": "free", "action": ""},
    )
    assert result["ready"] is False
    assert result["stopped_at"] == "Base folder"
    assert result["steps"][-1]["key"] == "base"
    assert all(step["key"] != "model" for step in result["steps"])
    assert result["steps"][-1]["action"].strip()


def test_complete_writes_the_first_run_flag_only_when_ready(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("BUBBA_SITE_DATA", str(tmp_path / "site"))
    state = _run(tmp_path)
    assert state["ready"] is True
    assert setup_check.status(root=tmp_path, **{
        key: value for key, value in {
            "paths": {"base_model": str(tmp_path / "base")},
            "platform_name": "Windows",
            "python_version": (3, 15, 2),
            "site_python": tmp_path / ".venv" / "Scripts" / "python.exe",
            "site_prefix": tmp_path / ".venv",
            "site_base_prefix": tmp_path,
            "store_path": tmp_path / "store" / "memory.sqlite3",
            "port": 8765,
            "torch_probe": lambda _python: {"ok": True, "detail": "CUDA ready.", "action": "", "name": "Test card", "total_mib": 8192, "free_mib": 4096},
            "quant_files": [tmp_path / "base" / "LFM3-1.7B-Q4_K_M.gguf"],
            "quant": "Q4_K_M",
            "context": 8192,
            "free_bytes": lambda _path: 100_000_000_000,
            "port_probe": lambda _port: {"free": True, "detail": "free", "action": ""},
        }.items()
    })["first_run"] is True

    done = setup_check.complete(
        root=tmp_path,
        paths={"base_model": str(tmp_path / "base")},
        platform_name="Windows",
        python_version=(3, 15, 2),
        site_python=tmp_path / ".venv" / "Scripts" / "python.exe",
        site_prefix=tmp_path / ".venv",
        site_base_prefix=tmp_path,
        store_path=tmp_path / "store" / "memory.sqlite3",
        port=8765,
        torch_probe=lambda _python: {"ok": True, "detail": "CUDA ready.", "action": "", "name": "Test card", "total_mib": 8192, "free_mib": 4096},
        quant_files=[tmp_path / "base" / "LFM3-1.7B-Q4_K_M.gguf"],
        quant="Q4_K_M",
        context=8192,
        free_bytes=lambda _path: 100_000_000_000,
        port_probe=lambda _port: {"free": True, "detail": "free", "action": ""},
    )
    assert done["completed"] is True
    assert done["first_run"] is False
    marker = Path(os.environ["BUBBA_SITE_DATA"]) / "setup.json"
    assert marker.is_file()
    marker_payload = json.loads(marker.read_text(encoding="utf-8"))
    assert marker_payload["quant"] == "Q4_K_M"
    assert marker_payload["context"] == 8192


def test_a_failed_complete_is_refused_with_the_first_action(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("BUBBA_SITE_DATA", str(tmp_path / "site"))
    venv, _base, store = _machine(tmp_path)
    missing = tmp_path / "missing-base"
    with pytest.raises(Exception) as caught:
        setup_check.complete(
            root=tmp_path,
            paths={"base_model": str(missing)},
            platform_name="Windows",
            python_version=(3, 15, 2),
            site_python=venv,
            site_prefix=tmp_path / ".venv",
            site_base_prefix=tmp_path,
            store_path=store,
            port=8765,
            torch_probe=lambda _python: {"ok": True, "detail": "CUDA ready.", "action": "", "name": "Test card", "total_mib": 8192, "free_mib": 4096},
            quant_files=[tmp_path / "base" / "LFM3-1.7B-Q4_K_M.gguf"],
            quant="Q4_K_M",
            context=8192,
            free_bytes=lambda _path: 100_000_000_000,
            port_probe=lambda _port: {"free": True, "detail": "free", "action": ""},
        )
    assert "Setup is not ready" in str(caught.value)
    assert "base_model" in getattr(caught.value, "action", "")
