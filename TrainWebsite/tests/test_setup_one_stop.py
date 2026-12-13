"""The one-stop installer: safe folders, model table, and missing-item flow."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

TRAINWEBSITE = Path(__file__).resolve().parents[1]
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))

import setup_one_stop as installer  # noqa: E402
import setup_shared  # noqa: E402
from app import setup_check  # noqa: E402


def _machine(tmp_path: Path, system: str = "Windows") -> installer.Machine:
    app = tmp_path / "TrainWebsite"
    app.mkdir(parents=True, exist_ok=True)
    return installer.Machine(system=system, project=tmp_path, app=app)


def test_windows_default_uses_the_drive_with_most_free_space(tmp_path, monkeypatch):
    machine = _machine(tmp_path)
    monkeypatch.setattr(installer, "_windows_drives", lambda: [Path("C:/"), Path("E:/")])
    defaults = installer.default_folders(machine)
    assert defaults["model"].startswith("C:")
    assert defaults["datasets"].startswith("C:")


def test_a_c_folder_is_accepted_like_any_other_drive(tmp_path):
    machine = _machine(tmp_path)
    assert installer._folder_problem(Path("C:/mine"), machine) is None


def test_model_table_reads_files_and_hub_sizes(tmp_path, monkeypatch):
    machine = _machine(tmp_path)
    base = tmp_path / "lfm3"
    base.mkdir()
    (base / "config.json").write_text("{}", encoding="utf-8")
    paths = {"model_roots": [str(tmp_path / "models")], "base_model": str(base), "gguf_root": str(base)}
    q4 = base / "LFM3-1.7B-Q4_K_M.gguf"
    with q4.open("wb") as handle:
        handle.truncate(1_100_000_000)
    q8 = base / "LFM3-1.7B-Q8_0.gguf"
    with q8.open("wb") as handle:
        handle.truncate(1_800_000_000)
    hub = {"siblings": [{"rfilename": "model.safetensors", "size": 3_475_000_000}]}
    rows = installer.model_rows(
        machine,
        paths,
        hub_fetch=lambda _repo: hub,
        card={"ok": True, "name": "Test card", "free_mib": 11_000},
    )
    names = [row["name"] for row in rows]
    assert "MrBubbaJ/Bubba1.7b" in names
    assert q4.name in names and q8.name in names
    assert any(row["name"] == "Q3_K_M" and not row["built"] for row in rows)
    q4_row = next(row for row in rows if row["name"] == q4.name)
    assert q4_row["size"] == 1_100_000_000
    assert q4_row["size_source"] == "measured file"
    assert q4_row["need"] > q4_row["size"]
    hub_row = next(row for row in rows if row["name"] == "MrBubbaJ/Bubba1.7b")
    assert hub_row["size"] == 3_475_000_000
    assert hub_row["size_source"] == "measured Hub"
    assert "No GGUF" in hub_row["detail"]


def test_the_model_check_requires_a_tokenizer_and_a_weight(tmp_path, monkeypatch):
    machine = _machine(tmp_path)
    base = tmp_path / "lfm3"
    base.mkdir()
    (base / "config.json").write_text("{}", encoding="utf-8")
    paths = {"base_model": str(base), "model_roots": [str(tmp_path / "models")]}
    monkeypatch.setattr(installer, "_card_memory", lambda _machine: {"ok": False, "detail": "no card"})
    monkeypatch.setattr(installer, "_port_free", lambda _port: (True, "free"))
    checks = installer.checks(machine, paths, port=8765)
    model = next(item for item in checks if item.key == "model")
    assert model.ok is False
    assert "tokenizer" in model.detail and "weight file" in model.detail


def test_linux_simulation_is_labelled_and_never_claims_a_run(capsys):
    code = installer.simulate_linux()
    text = capsys.readouterr().out
    assert code == 0
    assert "LINUX SIMULATION ONLY" in text
    assert "not a Linux run" in text
    assert "Detected Linux." in text
    assert "sudo apt-get install -y python3.12 python3.12-venv" in text
    assert "/usr/bin/python3.12" in text
    assert "SIMULATION: this command was not run" in text
    assert "would start on Linux" in text
    assert "no server was started" in text
    assert "No success was claimed" not in text
    assert "Missing: Memory store" in text
    assert "-m venv" in text
    assert "Hub GGUF" in text
    assert "5 GGUF file(s) are uploaded" in text
    assert "the temporary test files are on the host" in text


def test_simulated_card_install_says_it_needs_a_restart():
    machine = installer.Machine(system="Linux", simulated=True)
    check = installer.Check(
        "card", "NVIDIA card", True, "install driver", install=["sudo", "ubuntu-drivers", "autoinstall"],
        admin=True, reboot=True,
    )
    with pytest.raises(installer.SetupError, match="restart is required"):
        installer._run_install(machine, check, input_fn=lambda _prompt: "y")


def test_linux_missing_model_branch_shows_the_linux_download_command(tmp_path):
    machine = installer.Machine(system="Linux", simulated=True, project=tmp_path, app=tmp_path / "TrainWebsite")
    machine.sim_state.update({"venv": True, "packages": True, "torch": True, "card": True})
    checks = installer.checks(machine, {"base_model": str(tmp_path / "missing-model")}, port=8765)
    model = next(item for item in checks if item.key == "model")
    assert model.ok is False
    assert model.install and str(model.install[0]).endswith("hf")
    assert model.link and model.link.startswith("https://huggingface.co/")
    installer._run_install(machine, model, input_fn=lambda _prompt: "y")
    assert machine.sim_state["model"] is True


def test_linux_card_branch_offers_the_linux_driver_command(tmp_path):
    machine = installer.Machine(system="Linux", simulated=True, project=tmp_path, app=tmp_path / "TrainWebsite")
    machine.sim_state["card"] = False
    checks = installer.checks(machine, {"base_model": str(tmp_path / "missing")}, port=8765)
    card = next(item for item in checks if item.key == "card")
    assert card.ok is False
    assert card.install == ["sudo", "ubuntu-drivers", "autoinstall"]
    assert card.reboot is True


def test_a_missing_install_asks_once_and_stops_on_failure(tmp_path, monkeypatch):
    machine = _machine(tmp_path)
    missing = installer.Check(
        "packages", "Web packages", False, "missing", size="4.5 GB (estimate)",
        why="needed", install=["false"], link="https://example.test/",
    )
    monkeypatch.setattr(installer, "checks", lambda *_args, **_kwargs: [missing])
    monkeypatch.setattr(installer, "_run_install", lambda *_args, **_kwargs: (_ for _ in ()).throw(installer.SetupError("the install command exited with code 1. It did not succeed.")))
    seen: list[str] = []
    with pytest.raises(installer.SetupError, match="exited with code 1"):
        installer._fix_missing(
            machine,
            {},
            port=8765,
            input_fn=lambda prompt: "1" if "Choose" in prompt else "y",
            output=seen.append,
        )
    assert any("Missing: Web packages" in line for line in seen)
    assert any("4.5 GB" in line for line in seen)


def test_the_link_path_checks_the_url_and_continues_after_a_pass(tmp_path, monkeypatch):
    machine = _machine(tmp_path)
    states = iter(
        [
            [installer.Check("model", "Model files", False, "missing", size="3.5 GB", why="needed", install=["false"], link="https://example.test/model")],
            [installer.Check("model", "Model files", True, "present", size="3.5 GB", why="needed", install=["false"], link="https://example.test/model")],
            [],
        ]
    )
    monkeypatch.setattr(installer, "checks", lambda *_args, **_kwargs: next(states))
    monkeypatch.setattr(installer, "verified_url", lambda _url: (True, "HTTP 200"))
    seen: list[str] = []
    installer._fix_missing(
        machine,
        {},
        port=8765,
        input_fn=lambda prompt: "2" if "Choose" in prompt else ("n" if "browser" in prompt else ""),
        output=seen.append,
    )
    assert any("Vendor link checked: HTTP 200" in line for line in seen)
    assert any("https://example.test/model" in line for line in seen)
    assert any("Continuing from the next requirement" in line for line in seen)


def test_the_site_and_installer_use_one_check_list_and_model_table(tmp_path):
    assert list(setup_check.CHECK_ORDER) == list(setup_shared.CHECK_ORDER)
    base = tmp_path / "lfm3"
    base.mkdir()
    (base / "config.json").write_text("{}", encoding="utf-8")
    (base / "tokenizer.json").write_text("{}", encoding="utf-8")
    (base / "model.safetensors").write_text("weights", encoding="utf-8")
    q4 = base / "LFM3-1.7B-Q4_K_M.gguf"
    q4.write_bytes(b"q" * 2_000_000)
    site_options = setup_check.quant_options(base, tmp_path, [q4])
    installer_rows = setup_shared.model_rows(
        tmp_path,
        {"base_model": str(base), "gguf_root": str(base)},
        include_hub=False,
    )
    assert [(row["label"], row["bytes"]) for row in site_options if row["built"]] == [
        (row["label"], row["bytes"]) for row in installer_rows if row.get("built")
    ]


def test_the_second_run_menu_has_the_exact_words(tmp_path):
    machine = _machine(tmp_path)
    seen: list[str] = []
    code = installer.ready_menu(
        machine,
        {},
        input_fn=lambda _prompt: "3",
        output=seen.append,
        no_start=True,
    )
    assert code == 0
    text = "\n".join(seen)
    assert installer.MENU in text
    assert "Re-do the setup" in text
    assert "Start the website" in text
    assert "Quit" in text


def test_a_link_that_cannot_be_checked_is_not_printed(monkeypatch, tmp_path):
    check = installer.Check(
        "model", "Model files", False, "missing", size="3.5 GB", why="needed",
        install=["false"], link="https://example.test/not-here",
    )
    monkeypatch.setattr(installer, "verified_url", lambda _url: (False, "HTTP 404"))
    seen: list[str] = []
    installer._link_flow(check, lambda prompt: "", seen.append)
    text = "\n".join(seen)
    assert "could not verify" in text
    assert "https://example.test/not-here" not in text
