"""A merge export must accept a base model on any configured model folder.

The weights moved to ``F:\\BubbaAI-models`` and the exporter still refused a base
outside ``E:\\BubbaAI\\exports``, so every merge from the site failed with
"base model must live under ...". These tests hold the new rule: any folder
listed in ``configs/paths.json`` is a model folder.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

TRAINWEBSITE = Path(__file__).resolve().parent.parent
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))

from trainer import export  # noqa: E402


def _base(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model-00001-of-00001.safetensors").write_bytes(b"0")
    (folder / "config.json").write_text("{}", encoding="utf-8")
    return folder


def test_a_base_on_another_drive_is_accepted(tmp_path, monkeypatch):
    outside = _base(tmp_path / "F-drive" / "bubba-7b-a1b")
    file = tmp_path / "paths.json"
    file.write_text(json.dumps({"model_roots": [str(tmp_path / "F-drive")]}), encoding="utf-8")
    from common import paths as shared_paths

    monkeypatch.setattr(shared_paths, "PATHS_FILE", file)
    found = export.resolve_base_model({}, {"model_path": str(outside)})
    assert found == outside.resolve()


def test_a_base_outside_every_model_folder_is_refused(tmp_path, monkeypatch):
    stray = _base(tmp_path / "elsewhere" / "some-model")
    file = tmp_path / "paths.json"
    file.write_text(json.dumps({"model_roots": [str(tmp_path / "models")]}), encoding="utf-8")
    from common import paths as shared_paths

    monkeypatch.setattr(shared_paths, "PATHS_FILE", file)
    try:
        export.resolve_base_model({}, {"model_path": str(stray)})
    except export.ExportError as exc:
        assert "model folder" in str(exc)
    else:
        raise AssertionError("a base outside every model folder must be refused")


def test_a_run_under_the_moved_run_root_is_accepted(tmp_path, monkeypatch):
    runs = tmp_path / "moved" / "runs"
    run = runs / "proof-run"
    run.mkdir(parents=True)
    monkeypatch.setattr(export, "RUNS", runs.resolve())
    assert export.resolve_run_dir(str(run)) == run.resolve()


def test_the_old_exports_folder_still_works(tmp_path, monkeypatch):
    old = _base(tmp_path / "project" / "exports" / "bubba-old")
    file = tmp_path / "paths.json"
    file.write_text(json.dumps({"model_roots": [str(tmp_path / "models")]}), encoding="utf-8")
    from common import paths as shared_paths

    monkeypatch.setattr(shared_paths, "PATHS_FILE", file)
    monkeypatch.setattr(export, "PROJECT", tmp_path / "project")
    found = export.resolve_base_model({}, {"model_path": str(old)})
    assert found == old.resolve()
