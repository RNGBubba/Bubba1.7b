"""The trainer's folder reader must see the same file as the site.

``common/paths.py`` used to read ``TrainWebsite/configs/paths.json``, a file that
does not exist, so the token cache always fell back to a folder inside the
project while the real caches sat on the dataset drive. The file it reads is
checked here against the project folder, and the reader is checked on a file of
its own so no other test can change the answer.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

TRAINWEBSITE = Path(__file__).resolve().parent.parent
PROJECT = TRAINWEBSITE.parent
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))

from common import paths  # noqa: E402


def test_the_reader_uses_the_project_paths_file():
    assert paths.PATHS_FILE == PROJECT / "configs" / "paths.json"
    assert paths.PATHS_FILE.is_file(), "a checkout keeps configs/paths.json"


def test_every_big_folder_in_the_file_resolves_to_itself():
    payload = json.loads(paths.PATHS_FILE.read_text(encoding="utf-8"))
    for key in ("datasets_root", "snapshots_root", "gguf_root", "token_cache_root"):
        if key not in payload:
            continue
        assert paths.resolve(key) == Path(str(payload[key]))


def test_a_list_of_model_roots_answers_with_the_first_one():
    payload = json.loads(paths.PATHS_FILE.read_text(encoding="utf-8"))
    roots = payload.get("model_roots") or []
    if roots:
        assert paths.resolve("model_roots") == Path(str(roots[0]))


def test_a_paths_file_of_its_own_is_used(tmp_path, monkeypatch):
    wanted = tmp_path / "elsewhere" / "tokens"
    file = tmp_path / "paths.json"
    file.write_text(json.dumps({"token_cache_root": str(wanted)}), encoding="utf-8")
    monkeypatch.setattr(paths, "PATHS_FILE", file)
    assert paths.resolve("token_cache_root") == wanted


def test_a_relative_entry_is_read_from_the_project_folder(tmp_path, monkeypatch):
    file = tmp_path / "paths.json"
    file.write_text(json.dumps({"token_cache_root": "cache/tokens"}), encoding="utf-8")
    monkeypatch.setattr(paths, "PATHS_FILE", file)
    assert paths.resolve("token_cache_root") == paths.ROOT / "cache" / "tokens"


def test_a_missing_key_falls_back_inside_the_project(tmp_path, monkeypatch):
    file = tmp_path / "paths.json"
    file.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(paths, "PATHS_FILE", file)
    assert paths.resolve("gguf_root") == paths.ROOT / "cache" / "gguf"


def test_a_folder_call_takes_its_own_default(tmp_path, monkeypatch):
    file = tmp_path / "paths.json"
    file.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(paths, "PATHS_FILE", file)
    assert paths.folder("token_cache_root", "cache/mine") == paths.ROOT / "cache" / "mine"
