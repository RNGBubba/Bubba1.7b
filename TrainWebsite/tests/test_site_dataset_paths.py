"""The Train page takes a Hub dataset name or a folder, and says why not.

These tests do not download a real dataset. The live proof is in the vault note:
a 100-row TinyStories slice and a folder on C:.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi import HTTPException

TRAINWEBSITE = Path(__file__).resolve().parents[1]
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))

from app import datasets, site_api  # noqa: E402
from app.schemas import DatasetDownload  # noqa: E402


class FakeStream:
    def __init__(self, rows):
        self.rows = rows

    def __iter__(self):
        return iter(self.rows)


def test_format_check_accepts_a_text_column(monkeypatch):
    monkeypatch.setattr(
        datasets, "_load_streaming", lambda *args, **kwargs: FakeStream([{"text": "hello"}])
    )
    result = datasets.format_check("org/data")
    assert result["ok"] is True
    assert result["format"] == "text"
    assert result["field"] == "text"


def test_format_check_refuses_a_row_with_no_trainable_content(monkeypatch):
    monkeypatch.setattr(
        datasets, "_load_streaming", lambda *args, **kwargs: FakeStream([{"label": "nope"}])
    )
    with pytest.raises(HTTPException) as caught:
        datasets.format_check("org/data")
    assert caught.value.status_code == 400
    assert "text or messages" in caught.value.detail


def test_download_refuses_a_bad_format_before_the_queue(monkeypatch):
    check = {
        "path": "E:/data", "drive": "E:", "free": 100_000_000_000,
        "need": 1_000_000, "leftover": 99_999_000_000, "fits": True,
        "tight": False, "unknown": False, "missing": False, "error": None,
        "source": "test",
    }
    monkeypatch.setattr(datasets, "space_check", lambda *args, **kwargs: check)

    def refuse(*args, **kwargs):
        raise HTTPException(400, detail="No trainable row")

    monkeypatch.setattr(datasets, "format_check", refuse)
    with pytest.raises(HTTPException) as caught:
        datasets.start_download(
            DatasetDownload(repo="org/data", config="default", split="train", rows=10)
        )
    assert caught.value.status_code == 400
    assert "will not train" in caught.value.detail


def test_run_space_names_the_drive_and_the_shortfall():
    found = site_api._run_space({"weights_bytes": 1_000_000_000}, free_bytes=1)
    assert found is not None
    assert found["short_bytes"] > 0
    assert found["drive"]
    assert "GB" in found["message"]


def test_train_page_has_no_drive_placeholder_and_remembers_the_folder():
    source = (TRAINWEBSITE / "web" / "site" / "site.js").read_text(encoding="utf-8")
    assert "bubba.datasetFolder" in source
    assert "E:/Datasets" not in source
    assert "F:/" not in source
    assert "No sample dataset is shipped" in source
    assert "Format trains" in source


def test_page_clears_a_checked_name_or_folder_when_the_inputs_change():
    source = (TRAINWEBSITE / "web" / "site" / "site.js").read_text(encoding="utf-8")
    assert "B.$('#hf-repo').addEventListener('input', () => { hfResetChoices(); clearHf(); })" in source
    assert "B.$('#hf-rows').addEventListener('input', clearHf)" in source
    assert "B.$('#folder-path').addEventListener('input', clearFolder)" in source
    assert "space.error" in source
    assert "format_not_trainable" in (TRAINWEBSITE / "app" / "site_api.py").read_text(encoding="utf-8")


def test_hub_check_lists_every_config_and_split_and_defaults_as_before():
    source = (TRAINWEBSITE / "web" / "site" / "site.js").read_text(encoding="utf-8")
    assert "id=\"hf-config\"" in source
    assert "id=\"hf-split\"" in source
    assert "configs.map((item) =>" in source
    assert "hfConfig.value = configs[0].name" in source
    assert "item.name === 'train'" in source
    assert "Hub shards:" in source
    assert "Download will write" in source
    assert "hfChecked.config" in source
    assert "hfChecked.split" in source


class _Sibling:
    def __init__(self, name, size=100):
        self.rfilename = name
        self.size = size


class _Card:
    cardData = {"pretty_name": "Two configs"}
    gated = False


class _Files:
    def __init__(self, names):
        self.siblings = [_Sibling(name) for name in names]


class _Api:
    def dataset_info(self, repo, files_metadata=False, token=None):
        if files_metadata:
            return _Files(
                [
                    "en/train-00000.parquet",
                    "en/train-00001.parquet",
                    "en/test-00000.parquet",
                    "fr/train-00000.parquet",
                ]
            )
        return _Card()


def test_info_returns_every_config_with_shard_and_row_counts(monkeypatch):
    server = {
        "dataset_info": {
            "en": {
                "splits": {
                    "train": {"num_examples": 12_000, "num_bytes": 4096},
                    "test": {"num_examples": 500, "num_bytes": 512},
                }
            },
            "fr": {"splits": {"train": {"num_examples": 200, "num_bytes": 256}}},
        }
    }
    monkeypatch.setattr(datasets, "_server_info", lambda repo: server)
    monkeypatch.setattr(datasets, "_api", lambda: _Api())
    monkeypatch.setattr(datasets, "_INFO_CACHE", {})
    monkeypatch.setattr(datasets, "_FILES_CACHE", {})

    found = datasets.info("org/two-configs")

    assert [item["name"] for item in found["configs"]] == ["en", "fr"]
    english = found["configs"][0]["splits"]
    assert english[0]["name"] == "train"
    assert english[0]["rows"] == 12_000
    assert english[0]["shards"] == 2
    assert english[0]["write_shards"] == 3
    assert english[1]["shards"] == 1
    assert found["configs"][1]["splits"][0]["shards"] == 1
