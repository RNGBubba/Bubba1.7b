"""A folder the owner already has: scan, import in place, delete, space, paths.

The dataset page could only download from the Hub, so a 105 GB archive folder
could not be trained on at all. These tests hold the new path down: the folder
is never copied or moved, a run reads it where it is, a delete removes it (and
never a drive root), a download is refused before it fills the disk, and every
big folder is a setting the page can change.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

TRAINWEBSITE = Path(__file__).resolve().parent.parent
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))

from app import config, datasets, locations  # noqa: E402
from app.main import app  # noqa: E402
from trainer import data as trainer_data  # noqa: E402

client = TestClient(app)
HEADER = {"X-TrainWebsite": "1"}


@pytest.fixture()
def store(tmp_path, monkeypatch):
    """A private imports file, so a test never writes the real one."""

    monkeypatch.setattr(datasets, "IMPORTS_FILE", tmp_path / "imports.json")
    downloads = tmp_path / "downloads"
    downloads.mkdir()
    monkeypatch.setattr(config, "DATASETS", downloads)
    return tmp_path


def _jsonl_folder(root: Path, rows: int = 6) -> Path:
    folder = root / "MyDataset"
    folder.mkdir(parents=True)
    lines = [
        json.dumps({"instruction": f"question {i}", "output": f"answer {i}" * 5})
        for i in range(rows)
    ]
    (folder / "train.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return folder


def test_scan_reads_a_folder_without_writing_to_it(store):
    folder = _jsonl_folder(store)
    before = sorted(item.name for item in folder.iterdir())

    found = datasets.scan_folder(str(folder))

    assert found["ok"] is True
    assert found["files"] == 1
    assert found["format"] == "jsonl"
    assert found["rows"] == 6
    assert found["rows_exact"] is True
    assert found["bytes"] > 0
    assert "question 0" in found["preview"][0]
    assert sorted(item.name for item in folder.iterdir()) == before


def test_scan_explains_a_missing_folder(store):
    found = datasets.scan_folder(str(store / "nope"))
    assert found["ok"] is False
    assert "does not exist" in found["error"]


def test_scan_finds_nested_files_and_skips_the_cache(store):
    folder = store / "Archive"
    (folder / "data").mkdir(parents=True)
    (folder / "data" / "part.jsonl").write_text(
        json.dumps({"text": "hello there"}) + "\n", encoding="utf-8"
    )
    (folder / "_cache").mkdir()
    (folder / "_cache" / "blob.jsonl").write_text(
        json.dumps({"text": "cached copy"}) + "\n", encoding="utf-8"
    )

    found = datasets.scan_folder(str(folder))

    assert found["files"] == 1
    assert found["rows"] == 1


def test_import_keeps_the_folder_where_it_is(store):
    folder = _jsonl_folder(store)
    item = datasets.import_folder(str(folder))

    assert folder.is_dir()
    assert item["imported"] is True
    assert item["path"] == str(folder.resolve())
    assert item["rows"] == 6
    assert item["trainer_format"] == "auto"
    assert Path(str(store / "imports.json")).is_file()
    # Nothing was copied beside the folder.
    assert [entry.name for entry in folder.iterdir()] == ["train.jsonl"]


def test_import_twice_keeps_one_id(store):
    folder = _jsonl_folder(store)
    first = datasets.import_folder(str(folder))
    second = datasets.import_folder(str(folder))
    assert first["id"] == second["id"]
    assert len(datasets.installed()) == 1


def test_imported_folder_is_listed_and_usable_by_id(store):
    folder = _jsonl_folder(store)
    item = datasets.import_folder(str(folder))

    listed = [row for row in datasets.installed() if row["id"] == item["id"]]
    assert len(listed) == 1
    assert listed[0]["missing"] is False

    found = datasets.by_id(item["id"])
    assert found["rows"] == 6
    assert found["eval_rows"] >= 1
    assert datasets.dataset_root(item["id"]) == folder.resolve()


def test_import_refuses_a_folder_with_no_rows(store):
    folder = store / "Empty"
    folder.mkdir()
    (folder / "notes.txt").write_text("nothing to train on", encoding="utf-8")
    with pytest.raises(Exception) as caught:
        datasets.import_folder(str(folder))
    assert "No .parquet" in str(caught.value) or "No usable rows" in str(caught.value)


def test_trained_reader_reads_an_imported_folder_in_place(store):
    folder = _jsonl_folder(store)
    datasets.import_folder(str(folder))

    rows = list(trainer_data.iter_rows(folder))

    assert len(rows) == 6
    assert rows[0]["text"].startswith("question 0")
    assert rows[0]["messages"] is None


def test_trained_reader_reads_mixed_parquet_and_jsonl(tmp_path):
    folder = tmp_path / "Mixed"
    folder.mkdir()
    table = pa.table({"text": ["from parquet one", "from parquet two"]})
    pq.write_table(table, folder / "a.parquet")
    (folder / "b.jsonl").write_text(
        json.dumps({"messages": [{"role": "user", "content": "hi"}]}) + "\n",
        encoding="utf-8",
    )

    rows = list(trainer_data.iter_rows(folder))

    assert [row["text"] for row in rows] == ["from parquet one", "from parquet two", None]
    assert rows[2]["messages"] == [{"role": "user", "content": "hi"}]


def test_delete_removes_the_imported_folder_and_its_record(store):
    folder = _jsonl_folder(store)
    item = datasets.import_folder(str(folder))

    result = datasets.delete(item["id"])

    assert result["imported"] is True
    assert result["freed"] > 0
    assert not folder.exists()
    assert datasets.installed() == []
    with pytest.raises(HTTPException):
        datasets.by_id(item["id"])


def test_delete_refuses_a_drive_root_or_a_folder_that_holds_the_project(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets, "IMPORTS_FILE", tmp_path / "imports.json")
    monkeypatch.setattr(config, "PROJECT", tmp_path / "project")
    (tmp_path / "project").mkdir()
    root = Path(tmp_path.anchor or "/")
    with pytest.raises(Exception) as caught:
        datasets._refuse_unsafe_folder(root)
    assert "drive root" in str(caught.value)
    with pytest.raises(Exception) as caught:
        datasets._refuse_unsafe_folder(tmp_path)
    assert "holds" in str(caught.value)


def test_space_check_reports_fits_tight_and_short(monkeypatch):
    monkeypatch.setattr(datasets, "split_bytes", lambda repo, name, split: (10_000_000_000, 1_000))

    monkeypatch.setattr(config, "free_bytes", lambda path: 100_000_000_000)
    fits = datasets.space_check("org/data", None, "train", None, True)
    assert fits["fits"] is True and fits["tight"] is False

    monkeypatch.setattr(config, "free_bytes", lambda path: 10_500_000_000)
    tight = datasets.space_check("org/data", None, "train", None, True)
    assert tight["fits"] is True and tight["tight"] is True

    monkeypatch.setattr(config, "free_bytes", lambda path: 1_000_000_000)
    short = datasets.space_check("org/data", None, "train", None, True)
    assert short["fits"] is False
    text = datasets.shortfall_text(short)
    assert "Not enough space" in text and "GB" in text

    # A slice is never told it needs terabytes: a row is capped at 8 KB.
    monkeypatch.setattr(config, "free_bytes", lambda path: 100_000_000_000)
    monkeypatch.setattr(datasets, "split_bytes", lambda repo, name, split: (300_000_000_000, 2_000))
    slice_check = datasets.space_check("org/data", "default", "train", 10_000, False)
    assert slice_check["need"] < 500_000_000


def test_a_download_that_cannot_fit_is_refused_before_it_starts(monkeypatch):
    monkeypatch.setattr(
        datasets,
        "space_check",
        lambda *args, **kwargs: {
            "path": "X:/data",
            "drive": "X:",
            "free": 1_000_000_000,
            "need": 5_000_000_000,
            "leftover": -4_000_000_000,
            "fits": False,
            "tight": False,
            "source": "test",
        },
    )
    response = client.post(
        "/api/datasets/download",
        headers=HEADER,
        json={"repo": "org/data", "rows": 100},
    )
    assert response.status_code == 400
    assert "Not enough space" in response.json()["detail"]


def test_a_tight_download_needs_a_second_yes(monkeypatch):
    monkeypatch.setattr(
        datasets,
        "space_check",
        lambda *args, **kwargs: {
            "path": "X:/data",
            "drive": "X:",
            "free": 60_000_000_000,
            "need": 55_000_000_000,
            "leftover": 5_000_000_000,
            "fits": True,
            "tight": True,
            "source": "test",
        },
    )
    refused = client.post(
        "/api/datasets/download", headers=HEADER, json={"repo": "org/data", "rows": 100}
    )
    assert refused.status_code == 409
    assert "space_confirmed" in refused.json()["detail"]


def test_import_and_delete_through_the_api(store):
    folder = _jsonl_folder(store)
    scan = client.get("/api/datasets/scan", params={"path": str(folder)})
    assert scan.status_code == 200 and scan.json()["rows"] == 6

    imported = client.post(
        "/api/datasets/import", headers=HEADER, json={"path": str(folder), "name": "Mine"}
    )
    assert imported.status_code == 200
    dataset_id = imported.json()["id"]
    assert imported.json()["name"] == "Mine"

    listed = client.get("/api/datasets").json()["items"]
    assert any(row["id"] == dataset_id and row["imported"] for row in listed)

    removed = client.delete(f"/api/datasets/{dataset_id}", headers=HEADER)
    assert removed.status_code == 200
    assert removed.json()["imported"] is True
    assert not folder.exists()


def test_paths_api_lists_every_folder_and_saves_one(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PATHS_FILE", tmp_path / "configs" / "paths.json")
    wanted = tmp_path / "new-datasets"
    wanted.mkdir()

    before = client.get("/api/paths").json()
    assert {item["key"] for item in before["items"]} == set(config.PATHS_KEYS)
    for item in before["items"]:
        assert {"path", "exists", "free", "bytes", "error"} <= set(item)

    try:
        saved = client.post(
            "/api/paths", headers=HEADER, json={"key": "datasets_root", "path": str(wanted)}
        )
        assert saved.status_code == 200
        assert Path(saved.json()["path"]) == wanted
        assert config.DATASETS == wanted
        payload = json.loads((tmp_path / "configs" / "paths.json").read_text(encoding="utf-8"))
        # The file keeps forward slashes on every drive: it reads the same in a shell.
        assert payload["datasets_root"] == wanted.as_posix()
    finally:
        # The save changes the module globals as well as the file: put the real
        # folders back before the next test reads them.
        monkeypatch.undo()
        config.reload_paths()


def test_paths_refuses_a_file_and_a_folder_it_cannot_make(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PATHS_FILE", tmp_path / "paths.json")
    a_file = tmp_path / "file.txt"
    a_file.write_text("x", encoding="utf-8")
    refused = client.post(
        "/api/paths", headers=HEADER, json={"key": "gguf_root", "path": str(a_file)}
    )
    assert refused.status_code == 400
    assert "file" in refused.json()["detail"]


def test_a_missing_folder_says_so_and_does_not_break_the_page(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PATHS_FILE", tmp_path / "paths.json")
    monkeypatch.setattr(config, "SNAPSHOTS", tmp_path / "gone")
    entry = locations.entry("snapshots_root")
    assert entry["exists"] is False
    assert "missing" in entry["error"]
    assert entry["free"] >= 0
    status = client.get("/api/paths")
    assert status.status_code == 200


# ---------------------------------------------------------------- scan fidelity
from common import local_data  # noqa: E402


def test_a_json_array_counts_records_not_lines(tmp_path):
    folder = tmp_path / "JsonArray"
    folder.mkdir()
    records = [{"text": "one"}, {"text": "two"}, {"text": "three"}]
    (folder / "data.json").write_text(json.dumps(records, indent=2), encoding="utf-8")

    found = local_data.scan(folder)

    # A pretty-printed array has one field a line: a line count said 11 rows.
    assert found["rows"] == 3
    assert found["rows_exact"] is True
    assert len(list(local_data.iter_records(folder / "data.json"))) == 3


def test_a_csv_header_is_not_a_row(tmp_path):
    folder = tmp_path / "Csv"
    folder.mkdir()
    (folder / "data.csv").write_text("text,label\nhello,a\nworld,b\nyes,c\n", encoding="utf-8")

    found = local_data.scan(folder)

    assert found["rows"] == 3
    assert found["rows_exact"] is True


def test_a_broken_json_file_is_refused(tmp_path):
    folder = tmp_path / "Broken"
    folder.mkdir()
    (folder / "data.json").write_text("{not json", encoding="utf-8")

    found = datasets.scan_folder(str(folder))

    assert found["ok"] is False
    assert "No usable rows" in (found["error"] or "")
    with pytest.raises(HTTPException):
        datasets.import_folder(str(folder))


def test_a_json_file_over_the_cap_is_never_loaded(tmp_path, monkeypatch):
    folder = tmp_path / "Big"
    folder.mkdir()
    path = folder / "data.json"
    path.write_text(json.dumps([{"text": "x" * 50}]), encoding="utf-8")
    monkeypatch.setattr(local_data, "JSON_MAX_BYTES", 10)

    assert list(local_data.iter_records(path)) == []
    rows, exact, _read = local_data.count_rows(path)
    assert rows == 0 and exact is False


def test_a_junction_is_not_followed(tmp_path):
    folder = tmp_path / "Junction"
    folder.mkdir()
    (folder / "one.jsonl").write_text(json.dumps({"text": "hi"}) + "\n", encoding="utf-8")
    link = folder / "loop"
    made = __import__("subprocess").run(
        ["cmd", "/c", "mklink", "/J", str(link), str(folder)],
        capture_output=True,
        check=False,
    )
    if made.returncode != 0 or not link.exists():
        pytest.skip("this machine cannot make a junction")
    try:
        assert len(local_data.data_files(folder)) == 1
        assert local_data.scan(folder)["rows"] == 1
    finally:
        link.rmdir()


def test_space_check_names_a_missing_dataset_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATASETS", tmp_path / "gone")
    monkeypatch.setattr(datasets, "split_bytes", lambda repo, name, split: (1000, 10))
    check = datasets.space_check("org/data", None, "train", 100, False)
    assert check["missing"] is True
    assert "Pick one on the Folders list" in (check["error"] or "")
    assert "Pick one on the Folders list" in datasets.shortfall_text(check)


def test_shortfall_text_names_the_drive_once(monkeypatch):
    monkeypatch.setattr(config, "free_bytes", lambda path: 1_000)
    monkeypatch.setattr(datasets, "split_bytes", lambda repo, name, split: (10_000_000, 10))
    check = datasets.space_check("org/data", None, "train", None, True)
    assert "F::" not in datasets.shortfall_text(check)


def test_a_full_split_of_unknown_size_is_never_called_safe(monkeypatch):
    monkeypatch.setattr(datasets, "split_bytes", lambda repo, name, split: (None, None))
    monkeypatch.setattr(config, "free_bytes", lambda path: 1_000_000_000_000)
    check = datasets.space_check("org/data", None, "train", None, True)
    assert check["fits"] is True
    assert check["tight"] is True
    assert check["unknown"] is True


def test_a_slice_cannot_ask_for_more_rows_than_the_split(monkeypatch):
    monkeypatch.setattr(datasets, "split_bytes", lambda repo, name, split: (30_000_000, 1_000))
    monkeypatch.setattr(config, "free_bytes", lambda path: 100_000_000_000)
    small = datasets.space_check("org/data", None, "train", 1_000, False)
    big = datasets.space_check("org/data", None, "train", 90_000_000, False)
    assert small["need"] == big["need"]


def test_delete_refuses_while_a_run_uses_the_dataset(store, monkeypatch):
    folder = _jsonl_folder(store)
    item = datasets.import_folder(str(folder))
    from app import jobs

    monkeypatch.setattr(jobs.trainer, "dataset_in_use", lambda dataset_id: "20260101-000000-aaaa")
    with pytest.raises(HTTPException) as caught:
        datasets.delete(item["id"])
    assert caught.value.status_code == 409
    assert folder.is_dir()
