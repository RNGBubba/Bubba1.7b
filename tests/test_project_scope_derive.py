"""Tests for the one project rule: a turn's project is its tool root."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import pytest

from bubba.cognition.memory.api import open_memory
from bubba.cognition.project_scope import (
    NO_PROJECT_NOTICE,
    ProjectLog,
    derive_for_turn,
    derive_project,
    project_id_for_root,
)
from bubba.serving.memory import MemoryReader

TEMP_ROOT = Path("E:/BubbaAIv2-tmp")


@pytest.fixture()
def work() -> Path:
    TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="project_scope_", dir=str(TEMP_ROOT)))
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _folder(root: Path, name: str) -> Path:
    path = root / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def test_the_same_folder_gives_the_same_id(work: Path) -> None:
    folder = _folder(work, "alpha")
    first = derive_project(folder)
    second = derive_project(str(folder) + os.sep)
    assert first.project_id == second.project_id
    assert first.project_id is not None
    assert first.project_id.startswith("proj_")
    assert len(first.project_id) == len("proj_") + 16
    assert first.source == "tool_root"
    assert first.real_root


@pytest.mark.skipif(os.name != "nt", reason="Windows paths are case-insensitive")
def test_windows_case_does_not_split_one_folder(work: Path) -> None:
    folder = _folder(work, "Alpha")
    assert derive_project(folder).project_id == derive_project(
        Path(str(folder).upper())
    ).project_id


def test_two_folders_give_two_ids(work: Path) -> None:
    a = derive_project(_folder(work, "alpha"))
    b = derive_project(_folder(work, "beta"))
    assert a.project_id and b.project_id
    assert a.project_id != b.project_id
    assert project_id_for_root(a.real_root) == a.project_id


def test_nothing_to_derive_is_a_refusal(work: Path) -> None:
    assert derive_project(None).project_id is None
    assert derive_project("").project_id is None
    assert derive_project("relative-folder").project_id is None
    assert derive_project(work / "missing").project_id is None
    a_file = work / "a.txt"
    a_file.write_text("x", encoding="utf-8")
    assert derive_project(a_file).project_id is None
    two = derive_project([_folder(work, "alpha"), _folder(work, "beta")])
    assert two.project_id is None
    assert "more than one" in two.reason
    drive = Path("E:/") if os.name == "nt" else Path("/")
    assert derive_project(drive).project_id is None
    assert derive_project(drive).source == "none"


def test_an_override_is_the_one_escape_hatch(work: Path) -> None:
    folder = _folder(work, "alpha")
    turn = derive_project(folder, override="beta")
    assert turn.project_id == "beta"
    assert turn.source == "override"
    assert turn.real_root
    bad = derive_project(folder, override="Not A Project")
    assert bad.project_id is None
    assert bad.source == "override"
    assert "override" in bad.reason


def test_every_turn_is_one_log_line(work: Path) -> None:
    folder = _folder(work, "alpha")
    log = ProjectLog(work / "logs" / "derivations.jsonl")
    for index in range(1, 4):
        derive_for_turn(folder, turn=index, log=log, session="a")
    rows = log.read()
    assert [row["turn"] for row in rows] == [1, 2, 3]
    assert all(row["source"] == "tool_root" for row in rows)
    assert all(row["session"] == "a" for row in rows)
    assert all(row["project_id"] == rows[0]["project_id"] for row in rows)
    assert all(row["rule"] == "tool_root_v1" for row in rows)


def test_no_project_carries_a_notice(work: Path) -> None:
    turn = derive_project(work / "missing")
    assert turn.project_id is None
    assert "not read or written" in NO_PROJECT_NOTICE


def test_a_turn_never_sees_another_folders_records(work: Path) -> None:
    alpha = derive_project(_folder(work, "alpha"))
    beta = derive_project(_folder(work, "beta"))
    assert alpha.project_id and beta.project_id
    memory = work / "memory"
    fabric = open_memory(memory)
    try:
        a_rec = fabric.observe(
            "ALPHA-731 is the alpha launch code. It belongs to alpha only.",
            kind="semantic",
            project_id=alpha.project_id,
            confidence=0.9,
        )
        b_rec = fabric.observe(
            "BETA-942 is the beta launch code. It belongs to beta only.",
            kind="semantic",
            project_id=beta.project_id,
            confidence=0.9,
        )
        shared = fabric.observe(
            "Standing rule for every project: name the project in the answer.",
            kind="semantic",
            project_id="shared",
            confidence=0.9,
        )
    finally:
        fabric.close()

    reader_a = MemoryReader(memory, project_id=alpha.project_id, limit=8)
    reader_b = MemoryReader(memory, project_id=beta.project_id, limit=8)
    try:
        a_ids = {record.id for record in reader_a.search("alpha launch code", live_check=False)}
        b_ids = {record.id for record in reader_b.search("beta launch code", live_check=False)}
        a_on_beta = {
            record.id for record in reader_a.search("beta launch code", live_check=False)
        }
        b_on_alpha = {
            record.id for record in reader_b.search("alpha launch code", live_check=False)
        }
        a_shared = {
            record.id for record in reader_a.search("standing rule", live_check=False)
        }
        b_shared = {
            record.id for record in reader_b.search("standing rule", live_check=False)
        }
    finally:
        reader_a.close()
        reader_b.close()

    assert a_rec["record_id"] in a_ids
    assert b_rec["record_id"] not in a_ids
    assert b_rec["record_id"] in b_ids
    assert a_rec["record_id"] not in b_ids
    assert b_rec["record_id"] not in a_on_beta
    assert a_rec["record_id"] not in b_on_alpha
    assert shared["record_id"] in a_shared
    assert shared["record_id"] in b_shared


def test_an_override_reads_the_named_project(work: Path) -> None:
    alpha = derive_project(_folder(work, "alpha"))
    beta = derive_project(_folder(work, "beta"))
    memory = work / "memory"
    fabric = open_memory(memory)
    try:
        b_rec = fabric.observe(
            "BETA-942 is the beta launch code.",
            kind="semantic",
            project_id=beta.project_id,
            confidence=0.9,
        )
    finally:
        fabric.close()
    turn = derive_project(_folder(work, "alpha"), override=beta.project_id)
    reader = MemoryReader(memory, project_id=turn.project_id, limit=5)
    try:
        ids = {record.id for record in reader.search("beta launch code", live_check=False)}
    finally:
        reader.close()
    assert turn.source == "override"
    assert b_rec["record_id"] in ids
