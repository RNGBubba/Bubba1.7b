"""Tests for the agentic memory trial harness and its CPU dry run."""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_agentic_memory_trial as trial  # noqa: E402

TEMP_ROOT = Path("E:/BubbaAIv2-tmp")


@pytest.fixture()
def work() -> Path:
    TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="agentic_trial_test_", dir=str(TEMP_ROOT)))
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_parse_action_reads_a_brace_inside_a_string() -> None:
    action, error = trial.parse_action(
        '{"action":"write","path":"app.py","content":"x { y }"}'
    )
    assert error is None
    assert action is not None
    assert action["content"] == "x { y }"


def test_parse_action_repairs_a_single_quote_escape() -> None:
    action, error = trial.parse_action(
        '{"action":"write","path":"a.py","content":"it\\\'s ok"}'
    )
    assert error is None
    assert action is not None
    assert action["content"] == "it's ok"


def test_parse_action_refuses_prose() -> None:
    action, error = trial.parse_action("I will write the file now.")
    assert action is None
    assert error


def test_a_no_project_memory_never_opens_the_store(work: Path) -> None:
    memory = trial.SessionMemory(work / "memory", None, "test")
    assert memory.reader is None
    assert memory.fabric is None
    result = memory.read("anything")
    assert result["records"] == []
    assert result["block"] is None
    assert not (work / "memory" / "store" / "memory.sqlite3").exists()
    assert memory.write("x", kind="semantic") is None
    memory.close()


def test_the_tools_refuse_outside_paths_and_shells(work: Path) -> None:
    tools = trial.TrialTools(work)
    assert tools.write("app.py", "print('ok')\n").startswith("wrote")
    with pytest.raises(trial.ToolError):
        tools.read("../secret.txt")
    with pytest.raises(trial.ToolError):
        tools.write("/abs/path.py", "x")
    with pytest.raises(trial.ToolError):
        tools.run(["cmd", "/c", "dir"])
    with pytest.raises(trial.ToolError):
        tools.run(["python", "-c", "print(1)"])
    with pytest.raises(trial.ToolError):
        tools.run(["echo", "x"])


def test_the_dry_run_has_both_sessions_and_cites_memory(work: Path) -> None:
    report = trial.run_stub(work)
    assert report["stub"] is True
    assert report["isolation"]["ok"] is True
    assert report["session_a"]["acceptance"]["passed"] is True
    assert report["session_a"]["self_tests"]["passed"] is True
    assert report["session_b"]["answer"]["scores"]["right"] is True
    assert report["session_b"]["answer"]["scores"]["used_memory"] is True
    assert report["session_b"]["answer"]["scores"]["fact_only_memory"] is True
    assert report["session_b"]["edit"]["acceptance"]["passed"] is True
    assert report["session_b"]["edit"]["self_tests"]["passed"] is True
    assert report["result"]["pass"] is True
    assert report["memory_only_fact"]["right"] is True
    assert report["memory_only_fact"]["cited_a_fact_record"] is True
    assert report["memory_only_fact"]["student_in_files"] is False
    assert isinstance(report["session_a"]["env_project_keys"], list)
    run_dir = Path(report["run_dir"])
    assert (run_dir / "report.json").is_file()
    summary = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "## What Session B answered" in summary
    assert "## Which memory records it used" in summary
