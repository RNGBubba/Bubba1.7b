"""The no-model checks for the one-shot live project Chat proof."""

from __future__ import annotations

import argparse
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import prove_project_chat as proof  # noqa: E402


def test_the_proof_prints_the_same_saved_project_line_as_the_page() -> None:
    assert proof._saved_project_line("alpha") == "This turn ran as Project alpha + shared."
    assert proof._saved_project_line("shared") == "This turn ran as Project shared only."
    assert proof._saved_project_line(None) == "Project: unknown, saved before projects."


def test_the_proof_reads_store_counts_as_named_rows(tmp_path) -> None:
    """A plain sqlite connection must still give table_counts named rows."""

    database = tmp_path / "memory.sqlite3"
    connection = sqlite3.connect(database)
    for name in (
        "raw_blob", "memory_record", "record_revision", "session", "assertion",
        "contradiction", "graph_node", "graph_edge", "procedure", "evidence_pack",
        "pass_run", "vector_entry",
    ):
        connection.execute(f"CREATE TABLE {name} (id INTEGER)")
    connection.execute("INSERT INTO memory_record (id) VALUES (1)")
    connection.commit()
    connection.close()
    counts = proof._counts(database)
    assert counts["memory_record"] == 1
    assert counts["graph_node"] == 0


def test_the_proof_reads_the_done_event_and_the_saved_project() -> None:
    done, kinds = proof._sse_done(
        'event: memory\ndata: {"used":[{"id":"rec_a"}]}\n\n'
        'event: done\ndata: {"message":{"content":"ALPHA-731","project_id":"alpha"}}\n\n'
    )
    assert kinds == ["memory", "done"]
    assert done is not None
    assert done["message"]["project_id"] == "alpha"


def test_preflight_is_free_only_when_the_card_and_site_are_clear(monkeypatch) -> None:
    monkeypatch.setattr(proof, "_llama_processes", lambda: [])
    monkeypatch.setattr(proof, "_lease_from_file", lambda: {})
    monkeypatch.setattr(
        proof,
        "_get",
        lambda site, path, timeout=5.0: (
            {"lease": {}, "active_jobs": 0}
            if path.endswith("/health")
            else {"running": False, "state": None}
        ),
    )
    result = proof.preflight("http://127.0.0.1:8798")
    assert result["free"] is True
    assert result["reasons"] == []

    monkeypatch.setattr(
        proof,
        "_get",
        lambda site, path, timeout=5.0: (
            {"lease": {"holder": {"kind": "train", "id": "run-1"}}, "active_jobs": 1}
            if path.endswith("/health")
            else {"running": False, "state": None}
        ),
    )
    busy = proof.preflight("http://127.0.0.1:8798")
    assert busy["free"] is False
    assert any("lease" in reason.lower() for reason in busy["reasons"])


def test_preflight_refuses_a_llama_server_even_with_no_lease(monkeypatch) -> None:
    monkeypatch.setattr(proof, "_llama_processes", lambda: ["llama-server pid 42"])
    monkeypatch.setattr(proof, "_lease_from_file", lambda: {})
    monkeypatch.setattr(proof, "_get", lambda site, path, timeout=5.0: (
        {"lease": {}} if path.endswith("/health") else {"running": False, "state": None}
    ))
    result = proof.preflight("http://127.0.0.1:8798")
    assert result["free"] is False
    assert any("llama-server" in reason for reason in result["reasons"])


def test_the_proof_never_treats_an_unknown_saved_project_as_a_claim() -> None:
    assert proof._saved_project_line(None).startswith("Project: unknown")


def test_the_proof_waits_for_health_ok_not_loading(monkeypatch) -> None:
    monkeypatch.setattr(
        proof,
        "_get",
        lambda site, path, timeout=5.0: {
            "running": True,
            "state": "running",
            "health": {"status": "loading", "memory_available": False},
        },
    )
    with pytest.raises(RuntimeError, match="did not become ready"):
        proof._wait_serve("http://127.0.0.1:8798", timeout=0.01)


def test_the_parent_fails_cleanly_when_the_child_times_out(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(proof, "preflight", lambda site: {"free": True, "reasons": []})
    monkeypatch.setattr(proof, "STORE", tmp_path / "store")
    monkeypatch.setattr(proof, "_snapshot_store", lambda snapshot: snapshot.mkdir(parents=True))
    monkeypatch.setattr(proof, "verify", lambda snapshot, source: {"ok": True})
    monkeypatch.setattr(proof, "_counts", lambda path: {})
    monkeypatch.setattr(proof, "_active", lambda path: 0)
    monkeypatch.setattr(proof, "_restore", lambda snapshot: None)
    monkeypatch.setattr(proof, "_proof_rows", lambda ids: 0)
    monkeypatch.setattr(proof, "_cleanup_marker", lambda site, marker: {"marker": False})
    monkeypatch.setattr(proof, "_write_result", lambda result: None)
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("child", 900)

    monkeypatch.setattr(proof, "subprocess", argparse.Namespace(run=timeout))
    args = argparse.Namespace(site="http://127.0.0.1:8798")
    assert proof._parent(args) == 1


def test_the_proof_reads_the_gpu_layer_count_from_the_config() -> None:
    assert proof._gpu_layers() >= 1
