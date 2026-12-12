"""Prove project isolation end to end on the migrated live store, then restore it.

The proof writes alpha, beta and shared records, a graph, facts and procedures
to the live store. It answers one alpha question with the CPU model, then puts
the verified whole-store snapshot back. No model is put on the card.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from _bootstrap import ROOT as _ROOT  # noqa: E402,F401

from backup_memory import verify  # noqa: E402
from bubba.config import ProjectPaths  # noqa: E402
from bubba.cognition.memory.api import MemoryFabric  # noqa: E402
from bubba.cognition.memory.config import DEFAULT_PROJECT, MemoryConfig  # noqa: E402
from bubba.cognition.memory.db import table_counts  # noqa: E402
from bubba.cognition.memory.embeddings import BgeEmbedder  # noqa: E402
from bubba.serving.memory import MemoryReader, build_block  # noqa: E402

OUT = ROOT / "data" / "eval" / "memory" / "project_turn_proof.json"
STORE = ROOT / "store"
TRIGGER = "Which proof procedure closes the project?"
QUESTION = (
    "Which proof launch code belongs to project alpha? Use memory. "
    "State the code and the alpha record id. Do not use project beta."
)
ALPHA_CODE = "ALPHA-731"
BETA_CODE = "BETA-942"


def _free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = int(sock.getsockname()[1])
    sock.close()
    return port


def _get(url: str, timeout: float = 3.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as reply:
        return json.loads(reply.read().decode("utf-8"))


def _post(url: str, payload: dict, timeout: float = 600.0) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        return json.loads(reply.read().decode("utf-8"))


def _counts(database: Path) -> dict[str, int]:
    connection = sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        return table_counts(connection)
    finally:
        connection.close()


def _active(database: Path) -> int:
    connection = sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True)
    try:
        return int(
            connection.execute(
                "SELECT COUNT(*) FROM memory_record WHERE status='active' AND tombstoned=0"
            ).fetchone()[0]
        )
    finally:
        connection.close()


def _ids_in(rows: list[dict]) -> set[str]:
    return {str(row.get("record_id") or "") for row in rows}


def _text_in(rows: list[dict]) -> str:
    return "\n".join(str(row.get("content") or "") for row in rows)


def _snapshot_store(snapshot: Path) -> None:
    """Copy the store, but build its DB with SQLite backup so no WAL is copied."""

    snapshot.mkdir(parents=True)
    for child in STORE.iterdir():
        if child.name in {"memory.sqlite3", "memory.sqlite3-wal", "memory.sqlite3-shm"}:
            continue
        if child.is_dir():
            shutil.copytree(child, snapshot / child.name)
        else:
            shutil.copy2(child, snapshot / child.name)
    source = sqlite3.connect(STORE / "memory.sqlite3")
    target = sqlite3.connect(snapshot / "memory.sqlite3")
    try:
        source.backup(target)
        target.execute("PRAGMA journal_mode=DELETE")
    finally:
        target.close()
        source.close()


def _restore(snapshot: Path) -> None:
    """Put the whole-store snapshot back, including raw files and vectors."""

    if STORE.exists():
        shutil.rmtree(STORE)
    shutil.copytree(snapshot, STORE)


def _restored_proof_rows(result: dict) -> int:
    """Proof ids that survived the restore; zero is the expected answer."""

    proof_ids = [
        value
        for key in (
            "alpha_record_id",
            "beta_record_id",
            "shared_record_id",
            "alpha_procedure_record_id",
            "beta_procedure_record_id",
            "shared_procedure_record_id",
        )
        if (value := result.get(key))
    ]
    if not proof_ids:
        return -1
    connection = sqlite3.connect(
        f"file:{(STORE / 'memory.sqlite3').as_posix()}?mode=ro", uri=True
    )
    try:
        placeholders = ",".join("?" for _ in proof_ids)
        return int(
            connection.execute(
                f"SELECT COUNT(*) FROM memory_record WHERE id IN ({placeholders})",
                proof_ids,
            ).fetchone()[0]
        )
    finally:
        connection.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prove project isolation on the live store")
    parser.add_argument(
        "--no-restore",
        action="store_true",
        help="leave the verified snapshot in place for a separate restore process",
    )
    parser.add_argument(
        "--snapshot",
        default=None,
        help="an existing verified whole-store snapshot to restore later",
    )
    args = parser.parse_args(argv)
    restore = not args.no_restore
    if ROOT.name != "BubbaAIv2":
        raise SystemExit(f"refusing: {ROOT} is not the BubbaAIv2 project root")
    if args.snapshot:
        snapshot = Path(args.snapshot)
        work = snapshot.parent
        pre_counts = _counts(STORE / "memory.sqlite3")
    else:
        work = Path(tempfile.mkdtemp(prefix="bubba-project-proof-"))
        snapshot = work / "store"
        _snapshot_store(snapshot)
        pre_counts = _counts(STORE / "memory.sqlite3")
    pre_active = _active(STORE / "memory.sqlite3")
    snapshot_check = verify(snapshot / "memory.sqlite3", source=STORE / "memory.sqlite3")
    result: dict = {
        "ok": False,
        "date": time.strftime("%Y-%m-%d"),
        "ran_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "store": str(STORE / "memory.sqlite3"),
        "snapshot": "<temporary verified snapshot; removed after proof>",
        "snapshot_verified": snapshot_check["ok"],
        "pre_counts": pre_counts,
        "pre_active": pre_active,
        "default_project": DEFAULT_PROJECT,
        "question": QUESTION,
        "trigger": TRIGGER,
        "alpha_code": ALPHA_CODE,
        "beta_code": BETA_CODE,
    }
    fabric = None
    reader_a = None
    reader_b = None
    process = None
    try:
        if not snapshot_check["ok"]:
            raise SystemExit(f"snapshot failed verification: {snapshot_check['problems']}")
        config = MemoryConfig.from_paths(ProjectPaths.from_env(ROOT))
        fabric = MemoryFabric(config, embedder=BgeEmbedder())
        alpha = fabric.observe(
            f"Project alpha proof record: the alpha launch code is {ALPHA_CODE}. "
            "It belongs only to project alpha.",
            kind="semantic",
            project_id="alpha",
            confidence=0.9,
            facts=[{"subject": "alpha proof", "predicate": "launch_code", "object": ALPHA_CODE}],
            entities=[
                {"name": "Proof Relay", "type": "system"},
                {"name": "Alpha Beacon", "type": "signal"},
            ],
            relations=[
                {
                    "src": "Proof Relay",
                    "src_type": "system",
                    "dst": "Alpha Beacon",
                    "dst_type": "signal",
                    "relation": "uses",
                }
            ],
            extract=False,
            check_near=False,
        )
        beta = fabric.observe(
            f"Project beta proof record: the beta launch code is {BETA_CODE}. "
            "It belongs only to project beta.",
            kind="semantic",
            project_id="beta",
            confidence=0.9,
            facts=[{"subject": "beta proof", "predicate": "launch_code", "object": BETA_CODE}],
            entities=[
                {"name": "Proof Relay", "type": "system"},
                {"name": "Beta Beacon", "type": "signal"},
            ],
            relations=[
                {
                    "src": "Proof Relay",
                    "src_type": "system",
                    "dst": "Beta Beacon",
                    "dst_type": "signal",
                    "relation": "uses",
                }
            ],
            extract=False,
            check_near=False,
        )
        shared = fabric.observe(
            "Standing rule for every project: name the project in a proof answer "
            "and never use another project's launch code.",
            kind="semantic",
            project_id="shared",
            confidence=0.9,
            extract=False,
            check_near=False,
        )
        alpha_proc = fabric.save_procedure(
            "Close the alpha proof",
            [f"Use {ALPHA_CODE} only in project alpha."],
            task=TRIGGER,
            outcome="success",
            trigger=TRIGGER,
            project_id="alpha",
        )
        beta_proc = fabric.save_procedure(
            "Close the beta proof",
            [f"Use {BETA_CODE} only in project beta."],
            task=TRIGGER,
            outcome="success",
            trigger=TRIGGER,
            project_id="beta",
        )
        shared_proc = fabric.save_procedure(
            "Close the shared proof",
            ["Use the shared rule in every project."],
            task=TRIGGER,
            outcome="success",
            trigger=TRIGGER,
            project_id="shared",
        )
        result.update(
            {
                "alpha_record_id": alpha["record_id"],
                "beta_record_id": beta["record_id"],
                "shared_record_id": shared["record_id"],
                "alpha_procedure_record_id": alpha_proc["record_id"],
                "beta_procedure_record_id": beta_proc["record_id"],
                "shared_procedure_record_id": shared_proc["record_id"],
            }
        )

        alpha_rows = fabric.search("proof alpha launch code", project_id="alpha")
        beta_rows = fabric.search("proof beta launch code", project_id="beta")
        alpha_ids = _ids_in(alpha_rows)
        beta_ids = _ids_in(beta_rows)
        result["alpha_search_ids"] = sorted(alpha_ids)
        result["beta_search_ids"] = sorted(beta_ids)
        result["alpha_has_alpha"] = alpha["record_id"] in alpha_ids
        result["alpha_has_shared"] = shared["record_id"] in alpha_ids
        result["alpha_has_beta"] = beta["record_id"] in alpha_ids
        result["alpha_text_has_beta"] = BETA_CODE in _text_in(alpha_rows)
        result["beta_has_beta"] = beta["record_id"] in beta_ids
        result["beta_has_shared"] = shared["record_id"] in beta_ids
        result["beta_has_alpha"] = alpha["record_id"] in beta_ids
        result["beta_text_has_alpha"] = ALPHA_CODE in _text_in(beta_rows)

        alpha_facts = fabric.assertions(alpha["record_id"], project_id="alpha")
        beta_facts = fabric.assertions(beta["record_id"], project_id="beta")
        result["alpha_fact_ids"] = [fact["id"] for fact in alpha_facts]
        result["beta_fact_ids"] = [fact["id"] for fact in beta_facts]
        result["facts_separate"] = bool(alpha_facts) and bool(beta_facts) and (
            {fact["id"] for fact in alpha_facts} != {fact["id"] for fact in beta_facts}
        )

        alpha_proc_rows = fabric.search(TRIGGER, project_id="alpha")
        beta_proc_rows = fabric.search(TRIGGER, project_id="beta")
        alpha_proc_ids = _ids_in(alpha_proc_rows)
        beta_proc_ids = _ids_in(beta_proc_rows)
        result["alpha_procedure_ids"] = sorted(alpha_proc_ids)
        result["beta_procedure_ids"] = sorted(beta_proc_ids)
        result["alpha_proc_has_shared"] = shared_proc["record_id"] in alpha_proc_ids
        result["alpha_proc_has_beta"] = beta_proc["record_id"] in alpha_proc_ids
        result["beta_proc_has_shared"] = shared_proc["record_id"] in beta_proc_ids
        result["beta_proc_has_alpha"] = alpha_proc["record_id"] in beta_proc_ids

        alpha_node = fabric.graph.resolve("Proof Relay", "system", project_id="alpha")
        alpha_walk = fabric.graph.traverse([alpha_node] if alpha_node else [], project_id="alpha")
        alpha_names = {str(node["name"]) for node in alpha_walk["nodes"]}
        result["alpha_graph_names"] = sorted(alpha_names)
        result["alpha_graph_has_beta"] = "Beta Beacon" in alpha_names
        result["alpha_graph_has_alpha"] = "Alpha Beacon" in alpha_names

        reader_a = MemoryReader(ROOT, project_id="alpha", limit=8)
        reader_b = MemoryReader(ROOT, project_id="beta", limit=8)
        alpha_prompt_rows = reader_a.search(QUESTION, live_check=False)
        beta_prompt_rows = reader_b.search("proof beta launch code", live_check=False)
        block = build_block(list(alpha_prompt_rows), 4000)
        result["prompt_ids"] = [record.id for record in alpha_prompt_rows]
        result["prompt_has_alpha_code"] = ALPHA_CODE in block.text
        result["prompt_has_beta_code"] = BETA_CODE in block.text
        result["prompt_has_shared"] = shared["record_id"] in result["prompt_ids"]
        result["turn_prompt"] = block.text
        result["beta_prompt_has_alpha_code"] = ALPHA_CODE in _text_in(
            [{"content": record.text} for record in beta_prompt_rows]
        )

        serving = json.loads(
            (ROOT / "configs" / "serving-llamacpp.json").read_text(encoding="utf-8")
        )
        port = _free_port()
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        command = [
            str(serving["exe"]),
            "-m",
            str(serving["gguf"]),
            "--alias",
            str(serving["alias"]),
            "-ngl",
            "0",
            "-c",
            "4096",
            "-ctk",
            "f16",
            "-ctv",
            "f16",
            "-fa",
            "off",
            "-np",
            "1",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--seed",
            "42",
            "--jinja",
            "--reasoning",
            "off",
            "--reasoning-budget",
            "0",
            "--chat-template-file",
            str(serving["chat_template_file"]),
            "--chat-template-kwargs",
            json.dumps(serving["chat_template_kwargs"], separators=(",", ":")),
            "--no-kv-offload",
        ]
        process = subprocess.Popen(
            command,
            cwd=str(ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        deadline = time.time() + 600
        health: dict = {}
        while time.time() < deadline:
            if process.poll() is not None:
                output = process.stdout.read() if process.stdout else ""
                result["server_error"] = output[-4000:]
                break
            try:
                health = _get(f"http://127.0.0.1:{port}/health")
                if health.get("status") == "ok":
                    result["health"] = health
                    break
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                pass
            time.sleep(1.0)
        if health.get("status") == "ok":
            started = time.perf_counter()
            reply = _post(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                {
                    "messages": [
                        {"role": "system", "content": block.text},
                        {"role": "user", "content": QUESTION},
                    ],
                    "temperature": 0,
                    "max_tokens": 300,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "stream": False,
                },
            )
            result["answer_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
            answer = reply["choices"][0]["message"].get("content", "")
            result["answer"] = answer
            result["finish"] = reply["choices"][0].get("finish_reason")
            result["answer_finished"] = result["finish"] == "stop"
            result["answer_has_alpha_code"] = ALPHA_CODE in answer
            result["answer_has_beta_code"] = BETA_CODE in answer
            result["answer_has_alpha_id"] = alpha["record_id"] in answer
            result["cpu_model"] = "LFM3-1.7B-Q4_K_M on CPU (n_gpu_layers 0)"
    finally:
        if process is not None:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
            result["server_stopped"] = process.poll() is not None
        if reader_a is not None:
            reader_a.close()
        if reader_b is not None:
            reader_b.close()
        if fabric is not None:
            fabric.close()
        result["proof_counts"] = _counts(STORE / "memory.sqlite3")
        if restore:
            _restore(snapshot)
            result["restored"] = True
            result["post_counts"] = _counts(STORE / "memory.sqlite3")
            result["post_active"] = _active(STORE / "memory.sqlite3")
            result["restored_proof_rows"] = _restored_proof_rows(result)
            shutil.rmtree(work, ignore_errors=True)
        else:
            result["restored"] = False
            result["requires_restore"] = True
            result["restore_snapshot"] = "<temporary verified snapshot; removed after proof>"

    proof_required = (
        result.get("alpha_has_alpha"),
        result.get("alpha_has_shared"),
        not result.get("alpha_has_beta"),
        not result.get("alpha_text_has_beta"),
        result.get("beta_has_beta"),
        result.get("beta_has_shared"),
        not result.get("beta_has_alpha"),
        not result.get("beta_text_has_alpha"),
        result.get("facts_separate"),
        result.get("alpha_proc_has_shared"),
        not result.get("alpha_proc_has_beta"),
        result.get("beta_proc_has_shared"),
        not result.get("beta_proc_has_alpha"),
        not result.get("alpha_graph_has_beta"),
        result.get("alpha_graph_has_alpha"),
        result.get("prompt_has_alpha_code"),
        not result.get("prompt_has_beta_code"),
        result.get("prompt_has_shared"),
        not result.get("beta_prompt_has_alpha_code"),
        result.get("answer_has_alpha_code"),
        not result.get("answer_has_beta_code"),
        result.get("answer_has_alpha_id"),
        result.get("answer_finished"),
        result.get("server_stopped"),
    )
    result["proof_ok"] = all(proof_required)
    restore_required = (
        result.get("restored"),
        result.get("restored_proof_rows") == 0,
        result.get("post_counts") == pre_counts,
        result.get("post_active") == pre_active,
    )
    result["ok"] = result["proof_ok"] and (not restore or all(restore_required))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                key: result.get(key)
                for key in (
                    "ok",
                    "alpha_record_id",
                    "beta_record_id",
                    "shared_record_id",
                    "alpha_has_beta",
                    "beta_has_alpha",
                    "alpha_graph_has_beta",
                    "alpha_proc_has_beta",
                    "prompt_has_alpha_code",
                    "prompt_has_beta_code",
                    "answer",
                    "answer_ms",
                    "restored",
                    "post_counts",
                    "restored_proof_rows",
                )
            },
            indent=2,
        )
    )
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
