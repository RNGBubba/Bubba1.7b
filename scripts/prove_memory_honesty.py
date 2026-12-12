"""Prove the memory honesty rule on the live store, end to end.

The old record is made from the S4 note's 222-record claim. The fresh value is
read from the current README. The live store is backed up and verified before
the write. The correction keeps the old record with a date and serves the LIVE
VALUE notice through the real reader. The answer model runs on the CPU; this
script never puts a model on the card.

Run with the S1 venv::

    python scripts/prove_memory_honesty.py
"""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from _bootstrap import ROOT as _ROOT  # noqa: E402,F401

from backup_memory import backup, verify  # noqa: E402
from bubba.config import ProjectPaths  # noqa: E402
from bubba.cognition.memory.api import MemoryFabric  # noqa: E402
from bubba.cognition.memory.config import MemoryConfig  # noqa: E402
from bubba.cognition.memory.embeddings import BgeEmbedder  # noqa: E402
from bubba.serving.memory import MemoryReader, build_block, prepare_chat  # noqa: E402

OUT = ROOT / "data" / "eval" / "memory" / "honesty_proof.json"
TMP = ROOT / ".cache" / "honesty-serving"
OLD_SOURCE = "vault/30 Memory/S4 Live Writable Store 2026-12-12.md"
QUESTION = (
    "Use the memory record. Answer only from its LIVE VALUE line. State the value, "
    "the current record id, the source named after 'verified from', and the older "
    "record id that disagrees. Do not invent a source."
)
OLD_TEXT = "The live store has 222 active records and 222 BGE rows."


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


def _fresh_value() -> tuple[str, str]:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for line in text.splitlines():
        if "The live store has **224 active records" in line:
            return "The live store has 224 active records and one current procedure.", line
    raise RuntimeError("README.md has no current 224 active-record line")


def _start_cpu_server(port: int) -> subprocess.Popen:
    source = json.loads((ROOT / "configs" / "serving-llamacpp.json").read_text(encoding="utf-8"))
    source.update(
        {
            "memory_root": str(ROOT),
            "memory_limit": 5,
            "memory_chars": 4000,
            "context": 4096,
            "n_gpu_layers": "0",
            "cache_type_k": "f16",
            "cache_type_v": "f16",
            "flash_attn": "off",
            "extra_args": ["--no-kv-offload"],
            "startup_timeout_s": 600,
        }
    )
    TMP.mkdir(parents=True, exist_ok=True)
    config_path = TMP / "serving-honesty.json"
    config_path.write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "bubba.serving",
            "--engine",
            "llamacpp",
            "--config",
            str(config_path),
            "--port",
            str(port),
            "--max-model-len",
            "4096",
        ],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def main() -> int:
    if ROOT.name != "BubbaAIv2":
        raise SystemExit(f"refusing: {ROOT} is not the BubbaAIv2 project root")
    fresh_value, fresh_line = _fresh_value()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    backup_root = ROOT / ".cache" / "honesty-backup"
    record = backup(ROOT / "store", backup_root, stamp=stamp)
    checked = verify(Path(record["database"]), source=ROOT / "store" / "memory.sqlite3")
    if not checked["ok"]:
        raise SystemExit(f"live backup failed verification: {checked['problems']}")

    config = MemoryConfig.from_paths(ProjectPaths.from_env(ROOT))
    fabric = MemoryFabric(config, embedder=BgeEmbedder())
    result: dict = {
        "ok": False,
        "date": time.strftime("%Y-%m-%d"),
        "ran_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "store": str(ROOT / "store" / "memory.sqlite3"),
        "backup": {
            "target": record["target"],
            "database": record["database"],
            "bytes": record["database_bytes"],
            "verify": checked,
        },
        "old_source": OLD_SOURCE,
        "old_text": OLD_TEXT,
        "fresh_source": "README.md",
        "fresh_value": fresh_value,
        "fresh_line": fresh_line,
    }
    try:
        before = fabric.con.execute(
            "SELECT count(*) FROM memory_record WHERE tombstoned = 0 AND status = 'active'"
        ).fetchone()[0]
        old_row = fabric.con.execute(
            "SELECT id FROM memory_record WHERE content = ? ORDER BY created_at DESC LIMIT 1",
            (OLD_TEXT,),
        ).fetchone()
        new_row = fabric.con.execute(
            "SELECT id, content, meta FROM memory_record "
            "WHERE status = 'active' AND content LIKE 'LIVE VALUE%' "
            "AND content LIKE ? ORDER BY created_at DESC LIMIT 1",
            (f"%{old_row[0] if old_row else 'no-such-old-record'}%",),
        ).fetchone()
        if old_row is not None and new_row is not None:
            old_id = old_row[0]
            new_id = new_row[0]
            old_after = fabric.records.require(old_id)
            new_after = fabric.records.require(new_id)
            corrected = {
                "changed": True,
                "record_id": new_id,
                "old_record_id": old_id,
            }
        else:
            if before != 223:
                raise RuntimeError(f"expected 223 active records before the proof, found {before}")
            observed = fabric.observe(
                OLD_TEXT,
                kind="semantic",
                source=OLD_SOURCE,
                confidence=0.9,
                meta={
                    "source_path": OLD_SOURCE,
                    "source_date": "2026-12-12",
                    "observed_at": "2026-12-12",
                    "note": "S4 claim before the S6 procedure write",
                },
                extract=False,
                check_near=False,
            )
            corrected = fabric.verify_record(
                observed["record_id"],
                fresh_value,
                source="README.md",
                source_kind="file",
                confidence=1.0,
            )
            old_after = fabric.records.require(observed["record_id"])
            new_after = fabric.records.require(corrected["record_id"])
        result.update(
            {
                "old_record_id": corrected["old_record_id"],
                "new_record_id": corrected["record_id"],
                "changed": corrected["changed"],
                "old_status": old_after["status"],
                "old_content_kept": old_after["content"] == OLD_TEXT,
                "old_superseded_at": old_after["meta"].get("superseded_at"),
                "old_changed_since": old_after["meta"].get("changed_since"),
                "new_check_status": new_after["meta"].get("check_status"),
                "new_source_kind": new_after["meta"].get("source_kind"),
                "new_confidence": new_after["confidence"],
                "new_content": new_after["content"],
                "active_after_write": int(
                    fabric.con.execute(
                        "SELECT count(*) FROM memory_record "
                        "WHERE tombstoned = 0 AND status = 'active'"
                    ).fetchone()[0]
                ),
                "procedure_after_write": int(
                    fabric.con.execute("SELECT count(*) FROM procedure").fetchone()[0]
                ),
            }
        )
    finally:
        fabric.close()

    reader = MemoryReader(ROOT)
    try:
        records = reader.search(QUESTION, limit=5)
        block = build_block(list(records), 4000)
        result["search"] = [
            {"id": item.id, "text": item.text[:1200]} for item in records
        ]
        result["prompt_has_live_value"] = "LIVE VALUE" in block.text
        result["prompt_has_memory_check"] = "MEMORY CHECK" in block.text
        result["prompt_has_old_id"] = corrected["old_record_id"] in block.text
        result["prompt_has_new_id"] = corrected["record_id"] in block.text
        prepared = prepare_chat(
            reader, {"messages": [{"role": "user", "content": QUESTION}]}
        )
        result["prepared_has_live_value"] = bool(
            prepared
            and any("LIVE VALUE" in str(message.get("content") or "") for message in prepared.messages)
        )
    finally:
        reader.close()

    port = _free_port()
    process = _start_cpu_server(port)
    base = f"http://127.0.0.1:{port}"
    try:
        deadline = time.time() + 600
        while time.time() < deadline:
            if process.poll() is not None:
                output = process.stdout.read() if process.stdout else ""
                result["server_error"] = output[-4000:]
                break
            try:
                health = _get(base + "/health")
                if health.get("status") == "ok":
                    result["health"] = health
                    break
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                pass
            time.sleep(1.0)
        if result.get("health"):
            reply = _post(
                base + "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": QUESTION}],
                    "temperature": 0,
                    "max_tokens": 220,
                    "stream": False,
                },
            )
            answer = reply["choices"][0]["message"].get("content", "")
            memory = reply.get("bubba_memory") or {}
            used = memory.get("used") or []
            result.update(
                {
                    "question": QUESTION,
                    "answer": answer,
                    "finish": reply["choices"][0].get("finish_reason"),
                    "bubba_memory": memory,
                    "used_ids": [item.get("id") for item in used],
                    "used_new_record": any(
                        item.get("id") == corrected["record_id"] for item in used
                    ),
                    "used_old_record": any(
                        item.get("id") == corrected["old_record_id"] for item in used
                    ),
                    "answer_has_224": "224" in answer,
                    "answer_has_readme": "README.md" in answer,
                    "answer_mentions_wrong_source": "S5" in answer,
                    "answer_has_live_value": "LIVE VALUE" in answer,
                    "answer_has_old_id": corrected["old_record_id"] in answer,
                    "cpu_model": "LFM3-1.7B-Q4_K_M on CPU (n_gpu_layers 0, CUDA_VISIBLE_DEVICES empty)",
                }
            )
    finally:
        process.terminate()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)
        result["server_stopped"] = process.poll() is not None

    result["ok"] = bool(
        result.get("changed")
        and result.get("old_status") == "superseded"
        and result.get("old_content_kept")
        and result.get("prompt_has_live_value")
        and result.get("prompt_has_memory_check")
        and result.get("prompt_has_old_id")
        and result.get("used_new_record")
        and result.get("answer_has_224")
        and result.get("answer_has_readme")
        and not result.get("answer_mentions_wrong_source")
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                key: result.get(key)
                for key in (
                    "ok",
                    "old_record_id",
                    "new_record_id",
                    "changed",
                    "old_status",
                    "active_after_write",
                    "prompt_has_live_value",
                    "used_new_record",
                    "answer",
                    "server_stopped",
                )
            },
            indent=2,
        )
    )
    print(f"wrote {OUT}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
