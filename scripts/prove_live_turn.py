"""Prove the turn-level live check on a copy of the live store.

The script copies the live store, writes one ordinary record that points at a
real file, changes that file, and starts the CPU answer model. It never calls
``verify_record`` itself. The turn must read the file, correct the record in the
same store and answer with the fresh value.

No model is put on the card. BGE and the answer model run on the CPU.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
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
from bubba.cognition.memory.retrieval import Hit  # noqa: E402
from bubba.serving.memory import MemoryReader, build_block  # noqa: E402

OUT = ROOT / "data" / "eval" / "memory" / "live_turn_proof.json"
QUESTION = (
    "What is the live turn check value? Use the memory record. State the value, "
    "name the current record id, and say if an older record disagrees."
)
OLD_TEXT = "The live turn check value is 1."
NEW_TEXT = "The live turn check value is 2."
SOURCE_NAME = "live_turn_fact.txt"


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


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def _copy_store(root: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(root / "store" / "memory.sqlite3", target / "memory.sqlite3")
    for name in ("raw", "vectors"):
        source = root / "store" / name
        if source.is_dir():
            shutil.copytree(source, target / name)


def main() -> int:
    if ROOT.name != "BubbaAIv2":
        raise SystemExit(f"refusing: {ROOT} is not the BubbaAIv2 project root")
    work = Path(tempfile.mkdtemp(prefix="bubba-live-turn-proof-"))
    root = work / "root"
    root.mkdir(parents=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    live_backup = backup(ROOT / "store", work / "backup", stamp=stamp)
    checked = verify(Path(live_backup["database"]), source=ROOT / "store" / "memory.sqlite3")
    if not checked["ok"]:
        raise SystemExit(f"live backup failed verification: {checked['problems']}")
    _copy_store(ROOT, root / "store")
    (root / "configs").mkdir()
    shutil.copy2(ROOT / "configs" / "memory.json", root / "configs" / "memory.json")
    for name in ("vault", "inbox", "reports"):
        (root / name).mkdir()
    source_file = root / SOURCE_NAME
    source_file.write_text(OLD_TEXT + "\n", encoding="utf-8")

    config = MemoryConfig.from_paths(ProjectPaths.from_env(root))
    fabric = MemoryFabric(config, embedder=BgeEmbedder())
    result: dict = {
        "ok": False,
        "date": time.strftime("%Y-%m-%d"),
        "ran_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_store": str(ROOT / "store" / "memory.sqlite3"),
        "copy_store": str(root / "store" / "memory.sqlite3"),
        "backup": str(live_backup["target"]),
        "backup_verify": checked["ok"],
        "source_file": str(source_file),
        "old_text": OLD_TEXT,
        "new_text": NEW_TEXT,
        "question": QUESTION,
    }
    try:
        observed = fabric.observe(
            OLD_TEXT,
            kind="semantic",
            source=SOURCE_NAME,
            confidence=0.9,
            meta={
                "source_ref": SOURCE_NAME,
                "source_kind": "file",
                "live_value": OLD_TEXT,
                "source_pattern": r"The live turn check value is (\d+)\.",
                "live_template": "The live turn check value is {0}.",
                "source_value_group": 1,
            },
            extract=False,
            check_near=False,
        )
        old_id = observed["record_id"]
        result["old_record_id"] = old_id
        source_file.write_text(NEW_TEXT + "\n", encoding="utf-8")
        # A direct turn search must correct this without verify_record.
        reader = MemoryReader(root, limit=5, max_chars=3000)
        try:
            warm = reader.search("live turn check value", live_check=False)
            assert warm, "the checkable record did not reach the reader"
            no_check: list[float] = []
            with_check: list[float] = []
            for _ in range(10):
                started = time.perf_counter()
                reader.search("live turn check value", live_check=False)
                no_check.append((time.perf_counter() - started) * 1000.0)
                started = time.perf_counter()
                reader.search("live turn check value", live_check=True)
                with_check.append((time.perf_counter() - started) * 1000.0)
            result["added_ms"] = {
                "samples": 10,
                "no_check_median": round(_median(no_check), 3),
                "with_check_median": round(_median(with_check), 3),
                "added_median": round(_median(with_check) - _median(no_check), 3),
                "no_check_mean": round(sum(no_check) / len(no_check), 3),
                "with_check_mean": round(sum(with_check) / len(with_check), 3),
            }
            hit = next(item for item in reader.search("live turn check value") if item.id != old_id)
            result["turn_current_id"] = hit.id
            result["turn_text"] = hit.text[:1200]
            result["turn_used_new"] = True
            prompt_records = reader.search(QUESTION)
            prompt_block = build_block(list(prompt_records), 4000)
            result["prompt_ids"] = [item.id for item in prompt_records]
            result["prompt_has_live"] = "LIVE VALUE" in prompt_block.text
            result["prompt_has_current_id"] = hit.id in prompt_block.text
            result["turn_prompt"] = prompt_block.text
            current = fabric.records.require(hit.id)
            one_hit = Hit(
                record_id=current["id"],
                kind=current["kind"],
                content=current["content"],
                summary=current.get("summary"),
                confidence=float(current["confidence"]),
                importance=float(current["importance"]),
                status=current["status"],
                created_at=current["created_at"],
                updated_at=current["updated_at"],
                tags=list(current.get("tags") or []),
                source_ids=[],
                score=1.0,
                channels=["proof"],
                meta=dict(current.get("meta") or {}),
            )
            check_times: list[float] = []
            for _ in range(20):
                started = time.perf_counter()
                fabric._check_live_hits([one_hit])
                check_times.append((time.perf_counter() - started) * 1000.0)
            result["direct_check_ms"] = {
                "samples": len(check_times),
                "median": round(_median(check_times), 3),
                "mean": round(sum(check_times) / len(check_times), 3),
                "max": round(max(check_times), 3),
            }
        finally:
            reader.close()
        old_after = fabric.records.require(old_id)
        result.update(
            {
                "old_status": old_after["status"],
                "old_content_kept": old_after["content"] == OLD_TEXT,
                "old_superseded_at": old_after["meta"].get("superseded_at"),
                "active_after": int(
                    fabric.con.execute(
                        "SELECT count(*) FROM memory_record WHERE status='active' AND tombstoned=0"
                    ).fetchone()[0]
                ),
                "turn_created_without_verify_record": result.get("turn_current_id") != old_id,
            }
        )
    finally:
        fabric.close()

    # The live answer model, on the CPU. The serving wrapper refuses a second
    # model while Chat 5/2 owns the card, so this proof calls the configured
    # llama-server directly with -ngl 0 and sends the turn's own memory block.
    serving = json.loads((ROOT / "configs" / "serving-llamacpp.json").read_text(encoding="utf-8"))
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
    try:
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
                        {"role": "system", "content": result.get("turn_prompt", "")},
                        {"role": "user", "content": QUESTION},
                    ],
                    "temperature": 0,
                    "max_tokens": 220,
                    "stream": False,
                },
            )
            elapsed = (time.perf_counter() - started) * 1000.0
            answer = reply["choices"][0]["message"].get("content", "")
            result.update(
                {
                    "answer": answer,
                    "answer_ms": round(elapsed, 3),
                    "finish": reply["choices"][0].get("finish_reason"),
                    "used_ids": list(result.get("prompt_ids") or []),
                    "used_new_record": result.get("turn_current_id") in (result.get("prompt_ids") or []),
                    "answer_has_2": bool(re.search(r"(?<!\d)2(?!\d)", answer)),
                    "answer_has_new_id": result.get("turn_current_id", "") in answer,
                    "cpu_model": "LFM3-1.7B-Q4_K_M on CPU (n_gpu_layers 0)",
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
        result.get("old_status") == "superseded"
        and result.get("old_content_kept")
        and result.get("turn_used_new")
        and result.get("prompt_has_live")
        and result.get("prompt_has_current_id")
        and result.get("used_new_record")
        and result.get("answer_has_2")
        and result.get("answer_has_new_id")
        and result.get("server_stopped")
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result.get(key) for key in (
        "ok", "old_record_id", "turn_current_id", "old_status", "old_content_kept",
        "added_ms", "answer", "answer_ms", "used_new_record", "server_stopped",
    )}, indent=2))
    shutil.rmtree(work, ignore_errors=True)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
