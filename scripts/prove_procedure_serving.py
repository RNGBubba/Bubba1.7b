"""Ask the live store's procedural memory through the real serving path.

The temporary serving config points ``memory_root`` at the live project root.
The shipped config and serving code are not edited. The child model server is
stopped before this script returns. Run with the S1 venv.
"""

from __future__ import annotations

import json
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

WRITER = ROOT / "data" / "eval" / "memory" / "procedure_writer.json"
OUT = ROOT / "data" / "eval" / "memory" / "procedure_serving.json"
TMP = ROOT / ".cache" / "procedure-serving-proof"
QUESTION = "How do I correct the memory capacity measurement?"


def _free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = int(sock.getsockname()[1])
    sock.close()
    return port


def _get(url: str, timeout: float = 3.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as reply:
        return json.loads(reply.read().decode("utf-8"))


def _post(url: str, payload: dict, timeout: float = 300.0) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        return json.loads(reply.read().decode("utf-8"))


def main() -> int:
    if ROOT.name != "BubbaAIv2":
        raise SystemExit(f"refusing: {ROOT} is not the BubbaAIv2 project root")
    if not WRITER.is_file():
        raise SystemExit(f"run scripts/prove_procedure.py first: {WRITER} is missing")
    writer = json.loads(WRITER.read_text(encoding="utf-8"))
    procedure = writer.get("procedure") or {}
    procedure_name = str(procedure.get("name") or "")
    procedure_record = str(procedure.get("record_id") or "")
    if not procedure_name or not procedure_record:
        raise SystemExit("the writer result has no current procedure")

    source = json.loads((ROOT / "configs" / "serving-llamacpp.json").read_text(encoding="utf-8"))
    source["memory_root"] = str(ROOT)
    source["memory_limit"] = 5
    source["memory_chars"] = 4000
    TMP.mkdir(parents=True, exist_ok=True)
    config_path = TMP / "serving-procedure.json"
    config_path.write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")
    port = _free_port()
    command = [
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
    ]
    prompt = (
        "The first memory record is a stored procedure. Use only that record. "
        f"Name the procedure {procedure_name!r}, list its steps in order, and name "
        "its record id and file path. Keep the answer short."
    )
    process = subprocess.Popen(
        command,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    base = f"http://127.0.0.1:{port}"
    health: dict = {}
    result: dict = {}
    try:
        deadline = time.time() + 240
        while time.time() < deadline:
            if process.poll() is not None:
                output = process.stdout.read() if process.stdout else ""
                raise SystemExit(f"serving exited {process.returncode}:\n{output[-3000:]}")
            try:
                health = _get(base + "/health")
                if health.get("status") == "ok":
                    break
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                pass
            time.sleep(1.0)
        else:
            raise SystemExit("serving did not become healthy")
        reply = _post(
            base + "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "max_tokens": 260,
                "stream": False,
            },
        )
        answer = reply["choices"][0]["message"].get("content", "")
        memory = reply.get("bubba_memory") or {}
        used = memory.get("used") or []
        used_procedure = next(
            (item for item in used if item.get("id") == procedure_record), None
        )
        step_fragments = [
            "Warm the encoder",
            "Measure 50 real adds",
            "Report median",
            "Rebuild the real-content store",
            "Re-run the restart",
        ]
        procedure_text = str((used_procedure or {}).get("text") or "")
        steps_in_prompt = [
            fragment
            for fragment in step_fragments
            if fragment.casefold() in procedure_text.casefold()
        ]
        steps_named = [
            fragment
            for fragment in step_fragments
            if fragment.casefold() in answer.casefold()
        ]
        result = {
            "ok": bool(used_procedure)
            and len(steps_in_prompt) == len(step_fragments)
            and len(steps_named) == len(step_fragments)
            and procedure_name.casefold() in answer.casefold(),
            "store": str(ROOT / "store" / "memory.sqlite3"),
            "memory_root": str(ROOT),
            "question": QUESTION,
            "prompt": prompt,
            "health": health,
            "answer": answer,
            "finish": reply["choices"][0].get("finish_reason"),
            "bubba_memory": memory,
            "used": used,
            "used_procedure": used_procedure,
            "procedure_record": procedure_record,
            "procedure_name": procedure_name,
            "answer_names_procedure": procedure_name.casefold() in answer.casefold(),
            "steps_in_prompt": steps_in_prompt,
            "steps_named": steps_named,
            "server_stopped": False,
            "port": port,
        }
    finally:
        process.terminate()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)
        if result:
            result["server_stopped"] = process.poll() is not None
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                key: result.get(key)
                for key in (
                    "ok",
                    "answer",
                    "used_procedure",
                    "answer_names_procedure",
                    "steps_named",
                    "server_stopped",
                )
            },
            indent=2,
        )
    )
    print(f"wrote {OUT}")
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
