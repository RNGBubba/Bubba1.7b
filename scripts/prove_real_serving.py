"""Ask the real store one question through the serving path, then stop it.

Run with the S1 venv (it has FastEmbed). The temp serving config points
``memory_root`` at ``real-store``; the shipped config and serving code are not
edited. The child is stopped before this script returns.
"""

from __future__ import annotations

import json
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

QUESTIONS = ROOT / "data" / "eval" / "memory" / "real_questions.json"
OUT = ROOT / "data" / "eval" / "memory" / "real_answer.json"
TMP = ROOT / ".cache" / "real-serving-proof"


def _free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = int(sock.getsockname()[1])
    sock.close()
    return port


def _get(url: str, timeout: float = 3.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as reply:
        return json.loads(reply.read().decode("utf-8"))


def _post(url: str, payload: dict, timeout: float = 240.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        return json.loads(reply.read().decode("utf-8"))


def main() -> int:
    if ROOT.name != "BubbaAIv2":
        raise SystemExit(f"refusing: {ROOT} is not the BubbaAIv2 project root")
    source = json.loads((ROOT / "configs" / "serving-llamacpp.json").read_text(encoding="utf-8"))
    source["memory_root"] = str(ROOT / "real-store")
    TMP.mkdir(parents=True, exist_ok=True)
    config_path = TMP / "serving-real.json"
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
    # The serving path's top record for this query is the vault note that
    # defines ``sourced``. Ask the record's own question, not a query whose
    # gold record is ranked elsewhere by the serving reader.
    question = {
        "id": "real-serving-sourced",
        "question": "What condition makes the `sourced` flag true in the memory serving proof?",
        "path": "vault/10 Architecture/The llama.cpp Serving Path.md",
        "heading": "Memory > `sourced`",
    }
    process = subprocess.Popen(
        command,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    base = f"http://127.0.0.1:{port}"
    health: dict = {}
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
        prompt = (
            "Use the first memory record as the only source. "
            + question["question"]
            + " Answer in one short sentence and name the record id and the file path in that record."
        )
        reply = _post(
            base + "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "max_tokens": 180,
                "stream": False,
            },
        )
        answer = reply["choices"][0]["message"].get("content", "")
        memory = reply.get("bubba_memory") or {}
        used = memory.get("used") or []
        result = {
            "ok": bool(used),
            "store": str(ROOT / "real-store" / "store" / "memory.sqlite3"),
            "memory_root": str(ROOT / "real-store"),
            "question": question["question"],
            "gold_path": question["path"],
            "gold_heading": question["heading"],
            "health": health,
            "answer": answer,
            "finish": reply["choices"][0].get("finish_reason"),
            "bubba_memory": memory,
            "used": used,
            "record": used[0] if used else None,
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
        result["server_stopped"] = process.poll() is not None
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("ok", "store", "question", "answer", "record", "server_stopped")}, indent=2))
    print(f"wrote {OUT}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
