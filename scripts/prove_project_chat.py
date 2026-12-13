"""Prove a live Chat turn on the card uses project A, never project B.

One command:
    E:/BubbaAIv2-s1-venv/Scripts/python.exe scripts/prove_project_chat.py

The script refuses to touch the card if llama-server or a GPU lease is present.
It snapshots the whole memory store, writes one distinct record with an explicit
fact in alpha and one in beta, starts the site's own llama.cpp server on the card,
checks the served command's ``-ngl`` setting against the config, asks a short alpha
question through the real Chat stream with ``project_id=alpha``, and checks the
saved answer. It then stops the server, deletes its proof conversation, and
restores the store from the verified snapshot. The parent restores after the
child exits, so Windows has no open database handle during the swap.

Use ``--check`` to check the card and the site without writing anything.
"""

from __future__ import annotations

import argparse
import json
import os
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
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from backup_memory import verify  # noqa: E402
from bubba.config import ProjectPaths  # noqa: E402
from bubba.cognition.memory.api import MemoryFabric  # noqa: E402
from bubba.cognition.memory.config import MemoryConfig  # noqa: E402
from bubba.cognition.memory.db import table_counts  # noqa: E402
from bubba.cognition.memory.embeddings import BgeEmbedder  # noqa: E402

try:
    import psutil
except ImportError:  # pragma: no cover - the measured machine has psutil
    psutil = None

STORE = ROOT / "store"
OUT = ROOT / "data" / "eval" / "memory" / "project_chat_proof.json"
SITE = "http://127.0.0.1:8798"
ALPHA = "alpha"
BETA = "beta"
ALPHA_CODE = "ALPHA-731"
BETA_CODE = "BETA-942"
QUESTION = "What is the alpha proof code? Use memory and give the code."
CHAT_TITLE = "Temporary project chat proof"
MUTATION = {"X-TrainWebsite": "1", "Content-Type": "application/json"}


def _request(
    site: str,
    path: str,
    *,
    payload: dict[str, Any] | None = None,
    method: str = "GET",
    timeout: float = 30.0,
    headers: dict[str, str] | None = None,
) -> Any:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        site.rstrip("/") + path,
        data=data,
        method=method,
        headers={**(MUTATION if payload is not None or method != "GET" else {}), **(headers or {})},
    )
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        body = reply.read().decode("utf-8", "replace")
    return json.loads(body) if body else {}


def _get(site: str, path: str, timeout: float = 5.0) -> dict[str, Any]:
    return _request(site, path, timeout=timeout)


def _post(site: str, path: str, payload: dict[str, Any] | None = None, timeout: float = 30.0) -> dict[str, Any]:
    return _request(site, path, payload=payload or {}, method="POST", timeout=timeout)


def _delete(site: str, path: str, timeout: float = 10.0) -> dict[str, Any]:
    return _request(site, path, method="DELETE", timeout=timeout)


def _free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = int(sock.getsockname()[1])
    sock.close()
    return port


def _llama_processes() -> list[str]:
    if psutil is None:
        return ["psutil is not installed, so the llama-server check cannot run"]
    found: list[str] = []
    for process in psutil.process_iter(["name", "cmdline"]):
        try:
            name = str(process.info.get("name") or "")
            command = " ".join(str(part) for part in (process.info.get("cmdline") or []))
        except (psutil.Error, OSError, TypeError):
            continue
        text = f"{name} {command}".casefold()
        if "llama-server" in text:
            found.append(f"{name or 'process'} pid {process.pid}")
    return found


def _lease_from_file() -> dict[str, Any]:
    path = ROOT / "TrainWebsite" / "data" / "site" / "gpu-lease.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(payload, dict):
        return {}
    holder = payload.get("holder")
    return holder if isinstance(holder, dict) else {}


def preflight(site: str) -> dict[str, Any]:
    """Check the card and the site before any write or serve start."""

    result: dict[str, Any] = {
        "site": site,
        "llama_server": _llama_processes(),
        "lease": {},
        "serve_running": False,
        "reasons": [],
        "free": False,
    }
    try:
        health = _get(site, "/api/v2/health", timeout=5.0)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        result["reasons"].append(f"The site is not answering at {site}: {type(exc).__name__}: {exc}")
        health = {}
    lease = health.get("lease") if isinstance(health, dict) else None
    if isinstance(lease, dict) and lease:
        result["lease"] = lease
    else:
        result["lease"] = _lease_from_file()
    if result["lease"]:
        result["reasons"].append("A GPU lease is present.")
    try:
        serve = _get(site, "/api/v2/serve/status", timeout=5.0)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        result["reasons"].append(f"The Serve status did not answer: {type(exc).__name__}: {exc}")
        serve = {}
    if bool(serve.get("running")):
        result["serve_running"] = True
        result["reasons"].append("A site model server is already running.")
    if result["llama_server"]:
        result["reasons"].append("A llama-server process is present.")
    result["free"] = not result["reasons"]
    return result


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


def _snapshot_store(snapshot: Path) -> None:
    """Copy the whole store; make the DB with SQLite backup, not a WAL copy."""

    snapshot.mkdir(parents=True)
    for child in STORE.iterdir():
        if child.name in {"memory.sqlite3", "memory.sqlite3-wal", "memory.sqlite3-shm"}:
            continue
        target = snapshot / child.name
        if child.is_dir():
            shutil.copytree(child, target)
        else:
            shutil.copy2(child, target)
    source = sqlite3.connect(f"file:{(STORE / 'memory.sqlite3').as_posix()}?mode=ro", uri=True)
    target = sqlite3.connect(snapshot / "memory.sqlite3")
    try:
        source.backup(target)
        target.execute("PRAGMA journal_mode=DELETE")
    finally:
        target.close()
        source.close()


def _restore(snapshot: Path) -> None:
    if STORE.exists():
        shutil.rmtree(STORE)
    shutil.copytree(snapshot, STORE)
    for suffix in ("-wal", "-shm"):
        Path(str(STORE / "memory.sqlite3") + suffix).unlink(missing_ok=True)


def _proof_rows(ids: list[str]) -> int:
    if not ids:
        return -1
    connection = sqlite3.connect(f"file:{(STORE / 'memory.sqlite3').as_posix()}?mode=ro", uri=True)
    try:
        placeholders = ",".join("?" for _ in ids)
        return int(
            connection.execute(
                f"SELECT COUNT(*) FROM memory_record WHERE id IN ({placeholders})", ids
            ).fetchone()[0]
        )
    finally:
        connection.close()


def _sse_done(raw: str) -> tuple[dict[str, Any] | None, list[str]]:
    kinds: list[str] = []
    done: dict[str, Any] | None = None
    for block in raw.split("\n\n"):
        lines = block.splitlines()
        kind = next((line[6:].strip() for line in lines if line.startswith("event:")), "")
        if kind:
            kinds.append(kind)
        if kind == "done":
            data = next((line[5:].strip() for line in lines if line.startswith("data:")), "")
            if data:
                done = json.loads(data)
    return done, kinds


def _wait_serve(site: str, timeout: float = 600.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        status = _get(site, "/api/v2/serve/status")
        last = status
        health = status.get("health")
        if status.get("running") and isinstance(health, dict) and health.get("status") == "ok":
            if health.get("memory_available") is True:
                return status
        if status.get("state") == "failed":
            raise RuntimeError(f"The model server failed: {status.get('last_error') or status.get('health_error')}")
        time.sleep(1.0)
    raise RuntimeError(f"The model server did not become ready: {last.get('state')} {last.get('health_error')}")


def _wait_down(site: str, timeout: float = 90.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            status = _get(site, "/api/v2/serve/status")
            state = str(status.get("state") or "")
            if not status.get("running") and state in {"", "stopped", "failed", "finished"} and not _llama_processes():
                return True
        except (urllib.error.URLError, OSError, ValueError):
            pass
        time.sleep(1.0)
    return False


def _gpu_layers() -> int:
    path = ROOT / "configs" / "serving-llamacpp.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    value = int(raw.get("n_gpu_layers") or 0)
    if value <= 0:
        raise RuntimeError(f"{path} has no GPU layers; this proof needs the card")
    return value


def _read_marker(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_marker(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _cleanup_marker(site: str, marker: Path) -> dict[str, Any]:
    """Parent-side cleanup only for the child's own marker.

    A killed child can leave a Serve job or a Chat session behind. The marker
    is written only after the child starts Serve or creates its conversation,
    so it cannot name another owner's work.
    """

    data = _read_marker(marker)
    if not data or data.get("site") != site:
        return {"marker": False}
    notes: dict[str, Any] = {"marker": True}
    session_id = str(data.get("session_id") or "")
    if session_id:
        try:
            _delete(site, f"/api/v2/chat/sessions/{session_id}?confirm=true")
            notes["session_deleted"] = True
        except (urllib.error.URLError, OSError, ValueError) as exc:
            notes["session_deleted"] = False
            notes["session_error"] = f"{type(exc).__name__}: {exc}"
    try:
        status = _get(site, "/api/v2/serve/status")
        if status.get("running"):
            try:
                _post(site, "/api/v2/serve/stop", {})
            except (urllib.error.URLError, OSError, ValueError):
                pass
            notes["server_stopped"] = _wait_down(site)
        else:
            notes["server_stopped"] = True
    except (urllib.error.URLError, OSError, ValueError) as exc:
        notes["server_stopped"] = False
        notes["serve_error"] = f"{type(exc).__name__}: {exc}"
    return notes


def _saved_project_line(project: str | None) -> str:
    if not project:
        return "Project: unknown, saved before projects."
    label = "Project shared only" if project == "shared" else f"Project {project} + shared"
    return f"This turn ran as {label}."


def _child(args: argparse.Namespace) -> int:
    result: dict[str, Any] = {
        "ok": False,
        "child": True,
        "site": args.site,
        "question": QUESTION,
        "alpha_code": ALPHA_CODE,
        "beta_code": BETA_CODE,
        "card": "llama.cpp on the card",
    }
    fabric: MemoryFabric | None = None
    session_id: str | None = None
    server_started = False
    marker = Path(args.serve_marker) if args.serve_marker else None
    try:
        check = preflight(args.site)
        result["preflight"] = check
        if not check["free"]:
            raise RuntimeError("; ".join(check["reasons"]) or "The card is not free.")
        gpu_layers = _gpu_layers()
        result["gpu_layers"] = gpu_layers
        result["card"] = f"llama.cpp on the card; {gpu_layers} GPU layers; context 4096; max_tokens 128"
        config = MemoryConfig.from_paths(ProjectPaths.from_env(ROOT))
        fabric = MemoryFabric(config, embedder=BgeEmbedder())
        alpha = fabric.observe(
            f"Project alpha proof record: the alpha proof code is {ALPHA_CODE}. "
            "This record belongs only to project alpha.",
            kind="semantic",
            project_id=ALPHA,
            confidence=0.99,
            facts=[{"subject": "alpha proof record", "predicate": "proof_code", "object": ALPHA_CODE}],
            extract=False,
            check_near=False,
        )
        beta = fabric.observe(
            f"Project beta proof record: the beta proof code is {BETA_CODE}. "
            "This record belongs only to project beta.",
            kind="semantic",
            project_id=BETA,
            confidence=0.99,
            facts=[{"subject": "beta proof record", "predicate": "proof_code", "object": BETA_CODE}],
            extract=False,
            check_near=False,
        )
        result["alpha_record_id"] = alpha["record_id"]
        result["beta_record_id"] = beta["record_id"]
        result["alpha_search_ids"] = [
            row["record_id"] for row in fabric.search("alpha proof code", project_id=ALPHA)
        ]
        result["beta_search_ids"] = [
            row["record_id"] for row in fabric.search("beta proof code", project_id=BETA)
        ]
        result["alpha_has_beta"] = beta["record_id"] in result["alpha_search_ids"]
        result["beta_has_alpha"] = alpha["record_id"] in result["beta_search_ids"]
        fabric.close()
        fabric = None

        port = _free_port()
        started = _post(
            args.site,
            "/api/v2/serve/start",
            {"engine": "llamacpp", "context": 4096, "port": port},
        )
        server_started = True
        if marker is not None:
            _write_marker(
                marker,
                {"site": args.site, "job_id": started.get("id"), "port": port, "phase": "serve"},
            )
        status = _wait_serve(args.site)
        command = str(status.get("command") or "")
        parts = command.split()
        if "-ngl" not in parts or parts.index("-ngl") + 1 >= len(parts) or int(parts[parts.index("-ngl") + 1]) != gpu_layers:
            raise RuntimeError(f"The served command is not on the {gpu_layers}-layer GPU path: {command!r}")
        if int(status.get("context") or 0) != 4096:
            raise RuntimeError(f"The served context is not 4096: {status.get('context')!r}")
        result["serve"] = {
            "state": status.get("state"),
            "port": status.get("port"),
            "server_pid": status.get("server_pid"),
            "context": status.get("context"),
            "command": command,
            "memory_available": (status.get("health") or {}).get("memory_available"),
        }
        session = _post(args.site, "/api/v2/chat/sessions", {"title": CHAT_TITLE})
        session_id = str(session["id"])
        if marker is not None:
            _write_marker(
                marker,
                {
                    "site": args.site,
                    "job_id": started.get("id"),
                    "port": port,
                    "session_id": session_id,
                    "phase": "chat",
                },
            )
        payload = {
            "content": QUESTION,
            "model_id": (status.get("model_id") or None),
            "temperature": 0,
            "max_tokens": 128,
            "memory": True,
            "tools": False,
            "project_id": ALPHA,
        }
        request = urllib.request.Request(
            f"{args.site.rstrip('/')}/api/v2/chat/sessions/{session_id}/stream",
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers=MUTATION,
        )
        with urllib.request.urlopen(request, timeout=300) as reply:
            raw = reply.read().decode("utf-8", "replace")
        done, kinds = _sse_done(raw)
        result["events"] = kinds
        if not done or not isinstance(done.get("message"), dict):
            raise RuntimeError(f"The stream did not save an answer; events={kinds}")
        message = done["message"]
        answer = str(message.get("content") or "")
        used = (message.get("memory") or {}).get("used") or []
        used_ids = {str(row.get("id")) for row in used if isinstance(row, dict)}
        project = message.get("project_id")
        saved = _get(args.site, f"/api/v2/chat/sessions/{session_id}")
        saved_assistant = [
            row for row in (saved.get("messages") or [])
            if isinstance(row, dict) and row.get("role") == "assistant"
        ]
        saved_project = saved_assistant[-1].get("project_id") if saved_assistant else None
        result.update(
            {
                "answer": answer,
                "answer_has_alpha_code": ALPHA_CODE in answer,
                "answer_has_beta_code": BETA_CODE in answer,
                "memory_used_ids": sorted(used_ids),
                "memory_used_alpha": result["alpha_record_id"] in used_ids,
                "memory_used_beta": result["beta_record_id"] in used_ids,
                "saved_project_id": project,
                "saved_project_line": _saved_project_line(project),
                "saved_session_project_id": saved_project,
                "saved_session_line": _saved_project_line(saved_project),
                "session_id": session_id,
            }
        )
        result["ok"] = bool(
            project == ALPHA
            and saved_project == ALPHA
            and ALPHA_CODE in answer
            and BETA_CODE not in answer
            and result["alpha_record_id"] in used_ids
            and result["beta_record_id"] not in used_ids
            and not result["alpha_has_beta"]
            and not result["beta_has_alpha"]
        )
    except Exception as exc:  # noqa: BLE001 - the result is the product here
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if fabric is not None:
            fabric.close()
        if session_id:
            try:
                _delete(args.site, f"/api/v2/chat/sessions/{session_id}?confirm=true")
                result["session_deleted"] = True
            except (urllib.error.URLError, OSError, ValueError) as exc:
                result["session_deleted"] = False
                result["session_delete_error"] = f"{type(exc).__name__}: {exc}"
        if server_started:
            try:
                _post(args.site, "/api/v2/serve/stop", {})
            except (urllib.error.URLError, OSError, ValueError):
                pass
            result["server_stopped"] = _wait_down(args.site)
        if session_id:
            try:
                _delete(args.site, f"/api/v2/chat/sessions/{session_id}?confirm=true")
                result["session_deleted"] = True
            except (urllib.error.URLError, OSError, ValueError):
                pass
    try:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        print(f"cannot write proof result: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({key: result.get(key) for key in (
        "ok", "answer", "saved_project_line", "saved_project_id",
        "answer_has_alpha_code", "answer_has_beta_code",
        "memory_used_ids", "server_stopped", "session_deleted", "error",
    )}, indent=2))
    return 0 if result.get("ok") and result.get("server_stopped") and result.get("session_deleted") else 1


def _parent(args: argparse.Namespace) -> int:
    check = preflight(args.site)
    result: dict[str, Any] = {
        "ok": False,
        "date": time.strftime("%Y-%m-%d"),
        "ran_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "site": args.site,
        "preflight": check,
        "question": QUESTION,
        "alpha_code": ALPHA_CODE,
        "beta_code": BETA_CODE,
        "proof": {},
        "proof_goal": "live project A Chat turn with a saved project line; project B absent",
    }
    if not check["free"]:
        result["error"] = "The card is not free: " + "; ".join(check["reasons"])
        _write_result(result)
        print(json.dumps({"ok": False, "error": result["error"]}, indent=2))
        return 2

    work = Path(tempfile.mkdtemp(prefix="bubba-project-chat-proof-"))
    snapshot = work / "store"
    child_out = work / "child.json"
    marker = work / "serve-marker.json"
    snapshot_ready = False
    try:
        result["pre_counts"] = _counts(STORE / "memory.sqlite3")
        result["pre_active"] = _active(STORE / "memory.sqlite3")
        _snapshot_store(snapshot)
        verified = verify(snapshot / "memory.sqlite3", source=STORE / "memory.sqlite3")
        result["snapshot_verified"] = bool(verified.get("ok"))
        if not verified.get("ok"):
            raise RuntimeError(f"snapshot verification failed: {verified.get('problems')}")
        snapshot_ready = True
        child = subprocess.run(
            [
                sys.executable,
                __file__,
                "--child",
                "--site",
                args.site,
                "--serve-marker",
                str(marker),
                "--out",
                str(child_out),
            ],
            cwd=str(ROOT),
            timeout=900,
        )
        result["child_exit"] = child.returncode
        try:
            child_result = json.loads(child_out.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            child_result = {"ok": False, "error": f"child result not readable: {exc}"}
        result["proof"] = child_result
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["proof"] = {}
    finally:
        proof = result.get("proof") if isinstance(result.get("proof"), dict) else {}
        if not (proof.get("server_stopped") is True and proof.get("session_deleted") is True):
            result["parent_cleanup"] = _cleanup_marker(args.site, marker)
        if snapshot_ready:
            try:
                _restore(snapshot)
                result["restored"] = True
            except Exception as exc:  # noqa: BLE001
                result["restored"] = False
                result["restore_error"] = f"{type(exc).__name__}: {exc}"
        else:
            result["restored"] = False
            result["restore_error"] = "the store was not changed because the snapshot was not verified"
    if result.get("restored"):
        result["post_counts"] = _counts(STORE / "memory.sqlite3")
        result["post_active"] = _active(STORE / "memory.sqlite3")
        proof = result.get("proof") if isinstance(result.get("proof"), dict) else {}
        ids = [
            str(proof.get(key))
            for key in ("alpha_record_id", "beta_record_id")
            if proof.get(key)
        ]
        result["restored_proof_rows"] = _proof_rows(ids)
        result["ok"] = bool(
            proof.get("ok")
            and proof.get("server_stopped") is True
            and proof.get("session_deleted") is True
            and result.get("snapshot_verified")
            and result.get("restored")
            and result.get("restored_proof_rows") == 0
            and result.get("post_counts") == result.get("pre_counts")
            and result.get("post_active") == result.get("pre_active")
        )
    _write_result(result)
    if result.get("ok"):
        shutil.rmtree(work, ignore_errors=True)
    else:
        result["snapshot_kept"] = str(snapshot)
        _write_result(result)
    print(json.dumps({key: result.get(key) for key in (
        "ok", "proof", "restored", "restored_proof_rows", "post_counts",
        "pre_counts", "error", "snapshot_kept",
    )}, indent=2))
    return 0 if result.get("ok") else 1


def _write_result(result: dict[str, Any]) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prove a live Chat turn uses project alpha and not beta")
    parser.add_argument("--site", default=os.environ.get("BUBBA_SITE_URL", SITE))
    parser.add_argument("--check", action="store_true", help="check the card and site; write nothing")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--serve-marker", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--out", default=str(OUT), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if ROOT.name != "BubbaAIv2":
        print(f"refusing: {ROOT} is not the BubbaAIv2 project root", file=sys.stderr)
        return 2
    if args.check:
        check = preflight(args.site)
        print(json.dumps(check, indent=2))
        return 0 if check["free"] else 2
    if args.child:
        return _child(args)
    return _parent(args)


if __name__ == "__main__":
    raise SystemExit(main())
