"""Start, look at and stop the console server that ``Start-TrainWebsite.cmd`` runs.

    python console.py serve --port 8765     # run the site under a job object
    python console.py status --port 8765    # is the port free, ours, or another program's
    python console.py stop --port 8765      # stop our site, and only that

The site runs as a child of this process inside a Windows job object with
``JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE``. Closing the console window closes the
last handle to the job, and Windows then ends every process in the job, so the
server cannot stay alive on the port after the window is gone.

``status`` and ``stop`` look at the listening socket of one port. ``stop``
refuses unless the listener is python and answers our own ``/api/health``, so a
server on another port, or another program on this port, is never touched.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
PYTHON = sys.executable
FREE = 0
OURS = 1
OTHER = 2
REFUSED = 3
FAILED = 4


def health_ok(port: int, host: str = "127.0.0.1", timeout: float = 2.0) -> bool:
    """True when our app answers on the port."""

    try:
        with urllib.request.urlopen(f"http://{host}:{port}/api/health", timeout=timeout) as reply:
            if int(reply.status) != 200:
                return False
            body = json.loads(reply.read().decode("utf-8", "replace") or "{}")
    except (urllib.error.URLError, OSError, ValueError):
        return False
    return isinstance(body, dict) and bool(body.get("ok"))


def listener(port: int) -> int | None:
    """The pid that listens on the port, or None when nothing does."""

    import psutil

    for connection in psutil.net_connections(kind="tcp"):
        if connection.status != psutil.CONN_LISTEN or not connection.laddr:
            continue
        if int(connection.laddr.port) == port and connection.pid:
            return int(connection.pid)
    return None


def _is_python(pid: int) -> bool:
    import psutil

    try:
        name = psutil.Process(pid).name().lower()
    except psutil.Error:
        return False
    return name.startswith("python")


def classify(port: int) -> tuple[int, int | None]:
    """FREE, OURS or OTHER, with the pid that holds the port when there is one."""

    pid = listener(port)
    if pid is None:
        return FREE, None
    if _is_python(pid) and health_ok(port):
        return OURS, pid
    return OTHER, pid


def stop(port: int) -> int:
    """Stop our own server on the port. Never another program, never another port."""

    state, pid = classify(port)
    if state == FREE:
        print(f"nothing is listening on port {port}")
        return 0
    if state == OTHER:
        print(f"port {port} belongs to another program (pid {pid}); not stopping it")
        return REFUSED
    assert pid is not None
    import psutil

    process = psutil.Process(pid)
    for child in process.children(recursive=True):
        try:
            child.kill()
        except psutil.Error:
            pass
    try:
        process.kill()
        process.wait(timeout=10)
    except psutil.Error as exc:
        print(f"could not stop pid {pid}: {exc}")
        return FAILED
    print(f"stopped the server on port {port} (pid {pid})")
    return 0


# --------------------------------------------------------------------- windows
def _win_dlls():
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.restype = ctypes.c_void_p
    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
    kernel32.SetInformationJobObject.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]
    kernel32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    return ctypes, kernel32


def _kill_on_close_job():
    """A job object that ends its members when the last handle closes."""

    ctypes, kernel32 = _win_dlls()

    class _Counters(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _Basic(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", ctypes.c_uint32),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", ctypes.c_uint32),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", ctypes.c_uint32),
            ("SchedulingClass", ctypes.c_uint32),
        ]

    class _Extended(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _Basic),
            ("IoInfo", _Counters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        return None
    info = _Extended()
    info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
        return None
    if not kernel32.AssignProcessToJobObject(job, kernel32.GetCurrentProcess()):
        return None
    return job


def serve(port: int, host: str = "127.0.0.1") -> int:
    """Run uvicorn as a child that dies with this process and its console."""

    command = [
        PYTHON,
        "-m",
        "uvicorn",
        "app.main:app",
        "--host",
        host,
        "--port",
        str(port),
    ]
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    job = _kill_on_close_job() if os.name == "nt" else None
    child = subprocess.Popen(command, cwd=str(APP_DIR), env=env)
    if os.name == "nt":
        import ctypes

        handler_type = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_uint32)

        def _on_event(event: int) -> bool:
            # 0 CTRL_C, 1 CTRL_BREAK, 2 CTRL_CLOSE, 5 LOGOFF, 6 SHUTDOWN.
            if event in (0, 1, 2, 5, 6):
                try:
                    child.terminate()
                except OSError:
                    pass
            return False

        handler = handler_type(_on_event)
        try:
            ctypes.windll.kernel32.SetConsoleCtrlHandler(handler, True)
        except (AttributeError, OSError):
            pass
    else:
        handler = None

    def _forward(signum, frame):  # noqa: ANN001 - signal signature
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _forward)
    code = 0
    try:
        code = child.wait()
    except KeyboardInterrupt:
        code = 130
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
        if job is None and os.name == "nt":
            print("[warn] no job object: the server may outlive this window", file=sys.stderr)
    return code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run and check the TrainWebsite console.")
    parser.add_argument("action", choices=("serve", "status", "stop"))
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)

    if args.action == "serve":
        return serve(args.port)
    if args.action == "status":
        state, pid = classify(args.port)
        if state == FREE:
            print(f"free {args.port}")
        elif state == OURS:
            print(f"ours {args.port} {pid}")
        else:
            print(f"other {args.port} {pid}")
        return 0 if state == FREE else (1 if state == OURS else OTHER)
    return stop(args.port)


if __name__ == "__main__":
    raise SystemExit(main())
