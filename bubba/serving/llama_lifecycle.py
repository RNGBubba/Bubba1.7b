"""The single-instance lifecycle around one ``llama-server`` child.

This module owns the pieces that must survive a crash and keep the card to one
model: the process-lifetime file lock, the Windows kill-on-close job, the
health probe that finds an orphaned child, and the small state file the next
start reads. The server itself stays in ``llamacpp.py`` and uses these pieces.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from ..log import get_logger

LOG = get_logger("serving.llamacpp.lifecycle")


class _FileLock:
    """One exclusive lock held for the life of the process that took it.

    The operating system drops it when the process dies, so a crash never
    leaves a lock that blocks the next start.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._handle = None

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(self.path, "a+b")  # noqa: SIM115 - the lock lives in this handle
        if self.path.stat().st_size == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:  # pragma: no cover - this project runs on Windows
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            return False
        self._handle = handle
        return True

    def release(self) -> None:
        handle, self._handle = self._handle, None
        if handle is None:
            return
        try:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:  # pragma: no cover
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            handle.close()


def _health_alive(host: str, port: object) -> bool:
    """Whether an earlier llama-server still answers on its recorded port.

    A killed parent releases the lock but leaves the child. The state file is
    only cleared once nothing answers there, so a crash cannot hide a model.
    """

    if not isinstance(port, int) or port <= 0:
        return False
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/health", timeout=1.5) as reply:
            body = json.loads(reply.read().decode("utf-8"))
        return str(body.get("status", "")).startswith(("ok", "loading"))
    except urllib.error.HTTPError as exc:
        try:
            body = json.loads(exc.read().decode("utf-8"))
        except (OSError, ValueError):
            return False
        return str(body.get("status", "")).startswith("loading")
    except (urllib.error.URLError, OSError, ValueError):
        return False


class _KillOnCloseJob:
    """A Windows job that kills the child when this process dies.

    ``Popen.terminate`` on Windows calls TerminateProcess on the Python parent.
    No ``finally`` runs, so a plain child becomes an orphan. A job with
    KILL_ON_JOB_CLOSE has the kernel kill the child when the parent's handle
    closes, including a hard kill. On other systems this is a no-op.
    """

    KILL_ON_JOB_CLOSE = 0x2000

    def __init__(self) -> None:
        self._handle: Any = None

    def assign(self, pid: int) -> None:
        if os.name != "nt":
            return
        import ctypes
        from ctypes import wintypes

        class Basic(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_longlong),
                ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class Io(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_ulonglong),
                ("WriteOperationCount", ctypes.c_ulonglong),
                ("OtherOperationCount", ctypes.c_ulonglong),
                ("ReadTransferCount", ctypes.c_ulonglong),
                ("WriteTransferCount", ctypes.c_ulonglong),
                ("OtherTransferCount", ctypes.c_ulonglong),
            ]

        class Extended(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", Basic),
                ("IoInfo", Io),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel32.CreateJobObjectW(None, None)
        if not handle:
            LOG.warning("could not create the kill-on-close job: %s", ctypes.get_last_error())
            return
        info = Extended()
        info.BasicLimitInformation.LimitFlags = self.KILL_ON_JOB_CLOSE
        if not kernel32.SetInformationJobObject(
            handle, 9, ctypes.byref(info), ctypes.sizeof(info)
        ):
            LOG.warning("could not set the kill-on-close job: %s", ctypes.get_last_error())
            kernel32.CloseHandle(handle)
            return
        process_handle = kernel32.OpenProcess(0x0101, False, int(pid))
        if not process_handle:
            LOG.warning("could not open the child for the job: %s", ctypes.get_last_error())
            kernel32.CloseHandle(handle)
            return
        try:
            if not kernel32.AssignProcessToJobObject(handle, process_handle):
                LOG.warning("could not put the child in the job: %s", ctypes.get_last_error())
                kernel32.CloseHandle(handle)
                return
        finally:
            kernel32.CloseHandle(process_handle)
        self._handle = handle

    def close(self) -> None:
        if self._handle is None:
            return
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle(self._handle)
        self._handle = None


class ServerState:
    """The small state file that tells the next start what is on the card."""

    def __init__(self, runtime: Path) -> None:
        self.path = runtime / "server.json"
        self.lock_path = runtime / "server.lock"
        self.log_path = runtime / "llama-server.log"

    def current(self) -> dict[str, Any] | None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    def write(self, record: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        temp.replace(self.path)

    def clear(self) -> None:
        try:
            if self.path.is_file():
                self.path.unlink()
        except OSError:
            pass

    def tail(self, lines: int = 25) -> str:
        try:
            rows = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return ""
        return "\n".join(rows[-lines:])
