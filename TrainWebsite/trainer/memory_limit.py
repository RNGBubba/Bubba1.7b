"""A hard RAM limit for the trainer process.

The console offers a RAM slider as a share of the real memory of this machine.
Writing that number into a config is not a limit, so this module applies a real
one before the model loads: a Job object with a process-memory cap on Windows,
``RLIMIT_AS`` on POSIX. When the limit cannot be applied the run fails loudly.
"""

from __future__ import annotations

import ctypes
import sys

import psutil

RAM_PERCENT_MAX = 60

# Windows job-object constants.
_JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x100
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9


class _IoCounters(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_ulonglong),
        ("WriteOperationCount", ctypes.c_ulonglong),
        ("OtherOperationCount", ctypes.c_ulonglong),
        ("ReadTransferCount", ctypes.c_ulonglong),
        ("WriteTransferCount", ctypes.c_ulonglong),
        ("OtherTransferCount", ctypes.c_ulonglong),
    ]


class _BasicLimitInformation(ctypes.Structure):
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


class _ExtendedLimitInformation(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _BasicLimitInformation),
        ("IoInfo", _IoCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


def total_ram_bytes() -> int:
    return int(psutil.virtual_memory().total)


def limit_bytes(percent: int, total_bytes: int | None = None) -> int | None:
    """The cap in bytes, or None for 0 ("no limit"). Clamped to 0..60 percent."""

    try:
        share = int(percent)
    except (TypeError, ValueError):
        raise ValueError(f"ram_percent must be a whole number, got {percent!r}") from None
    share = max(0, min(RAM_PERCENT_MAX, share))
    if share == 0:
        return None
    total = int(total_bytes if total_bytes is not None else total_ram_bytes())
    if total <= 0:
        raise ValueError("cannot size a RAM limit without a system RAM total")
    return int(total * share / 100)


def _apply_windows(cap: int) -> str:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.restype = ctypes.c_void_p
    kernel32.CreateJobObjectW.argtypes = (ctypes.c_void_p, ctypes.c_wchar_p)
    kernel32.SetInformationJobObject.argtypes = (
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint32,
    )
    kernel32.AssignProcessToJobObject.argtypes = (ctypes.c_void_p, ctypes.c_void_p)
    handle = kernel32.CreateJobObjectW(None, None)
    if not handle:
        raise OSError(ctypes.get_last_error(), "CreateJobObjectW failed")
    info = _ExtendedLimitInformation()
    info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_PROCESS_MEMORY
    info.ProcessMemoryLimit = ctypes.c_size_t(cap)
    ok = kernel32.SetInformationJobObject(
        ctypes.c_void_p(handle),
        _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
        ctypes.byref(info),
        ctypes.sizeof(info),
    )
    if not ok:
        raise OSError(ctypes.get_last_error(), "SetInformationJobObject failed")
    process = kernel32.GetCurrentProcess()
    if not kernel32.AssignProcessToJobObject(ctypes.c_void_p(handle), ctypes.c_void_p(process)):
        raise OSError(ctypes.get_last_error(), "AssignProcessToJobObject failed")
    return "job object"


def _apply_posix(cap: int) -> str:
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    wanted = cap if hard == resource.RLIM_INFINITY else min(cap, hard)
    resource.setrlimit(resource.RLIMIT_AS, (wanted, hard))
    return "RLIMIT_AS"


def apply_ram_limit(percent: int, total_bytes: int | None = None) -> str:
    """Apply the limit and return one honest line for the run log.

    Raises when the limit cannot be applied: a run that claims a cap it does not
    have is worse than a run without one.
    """

    total = int(total_bytes if total_bytes is not None else total_ram_bytes())
    cap = limit_bytes(percent, total)
    share = max(0, min(RAM_PERCENT_MAX, int(percent or 0)))
    total_gb = total / 1e9
    if cap is None:
        return f"ram limit: off (0% of {total_gb:.1f} GB means no cap)"
    how = _apply_windows(cap) if sys.platform == "win32" else _apply_posix(cap)
    return f"ram limit: {share}% of {total_gb:.1f} GB = {cap / 1e9:.1f} GB ({how})"
