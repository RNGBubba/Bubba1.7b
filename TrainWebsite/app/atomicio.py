"""Write and read the small JSON files that another program may hold open.

On Windows a file can be held for a few milliseconds by antivirus, the search
indexer, Explorer or another thread. A write through ``os.replace`` then fails
with ``WinError 5`` (access denied) and the save is lost. Every writer in the
app and the trainer uses the retry loop here, so the rule is in one place.

The temp file lives in the same folder (a rename cannot cross a disk), is
flushed and ``os.fsync``-ed, and is closed before the replace. Its name carries
the process and thread id, so two writers cannot collide on it.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

LOG = logging.getLogger("trainwebsite.atomicio")

# Five tries over about 1.5 s. A real lock (antivirus, a preview pane) clears
# in far less; a longer wait would only make the page feel stuck.
TRIES = 5
DELAYS = (0.05, 0.15, 0.30, 0.45, 0.55)
LOCK_ERRNOS = {errno.EACCES, errno.EPERM, errno.EBUSY}
LOCK_WINERRORS = {5, 32, 33}


class LockedError(OSError):
    """Another program or thread holds the file open, so it could not be saved."""

    def __init__(self, message: str, path: Path) -> None:
        super().__init__(message)
        self.path = path


def is_lock_error(exc: BaseException) -> bool:
    """True when ``exc`` is Windows saying the file is held open."""

    if isinstance(exc, PermissionError):
        return True
    if not isinstance(exc, OSError):
        return False
    if getattr(exc, "winerror", None) in LOCK_WINERRORS:
        return True
    return exc.errno in LOCK_ERRNOS


def temp_path(path: Path | str) -> Path:
    """A temp name that belongs to one process and one thread."""

    target = Path(path)
    return target.with_name(f"{target.name}.tmp-{os.getpid()}-{threading.get_ident()}")


def atomic_write_json(path: Path | str, payload: Any) -> Path:
    """Write JSON through a temp file and ``os.replace``, retrying a locked file.

    Raises :class:`LockedError` after the last try, with the path in the message.
    The temp file is removed on every failed attempt.
    """

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Same text as the plain writer this replaces: indent 2, sorted keys, one
    # trailing newline. Older files keep loading because the shape did not change.
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    tmp = temp_path(target)
    last: OSError | None = None
    for attempt in range(TRIES):
        try:
            with tmp.open("w", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            # The handle is closed now: Windows cannot replace an open file.
            os.replace(tmp, target)
            return target
        except OSError as exc:
            last = exc
            try:
                tmp.unlink()
            except OSError:
                pass
            if not is_lock_error(exc):
                raise
            if attempt + 1 >= TRIES:
                break
            time.sleep(DELAYS[min(attempt, len(DELAYS) - 1)])
    waited = sum(DELAYS[: TRIES - 1])
    raise LockedError(
        f"cannot save {target}: another program holds the file open "
        f"(tried {TRIES} times over about {waited:.1f} s; the last error was {last})",
        target,
    )


def read_json_retry(
    path: Path | str,
    default: Any = None,
    *,
    tries: int = 4,
    delays: tuple[float, ...] = (0.02, 0.05, 0.10, 0.20),
) -> Any:
    """Read JSON, retrying a lock, then give ``default`` instead of failing.

    A reader can meet the same lock as a writer. A page lists many files, so one
    locked file is skipped with a log line, never raised to the caller.
    """

    target = Path(path)
    last: OSError | None = None
    for attempt in range(tries):
        try:
            with target.open("r", encoding="utf-8") as handle:
                return json.load(handle)
        except FileNotFoundError:
            return default
        except json.JSONDecodeError:
            return default
        except OSError as exc:
            last = exc
            if not is_lock_error(exc):
                return default
            if attempt + 1 < tries:
                time.sleep(delays[min(attempt, len(delays) - 1)])
    LOG.warning("skipped %s: another program holds it open (%s)", target, last)
    return default
