"""Snapshots of the current weights, and the promotion of a new run's result.

One folder per model name under ``exports/`` holds the weights a new run starts
from. Before a run writes anything, the console copies that folder into
``snapshots/<model>-<date>-<time>/``; when the run finishes, its merged result
replaces the weights under the same name. The copy is what makes a roll back
possible, and the same name is what keeps the Server and Chat pages working.

Nothing here deletes an export or a checkpoint: a roll back writes the weights
of a snapshot back into the model folder, and a delete removes one snapshot
folder only.
"""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from . import config

LOG = logging.getLogger("trainwebsite.snapshots")

# 20 GB: below this the owner gets a plain warning on the page.
LOW_FREE_BYTES = 20 * 1024**3
_MANIFEST = "snapshot.json"
# Written into a snapshot folder while it is being copied. The folder is only a
# snapshot once ``snapshot.json`` exists; a folder with this marker and no
# record is a copy whose process died, and the next server start removes it.
_COPYING = ".copying"
_LINEAGE = "lineage.json"
_ID = re.compile(r"[A-Za-z0-9._-]{1,160}")

_BUSY_LOCK = threading.Lock()
_BUSY: str | None = None


class SnapshotError(RuntimeError):
    """A snapshot or a restore failed, with a message the owner can act on."""


class SnapshotCancelled(SnapshotError):
    """The owner stopped the run while its snapshot was being copied.

    It is not a failure: the half-copied folder is removed, and the run says it
    stopped before the trainer started.
    """


class SnapshotInUse(SnapshotError):
    """A snapshot is the base of the current lineage and must not be deleted."""

    def __init__(self, dependency: dict[str, Any]) -> None:
        self.dependency = dependency
        self.snapshot_id = str(dependency.get("snapshot") or "")
        self.run_id = str(dependency.get("run_id") or "") or None
        self.model = str(dependency.get("model") or "")
        run = self.run_id or "no run id was recorded"
        super().__init__(
            f"Snapshot {self.snapshot_id} is the base of the current {self.model} "
            f"lineage; run {run} depends on it. Roll back to another snapshot first."
        )


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def root() -> Path:
    """Where snapshots live. Read through config so a test can point it elsewhere."""

    return Path(config.SNAPSHOTS)


def _valid_folder(folder: str) -> str:
    text = str(folder or "").strip()
    if not _ID.fullmatch(text) or text in {".", ".."}:
        raise SnapshotError(f"{text!r} is not a model folder name")
    return text


def model_dir(folder: str) -> Path:
    """``exports/<folder>``, refusing anything that escapes the exports root.

    A folder name that a run or a snapshot recorded before a rename resolves
    through the alias table, so a roll back and a merge still find the weights.
    """

    name = _valid_folder(config.modelnames.resolve(str(folder or "").strip()))
    path = config.model_folder(name).resolve()
    if not config.is_model_path(path):
        raise SnapshotError(
            f"model folder {name!r} is not inside a model root "
            f"({', '.join(str(root) for root in config.MODEL_ROOTS)})"
        )
    return path


def _read(path: Path) -> dict[str, Any]:
    payload = config.read_json(path, {}) or {}
    return payload if isinstance(payload, dict) else {}


def lineage(folder: str) -> dict[str, Any]:
    """What the console recorded about the weights now in the model folder."""

    try:
        return _read(model_dir(folder) / _LINEAGE)
    except SnapshotError:
        return {}


def _whole(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def token_split(folder: str) -> dict[str, Any]:
    """The ledger split for one model folder: base, ours, and the sum.

    ``base_tokens`` is what the weights already carried when this folder started
    (a vendor base counts its published training). ``own_tokens`` is what our
    own runs added. ``tokens_total`` is always the sum, so the two fields can
    never disagree with the number the pages show.
    """

    payload = lineage(folder)
    base = _whole(payload.get("base_tokens"))
    own = _whole(payload.get("own_tokens"))
    if not (base + own):
        # Older lineage files predate the split: their total is all we know, and
        # it counts as ours because there is no base half to name.
        for key in ("tokens_total", "tokens"):
            value = _whole(payload.get(key))
            if value:
                own = value
                break
    # Every run ever made for this model counts, not only the last merge. The
    # lineage record can lag (a run that stopped before a merge, or a folder
    # that was rolled back), so the run ledger wins when it is larger.
    try:
        from . import metrics

        key = config.modelnames.resolve(folder) or folder
        usage = metrics.model_usage().get(key) or {}
        own = max(own, _whole(usage.get("tokens")))
    except Exception:  # noqa: BLE001 - a ledger read must not hide the base
        pass
    total = base + own
    return {
        "base_tokens": base,
        "own_tokens": own,
        "tokens_total": total,
        "base_model": payload.get("base_model"),
        "base_tokens_kind": payload.get("base_tokens_kind"),
        "base_tokens_source": payload.get("base_tokens_source"),
        "steps_total": _whole(payload.get("steps_total") or payload.get("step")),
    }


def base_tokens(folder: str) -> int:
    """Tokens the current weights have already seen. 0 until a first merge."""

    return int(token_split(folder)["tokens_total"])


def base_step(folder: str) -> int:
    """Steps the current weights have seen, across every merge into this name.

    ``steps_total`` adds up the merged checkpoints. Older lineage files only
    have ``step``, the step of the last merged checkpoint, so they fall back to
    that rather than showing 0.
    """

    payload = lineage(folder)
    for key in ("steps_total", "step"):
        try:
            value = int(payload.get(key) or 0)
        except (TypeError, ValueError):
            value = 0
        if value:
            return value
    return 0


def readable_size(value: int | float | None) -> str:
    size = float(value or 0)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit in {"B", "KB"} else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def folder_bytes(path: Path) -> int:
    total = 0
    try:
        for item in path.rglob("*"):
            if item.is_file():
                try:
                    total += item.stat().st_size
                except OSError:
                    continue
    except OSError:
        return total
    return total


# ------------------------------------------------------------------ busy guard
def busy() -> str | None:
    """What long weight operation is running, if any."""

    with _BUSY_LOCK:
        return _BUSY


def _begin(what: str) -> None:
    global _BUSY
    with _BUSY_LOCK:
        if _BUSY:
            raise HTTPException(status_code=409, detail=f"{_BUSY} is running; wait for it")
        _BUSY = what


def _end() -> None:
    global _BUSY
    with _BUSY_LOCK:
        _BUSY = None


# ------------------------------------------------------------------- snapshots
def snapshot_dir(snapshot_id: str) -> Path:
    text = str(snapshot_id or "").strip()
    if not _ID.fullmatch(text) or text in {".", ".."}:
        raise SnapshotError("invalid snapshot id")
    base = root().resolve()
    path = (base / text).resolve()
    if not path.is_relative_to(base) or not path.is_dir():
        raise SnapshotError(f"snapshot {text!r} is not on disk")
    return path


def _summary(folder: Path) -> dict[str, Any]:
    payload = _read(folder / _MANIFEST)
    size = payload.get("bytes")
    try:
        size = int(size or 0)
    except (TypeError, ValueError):
        size = 0
    if size <= 0:
        size = folder_bytes(folder)
    return {
        "id": folder.name,
        "model": payload.get("model") or folder.name.rsplit("-", 2)[0],
        "name": payload.get("name") or payload.get("model") or folder.name,
        "folder": payload.get("folder") or payload.get("model"),
        "created_at": payload.get("created_at"),
        "step": payload.get("step") or 0,
        "tokens_total": payload.get("tokens_total") or 0,
        "base_tokens": payload.get("base_tokens") or 0,
        "own_tokens": payload.get("own_tokens"),
        "bytes": size,
        "size": readable_size(size),
        "note": payload.get("note") or "",
        "kind": payload.get("kind") or "before-run",
        "run_id": payload.get("run_id"),
        "continued_from": payload.get("continued_from"),
        "merged": bool(payload.get("merged")),
    }


def list_all() -> list[dict[str, Any]]:
    """Every snapshot, newest first. A folder without a manifest is not listed."""

    base = root()
    if not base.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for folder in sorted(base.iterdir()):
        if not folder.is_dir() or not (folder / _MANIFEST).is_file():
            continue
        if folder.name.startswith("."):
            continue
        items.append(_summary(folder))
    # Newest first; the id breaks a tie when two snapshots share a second.
    items.sort(
        key=lambda item: (str(item.get("created_at") or ""), str(item.get("id") or "")),
        reverse=True,
    )
    return items


def clean_partials() -> list[str]:
    """Remove snapshot folders a dead process left half-copied.

    A folder is only a snapshot once ``snapshot.json`` exists. A folder that
    still carries the ``.copying`` marker is a copy in progress: it is left
    alone while its process is alive, and removed when that process is gone.
    Nothing else is touched.
    """

    base = root()
    if not base.is_dir():
        return []
    removed: list[str] = []
    for folder in sorted(base.iterdir()):
        if not folder.is_dir() or folder.name.startswith("."):
            continue
        if (folder / _MANIFEST).is_file():
            continue
        marker = folder / _COPYING
        if not marker.is_file():
            continue
        payload = _read(marker)
        pid = payload.get("pid")
        if isinstance(pid, int) and config.pid_alive(pid):
            continue
        shutil.rmtree(folder, ignore_errors=True)
        removed.append(folder.name)
        LOG.info("removed the half-copied snapshot %s", folder.name)
    return removed


def disk() -> dict[str, Any]:
    """Space used by the snapshots, and space left on that drive."""

    base = root()
    used = folder_bytes(base) if base.is_dir() else 0
    try:
        usage = shutil.disk_usage(base if base.is_dir() else Path(config.PROJECT))
        free, total = usage.free, usage.total
    except OSError:
        free, total = 0, 0
    return {
        "path": str(base),
        "used_bytes": used,
        "used": readable_size(used),
        "free_bytes": free,
        "free": readable_size(free),
        "total_bytes": total,
        "total": readable_size(total),
        "low": bool(free and free < LOW_FREE_BYTES),
        "low_limit": readable_size(LOW_FREE_BYTES),
    }


def snapshot_model(
    folder: str,
    *,
    note: str = "",
    kind: str = "before-run",
    tokens_total: int | None = None,
    step: int | None = None,
    progress: Callable[[int, int], None] | None = None,
    cancel: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Copy the weights of one model folder into a new snapshot folder.

    ``progress(copied, total)`` is called as each file lands, so the page can say
    how far a 13.8 GB copy has got instead of showing a spinner and no reason.
    ``cancel()`` is checked between 64 MB blocks: when it says true, the copy
    stops and the half-copied folder is removed, so a stopped run does not spend
    minutes on weights it no longer needs, and leaves no 9 GB of hidden files.
    """

    source = model_dir(folder)
    if not (source / "config.json").is_file():
        raise SnapshotError(
            f"{source} has no config.json, so there are no weights to copy; "
            "a run cannot start without a snapshot"
        )
    _begin(f"a snapshot of {folder}")
    try:
        base = root()
        # A snapshot is a full copy of the weights: refuse before the disk fills.
        total = folder_bytes(source)
        try:
            config.check_free_space(base.parent, total, what=f"a snapshot of {folder}")
        except RuntimeError as exc:
            raise SnapshotError(f"{exc}. The run did not start.") from exc
        base.mkdir(parents=True, exist_ok=True)
        target = base / f"{folder}-{_stamp()}"
        if target.exists():
            target = base / f"{folder}-{_stamp()}-{secrets.token_hex(2)}"
        # The page names a snapshot by the model and the date it was taken, so
        # a roll back target is never a bare folder name.
        moment = " ".join(target.name.rsplit("-", 2)[-2:])
        lineage_now = lineage(folder)
        payload = {
            "model": folder,
            "name": f"{config.modelnames.display_name(folder)} · {moment}",
            "folder": folder,
            "kind": kind,
            "created_at": _now(),
            "step": int(step if step is not None else base_step(folder)),
            "steps_total": _whole(lineage_now.get("steps_total") or lineage_now.get("step")),
            "tokens_total": int(tokens_total if tokens_total is not None else base_tokens(folder)),
            # Keep the merge the weights came from on the snapshot too, so a
            # roll back can restore the provenance and not only the bytes.
            "run_id": lineage_now.get("run_id"),
            "continued_from": lineage_now.get("continued_from"),
            "merged": bool(lineage_now.get("merged") or lineage_now.get("run_id")),
            "note": note,
        }
        copied = 0
        # The marker makes a folder this copy is still writing distinguishable
        # from a finished snapshot, so a later start can clear what a crash left.
        target.mkdir(parents=True, exist_ok=True)
        config.write_json(
            target / _COPYING,
            {"pid": os.getpid(), "model": folder, "started_at": _now()},
        )

        def _copy(one: str, two: str) -> str:
            """Copy one file in 64 MB pieces, so the progress line moves."""

            nonlocal copied
            with open(one, "rb") as source_file, open(two, "wb") as target_file:
                while True:
                    if cancel is not None and cancel():
                        raise SnapshotCancelled(
                            f"the snapshot copy of {folder} was stopped at "
                            f"{copied / 1e9:.1f} GB of {total / 1e9:.1f} GB"
                        )
                    block = source_file.read(64 * 1024 * 1024)
                    if not block:
                        break
                    target_file.write(block)
                    copied += len(block)
                    if progress is not None:
                        try:
                            progress(copied, total)
                        except Exception:  # noqa: BLE001 - a progress line must not stop a copy
                            LOG.debug("snapshot progress callback failed", exc_info=True)
            shutil.copystat(one, two)
            return two

        try:
            shutil.copytree(source, target, copy_function=_copy, dirs_exist_ok=True)
        except SnapshotCancelled as exc:
            shutil.rmtree(target, ignore_errors=True)
            raise SnapshotCancelled(
                f"{exc}, so the half-copied folder was removed and the trainer never started"
            ) from exc
        except (OSError, shutil.Error) as exc:
            shutil.rmtree(target, ignore_errors=True)
            raise SnapshotError(
                f"could not copy {source} into a snapshot: {exc}. The run did not start."
            ) from exc
        split = token_split(folder)
        payload["base_tokens"] = split["base_tokens"]
        payload["own_tokens"] = split["own_tokens"]
        payload["base_model"] = split.get("base_model")
        payload["base_tokens_kind"] = split.get("base_tokens_kind")
        payload["base_tokens_source"] = split.get("base_tokens_source")
        payload["bytes"] = folder_bytes(target)
        payload["size"] = readable_size(payload["bytes"])
        try:
            (target / _COPYING).unlink()
        except OSError:
            pass
        try:
            config.write_json(target / _MANIFEST, payload)
        except OSError as exc:
            shutil.rmtree(target, ignore_errors=True)
            raise SnapshotError(
                f"could not write the snapshot record: {exc}. The run did not start."
            ) from exc
        LOG.info("snapshot %s (%s)", target.name, payload["size"])
        return _summary(target)
    finally:
        _end()


# ------------------------------------------------------------------ promotion
def _swap_in(target: Path, source: Path) -> None:
    """Replace ``target`` with ``source``: old aside, new in, old away."""

    parent = target.parent
    token = secrets.token_hex(3)
    incoming = parent / f".{target.name}.incoming-{token}"
    previous = parent / f".{target.name}.previous-{token}"
    if incoming.exists():
        shutil.rmtree(incoming, ignore_errors=True)
    try:
        source.rename(incoming)
    except OSError:
        shutil.copytree(source, incoming)
    try:
        target.rename(previous)
    except OSError as exc:
        shutil.rmtree(incoming, ignore_errors=True)
        raise SnapshotError(f"could not move the current weights aside: {exc}") from exc
    try:
        incoming.rename(target)
    except OSError as exc:
        previous.rename(target)
        shutil.rmtree(incoming, ignore_errors=True)
        raise SnapshotError(f"could not put the new weights in place: {exc}") from exc
    shutil.rmtree(previous, ignore_errors=True)


def promote(
    folder: str,
    merged: Path,
    *,
    run_id: str | None,
    tokens_total: int,
    step: int = 0,
    base: str = "",
    note: str = "",
    check: dict[str, Any] | None = None,
    steps_total: int | None = None,
) -> dict[str, Any]:
    """Make ``merged`` the current weights of ``folder``, same name."""

    target = model_dir(folder)
    if not merged.is_dir() or not (merged / "config.json").is_file():
        raise SnapshotError(f"{merged} is not a model folder; nothing to promote")
    _begin(f"the merge into {folder}")
    try:
        # The base half of the ledger survives a merge; only our own half grows.
        previous = token_split(folder)
        previous_lineage = lineage(folder)
        _swap_in(target, merged)
        base_count = _whole(previous.get("base_tokens"))
        own_count = max(0, int(tokens_total or 0) - base_count)
        payload = {
            "model": folder,
            "name": config.modelnames.display_name(folder),
            "folder": folder,
            "base": base,
            "run_id": run_id,
            "merged": True,
            # The run whose merged weights this checkpoint started from. The
            # next run reads this chain; a rollback must keep it.
            "continued_from": previous_lineage.get("run_id"),
            "base_step": _whole(
                previous_lineage.get("steps_total") or previous_lineage.get("step")
            ),
            "weights_manifest": "manifest.json",
            "date": _now(),
            "step": int(step or 0),
            # The step of this checkpoint, and the sum of every merge into this
            # name. The picker and the Server card show the sum.
            "steps_total": int(steps_total if steps_total is not None else (step or 0)),
            "tokens_total": int(tokens_total or 0),
            "base_tokens": base_count,
            "own_tokens": own_count,
            "base_model": previous.get("base_model") or base or None,
            "base_tokens_kind": previous.get("base_tokens_kind"),
            "base_tokens_source": previous.get("base_tokens_source"),
            "note": note,
            "check": check or {},
        }
        config.write_json(target / _LINEAGE, payload)
        LOG.info("promoted %s into %s (%s tokens)", merged, target, tokens_total)
        return payload
    finally:
        _end()


def usable_checkpoint(run_id: str) -> Path | None:
    """The newest checkpoint of this run that holds a full adapter, if any.

    A stopped or failed run keeps its work when it saved one of these. The
    newest is the one a merge uses, so a run that saved nothing has nothing to
    merge and the weights stay as they were.
    """

    root = config.run_dir(run_id) / "checkpoints"
    try:
        folders = sorted(path for path in root.iterdir() if path.is_dir())
    except OSError:
        return None
    for folder in reversed(folders):
        if (folder / "adapter.json").is_file() and (folder / "adapter.safetensors").is_file():
            return folder
    return None


def _checkpoint_facts(checkpoint: Path) -> tuple[int, int]:
    """``(tokens_seen, step)`` as the checkpoint itself recorded them.

    The run status is written at an eval, so a run stopped between two evals
    would report fewer tokens than its last checkpoint holds. The checkpoint
    file is the record of what was actually saved.
    """

    payload = _read(checkpoint / "state.json")
    try:
        seen = int(payload.get("tokens_seen") or 0)
    except (TypeError, ValueError):
        seen = 0
    try:
        step = int(payload.get("step") or 0)
    except (TypeError, ValueError):
        step = 0
    return seen, step


def _check_sidecars(folder: Path, run_id: str, log_path: Path) -> dict[str, Any]:
    """Load a merged folder and check its sidecars are closed as exported.

    The check runs before the folder becomes the current weights, so a merge
    that changes the graph never replaces a working model.
    """

    script = config.TRAINER / "checkbase.py"
    if not script.is_file():
        raise SnapshotError("trainer/checkbase.py is missing; the merge was not kept")
    argv = [
        sys.executable,
        "-u",
        str(script),
        "--model",
        str(folder),
        "--run-dir",
        str(config.run_dir(run_id)),
    ]
    try:
        done = subprocess.run(
            argv,
            cwd=str(config.ROOT),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=1800,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SnapshotError(f"could not check the merged weights: {exc}") from exc
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"\n[{_now()}] sidecar check on {folder}\n")
        handle.write(done.stdout or "")
        handle.write(done.stderr or "")
    if done.returncode != 0:
        reason = (done.stderr or done.stdout or "").strip().splitlines()
        why = reason[-1] if reason else f"exit code {done.returncode}"
        raise SnapshotError(
            "the merged weights did not load with the sidecars closed as they "
            f"were exported ({why}). The old weights are unchanged."
        )
    # The check prints its own log lines before the report, so take the last
    # JSON object in the output instead of the whole stream.
    text = done.stdout or ""
    start, end = text.find("{"), text.rfind("}")
    report: dict[str, Any] = {}
    if 0 <= start < end:
        try:
            parsed = json.loads(text[start : end + 1])
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            report = parsed
    return report


def merge_and_promote(run_id: str) -> dict[str, Any]:
    """Merge a run's adapter into the current weights of its model.

    The merge runs in a subprocess because it loads the base in bf16 on the CPU,
    exactly like the Export page does. The result is written into a staging
    folder, checked, then swapped in, so the model folder is never half written
    and a merge that changes the graph is never kept.

    A run that finished, was stopped by hand or stopped on an error all come
    through here: the newest checkpoint is the work that is kept.
    """

    cfg = config.read_json(config.run_dir(run_id) / "config.json", {}) or {}
    folder = str(cfg.get("model_folder") or cfg.get("model") or "")
    if not folder:
        raise SnapshotError("the run config has no model folder to merge into")
    target = model_dir(folder)
    if not target.is_dir():
        raise SnapshotError(f"the model folder {target} is gone; nothing to merge into")
    base_path = Path(str(cfg.get("model_path") or ""))
    if not base_path.is_dir():
        # A run recorded before the folder was renamed points at the same model
        # under the old name, which the alias table resolves.
        renamed = config.model_folder(config.modelnames.resolve(base_path.name))
        if renamed.is_dir():
            base_path = renamed
    if not base_path.is_dir():
        raise SnapshotError("the run records no base weights; cannot merge")
    checkpoint = usable_checkpoint(run_id)
    if checkpoint is None:
        raise SnapshotError("the run saved no checkpoint, so there is nothing to merge")
    seen, step = _checkpoint_facts(checkpoint)
    if not seen:
        status = config.read_json(config.run_dir(run_id) / "status.json", {}) or {}
        try:
            seen = int(status.get("tokens_seen") or 0)
            step = step or int(status.get("step") or 0)
        except (TypeError, ValueError):
            seen, step = 0, step
    tokens_total = base_tokens(folder) + seen
    steps_total = base_step(folder) + int(step or 0)
    staging = Path(config.OUT_EXPORTS) / run_id / "current"
    if staging.exists():
        shutil.rmtree(staging, ignore_errors=True)
    # A sharded base is merged one shard at a time. Loading it whole in bf16 on
    # the host is 14 GB for the 7B model, and transformers ran out of memory at
    # a 512 MB concat. The streaming merge peaks at one tensor instead.
    stream = (target / "model.safetensors.index.json").is_file()
    if stream:
        script = config.TRAINER / "merge_stream.py"
        argv = [
            sys.executable,
            "-u",
            str(script),
            "--run-dir",
            str(config.run_dir(run_id)),
            "--base",
            str(target),
            "--out",
            str(staging),
        ]
    else:
        script = config.TRAINER / "export.py"
        argv = [
            sys.executable,
            "-u",
            str(script),
            "--run-dir",
            str(config.run_dir(run_id)),
            "--kind",
            "merged",
            "--quant",
            "bf16",
            "--out-dir",
            str(staging),
            "--overwrite",
            "--tokens-total",
            str(tokens_total),
        ]
    log_path = config.run_dir(run_id) / "merge.log"
    # A base trusted by record, not by a manifest, was loaded by the run only
    # with the trainer's opt-in. The merge must use that same decision, or it
    # refuses the base after the run already trained on it.
    job = config.read_json(config.run_dir(run_id) / "job.json", {})
    job_env = job.get("env") if isinstance(job, dict) else {}
    env = {**os.environ, "BUBBA_RUNS": str(config.RUNS)}
    if str((job_env or {}).get("TRAINWEBSITE_ALLOW_UNVERIFIED") or "") == "1":
        env["TRAINWEBSITE_ALLOW_UNVERIFIED"] = "1"
    with log_path.open("ab") as handle:
        handle.write(f"\n[{_now()}] merging {run_id} into {target}\n".encode())
        handle.flush()
        try:
            code = subprocess.call(
                argv,
                cwd=str(config.ROOT),
                stdin=subprocess.DEVNULL,
                stdout=handle,
                stderr=subprocess.STDOUT,
                env=env,
            )
        except OSError as exc:
            raise SnapshotError(f"could not run the merge: {exc}") from exc
    if code != 0 or not (staging / "config.json").is_file():
        shutil.rmtree(staging, ignore_errors=True)
        raise SnapshotError(
            f"the merge exited with code {code}; see {log_path.name} in the run folder. "
            "The old weights are unchanged."
        )
    # The merged folder must load with the sidecars closed the way it was
    # exported. A folder that fails this never becomes the current weights.
    if stream:
        # A 7B will not fit on the card for a load check. The streaming merge
        # refuses to write unless every base tensor is present and every adapted
        # tensor was found, and it records that below; that is the check here.
        record = _read(staging / "merge_record.json")
        if not record or not record.get("tensors_changed"):
            shutil.rmtree(staging, ignore_errors=True)
            raise SnapshotError(
                "the streaming merge wrote no record of the tensors it changed. "
                "The old weights are unchanged."
            )
        report = record
    else:
        try:
            report = _check_sidecars(staging, run_id, log_path)
        except SnapshotError:
            shutil.rmtree(staging, ignore_errors=True)
            raise
    payload = promote(
        folder,
        staging,
        run_id=run_id,
        tokens_total=tokens_total,
        step=step,
        base=folder,
        note=f"merged from run {run_id}",
        check=report,
        steps_total=steps_total,
    )
    return {
        "ok": True,
        "folder": folder,
        "model": folder,
        "tokens_total": tokens_total,
        "tokens_this_run": seen,
        "step": step,
        "steps_total": steps_total,
        "checkpoint": checkpoint.name,
        "check": report,
        "message": (
            f"{folder} now holds run {run_id} ({checkpoint.name}): "
            f"{tokens_total:,} tokens and {steps_total:,} steps seen"
        ),
        "lineage": payload,
    }


# --------------------------------------------------------------------- actions
def rollback(snapshot_id: str) -> dict[str, Any]:
    """Snapshot the current weights, then put the chosen snapshot back."""

    source = snapshot_dir(snapshot_id)
    payload = _read(source / _MANIFEST)
    folder = _valid_folder(str(payload.get("folder") or payload.get("model") or ""))
    guard = snapshot_model(
        folder,
        note=f"taken before rolling back to {source.name}",
        kind="before-rollback",
    )
    _begin(f"the roll back to {source.name}")
    try:
        target = model_dir(folder)
        # Stage beside the target, so the swap stays on one disk.
        staging = target.parent / f".{folder}.rollback-{secrets.token_hex(3)}"
        shutil.copytree(source, staging)
        (staging / _MANIFEST).unlink(missing_ok=True)
        _swap_in(target, staging)
        tokens = int(payload.get("tokens_total") or 0)
        # The snapshot folder carries the lineage of its weights. Restore that
        # chain, then say which snapshot was used: a rollback to a merged
        # checkpoint is still a continuation, not a run with no provenance.
        restored = _read(target / _LINEAGE)
        config.write_json(
            target / _LINEAGE,
            {
                **restored,
                "model": folder,
                "name": config.modelnames.display_name(folder),
                "folder": folder,
                "base": source.name,
                "run_id": restored.get("run_id"),
                "merged": bool(restored.get("merged") or restored.get("run_id")),
                "continued_from": restored.get("continued_from"),
                "date": _now(),
                "step": int(payload.get("step") or restored.get("step") or 0),
                "steps_total": int(
                    payload.get("steps_total")
                    or restored.get("steps_total")
                    or payload.get("step")
                    or 0
                ),
                "tokens_total": tokens,
                "rolled_back_to": source.name,
                "note": f"rolled back to snapshot {source.name}",
            },
        )
    finally:
        _end()
    return {
        "ok": True,
        "snapshot": source.name,
        "model": folder,
        "guard_snapshot": guard["id"],
        "tokens_total": int(payload.get("tokens_total") or 0),
        "message": (
            f"{folder} now holds snapshot {source.name}; the weights it replaced "
            f"are in snapshot {guard['id']}"
        ),
    }


def dependency(snapshot_id: str) -> dict[str, Any]:
    """Say whether the current lineage names this snapshot as its base.

    A roll back records the source snapshot in both ``base`` and
    ``rolled_back_to``. That snapshot is the provenance of the current weights;
    deleting it would remove the only record of where they came from.
    """

    source = snapshot_dir(snapshot_id)
    payload = _read(source / _MANIFEST)
    model = _valid_folder(str(payload.get("folder") or payload.get("model") or ""))
    current = lineage(model)
    base = str(current.get("base") or "")
    rolled = str(current.get("rolled_back_to") or "")
    blocked = source.name in {base, rolled}
    run_id = current.get("run_id") or payload.get("run_id")
    return {
        "snapshot": source.name,
        "model": model,
        "run_id": run_id,
        "blocked": blocked,
        "base": base or None,
        "rolled_back_to": rolled or None,
    }


def delete(snapshot_id: str) -> dict[str, Any]:
    """Remove one snapshot folder. Nothing else is touched."""

    dep = dependency(snapshot_id)
    if dep["blocked"]:
        raise SnapshotInUse(dep)
    folder = snapshot_dir(snapshot_id)
    _begin(f"the delete of {folder.name}")
    try:
        shutil.rmtree(folder)
    except OSError as exc:
        raise SnapshotError(f"could not delete {folder}: {exc}") from exc
    finally:
        _end()
    return {"ok": True, "snapshot": folder.name, "message": f"deleted snapshot {folder.name}"}


def current() -> list[dict[str, Any]]:
    """The weights each model name points at now."""

    out: list[dict[str, Any]] = []
    for folder in config.modelnames.table():
        path = config.model_folder(folder)
        if not (path / "config.json").is_file():
            continue
        payload = lineage(folder)
        # One number: base training plus every run of that model. The lineage
        # total alone is the last merge, so it lags a run that has not merged.
        split = token_split(folder)
        tokens = int(split.get("tokens_total") or 0)
        out.append(
            {
                "folder": folder,
                "name": config.modelnames.display_name(folder),
                "tokens_total": tokens,
                "base_tokens": int(split.get("base_tokens") or 0),
                "own_tokens": int(split.get("own_tokens") or 0),
                "step": int(payload.get("step") or 0),
                "steps_total": int(payload.get("steps_total") or 0),
                "date": payload.get("date"),
                "run_id": payload.get("run_id"),
                "base": payload.get("base"),
                "note": payload.get("note") or "",
            }
        )
    return out


def state() -> dict[str, Any]:
    """Everything the Snapshots page shows, in one call."""

    items = list_all()
    target = config.target_tokens()
    for item in items:
        tokens = int(item.get("tokens_total") or 0)
        item["percent"] = round(tokens / target * 100, 2) if target else None
    models = current()
    for item in models:
        item["percent"] = round(item["tokens_total"] / target * 100, 2) if target else None
    return {
        "items": items,
        "models": models,
        "count": len(items),
        "disk": disk(),
        "target_tokens": target,
        "busy": busy(),
        "low_warning": (
            f"Only {disk()['free']} is free on that drive. Keep at least "
            f"{readable_size(LOW_FREE_BYTES)} for the next snapshot and merge."
            if disk()["low"]
            else None
        ),
    }
