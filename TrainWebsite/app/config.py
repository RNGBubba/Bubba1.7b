"""Paths, model registry and small shared helpers for the trainer UI."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import psutil
from fastapi import HTTPException, Request

from . import atomicio, modelnames, modelnotes

ROOT = Path(__file__).resolve().parent.parent
PROJECT = ROOT.parent
RUNS = Path(os.environ.get("BUBBA_RUNS") or (ROOT / "runs"))
DATA = ROOT / "data"
DATA_JOBS = DATA / "jobs"
OUT_EXPORTS = ROOT / "exports"

# The one file that says where the big folders live, so no path is written in
# two places. The model we train and the datasets we train on sit on the SSD;
# the older archive stays on the hard disk. A relative entry is read from the
# project folder, and a checkout without this file keeps the old layout.
PATHS_FILE = PROJECT / "configs" / "paths.json"
# Every big folder is named here and nowhere else. A fresh checkout, or a
# machine with no E: or F: drive, starts on the folders inside the project.
_DEFAULT_PATHS: dict[str, Any] = {
    # The folder ``ensure_dirs`` makes, so a fresh checkout shows Models as
    # ready instead of missing.
    "model_roots": ["TrainWebsite/exports"],
    "datasets_root": "TrainWebsite/data/datasets",
    "snapshots_root": "snapshots",
    "gguf_root": "cache/gguf",
    "token_cache_root": "cache/tokenized",
    "evalscope_root": "tools/evalscope",
    "backup_root": "../BubbaAI-backups",
}
PATHS_KEYS = (
    "model_roots",
    "datasets_root",
    "snapshots_root",
    "gguf_root",
    "token_cache_root",
    "evalscope_root",
    "backup_root",
)
# The owner's backup budget. The page shows what the folder holds against it.
BACKUP_LIMIT_BYTES = 400 * 1024**3
PATH_LABELS = {
    "model_roots": "Models",
    "datasets_root": "Datasets",
    "snapshots_root": "Snapshots",
    "gguf_root": "GGUF cache",
    "token_cache_root": "Token cache",
    "evalscope_root": "EvalScope",
    "backup_root": "Backups",
}
PATH_NOTES = {
    "model_roots": "one folder per model; a new model is made in the first one",
    "datasets_root": "downloaded datasets, one folder per dataset",
    "snapshots_root": "a copy of the weights before every run, for a roll back",
    "gguf_root": "the GGUF files the llama.cpp engine serves",
    "token_cache_root": "pre-tokenised rows, one folder per dataset; safe to delete",
    "evalscope_root": "the EvalScope install and its benchmark reports",
    "backup_root": "the rotating workspace backups; measured against 400 GB",
}


def _read_paths() -> dict[str, Any]:
    try:
        payload = json.loads(PATHS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        payload = {}
    return payload if isinstance(payload, dict) else {}


def _absolute(value: Any, default: str) -> Path:
    raw = str(value or default).strip()
    path = Path(raw).expanduser()
    return path if path.is_absolute() else (PROJECT / path)


_PATHS = _read_paths()
# New model folders are made in the first root; every root is searched for the
# weights a run, a merge or a roll back reads.
MODEL_ROOTS: list[Path] = []
# The dataset shards the trainer reads, by dataset id.
DATASETS = Path("")
# One folder per model name holds the weights a run starts from. A copy of that
# folder goes here before every run, so a run can always be undone.
SNAPSHOTS = Path("")
# The GGUF files the llama.cpp engine serves.
GGUF = Path("")
# Pre-tokenised rows a run may read instead of the parquet or jsonl files.
TOKEN_CACHE = Path("")
# The EvalScope install: its own venv, its caches and its benchmark reports.
EVALSCOPE = Path("")
# The rotating workspace backups. The overview page sizes this folder against
# the owner's 400 GB budget.
BACKUP = Path("")
# The gguf Python package the converter needs; empty when the project uses the
# package already in the venv.
CONVERTER_PATH = ""
# The public repo id the setup page and the download helper name. Change this
# one value when our own weights move; the README and the page read it.
MODEL_SOURCE = ""


def _apply_paths() -> None:
    """Read names out of ``_PATHS`` into the module globals every caller uses."""

    global MODEL_ROOTS, DATASETS, SNAPSHOTS, GGUF, TOKEN_CACHE, EVALSCOPE, BACKUP
    global CONVERTER_PATH, MODEL_SOURCE
    MODEL_ROOTS = [
        _absolute(item, "TrainWebsite/exports")
        for item in (_PATHS.get("model_roots") or _DEFAULT_PATHS["model_roots"])
    ] or [_absolute("TrainWebsite/exports", "TrainWebsite/exports")]
    DATASETS = _absolute(_PATHS.get("datasets_root"), _DEFAULT_PATHS["datasets_root"])
    SNAPSHOTS = _absolute(_PATHS.get("snapshots_root"), _DEFAULT_PATHS["snapshots_root"])
    GGUF = _absolute(_PATHS.get("gguf_root"), _DEFAULT_PATHS["gguf_root"])
    TOKEN_CACHE = _absolute(_PATHS.get("token_cache_root"), _DEFAULT_PATHS["token_cache_root"])
    EVALSCOPE = _absolute(_PATHS.get("evalscope_root"), _DEFAULT_PATHS["evalscope_root"])
    BACKUP = _absolute(_PATHS.get("backup_root"), _DEFAULT_PATHS["backup_root"])
    CONVERTER_PATH = str(_PATHS.get("converter_path") or "")
    MODEL_SOURCE = str(_PATHS.get("model_source") or "").strip()
    # Hugging Face writes its cache under the user profile on C: unless told
    # otherwise, and this project keeps nothing there. An owner's own HF_HOME
    # still wins; a fresh machine gets a cache beside its dataset folder.
    os.environ.setdefault("HF_HOME", str(DATASETS / ".hf-cache"))


_apply_paths()


def base_model_path() -> Path | None:
    """The frozen base folder named by ``base_model``, or None.

    This is a check-only path.  It is deliberately not part of the settings
    folder editor: the base is one large folder, not a cache the page may move
    without a person choosing it.
    """

    raw = str(_PATHS.get("base_model") or "").strip()
    if not raw:
        return None
    return _absolute(raw, raw)


def trainer_python() -> str:
    """The interpreter a job that needs torch starts under.

    The site's own environment holds the web app only. The trainer, the doctor
    and the internals view import torch, so they start under the interpreter
    named by ``trainer_python`` in ``configs/paths.json``. An empty or missing
    value falls back to the running interpreter, and the log says why a run will
    then stop at ``import torch``.
    """

    raw = str(_PATHS.get("trainer_python") or "").strip()
    if raw:
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = PROJECT / path
        if path.is_file():
            return str(path)
        logging.getLogger("trainwebsite").warning(
            "trainer_python does not exist: %s; torch jobs start under %s, which has no torch",
            path,
            sys.executable,
        )
    return sys.executable


def reload_paths() -> dict[str, Any]:
    """Read ``configs/paths.json`` again and use it at once.

    ``save_paths`` changes the file, so a test that writes a temporary one, or an
    owner who edits the file by hand, needs one call to put the process back on
    the real folders.
    """

    _PATHS.clear()
    _PATHS.update(_read_paths())
    _apply_paths()
    from . import llamacpp  # noqa: PLC0415 - reads the new GGUF folder at import

    llamacpp.use_paths()
    return paths_payload()


def paths_payload() -> dict[str, Any]:
    """The path settings as the page and the file see them."""

    payload = {key: _PATHS.get(key) for key in PATHS_KEYS if _PATHS.get(key)}
    payload.setdefault("model_roots", [str(item) for item in MODEL_ROOTS])
    payload.setdefault("datasets_root", str(DATASETS))
    payload.setdefault("snapshots_root", str(SNAPSHOTS))
    payload.setdefault("gguf_root", str(GGUF))
    payload.setdefault("token_cache_root", str(TOKEN_CACHE))
    payload.setdefault("evalscope_root", str(EVALSCOPE))
    payload.setdefault("backup_root", str(BACKUP))
    if _PATHS.get("converter_path"):
        payload["converter_path"] = _PATHS["converter_path"]
    if _PATHS.get("trainer_python"):
        payload["trainer_python"] = _PATHS["trainer_python"]
    if MODEL_SOURCE:
        payload["model_source"] = MODEL_SOURCE
    return payload


def save_paths(updates: dict[str, Any]) -> dict[str, Any]:
    """Write one folder setting and use it at once, with no restart (TW-paths).

    A bad value is refused before the file is touched, so a typo cannot leave
    the site on a folder that does not exist.
    """

    unknown = [
        key
        for key in updates
        if key not in PATHS_KEYS and key not in {"converter_path", "trainer_python"}
    ]
    if unknown:
        raise ValueError(f"unknown path setting: {', '.join(sorted(unknown))}")
    payload = _read_paths()
    for key, value in updates.items():
        if key == "trainer_python":
            raw = str(value or "").strip()
            path = Path(raw).expanduser()
            if not path.is_absolute():
                path = PROJECT / path
            if not path.is_file():
                raise ValueError(f"this interpreter does not exist: {path}")
            payload[key] = path.as_posix()
            continue
        if key == "model_roots":
            roots = [
                Path(str(item).strip()).as_posix() for item in (value or []) if str(item).strip()
            ]
            if not roots:
                raise ValueError("give at least one model folder")
            payload[key] = roots
            continue
        raw = str(value or "").strip()
        if not raw:
            raise ValueError("give a folder")
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = PROJECT / path
        if path.exists() and not path.is_dir():
            raise ValueError(f"this is a file, not a folder: {path}")
        # Forward slashes on every drive: the file reads the same on Windows and
        # under a shell, and a hand edit is easy to compare.
        payload[key] = path.as_posix()
    PATHS_FILE.parent.mkdir(parents=True, exist_ok=True)
    write_json(PATHS_FILE, payload)
    _PATHS.clear()
    _PATHS.update(payload)
    _apply_paths()
    from . import llamacpp  # noqa: PLC0415 - reads the new GGUF folder at import

    llamacpp.use_paths()
    return paths_payload()


def model_home(name: str) -> Path:
    """The root that holds this model folder, or the first root when it is gone."""

    for root in MODEL_ROOTS:
        if (root / name / "config.json").is_file():
            return root
    return MODEL_ROOTS[0]


def model_folder(name: str) -> Path:
    """The folder that holds one model's weights."""

    return model_home(name) / name


def is_model_path(path: Path | str) -> bool:
    """True when a path sits inside any model root."""

    try:
        resolved = Path(path).resolve()
    except OSError:
        return False
    return any(resolved.is_relative_to(root.resolve()) for root in MODEL_ROOTS)


# The token goal the owner sets (his LFM3 1.7B size target). 0 means not set yet.
TARGET_FILE = PROJECT / "configs" / "training-target.json"
WEB = ROOT / "web"
TRAINER = ROOT / "trainer"
LOGS = ROOT / "logs"
DOCTOR_PATH = ROOT / "doctor.json"

# One default for the schema, the UI and the docs (TW-35). Measured 2026-12-12
# on a 45,532-token document, batch 1: 8,192 fits the 12 GB card at 8.3 GiB and
# 954 tokens/s; 32,768 spills into system memory. The page warns above 8,192 and
# does not block the choice.
DEFAULT_SEQ_LEN = 8192
VERSION = "1.0.0"

TERMINAL_STATES = {"completed", "failed", "stopped", "interrupted"}
ACTIVE_STATES = {"queued", "starting", "running", "stopping"}

# The five datasets named in TRAINING_RECOMMENDATION.md. `full` downloads the
# whole split; `slice` caps rows. C4 is 305 GB, hence the confirmation in the UI.
FIVE_DATASETS: list[dict[str, Any]] = [
    {
        "repo": "roneneldan/TinyStories",
        "config": "default",
        "split": "train",
        "format": "text",
        "text_field": "text",
        "why": "pipeline smoke; eval is carved from the downloaded train split",
    },
    {
        "repo": "allenai/c4",
        "config": "en",
        "split": "train",
        "format": "text",
        "text_field": "text",
        "why": "continued-pretraining baseline (305 GB full)",
    },
    {
        "repo": "HuggingFaceFW/fineweb-edu",
        "config": "sample-10BT",
        "split": "train",
        "format": "text",
        "text_field": "text",
        "why": "higher-quality pretraining sample (28.5 GB)",
    },
    {
        "repo": "HuggingFaceTB/smoltalk",
        "config": "all",
        "split": "train",
        "format": "chat",
        "text_field": None,
        "why": "instruction tuning after a language-capable base",
    },
    {
        "repo": "HuggingFaceH4/ultrachat_200k",
        "config": "default",
        "split": "train_sft",
        "format": "chat",
        "text_field": None,
        "why": "multi-turn instruction tuning alternative",
    },
]


def ensure_dirs() -> None:
    """Make the folders this process writes. A missing big folder is not fatal.

    A machine with no second drive keeps the site usable: the run folder, the
    logs and the web files are local, and a big folder that cannot be made is
    reported on the page and asked for, never raised at start.
    """

    for path in (RUNS, DATA_JOBS, OUT_EXPORTS, WEB, LOGS):
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
    for path in (DATASETS, SNAPSHOTS, GGUF, TOKEN_CACHE, EVALSCOPE):
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logging.getLogger("trainwebsite.config").warning(
                "cannot use %s: %s (ask for a new folder on the page)", path, exc
            )


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path: Path, default: Any = None) -> Any:
    # Antivirus or a preview pane can hold a file open for a few milliseconds,
    # so a read retries briefly and then skips one file instead of failing.
    return atomicio.read_json_retry(path, default)


def write_json(path: Path, payload: Any) -> None:
    atomicio.atomic_write_json(path, payload)


def slugify(value: str) -> str:
    value = value.replace("/", "__").replace("\\", "__")
    value = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-")
    return value[:120] or "dataset"


def run_dir(run_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,80}", run_id):
        raise HTTPException(status_code=400, detail="invalid run id")
    candidate = (RUNS / run_id).resolve()
    if not candidate.is_relative_to(RUNS.resolve()):
        raise HTTPException(status_code=400, detail="invalid run path")
    return candidate


def dataset_dir(dataset_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,160}", dataset_id):
        raise HTTPException(status_code=400, detail="invalid dataset id")
    candidate = (DATASETS / dataset_id).resolve()
    if not candidate.is_relative_to(DATASETS.resolve()):
        raise HTTPException(status_code=400, detail="invalid dataset path")
    return candidate


def _manifest_of(folder: Path) -> dict[str, Any]:
    return read_json(folder / "manifest.json", {}) or {}


def _export_record(folder: Path) -> dict[str, Any]:
    """The export's own record: ``manifest.json``, else the older ``bubba_export.json``.

    A v2 export ships ``bubba_export.json`` only, so reading one name lost its
    parameter count and the New Run picker dropped the model entirely.
    """

    manifest = _manifest_of(folder)
    if isinstance(manifest, dict) and manifest:
        return manifest
    for name in ("bubba_export.json", "export.json"):
        payload = read_json(folder / name, {}) or {}
        if isinstance(payload, dict) and payload:
            return payload
    return {}


def _active_parameter_count(record: dict[str, Any]) -> int | None:
    """An export may record what one token touches; a dense one records nothing."""

    for key in ("active_parameter_count", "active_parameters", "parameters_active"):
        value = record.get(key)
        if isinstance(value, bool):
            continue
        try:
            count = int(value)
        except (TypeError, ValueError):
            continue
        if count > 0:
            return count
    return None


def _parameter_count(record: dict[str, Any]) -> int | None:
    """``parameter_count`` in a manifest, ``parameters`` in a bubba_export."""

    for key in ("parameter_count", "parameters"):
        value = record.get(key)
        if isinstance(value, bool):
            continue
        try:
            count = int(value)
        except (TypeError, ValueError):
            continue
        if count > 0:
            return count
    return None


def _sidecar_count(model_config: dict[str, Any]) -> int:
    """How many sidecars the folder declares, from its own nouns.

    ``bubba_families`` is the v1 list. A v2 config keeps the same list in
    ``architecture.modules`` and leaves ``bubba_families`` empty, so both are
    read and neither is invented.
    """

    families = model_config.get("bubba_families")
    if isinstance(families, list) and families:
        return len(families)
    architecture = model_config.get("architecture")
    modules = architecture.get("modules") if isinstance(architecture, dict) else None
    if isinstance(modules, list):
        return len([module for module in modules if isinstance(module, dict)])
    gate_state = model_config.get("gate_state")
    names = gate_state.get("names") if isinstance(gate_state, dict) else None
    return len([name for name in names if name]) if isinstance(names, list) else 0


def _readme_marks_untrained(folder: Path) -> bool:
    """Some development exports only state their provenance in README.md."""
    try:
        text = " ".join(
            (folder / "README.md").read_text(encoding="utf-8", errors="replace").split()
        )
    except OSError:
        return False
    lower = text.lower()
    return (
        "must not be presented as a trained model" in lower or "not a trained checkpoint" in lower
    )


# --------------------------------------------------------------- export trust
# A folder under exports/ is loaded with trust_remote_code=True, so the folder
# itself is executable code. The manifest records the sha256 of every file it
# shipped; verify the weights against it before any loader runs.
_SHA_CACHE: dict[tuple[str, int, int, int], str] = {}


def _file_digest(path: Path) -> str:
    """sha256 of one file, cached by path, size, mtime and ctime.

    The cache stores the digest, never a verdict: each caller compares the
    digest with its own expected hash. A record edited to another hash is
    therefore checked on every call, and two callers cannot read each other's
    result.
    """

    stat = path.stat()
    key = (
        str(path.resolve()),
        int(stat.st_size),
        int(stat.st_mtime_ns),
        int(stat.st_ctime_ns),
    )
    digest = _SHA_CACHE.get(key)
    if digest is None:
        digest = sha256_file(path)
        _SHA_CACHE[key] = digest
    return digest


def _manifest_hash(folder: Path, wanted: str = "model.safetensors") -> tuple[str | None, str]:
    """Return (sha256 of ``wanted``, which file recorded it).

    A sharded export records the hash of its index, which lists every tensor
    and the shard it lives in. One file is the whole trust record.
    """

    for name in ("manifest.json", "bubba_export.json"):
        payload = read_json(folder / name, {}) or {}
        files = payload.get("files")
        if not isinstance(files, dict):
            continue
        value = files.get(wanted)
        if isinstance(value, str) and len(value) == 64:
            return value.lower(), name
    return None, ""


def sha256_file(path: Path, chunk: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_export(path: Path | str) -> tuple[bool, str]:
    """Check model.safetensors against the hash its manifest recorded.

    The digest is cached per (path, size, mtime, ctime) so a 3.5 GB hash is
    computed once per process, but the comparison runs on every call. A folder
    with no recorded hash is *not* verified.
    """

    folder = Path(path)
    weights = folder / "model.safetensors"
    index = folder / "model.safetensors.index.json"
    if not weights.is_file() and index.is_file():
        # A sharded model has no single weights file, so its index is hashed:
        # it names every tensor and the shard that holds it.
        expected, source = _manifest_hash(folder, "model.safetensors.index.json")
        if not expected:
            return False, (
                f"{folder.name} is sharded and records no "
                "model.safetensors.index.json sha256 in manifest.json or bubba_export.json"
            )
        try:
            actual = _file_digest(index)
        except OSError as exc:
            return False, f"cannot read {index.name}: {exc}"
        if actual == expected:
            return True, f"sharded: the index sha256 matches {source}"
        return (
            False,
            f"sharded index sha256 mismatch for {folder.name}: {source} says "
            f"{expected[:12]}…, the file is {actual[:12]}…",
        )
    if not weights.is_file():
        return False, f"model.safetensors is missing from {folder.name}"
    expected, source = _manifest_hash(folder)
    if not expected:
        return False, (
            f"{folder.name} records no model.safetensors sha256 in manifest.json "
            "or bubba_export.json"
        )
    try:
        actual = _file_digest(weights)
    except OSError as exc:
        return False, f"cannot read {weights.name}: {exc}"
    if actual == expected:
        return True, f"sha256 matches {source}"
    return (
        False,
        f"sha256 mismatch for {folder.name}: {source} says {expected[:12]}…, "
        f"the file is {actual[:12]}…",
    )


def verify_trusted_model(path: Path | str, expected: str) -> tuple[bool, str]:
    """Check a vendor base against the sha256 its trust record names.

    A trust record says "I trust this folder". It is a gate only when it is tied
    to the bytes: the weight file must hash to the value the record names. A
    record with no hash, a missing file, or a file that changed since the record
    was written all refuse, and the message names the file. The digest is
    cached; the comparison is not.
    """

    folder = Path(path)
    wanted = str(expected or "").strip().lower()
    if len(wanted) != 64 or any(char not in "0123456789abcdef" for char in wanted):
        return False, (
            f"the trust record for {folder.name} holds no model.safetensors sha256, "
            "so it cannot prove which weights it trusts"
        )
    weights = folder / "model.safetensors"
    target = weights if weights.is_file() else folder / "model.safetensors.index.json"
    if not target.is_file():
        return False, f"{folder.name} holds no model.safetensors or index to check"
    try:
        actual = _file_digest(target)
    except OSError as exc:
        return False, f"cannot read {target.name}: {exc}"
    if actual == wanted:
        return True, f"{target.name} sha256 matches the trust record"
    return (
        False,
        f"{target.name} changed: the trust record says {wanted[:12]}…, "
        f"the file is {actual[:12]}…",
    )


def require_verified_export(path: Path | str, *, allow_unverified: bool = False) -> str:
    """Raise unless the export's weights match its manifest.

    A mismatch is never allowed. A folder that records no hash can be loaded
    only with an explicit opt-in (TRAINWEBSITE_ALLOW_UNVERIFIED=1), and the
    caller gets a warning string to log.
    """

    folder = Path(path)
    ok, reason = verify_export(folder)
    if ok:
        return reason
    # "records no ... sha256" covers both the single-file and the sharded
    # wording ("is sharded and records no model.safetensors.index.json sha256"):
    # a folder with no hash at all is the case the opt-in exists for.
    if "records no model.safetensors" in reason and allow_unverified:
        return (
            f"UNVERIFIED export {folder.name}: {reason}. Loaded because "
            "TRAINWEBSITE_ALLOW_UNVERIFIED=1."
        )
    # A sharded model has an index instead of one file, so there is no single
    # hash to compare. The same opt-in covers it and says so in the log.
    index = folder / "model.safetensors.index.json"
    if "model.safetensors is missing" in reason and allow_unverified and index.is_file():
        return (
            f"UNVERIFIED sharded model {folder.name}: {reason}, but "
            f"{index.name} lists its shards. Loaded because "
            "TRAINWEBSITE_ALLOW_UNVERIFIED=1."
        )
    raise RuntimeError(
        f"refusing to load {folder}: {reason}. A folder under exports/ runs its "
        "own Python with trust_remote_code=True, so it must match the hash in "
        "its manifest. Re-export the folder, or set "
        "TRAINWEBSITE_ALLOW_UNVERIFIED=1 only for an export you produced yourself."
    )


def _runs_on(folder_name: str) -> list[dict[str, Any]]:
    """Every run that trained these weights, oldest first."""

    found: list[dict[str, Any]] = []
    if not RUNS.is_dir():
        return found
    for folder in sorted(RUNS.iterdir()):
        cfg = read_json(folder / "config.json", {}) or {}
        if str(cfg.get("model_folder") or "") != folder_name:
            continue
        status = read_json(folder / "status.json", {}) or {}
        found.append(
            {
                "run_id": folder.name,
                "status": status if isinstance(status, dict) else {},
                "config": cfg,
                "at": str(
                    (status.get("finished_at") if isinstance(status, dict) else None)
                    or (status.get("updated_at") if isinstance(status, dict) else None)
                    or cfg.get("created_at")
                    or ""
                ),
            }
        )
    found.sort(key=lambda run: run["at"])
    return found


def _base_name(value: Any) -> str | None:
    """A base the reader can place: a folder name under exports/, else the repo."""

    if not isinstance(value, str) or not value.strip():
        return None
    text = value.replace("\\", "/").rstrip("/")
    last = text.split("/")[-1]
    if "exports/" in text.lower() or (model_home(last) / last).is_dir():
        return last
    return text


def _note_facts(
    name: str,
    record: dict[str, Any],
    model_config: dict[str, Any],
    *,
    params: int | None,
    active_params: int | None,
) -> dict[str, Any]:
    """The real numbers behind a model's sentence.

    Tokens and steps come from the ledger (``metrics.model_usage``), the date
    and loss from the last run's status, and the base from the export record.
    A folder with no run and no ``own_tokens`` reads as zero, which is the test
    band. Nothing here is assumed to be fine.
    """

    from . import metrics  # metrics imports this module, so import on use

    try:
        usage = metrics.model_usage().get(name) or {}
    except Exception:  # noqa: BLE001 - a ledger that cannot be read must not break the page
        usage = {}
    runs = _runs_on(name)

    tokens = int(usage.get("tokens") or 0)
    steps = int(usage.get("steps") or 0)
    last_run_at = usage.get("last_trained_at")
    last_loss: float | None = None

    if runs:
        status = runs[-1]["status"]
        last_run_at = last_run_at or status.get("finished_at") or status.get("updated_at")
        loss = status.get("loss")
        if isinstance(loss, (int, float)) and not isinstance(loss, bool):
            last_loss = float(loss)

    # A merged export records the run it came from, even though the ledger
    # keeps that run against its base folder. Both are real numbers.
    own = record.get("own_tokens")
    if tokens <= 0 and isinstance(own, (int, float)) and not isinstance(own, bool):
        tokens = max(0, int(own))
    if steps <= 0:
        count = record.get("steps_total")
        if isinstance(count, (int, float)) and not isinstance(count, bool):
            steps = max(0, int(count))
    if not last_run_at:
        last_run_at = record.get("created_at")

    home = model_home(name)
    lineage = read_json(home / name / "lineage.json", {}) or {}
    # The base half of the ledger: the tokens the weights held before our
    # training. It is part of the one number, never printed beside it.
    base_held = lineage.get("base_tokens")
    if isinstance(base_held, (int, float)) and not isinstance(base_held, bool):
        tokens += max(0, int(base_held))
    check = read_json(home / name / "v3_export_check.json", {}) or {}
    base = _base_name(
        record.get("base_model")
        or record.get("base")
        or model_config.get("bubba_base")
        or lineage.get("base_model")
        or lineage.get("base")
        or check.get("source")
    )
    pretrained: bool | None = None
    # The base folder's own answer wins: a merged export states its own flag,
    # which says nothing about the base it was merged from.
    if base and (model_home(base) / base).is_dir():
        base_config = read_json(model_home(base) / base / "config.json", {}) or {}
        flag = base_config.get("bubba_untrained")
        if isinstance(flag, bool):
            pretrained = not flag
        else:
            for run in reversed(_runs_on(base)):
                stated = run["config"].get("model_untrained")
                if isinstance(stated, bool):
                    pretrained = not stated
                    break
    if pretrained is None:
        stated = record.get("base_pretrained")
        if isinstance(stated, bool):
            pretrained = stated
        elif isinstance(record.get("untrained"), bool):
            pretrained = not bool(record["untrained"])
        elif isinstance(model_config.get("bubba_untrained"), bool):
            pretrained = not bool(model_config["bubba_untrained"])
        elif isinstance(lineage.get("base_tokens"), (int, float)) and lineage["base_tokens"] > 0:
            pretrained = True

    # A base that is one of our own folders shows its display name, so the
    # sentence never names a folder a reader cannot see on any page.
    if base and modelnames.display_name(base) != base:
        base = modelnames.display_name(base)

    return {
        "tokens": tokens,
        "steps": steps or None,
        "last_run_at": last_run_at,
        "last_loss": last_loss,
        "base": base,
        "base_pretrained": pretrained,
        "params": params,
        "active_params": active_params,
        "has_record": bool(record),
    }


def model_registry() -> list[dict[str, Any]]:
    """Every model folder under every root, with the root that holds it.

    The first root wins a name that exists twice, so a moved model is never
    listed from the old copy as well.
    """

    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    folders: list[Path] = []
    for root in MODEL_ROOTS:
        if not root.is_dir():
            continue
        for folder in sorted(root.iterdir()):
            if folder.name in seen or not (folder / "config.json").is_file():
                continue
            seen.add(folder.name)
            folders.append(folder)
    for folder in folders:
        config_path = folder / "config.json"
        config = read_json(config_path, {}) or {}
        manifest = _manifest_of(folder)
        record = _export_record(folder)
        name = folder.name
        # Only the two 1.785B export folders get the short ids. Other exports
        # (154M development checkpoints) keep their folder name.
        if name == "bubba-1_785b-256k-non-moe":
            model_id = "non-moe"
        elif name == "bubba-1_785b-256k-with-moe":
            model_id = "moe"
        else:
            model_id = name
        hashes = manifest.get("files") or {}
        # A sharded folder is trusted by the hash of its index, which names
        # every tensor and the shard it lives in.
        sharded = (folder / "model.safetensors.index.json").is_file() and not (
            folder / "model.safetensors"
        ).is_file()
        weights_file = "model.safetensors.index.json" if sharded else "model.safetensors"
        expected_hash, hash_source = _manifest_hash(folder, weights_file)
        weights_present = (folder / weights_file).is_file()
        loadable = bool(expected_hash) and weights_present
        if loadable:
            verify_reason = f"sha256 recorded in {hash_source}"
        elif not weights_present:
            verify_reason = f"{weights_file} is missing"
        else:
            verify_reason = "no model.safetensors sha256 in manifest.json or bubba_export.json"
        stage = str(manifest.get("training_stage") or record.get("training_stage") or "")
        # An export that states the flag itself is believed; the README marker
        # is only for a folder that states nothing. v2 carries a pretrained
        # vendor core with ``untrained: false`` next to a README quality
        # warning, and the old rule read that as random init.
        explicit = config.get("bubba_untrained")
        if explicit is None:
            explicit = record.get("untrained")
        if explicit is not None:
            untrained = bool(explicit)
        else:
            untrained = stage.lower().startswith("untrained") or _readme_marks_untrained(folder)
        if untrained and not stage:
            stage = "untrained"
        # A folder with no export record still shows its measured size when the
        # name table records it, rather than a blank that reads as unknown.
        params = _parameter_count(record) or modelnames.parameter_count(name)
        active_params = modelnames.active_count(name) or _active_parameter_count(record)
        facts = _note_facts(name, record, config, params=params, active_params=active_params)
        items.append(
            {
                "id": model_id,
                "folder": name,
                "label": modelnames.display_name(name),
                "server_id": modelnames.canonical_id(name),
                # Absolute, because a model can live on another disk than the
                # project. The page shows the folder name, not this path.
                "path": str(folder),
                "params": params,
                # A routed model also shows what one token touches.
                "active_params": active_params,
                # Built here, every request, from the ledger and the export
                # record. Never stored: a stored note goes stale and a missing
                # one reads as good news.
                "note": modelnotes.build_note(**facts),
                "note_facts": facts,
                "sidecars": _sidecar_count(config),
                "context": config.get("max_position_embeddings"),
                "layers": config.get("num_hidden_layers"),
                "hidden": config.get("hidden_size"),
                "training_stage": record.get("training_stage") or stage or None,
                "untrained": untrained,
                "fine_tuned": bool(config.get("bubba_fine_tuned")),
                "hash": (hashes.get(weights_file) if isinstance(hashes, dict) else None)
                or expected_hash,
                "sharded": sharded,
                "manifest_hash": expected_hash,
                "hash_source": hash_source or None,
                "loadable": loadable,
                "verify_reason": verify_reason,
            }
        )
    return items


def resolve_model(key: str) -> tuple[Path, dict[str, Any]]:
    """Resolve non-moe / moe / a folder name, refusing anything outside a root."""

    key = (key or "").strip()
    # An old folder name or a vendor repo name resolves to the folder that holds
    # the weights now, before the path checks below.
    key = modelnames.resolve(key)
    if not key or "/" in key or "\\" in key or key in {".", ".."}:
        raise HTTPException(status_code=400, detail="invalid model id")
    for item in model_registry():
        # The short id, the folder name, the server id and the display name all work.
        if key in {item["id"], item["folder"], item["server_id"], item["label"]}:
            folder = Path(item["path"]).resolve()
            if not is_model_path(folder):
                break
            return folder, item
    for root in MODEL_ROOTS:
        candidate = (root / key).resolve()
        if is_model_path(candidate) and (candidate / "config.json").is_file():
            for item in model_registry():
                if item["folder"] == candidate.name:
                    return candidate, item
    raise HTTPException(status_code=404, detail=f"unknown model {key!r}")


def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        process = psutil.Process(int(pid))
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError):
        return False


def kill_tree(pid: int) -> None:
    """Terminate a process and its children without a shell."""

    if not pid_alive(pid):
        return
    if os.name == "nt":
        try:
            import subprocess

            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            return
        except OSError:
            pass
    try:
        parent = psutil.Process(pid)
        processes = parent.children(recursive=True) + [parent]
    except psutil.Error:
        return
    for process in processes:
        try:
            process.terminate()
        except psutil.Error:
            pass
    _, alive = psutil.wait_procs(processes, timeout=8)
    for process in alive:
        try:
            process.kill()
        except psutil.Error:
            pass


def target_tokens() -> int:
    """The token goal for the percent on the run and snapshot pages. 0 = unset."""

    payload = read_json(TARGET_FILE, {}) or {}
    try:
        return max(0, int(payload.get("target_tokens") or 0))
    except (TypeError, ValueError):
        return 0


def set_target_tokens(value: int) -> int:
    """Write the token goal to ``configs/training-target.json``. 0 clears it.

    The goal is one number for every page: the run metadata, the snapshots and
    the model cards all read it from this file, so a save changes them all.
    """

    try:
        tokens = max(0, int(value))
    except (TypeError, ValueError):
        raise ValueError("the token goal must be a whole number of tokens") from None
    payload = read_json(TARGET_FILE, {}) or {}
    if not isinstance(payload, dict):
        payload = {}
    payload["target_tokens"] = tokens
    TARGET_FILE.parent.mkdir(parents=True, exist_ok=True)
    write_json(TARGET_FILE, payload)
    return tokens


def free_bytes(path: Path) -> int:
    try:
        return shutil.disk_usage(path).free
    except OSError:
        return 0


def check_free_space(path: Path, needed: int, *, what: str = "this job") -> None:
    """Refuse a job that cannot fit, with the same rule for every writer (TW-27).

    Datasets, checkpoints and exports all call this, so a run cannot start on a
    full disk and then fail halfway through a 3.5 GB write.
    """

    if needed <= 0:
        return
    free = free_bytes(path)
    if free and free < needed:
        raise RuntimeError(
            f"not enough disk for {what}: need about {needed / 1e9:.1f} GB, "
            f"have {free / 1e9:.1f} GB free on {path}"
        )


def serve_command(folder: Path | str, port: int = 8000) -> str:
    """The exact command that serves one merged export (TW-25, TW-28)."""

    return f'python -m bubba.serving --model "{Path(folder)}" --host 127.0.0.1 --port {int(port)}'


def require_mutation(request: Request) -> None:
    """Reject cross-site form posts and browser requests without the UI header."""

    if request.headers.get("x-trainwebsite") != "1":
        raise HTTPException(status_code=403, detail="missing X-TrainWebsite header")
    origin = request.headers.get("origin")
    if not origin:
        return
    host = (urlparse(origin).hostname or "").lower()
    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise HTTPException(status_code=403, detail="cross-origin request refused")


def tail_text(
    path: Path, offset: int = 0, limit: int = 65536, tail: bool = False
) -> tuple[str, int]:
    """Read ``limit`` bytes from ``offset``.

    ``tail=True`` keeps the old behaviour of the last ~32 KB. Without it,
    ``offset=0`` means the start of the file (TW-10).
    """

    try:
        size = path.stat().st_size
    except OSError:
        return "", 0
    if tail:
        offset = max(0, size - min(limit, 32768))
    elif offset < 0 or offset > size:
        offset = 0
    try:
        with path.open("rb") as handle:
            handle.seek(offset)
            data = handle.read(limit)
            new_offset = handle.tell()
    except OSError:
        return "", offset
    return data.decode("utf-8", errors="replace"), new_offset


def sse(event: str, payload: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
