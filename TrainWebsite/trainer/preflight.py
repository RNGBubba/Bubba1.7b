"""Checks that run before the first training step.

A long run must not start and die at hour four. Every check here runs before
the base is loaded, so a refusal costs seconds, not hours: the base hash
against its trust record, free space for the checkpoints, the dataset's row
and token count, the context against the card, and a time and disk estimate
from the rate this base measured on earlier runs. Each refusal names the
number it refused on.

``check_gate`` is the part that must run *before* the base's own Python:
the trust record and the disk. ``run_preflight`` adds the dataset and the card,
and needs the tokenizer only to count tokens.

The live rate line (tokens per second and time left) is ``live_rate``: both
numbers come from the step that just finished, never from a guess.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

# Measured on this card with LFM3-1.7B 4-bit and rank 16 (the README table):
# 2048 tokens needed 3,983 MiB, 8192 needed 8,475 MiB. The line between those
# two measurements is the estimate; rank adds only the adapter weights.
VRAM_POINTS = ((2048, 3983.0), (8192, 8475.0))
VRAM_SLOPE = (VRAM_POINTS[1][1] - VRAM_POINTS[0][1]) / (VRAM_POINTS[1][0] - VRAM_POINTS[0][0])
VRAM_BASE = VRAM_POINTS[0][1] - VRAM_SLOPE * VRAM_POINTS[0][0]
VRAM_HEADROOM = 0.95
DEFAULT_KEEP = 5
DISK_RESERVE_BYTES = 500 * 1024 * 1024
TOKEN_SAMPLE_ROWS = 5000
RESUME_STATE_FILES = ("adapter.safetensors", "optimizer.pt", "rng.pt", "scheduler.pt")


class PreflightError(RuntimeError):
    """A check refused the run; the message is the plain reason and number."""


def estimate_vram_mib(seq_len: int) -> float:
    """MiB a step needs at this context, from the two measured points."""

    return VRAM_BASE + VRAM_SLOPE * max(1, int(seq_len))


def live_rate(
    tokens: int, seconds: float, step_seconds_avg: float, remaining: int
) -> dict[str, float]:
    """Tokens per second and the time left, both from the step that finished."""

    seconds = max(1e-6, float(seconds))
    avg = max(1e-6, float(step_seconds_avg))
    return {
        "tok_s": round(int(tokens) / seconds, 1),
        "eta": round(avg * max(0, int(remaining)), 1),
    }


def _weight_name(folder: Path) -> str:
    single = folder / "model.safetensors"
    if single.is_file():
        return "model.safetensors"
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        return "model.safetensors.index.json"
    return ""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _row_count(config: dict[str, Any], folder: Path) -> int:
    manifest = {}
    try:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        manifest = {}
    for value in (manifest.get("rows"), config.get("dataset_rows")):
        try:
            if value is not None and int(value) > 0:
                return int(value)
        except (TypeError, ValueError):
            continue
    try:
        import pyarrow.parquet as pq
    except ImportError:  # pragma: no cover - the site venv always has pyarrow
        pq = None
    if pq is not None:
        total = 0
        found = False
        for path in sorted(folder.glob("*.parquet")):
            try:
                total += int(pq.ParquetFile(path).metadata.num_rows)
                found = True
            except (OSError, ValueError):
                continue
        if found:
            return total
    total = 0
    for path in sorted(folder.glob("*.jsonl")):
        try:
            with path.open("rb") as handle:
                total += sum(1 for line in handle if line.strip())
        except OSError:
            continue
    return total


def _token_count(
    config: dict[str, Any], folder: Path, tokenizer: Any, rows: int
) -> tuple[int, str]:
    """(tokens, how) for the training split: cache, config, or a tokenised sample."""

    planned = int(config.get("dataset_train_tokens") or 0)
    if planned > 0:
        return planned, "dataset_train_tokens in the run config"
    from data import dataset_manifest, encode_row, iter_rows, split_bounds, token_cache_dir

    cache = token_cache_dir(config)
    if cache is not None:
        shards = sorted(cache.glob("*.npy"))
        if shards:
            import numpy as np

            train = shards[:-1] if len(shards) > 1 else shards
            total = sum(int(len(np.load(path, mmap_mode="r"))) for path in train)
            if total > 0:
                return total, f"token cache ({len(train)} shard(s))"
    manifest = dataset_manifest(config)
    validation = manifest.get("validation_rows")
    _, train_rows = split_bounds(rows, validation)
    end = train_rows or None
    preferred = str(manifest.get("format") or "auto")
    tokens = 0
    seen = 0
    for row in iter_rows(folder, 0, end):
        ids, _ = encode_row(row, tokenizer, preferred)
        tokens += len(ids)
        seen += 1
        if seen >= TOKEN_SAMPLE_ROWS:
            break
    if seen == 0:
        return 0, "no rows could be read"
    total_rows = train_rows or rows
    if total_rows > seen:
        scaled = int(round(tokens * total_rows / seen))
        return scaled, f"estimated from {seen:,} of {total_rows:,} rows"
    return tokens, f"measured over {seen:,} rows"


def checkpoint_bytes(run_dir: Path, runs_root: Path) -> int | None:
    """Bytes one checkpoint took on this base, measured from the newest one."""

    def size_of(folder: Path) -> int:
        return sum(path.stat().st_size for path in folder.iterdir() if path.is_file())

    candidates = []
    patterns = {Path(run_dir): "checkpoints/step_*", Path(runs_root): "*/checkpoints/step_*"}
    for root, pattern in patterns.items():
        for folder in root.glob(pattern):
            if not folder.is_dir():
                continue
            if (folder / "adapter.safetensors").is_file() and (folder / "state.json").is_file():
                candidates.append((folder.stat().st_mtime, size_of(folder)))
    if not candidates:
        return None
    candidates.sort()
    return int(candidates[-1][1])


def measured_rate(runs_root: Path, model_folder: str, seq_len: int) -> dict[str, Any] | None:
    """Median tokens/s of finished runs on the same base and context."""

    values: list[float] = []
    per_step: list[float] = []
    for path in sorted(Path(runs_root).glob("*/result.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        nested = payload.get("trainer")
        trainer = nested if isinstance(nested, dict) else payload
        folder = str(trainer.get("model_path") or "").replace("\\", "/").rstrip("/").split("/")[-1]
        if folder != model_folder:
            continue
        result_len = trainer.get("seq_len")
        if isinstance(result_len, int) and result_len > 0 and result_len != seq_len:
            continue
        value = trainer.get("tokens_per_second")
        steps = trainer.get("steps_done")
        tokens = trainer.get("tokens_seen")
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
            values.append(float(value))
            # A resumed run's tokens_seen covers only its own segment; its
            # tokens per step would halve the estimate. Use straight runs only.
            if (
                not trainer.get("resumed_from")
                and isinstance(steps, (int, float))
                and steps > 0
                and isinstance(tokens, (int, float))
            ):
                per_step.append(float(tokens) / float(steps))
    if not values:
        return None
    values.sort()
    per_step.sort()
    return {
        "median_tok_s": round(values[len(values) // 2], 1),
        # Tokens a step really saw on this base: the dataset decides this, not
        # the context. A 4096-token window on short chat rows is not full.
        "tokens_per_step": round(per_step[len(per_step) // 2], 1) if per_step else None,
        "runs": len(values),
    }


def _trust_record(
    config: dict[str, Any], model_path: Path, base_hash: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    explicit = config.get("trust_record")
    if explicit:
        path = Path(str(explicit))
    else:
        model_id = str(config.get("model_id") or model_path.name)
        path = Path(__file__).resolve().parent.parent / "data" / "site" / "models.d" / f"{model_id}.json"
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        record = None
    want = _weight_name(model_path)
    have = base_hash.get(want) if want else None
    if not isinstance(record, dict) or not record.get("model_sha256"):
        return {
            "ok": False,
            "path": str(path),
            "reason": "no trust record with a model hash",
            "file": want,
            "sha256": (have or {}).get("sha256"),
        }
    expected = str(record.get("model_sha256") or "").lower()
    file_name = str(record.get("model_file") or want)
    entry = base_hash.get(file_name) or have
    if entry is None and len(base_hash) == 1:
        file_name, entry = next(iter(base_hash.items()))
    actual = str((entry or {}).get("sha256") or "").lower()
    if not actual and want.endswith(".index.json"):
        # A sharded export is trusted by the hash of its index; hash_folder
        # only walks the shard files, so read the index itself.
        index = model_path / want
        if index.is_file():
            file_name = want
            actual = _sha256_file(index)
    if actual != expected:
        return {
            "ok": False,
            "path": str(path),
            "reason": f"the base hash does not match the record for {file_name or 'the weights'}",
            "file": file_name,
            "sha256": actual,
            "expected": expected,
        }
    return {"ok": True, "path": str(path), "file": file_name, "sha256": actual}


def _resume_check(config: dict[str, Any], run_dir: Path, total_steps: int) -> dict[str, Any]:
    resume = config.get("resume_from")
    if not resume:
        return {}
    path = Path(str(resume))
    path = path if path.is_absolute() else Path(run_dir) / path
    if not (path / "adapter.safetensors").is_file():
        raise PreflightError(f"resume checkpoint has no adapter: {path}")
    try:
        meta = json.loads((path / "adapter.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        meta = {}
    resumed_step = int(meta.get("step") or 0)
    if resumed_step >= int(total_steps):
        raise PreflightError(
            f"the resume checkpoint is already at step {resumed_step}; max_steps is "
            f"{total_steps}, so there is nothing to train"
        )
    missing = [name for name in RESUME_STATE_FILES if not (path / name).is_file()]
    allow_partial = bool(config.get("allow_partial_resume"))
    if missing and not allow_partial:
        raise PreflightError(
            f"resume checkpoint {path.name} has no {', '.join(missing)}; the resume would not "
            "be exact. Set allow_partial_resume=true only if you accept a different curve"
        )
    return {
        "resume_from": str(path),
        "resume_step": resumed_step,
        "resume_exact": not missing,
    }


def check_gate(
    *,
    config: dict[str, Any],
    run_dir: Path,
    base_hash: dict[str, dict[str, Any]],
    total_steps: int,
    allow_unverified: bool = False,
) -> dict[str, Any]:
    """The checks that must run before the base's own Python is loaded.

    The trust record is compared with the hash of the weight file; free space
    for the checkpoints is measured; the resume checkpoint must be complete.
    """

    model_path = Path(str(config.get("model_path") or "")).resolve()
    runs_root = Path(run_dir).parent
    keep = int(
        config.get("keep_checkpoints") if config.get("keep_checkpoints") is not None else DEFAULT_KEEP
    )
    keep = max(0, keep)
    report: dict[str, Any] = {
        "ok": True,
        "run_dir": str(run_dir),
        "model_path": str(model_path),
        "model_path_config": str(config.get("model_path") or ""),
        "keep_checkpoints": keep,
    }
    trust = _trust_record(config, model_path, base_hash)
    report["trust"] = trust
    if not trust["ok"]:
        if allow_unverified:
            report["trust"] = {**trust, "allowed": "TRAINWEBSITE_ALLOW_UNVERIFIED=1"}
        else:
            raise PreflightError(f"{trust['reason']} ({trust['path']})")

    item = checkpoint_bytes(Path(run_dir), runs_root)
    report["checkpoint_bytes"] = item
    need_bytes = (item or 0) * keep + DISK_RESERVE_BYTES
    if item is None:
        need_bytes = 2_000_000_000
    usage = shutil.disk_usage(str(run_dir))
    free = int(getattr(usage, "free", usage[2]))
    report.update(free_bytes=free, need_bytes=need_bytes)
    if free < need_bytes:
        raise PreflightError(
            f"{free / 1e9:.2f} GB is free on {Path(run_dir).anchor or run_dir}, but this run "
            f"needs {need_bytes / 1e9:.2f} GB: {keep} checkpoint(s) of "
            f"{(item or 0) / 1e6:.0f} MB plus 0.5 GB for logs"
        )
    report.update(_resume_check(config, Path(run_dir), total_steps))
    return report


def run_preflight(
    *,
    config: dict[str, Any],
    run_dir: Path,
    base_hash: dict[str, dict[str, Any]],
    tokenizer: Any = None,
    total_steps: int,
    allow_unverified: bool = False,
) -> dict[str, Any]:
    """Every check; returns the report or raises ``PreflightError``."""

    report = check_gate(
        config=config,
        run_dir=run_dir,
        base_hash=base_hash,
        total_steps=total_steps,
        allow_unverified=allow_unverified,
    )
    model_path = Path(str(config.get("model_path") or "")).resolve()
    dataset_path = Path(str(config.get("dataset_path") or "")).resolve()
    folder = dataset_path.parent if dataset_path.is_file() else dataset_path
    runs_root = Path(run_dir).parent
    model_folder = str(config.get("model_folder") or model_path.name)
    seq_len = int(config.get("seq_len") or config.get("context") or 4096)
    report.update(
        dataset_path=str(dataset_path),
        seq_len=seq_len,
        total_steps=int(total_steps),
    )
    if not folder.is_dir():
        raise PreflightError(f"the dataset folder is missing: {folder}")
    rows = _row_count(config, folder)
    report["rows"] = rows
    if rows <= 0:
        raise PreflightError(f"the dataset at {folder} has 0 rows; nothing to train on")
    if tokenizer is None and not int(config.get("dataset_train_tokens") or 0):
        report.update(tokens=None, tokens_how="not counted yet")
    else:
        tokens, how = _token_count(config, folder, tokenizer, rows)
        report.update(tokens=tokens, tokens_how=how)
        if tokens <= 0:
            raise PreflightError(f"the dataset at {folder} holds 0 tokens after encoding")

    import torch

    if torch.cuda.is_available():
        total_mib = torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)
        estimate = estimate_vram_mib(seq_len)
        report.update(vram_estimate_mib=round(estimate, 0), vram_total_mib=round(total_mib, 0))
        if estimate > total_mib * VRAM_HEADROOM:
            raise PreflightError(
                f"{seq_len} tokens needs about {estimate:.0f} MiB; the card has "
                f"{total_mib:.0f} MiB, so the run would not fit (limit "
                f"{total_mib * VRAM_HEADROOM:.0f} MiB). Lower the context."
            )

    rate = measured_rate(runs_root, model_folder, seq_len)
    report["rate"] = rate
    per_step = seq_len * max(1, int(config.get("batch_size") or 1)) * max(
        1, int(config.get("grad_accum") or 1)
    )
    if rate and rate.get("tokens_per_step"):
        per_step = int(round(float(rate["tokens_per_step"])))
        report["tokens_per_step_measured"] = per_step
    if rate:
        seconds = total_steps * per_step / float(rate["median_tok_s"])
        report.update(
            estimated_seconds=round(seconds, 1),
            estimated_minutes=round(seconds / 60.0, 1),
            estimated_tokens=total_steps * per_step,
        )
    else:
        report.update(
            estimated_seconds=None,
            estimated_minutes=None,
            estimated_tokens=total_steps * per_step,
            rate_note="no finished run on this base yet; the live rate appears after step 2",
        )
    return report
