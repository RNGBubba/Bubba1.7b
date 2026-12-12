"""The rebuilt model registry.

A model is a folder under a configured model root.  The registry reads the
folder's own ``config.json`` and weights; it has no table of old model names and
no alias to the fallback folder.  One bad folder becomes one row with an issue,
never a failed list.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import config
from .site_store import SiteError, now_iso, read_json, slug

_DTYPE_BYTES = {
    "float32": 4,
    "fp32": 4,
    "float16": 2,
    "fp16": 2,
    "bfloat16": 2,
    "bf16": 2,
    "float8_e4m3fn": 1,
    "float8_e5m2": 1,
    "fp8": 1,
    "int8": 1,
    "uint8": 1,
}
_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".gguf", ".pt", ".pth")


def _override(folder: Path) -> dict[str, Any]:
    path = config.DATA / "site" / "models.d" / f"{slug(folder.name)}.json"
    payload = read_json(path, {})
    return payload if isinstance(payload, dict) else {}


def _keys(*names: str) -> list[str]:
    return [name for name in names]


def _number(config_data: dict[str, Any], *names: str) -> int | None:
    for name in names:
        value = config_data.get(name)
        if isinstance(value, bool):
            continue
        try:
            number = int(value)
        except (TypeError, ValueError):
            continue
        if number > 0:
            return number
    return None


def _read_config(folder: Path) -> tuple[dict[str, Any], str | None]:
    path = folder / "config.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        return {}, f"config.json cannot be read: {exc}"
    except ValueError as exc:
        return {}, f"config.json is not valid JSON: {exc}"
    if not isinstance(payload, dict):
        return {}, "config.json is not a JSON object"
    return payload, None


def _weight_files(folder: Path) -> list[Path]:
    found: list[Path] = []
    try:
        for item in folder.rglob("*"):
            try:
                if item.is_file() and item.suffix.lower() in _WEIGHT_SUFFIXES:
                    found.append(item)
            except OSError:
                continue
    except OSError:
        return found
    return sorted(found)


def _tokenizer_present(folder: Path) -> bool:
    for name in ("tokenizer.json", "tokenizer.model", "vocab.json", "spm.model"):
        if (folder / name).is_file():
            return True
    return False


def _chat_template(folder: Path) -> str | None:
    for name in ("chat_template.jinja", "chat_template.json"):
        if (folder / name).is_file():
            return name
    return None


def _manifest(folder: Path) -> dict[str, Any]:
    for name in ("manifest.json", "bubba_export.json", "export.json"):
        payload = read_json(folder / name, {})
        if isinstance(payload, dict) and payload:
            return payload
    return {}


def _record(folder: Path, root: Path, root_id: str) -> dict[str, Any]:
    base_id = slug(folder.name)
    override = _override(folder)
    model_id = str(override.get("id") or base_id)
    issues: list[str] = []
    config_data, config_error = _read_config(folder)
    if config_error:
        issues.append(config_error)
    weights = _weight_files(folder)
    if not weights:
        issues.append("no weight file (model.safetensors, a shard, or a .gguf)")
    if not _tokenizer_present(folder):
        issues.append("no tokenizer file (tokenizer.json or tokenizer.model)")
    manifest = _manifest(folder)
    architectures = config_data.get("architectures")
    architecture = str(
        config_data.get("model_type")
        or config_data.get("architecture")
        or (architectures[0] if isinstance(architectures, list) and architectures else None)
        or "unknown"
    )
    layers = _number(config_data, "num_hidden_layers", "n_layer", "num_layers")
    hidden = _number(config_data, "hidden_size", "n_embd", "d_model")
    heads = _number(config_data, "num_attention_heads", "n_head")
    kv_heads = _number(config_data, "num_key_value_heads", "num_kv_heads") or heads
    head_dim = _number(config_data, "head_dim")
    if head_dim is None and hidden and heads:
        head_dim = hidden // heads
    max_context = _number(
        config_data, "max_position_embeddings", "max_sequence_length", "seq_length", "n_positions"
    )
    trained_context = override.get("trained_context") or max_context
    num_experts = _number(config_data, "num_experts", "num_local_experts", "n_routed_experts")
    experts_per_token = _number(config_data, "num_experts_per_tok", "top_k", "moe_top_k")
    vocab = _number(config_data, "vocab_size")
    dtype = str(config_data.get("torch_dtype") or config_data.get("dtype") or "bfloat16")
    element = _DTYPE_BYTES.get(dtype.lower(), 2)
    cache: dict[str, int] | None = None
    if layers and kv_heads and head_dim:
        per_token = 2 * layers * kv_heads * head_dim
        cache = {"bf16": per_token * 2, "fp8": per_token}
    weights_bytes = 0
    for item in weights:
        try:
            weights_bytes += item.stat().st_size
        except OSError:
            issues.append(f"{item.name} cannot be read")
    quant_files = []
    for item in weights:
        suffix = item.suffix.lower().lstrip(".")
        label = "gguf" if suffix == "gguf" else ("safetensors" if suffix == "safetensors" else suffix)
        quant_files.append(
            {
                "quant": label,
                "path": item.relative_to(folder).as_posix(),
                "bytes": item.stat().st_size if item.exists() else 0,
            }
        )
    has_weights = bool(weights) and all(item.exists() for item in weights)
    usable = bool(config_data) and has_weights and _tokenizer_present(folder)
    untrained = bool(
        config_data.get("bubba_untrained")
        if isinstance(config_data.get("bubba_untrained"), bool)
        else manifest.get("untrained")
        if isinstance(manifest.get("untrained"), bool)
        else False
    )
    if not config_data and not config_error:
        issues.append("config.json is empty")
    status = "ready"
    if not folder.is_dir():
        status = "missing"
    elif config_error:
        status = "unreadable"
    elif not usable:
        status = "incomplete"
    elif untrained:
        status = "untrained"
    params = override.get("params")
    if not isinstance(params, int):
        raw = manifest.get("parameter_count") or manifest.get("parameters")
        params = raw if isinstance(raw, int) else None
    display = str(override.get("display_name") or folder.name.replace("_", " ").replace("-", " "))
    training = manifest.get("training") if isinstance(manifest.get("training"), dict) else {}
    if not training:
        lineage = read_json(folder / "lineage.json", {})
        if isinstance(lineage, dict):
            training = {
                "base_tokens": lineage.get("base_tokens") or 0,
                "own_tokens": lineage.get("own_tokens") or 0,
                "tokens_total": (lineage.get("base_tokens") or 0) + (lineage.get("own_tokens") or 0),
                "runs": 0,
                "steps_total": lineage.get("steps_total") or 0,
                "last_trained_at": lineage.get("last_trained_at"),
            }
    training = {
        "tokens_total": int(training.get("tokens_total") or 0),
        "base_tokens": int(training.get("base_tokens") or 0),
        "own_tokens": int(training.get("own_tokens") or 0),
        "steps_total": int(training.get("steps_total") or 0),
        "goal_tokens": int(training.get("goal_tokens") or 0),
        "runs": int(training.get("runs") or 0),
        "last_trained_at": training.get("last_trained_at"),
    }
    try:
        updated = int(folder.stat().st_mtime)
    except OSError:
        updated = 0
    from datetime import datetime, timezone

    updated_at = datetime.fromtimestamp(updated, timezone.utc).isoformat(timespec="seconds") if updated else None
    return {
        "id": model_id,
        "aliases": [str(item) for item in (override.get("aliases") or []) if str(item) != model_id],
        "display_name": display,
        "root_id": root_id,
        "folder_ref": {"root_id": root_id, "relative_path": folder.name},
        "architecture": architecture,
        "params": params,
        "params_active": override.get("params_active") if isinstance(override.get("params_active"), int) else None,
        "layers": layers,
        "hidden_size": hidden,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "num_experts": num_experts,
        "experts_per_token": experts_per_token,
        "vocab_size": vocab,
        "max_context": max_context,
        "trained_context": trained_context,
        "rope_scaling": config_data.get("rope_scaling") or override.get("rope_scaling"),
        "tokenizer": {"kind": "hf_folder", "path": "tokenizer.json" if (folder / "tokenizer.json").is_file() else None},
        "chat_template": _chat_template(folder),
        "cache_bytes_per_token": cache,
        "weights_bytes": weights_bytes,
        "quant_files": quant_files,
        "training": training,
        "status": status,
        "issues": issues,
        "capabilities": {
            "pytorch": any(item.suffix.lower() in {".safetensors", ".bin", ".pt", ".pth"} for item in weights),
            "llamacpp": any(item.suffix.lower() == ".gguf" for item in weights),
            "jspace": False,
        },
        "untrained": untrained,
        "updated_at": updated_at,
        "folder": folder.name,
        "path": str(folder),
        # A vendor base has no manifest that records its weights. The owner may mark
        # the folder trusted in its record (data/site/models.d/<id>.json), and the
        # run then starts with the log saying UNVERIFIED. It is never automatic.
        "trusted": bool(override.get("trusted")),
        "trust_reason": override.get("trust_reason"),
        # The hash the record trusts. Without it the record proves nothing, and
        # a changed weight file refuses before the trainer starts.
        "trust_sha256": str(override.get("model_sha256") or ""),
        "usable": usable,
        "servable": status == "ready",
        "dtype": dtype,
    }


def scan() -> list[dict[str, Any]]:
    """Every readable model folder, in root order, with generated ids."""

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, root in enumerate(config.MODEL_ROOTS, start=1):
        if not root.is_dir():
            continue
        root_id = f"model-root-{index}"
        try:
            folders = sorted(root.iterdir(), key=lambda item: item.name.lower())
        except OSError:
            continue
        for folder in folders:
            try:
                if not folder.is_dir():
                    continue
                if not (folder / "config.json").is_file():
                    continue
                key = str(folder.resolve()).lower()
                if key in seen:
                    continue
                seen.add(key)
                rows.append(_record(folder, root, root_id))
            except (OSError, ValueError) as exc:
                rows.append(
                    {
                        "id": slug(folder.name),
                        "aliases": [],
                        "display_name": folder.name,
                        "root_id": root_id,
                        "folder_ref": {"root_id": root_id, "relative_path": folder.name},
                        "architecture": "unknown",
                        "params": None,
                        "params_active": None,
                        "layers": None,
                        "hidden_size": None,
                        "kv_heads": None,
                        "head_dim": None,
                        "num_experts": None,
                        "experts_per_token": None,
                        "vocab_size": None,
                        "max_context": None,
                        "trained_context": None,
                        "rope_scaling": None,
                        "tokenizer": {"kind": "hf_folder", "path": None},
                        "chat_template": None,
                        "cache_bytes_per_token": None,
                        "weights_bytes": 0,
                        "quant_files": [],
                        "training": {
                            "tokens_total": 0,
                            "base_tokens": 0,
                            "own_tokens": 0,
                            "steps_total": 0,
                            "goal_tokens": 0,
                            "runs": 0,
                            "last_trained_at": None,
                        },
                        "status": "unreadable",
                        "issues": [f"the folder cannot be read: {exc}"],
                        "capabilities": {"pytorch": False, "llamacpp": False, "jspace": False},
                        "untrained": False,
                        "updated_at": None,
                        "folder": folder.name,
                        "path": str(folder),
                        "usable": False,
                        "servable": False,
                        "dtype": "unknown",
                    }
                )
    # Two folders can only share an id when their names slug to the same text.
    by_id: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_id.setdefault(row["id"], []).append(row)
    for model_id, group in by_id.items():
        if len(group) > 1:
            for offset, row in enumerate(group[1:], start=2):
                row["id"] = f"{model_id}-{offset}"
    return rows


def resolve(model_id: str) -> dict[str, Any]:
    key = str(model_id or "").strip()
    if not key:
        raise SiteError(400, "invalid_model", "Choose a model.", field="model_id")
    matches: list[dict[str, Any]] = []
    for row in scan():
        if key in {row["id"], row["folder"], row["display_name"], *row.get("aliases", [])}:
            matches.append(row)
    if not matches:
        raise SiteError(
            404, "unknown_model", f"No model named {key!r} is in the model folders.",
            action="Put the model folder under a model root, then rescan.",
        )
    unique: dict[str, dict[str, Any]] = {}
    for row in matches:
        unique[row["id"]] = row
    if len(unique) > 1:
        raise SiteError(
            400, "ambiguous_model",
            f"The name {key!r} matches more than one model: {', '.join(sorted(unique))}.",
            action="Use the model id.",
            details={"ids": sorted(unique)},
        )
    return next(iter(unique.values()))


def rescan(root_id: str | None = None) -> dict[str, Any]:
    rows = scan()
    if root_id:
        rows = [row for row in rows if row["root_id"] == root_id]
    return {"items": rows, "added": len(rows), "changed": 0, "scanned_at": now_iso()}


def cache_estimate(model: dict[str, Any], context: int, cache: str = "bf16") -> dict[str, Any]:
    if context < 1:
        raise SiteError(400, "invalid_context", "Context must be a positive number.", field="context")
    cache_bytes = model.get("cache_bytes_per_token")
    per_token = None
    if isinstance(cache_bytes, dict):
        per_token = cache_bytes.get("fp8" if cache == "fp8" else "bf16")
    if per_token is None:
        return {
            "cache_bytes_per_token": None,
            "cache_bytes": None,
            "estimate_source": "heuristic",
            "warning": "The model does not state its key/value head shape; the cache size is not known.",
        }
    return {
        "cache_bytes_per_token": int(per_token),
        "cache_bytes": int(per_token) * int(context),
        "estimate_source": "config",
        "warning": "",
    }
