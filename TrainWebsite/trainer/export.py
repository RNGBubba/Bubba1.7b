#!/usr/bin/env python
"""Export a TrainWebsite LoRA checkpoint.

Two outputs:

``merged``
    The full export with the LoRA deltas folded into bf16 weights. Every sidecar
    tensor the base carries is preserved, so this is the faithful model.

``gguf``
    A **core-only** GGUF. llama.cpp has no Bubba architecture: it cannot express
    the gated bus, the nine sidecars or MoE/LatentMoE. The export therefore
    remaps the dense blocks to a Llama-format state dict and drops every
    ``model.bus.*`` tensor. The file runs in llama.cpp/Ollama/LM Studio, but its
    outputs differ from the full export. The manifest says so explicitly.

The exporter never writes inside ``../exports``. Generated files live under
``TrainWebsite/exports/<run_id>/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
PROJECT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from app.config import require_verified_export  # noqa: E402

EXPORTS = ROOT / "exports"
# The site can move its run root with BUBBA_RUNS. The merge subprocess must
# accept the same folder, or a moved proof writes a run its own export refuses.
RUNS = Path(os.environ.get("BUBBA_RUNS") or (ROOT / "runs")).resolve()
LLAMA_CPP = ROOT / "tools" / "llama.cpp"


def llama_cpp_root() -> Path:
    """The llama.cpp checkout: ``llama_cpp_path`` from configs/paths.json first.

    The release build's converter can live outside this tree, on E: or F:, so the
    path is configuration, not a constant. ``tools/llama.cpp`` stays the
    fallback for a checkout made inside the project.
    """

    try:
        payload = read_json(PROJECT / "configs" / "paths.json")
    except Exception:  # noqa: BLE001 - a bad config falls back, it does not crash
        payload = {}
    configured = str(payload.get("llama_cpp_path") or "").strip()
    if configured:
        path = Path(configured)
        if not path.is_absolute():
            path = PROJECT / path
        if path.is_dir():
            return path
    return LLAMA_CPP

TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
    "special_tokens_map.json",
)
CODE_FILES = ("configuration_bubba.py", "modeling_bubba.py")
# The base export's own record and notes. Without them a merged folder loses
# the history of how the weights it started from were built.
RECORD_FILES = ("README.md", "bubba_export.json")

# Exactly the tensors a LlamaForCausalLM needs. Everything else is dropped and
# reported: nine tensors per layer, plus the embedding and the final norm.
CORE_TENSOR = re.compile(
    r"(?:"
    r"model\.embed_tokens\.weight"
    r"|model\.norm\.weight"
    r"|model\.layers\.\d+\.(?:input_layernorm|post_attention_layernorm)\.weight"
    r"|model\.layers\.\d+\.self_attn\.(?:q_proj|k_proj|v_proj|o_proj)\.weight"
    r"|model\.layers\.\d+\.mlp\.(?:gate_proj|up_proj|down_proj)\.weight"
    r")"
)


def expected_core_tensors(model_config: dict[str, Any]) -> int:
    """The core tensor count for this depth, never a fixed 36-layer number."""

    layers = int(model_config.get("num_hidden_layers") or 36)
    return layers * 9 + 2


QUANT_TARGET = {
    "q4_k_m": "Q4_K_M",
    "q5_k_m": "Q5_K_M",
    "q8_0": "Q8_0",
    "bf16": None,
}


class ExportError(RuntimeError):
    """A user-actionable export failure."""


def log(message: str) -> None:
    print(f"[export] {message}", flush=True)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _lexically_inside(path: Path, root: Path) -> bool:
    """Is ``path`` under ``root`` without following a junction?

    A model root may hold a junction to the shared cache instead of the weights.
    Resolving that junction would leave the root the owner declared for it, so
    this check reads the path as written.
    """

    child = os.path.normcase(os.path.abspath(path))
    parent = os.path.normcase(os.path.abspath(root))
    return child == parent or child.startswith(parent + os.sep)


def human_bytes(value: int) -> str:
    size = float(value)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} TB"


def resolve_run_dir(raw: str) -> Path:
    path = Path(raw).expanduser()
    if not path.is_absolute():
        # Accept both `runs/<id>` from TrainWebsite and `TrainWebsite/runs/<id>`
        # from the project root.
        direct = (Path.cwd() / path).resolve()
        path = direct if direct.is_dir() else (ROOT / path).resolve()
    path = path.resolve()
    if not path.is_dir():
        raise ExportError(f"run directory not found: {path}")
    if not inside(path, RUNS):
        raise ExportError(f"run directory must live under {RUNS}: {path}")
    return path


def resolve_checkpoint(run_dir: Path, raw: str | None) -> Path:
    root = (run_dir / "checkpoints").resolve()
    if raw is None:
        candidates = []
        for item in sorted(root.glob("step_*")):
            resolved = item.resolve()
            # A junction/symlink must not smuggle another run's adapter in.
            if not resolved.is_relative_to(root):
                continue
            if (resolved / "adapter.safetensors").is_file() and (
                resolved / "adapter.json"
            ).is_file():
                candidates.append(resolved)
        if not candidates:
            raise ExportError(f"no adapter checkpoints in {root}; train first")
        return candidates[-1]

    text = str(raw)
    path = Path(text).expanduser()
    if text.isdigit():
        path = root / f"step_{int(text):06d}"
    elif not path.is_absolute():
        direct = (Path.cwd() / path).resolve()
        path = direct if direct.is_dir() else (root / text).resolve()
    path = path.resolve()
    # An adapter from another run would silently merge the wrong weights under
    # this run's name. Only this run's own checkpoint directory is valid.
    if not path.is_relative_to(root):
        raise ExportError(f"checkpoint must be inside {root}, got {path}")
    if not path.is_dir():
        raise ExportError(f"checkpoint not found: {path}")
    for name in ("adapter.safetensors", "adapter.json"):
        if not (path / name).is_file():
            raise ExportError(f"checkpoint {path} is missing {name}")
    return path


def load_adapter(checkpoint: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]], float]:
    from safetensors.torch import load_file

    meta = read_json(checkpoint / "adapter.json")
    tensors = load_file(str(checkpoint / "adapter.safetensors"), device="cpu")
    modules: dict[str, dict[str, Any]] = {}
    for key, tensor in tensors.items():
        if key.startswith("A::"):
            modules.setdefault(key[3:], {})["A"] = tensor
        elif key.startswith("B::"):
            modules.setdefault(key[3:], {})["B"] = tensor
        else:
            raise ExportError(f"unexpected adapter tensor key: {key}")

    rank = int(meta.get("r") or 0)
    alpha = float(meta.get("alpha") or 0.0)
    if rank <= 0:
        raise ExportError("adapter.json is missing a positive r")
    scaling = float(meta.get("scaling") or (alpha / rank if alpha else 1.0))

    for name, pair in modules.items():
        if "A" not in pair or "B" not in pair:
            raise ExportError(f"adapter module {name} is missing A or B")
        a, b = pair["A"], pair["B"]
        if a.dim() != 2 or b.dim() != 2:
            raise ExportError(f"adapter module {name} is not a 2-D low-rank pair")
        if a.shape[0] != rank or b.shape[1] != rank:
            raise ExportError(
                f"adapter module {name} rank mismatch: A{a.shape} B{b.shape} r={rank}"
            )
    if not modules:
        raise ExportError("adapter.safetensors contains no A::/B:: tensors")
    return meta, modules, scaling


def model_roots() -> list[Path]:
    """Every folder a base model may live in, from ``configs/paths.json``.

    The weights moved from ``exports/`` to a second drive, and this guard still
    named the old folder, so every merge from the site refused the base with
    "base model must live under" plus an absolute drive path. A folder is allowed
    when the owner listed it as a model folder; ``exports/`` stays allowed for an
    old run whose base still sits there.
    """

    roots: list[Path] = [PROJECT / "exports"]
    try:
        from common import paths as shared_paths

        listed = shared_paths.read().get("model_roots") or shared_paths.DEFAULTS["model_roots"]
        for item in listed:
            path = Path(str(item)).expanduser()
            roots.append(path if path.is_absolute() else (shared_paths.ROOT / path))
    except Exception:  # noqa: BLE001 - the old single root still works
        log("model roots: configs/paths.json could not be read; using exports/")
    return roots


def resolve_base_model(meta: dict[str, Any], run_config: dict[str, Any]) -> Path:
    candidates: list[str] = []
    if meta.get("base_model"):
        candidates.append(str(meta["base_model"]))
    if run_config.get("model_path"):
        candidates.append(str(run_config["model_path"]))
    model = str(run_config.get("model") or "")
    if model in {"non-moe", "non_moe", "nonmoe"}:
        candidates.append("exports/bubba-1_785b-256k-non-moe")
    elif model in {"moe", "with-moe", "with_moe"}:
        candidates.append("exports/bubba-1_785b-256k-with-moe")
    elif model:
        candidates.append(f"exports/{model}")

    for candidate in candidates:
        raw = Path(candidate).expanduser()
        if not raw.is_absolute():
            raw = PROJECT / raw
        # Keep the path the owner wrote: the base folder is a junction to the
        # cache, and resolving it would leave the declared model root.
        path = Path(os.path.abspath(raw))
        # A base is any folder holding weight shards: one ``model.safetensors``
        # or a ``*.safetensors`` shard set with its index, which is what a stock
        # pretrained model ships as.
        sharded = bool(list(path.glob("*.safetensors"))) if path.is_dir() else False
        if sharded:
            if not any(_lexically_inside(path, root) for root in model_roots()):
                listed = ", ".join(str(root) for root in model_roots())
                raise ExportError(f"base model must live under a model folder ({listed}): {path}")
            return path
    raise ExportError(
        "could not resolve the base export; adapter.json needs base_model "
        "or the run config needs model_path"
    )


def load_base_model(path: Path):
    import torch
    from transformers import AutoModelForCausalLM

    # The base export runs its own Python (trust_remote_code), so verify it.
    verify_note = require_verified_export(
        path,
        allow_unverified=os.environ.get("TRAINWEBSITE_ALLOW_UNVERIFIED") == "1",
    )
    log(f"export check: {verify_note}")
    log(f"loading base in bf16 on CPU: {path}")
    common = dict(
        trust_remote_code=True,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    try:
        model = AutoModelForCausalLM.from_pretrained(str(path), dtype=torch.bfloat16, **common)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            str(path), torch_dtype=torch.bfloat16, **common
        )
    model.eval()
    return model


def _find_module(model, name: str):
    candidates = [name]
    if name.startswith("model."):
        candidates.append(name[len("model.") :])
    else:
        candidates.append(f"model.{name}")
    for candidate in candidates:
        try:
            return model.get_submodule(candidate), candidate
        except AttributeError:
            continue
    raise ExportError(f"adapter targets a module the base does not have: {name}")


def close_sidecars(model, names: list[str]) -> list[str]:
    """Close each named sidecar, the way the training graph had it closed."""

    closed: list[str] = []
    for name in names:
        try:
            sidecar = model.model.bus.get(name)
            close = getattr(sidecar, "close", None)
            if close is not None:
                close()
            model.model.bus.disabled.add(name)
            closed.append(name)
        except Exception as exc:  # noqa: BLE001 - keep the export usable
            log(f"could not close sidecar {name}: {exc}")
    return closed


def check_model_sidecars(
    model,
    expected: list[str],
    *,
    bus_enabled: bool | None = None,
    gates: dict[str, list[float]] | None = None,
) -> dict[str, Any]:
    """Prove a loaded model runs the graph it was trained with.

    ``expected`` is ``disabled_sidecars`` from the adapter. A sidecar that is
    declared closed but is still open means the merged folder would answer with
    a different graph than the one the adapter learned on.

    A sidecar counts as closed when its name is in ``bus.disabled``, or when
    every gate it attaches to is zero: the loader reads the gate state from the
    folder's config, so a zeroed gate is the exported way to keep it shut.
    """

    bus = getattr(getattr(model, "model", None), "bus", None)
    if bus is None:
        # LFM3 has no sidecar bus. That is a pass when the adapter expects no
        # sidecars; a run that names one still fails, because it cannot be shut.
        return {
            "ok": not expected,
            "reason": "the model has no bus",
            "expected": sorted(expected),
            "open": sorted(expected),
        }
    live = sorted(str(name) for name in getattr(bus, "disabled", set()))
    names = [str(name) for name in (getattr(bus, "names", None) or [])]
    shut_by_gate = sorted(
        str(name)
        for name, values in (gates or {}).items()
        if values and all(float(value) == 0.0 for value in values)
    )
    # The forward pass skips a sidecar by its name in ``bus.disabled``, so that
    # set is the graph the model runs; a zeroed gate is the same thing on load.
    open_now = sorted(
        {name for name in expected if name not in live and name not in shut_by_gate}
        | {name for name in expected if names and name not in names}
    )
    enabled = getattr(bus, "enabled", None)
    enabled_ok = True if bus_enabled is None else bool(enabled) is bool(bus_enabled)
    return {
        "ok": not open_now and enabled_ok,
        "expected": sorted(expected),
        "disabled": live,
        "closed_by_gate": shut_by_gate,
        "names": names,
        "open": open_now,
        "open_count": max(0, len(names) - len(live)) if names else None,
        "bus_enabled": enabled,
        "bus_enabled_ok": enabled_ok,
    }


def check_base_sidecars(folder: Path, expected: list[str] | None = None) -> dict[str, Any]:
    """Load one merged folder and check its sidecars are closed as exported."""

    path = Path(folder)
    config = read_json(path / "config.json") or {}
    declared = [str(name) for name in (config.get("disabled_sidecars") or [])]
    want = list(expected if expected is not None else declared)
    gate = config.get("gate_state") or {}
    enabled = gate.get("enabled") if isinstance(gate, dict) else None
    gates = gate.get("gates") if isinstance(gate, dict) else None
    model = load_base_model(path)
    report = check_model_sidecars(
        model,
        want,
        bus_enabled=enabled if enabled is not None else None,
        gates=gates if isinstance(gates, dict) else None,
    )
    report["folder"] = str(path)
    report["declared"] = declared
    return report


def apply_adapter(
    model,
    modules: dict[str, dict[str, Any]],
    scaling: float,
) -> int:
    """Fold ``scaling * B @ A`` into every targeted weight. Returns the count."""
    import torch

    applied = 0
    for name, pair in sorted(modules.items()):
        module, resolved = _find_module(model, name)
        weight = getattr(module, "weight", None)
        if weight is None and hasattr(module, "base"):
            # An already-injected model keeps the frozen weight on ``base``.
            weight = getattr(module.base, "weight", None)
        if weight is None:
            raise ExportError(f"module {resolved} has no weight")
        delta = (pair["B"].to(torch.float32) @ pair["A"].to(torch.float32)) * scaling
        if tuple(delta.shape) != tuple(weight.shape):
            raise ExportError(
                f"delta shape {tuple(delta.shape)} does not match {resolved} "
                f"weight {tuple(weight.shape)}"
            )
        weight.data.add_(delta.to(weight.dtype))
        applied += 1
    return applied


def copy_auxiliary(base: Path, out: Path) -> list[str]:
    copied: list[str] = []
    for name in TOKENIZER_FILES + CODE_FILES + RECORD_FILES:
        source = base / name
        if source.is_file():
            shutil.copy2(source, out / name)
            copied.append(name)
    # A non-Bubba base (LFM3) carries its own model code. Keep every root module
    # so the saved auto_map still points at a file that exists in this folder.
    for source in sorted(base.glob("*.py")):
        target = out / source.name
        if not target.exists():
            shutil.copy2(source, target)
            copied.append(source.name)
    configs = base / "configs"
    if configs.is_dir():
        shutil.copytree(configs, out / "configs", dirs_exist_ok=True)
        copied.append("configs/")
    return copied


def _whole(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _token_ledger(
    run_dir: Path, checkpoint: Path, tokens_total: int | None, step: int
) -> dict[str, int]:
    """The token and step ledger of a merged export.

    The run records the base half it started from and the checkpoint records
    what that run saw. A merged folder carries both halves separately and their
    sum, so the next run continues the count instead of starting at zero.
    """

    run_config = read_json(run_dir / "config.json") or {}
    state = read_json(checkpoint / "state.json") or {}
    base = _whole(run_config.get("base_tokens") or state.get("base_tokens"))
    if tokens_total is not None:
        total = _whole(tokens_total)
        own = max(0, total - base)
    else:
        own = _whole(state.get("own_tokens") or state.get("tokens_seen"))
        total = base + own
    base_step = _whole(run_config.get("base_step"))
    return {
        "base_tokens": base,
        "own_tokens": own,
        "tokens_total": total,
        "step": int(step),
        "steps_total": base_step + int(step),
    }


def merge_checkpoint(
    run_dir: Path,
    checkpoint: Path,
    base: Path,
    meta: dict[str, Any],
    modules: dict[str, dict[str, Any]],
    scaling: float,
    out_dir: Path | None = None,
    tokens_total: int | None = None,
) -> Path:
    # The console passes ``out_dir`` so a finished run can be written straight
    # into the folder that becomes the model's current weights.
    out = Path(out_dir) if out_dir else EXPORTS / run_dir.name / "merged"
    out.mkdir(parents=True, exist_ok=True)

    model = load_base_model(base)
    applied = apply_adapter(model, modules, scaling)
    # A checkpoint can name a sidecar this model does not have (an older run on
    # a small export). Closing it would be a claim about a graph that is not
    # there, and the sidecar check would fail on a folder that is correct.
    # The 7B we train has no sidecar bus at all, so this read used to end every
    # merge with an attribute error on the model object.
    bus = getattr(getattr(model, "model", None), "bus", None)
    present = set(getattr(bus, "names", None) or []) if bus is not None else set()
    disabled = [str(name) for name in (meta.get("disabled_sidecars") or []) if str(name) in present]
    for name in close_sidecars(model, disabled):
        log(f"sidecar {name} stays closed (training mode {meta.get('train_mode')})")
    log(f"merged {applied} LoRA modules (r={meta.get('r')}, scaling={scaling:g})")

    log(f"saving merged bf16 model to {out}")
    # Remove a previous shard set so a smaller re-export cannot leave stale
    # tensors behind next to the new weights.
    for stale in out.glob("*.safetensors"):
        stale.unlink()
    (out / "model.safetensors.index.json").unlink(missing_ok=True)
    model.save_pretrained(str(out), safe_serialization=True, max_shard_size="4GB")
    copied = copy_auxiliary(base, out)

    config_path = out / "config.json"
    if config_path.is_file():
        config = read_json(config_path)
        config["bubba_untrained"] = False
        config["bubba_fine_tuned"] = True
        config["training_run"] = run_dir.name
        config["adapter_step"] = int(meta.get("step") or 0)
        config["training_mode"] = meta.get("train_mode")
        if disabled:
            architecture = config.get("architecture") or {}
            for module in architecture.get("modules", []):
                if module.get("name") in disabled:
                    module["gate"] = "closed"
            gate_state = config.setdefault("gate_state", {})
            gates = gate_state.setdefault("gates", {})
            for name in disabled:
                if name in gates:
                    gates[name] = [0.0 for _ in gates[name]]
            # The loader reads the closed set from ``gate_state.disabled``; a
            # folder that only lists ``disabled_sidecars`` loads them open.
            gate_state["disabled"] = sorted(
                {str(name) for name in (gate_state.get("disabled") or [])} | set(disabled)
            )
            config["disabled_sidecars"] = disabled
        # save_pretrained rewrites auto_map to the module it loaded from
        # (``hf.*``). Restore the base's own map: a Bubba base points at its
        # self-contained shims, and an LFM3 base points at configuration_lfm3.py
        # and modeling_lfm3.py, which copy_auxiliary just copied.
        base_config = read_json(base / "config.json") or {}
        base_auto = base_config.get("auto_map")
        if isinstance(base_auto, dict) and base_auto:
            config["auto_map"] = base_auto
        elif (out / "configuration_bubba.py").is_file():
            config["auto_map"] = {
                "AutoConfig": "configuration_bubba.BubbaHFConfig",
                "AutoModelForCausalLM": "modeling_bubba.BubbaHFForCausalLM",
            }
        write_json(config_path, config)

    weights = sorted(out.glob("*.safetensors"))
    base_hash = base_weights_hash(base)
    ledger = _token_ledger(run_dir, checkpoint, tokens_total, int(meta.get("step") or 0))
    merged_config = read_json(out / "config.json") or {}
    declared = [
        str(module.get("name"))
        for module in ((merged_config.get("architecture") or {}).get("modules") or [])
        if isinstance(module, dict) and module.get("name")
    ]
    payload = {
        "kind": "merged",
        "created_at": now(),
        "run_id": run_dir.name,
        "checkpoint": checkpoint.name,
        "adapter_step": int(meta.get("step") or 0),
        "base_model": str(base),
        "base_sha256": base_hash,
        "adapter": {
            "r": int(meta.get("r") or 0),
            "alpha": float(meta.get("alpha") or 0.0),
            "scaling": scaling,
            "modules_merged": applied,
        },
        "files": [{"name": path.name, "bytes": path.stat().st_size} for path in weights]
        + [
            {"name": name, "bytes": (out / name).stat().st_size}
            for name in copied
            if (out / name).is_file()
        ],
        # The token count this folder now carries, split as it is kept: the base
        # half, what our own runs added, and the sum the pages show.
        "base_tokens": ledger["base_tokens"],
        "own_tokens": ledger["own_tokens"],
        "tokens_total": ledger["tokens_total"],
        "steps_total": ledger["steps_total"],
        "notes": [
            "LoRA deltas folded into bf16 weights; optimizer state is not included.",
            f"Training graph: {meta.get('train_mode') or 'full'}; disabled sidecars: {', '.join(disabled) or 'none'}.",
            (
                f"{len(declared)} sidecars are declared in this graph; {len(disabled)} "
                "stay closed exactly as they were in training."
            ),
            "This is a fine-tuned adapter result, not evidence of language quality.",
        ],
    }
    write_json(out / "export.json", payload)
    _write_manifest(out)
    log(f"merged export ready: {out} ({human_bytes(sum(f['bytes'] for f in payload['files']))})")
    return out


def _write_manifest(out: Path) -> None:
    """Record the merged weights' own sha256 in ``manifest.json``.

    The base export's ``bubba_export.json`` names the hash of the weights
    *before* the merge, so a folder that only carried it would fail the weight
    check and every later run would need the unverified override. A manifest
    built from the merged folder names the new hash. A failure here is logged
    and does not fail the merge: the weights are already written.

    The real LFM3 base has no ``bubba_export.json``, so the release builder
    cannot run on it. That must not leave the merged folder with no record at
    all: a minimal manifest still names the weight file's own hash, which is
    what the loader's check reads.
    """

    if (out / "bubba_export.json").is_file():
        try:
            if str(PROJECT) not in sys.path:
                sys.path.insert(0, str(PROJECT))
            from bubba.release_manifest import write_manifest

            manifest = write_manifest(out, root=PROJECT, include_weights=True)
            log(
                f"manifest.json written: model.safetensors {manifest['files']['model.safetensors'][:12]}…"
            )
            return
        except Exception as exc:  # noqa: BLE001 - the merge itself already succeeded
            log(f"could not build the release manifest for {out}: {exc}")

    try:
        files: dict[str, str] = {}
        index = out / "model.safetensors.index.json"
        if index.is_file():
            files[index.name] = sha256_file(index)
        for path in sorted(out.glob("*.safetensors")):
            files[path.name] = sha256_file(path)
        if not files:
            log(f"no weight file to record for {out}; manifest.json not written")
            return
        record = read_json(out / "export.json") or {}
        payload = {
            "schema": "bubba-merged-manifest/1",
            "kind": "merged",
            "run_id": record.get("run_id"),
            "base_sha256": record.get("base_sha256"),
            "base_tokens": record.get("base_tokens"),
            "tokens_total": record.get("tokens_total"),
            "steps_total": record.get("steps_total"),
            "training": {
                "run_id": record.get("run_id"),
                "base_tokens": record.get("base_tokens"),
                "tokens_total": record.get("tokens_total"),
                "steps_total": record.get("steps_total"),
            },
            "files": files,
            "created_at": now(),
        }
        write_json(out / "manifest.json", payload)
        first = next(iter(files.items()))
        log(f"manifest.json written: {first[0]} {first[1][:12]}…")
    except Exception as exc:  # noqa: BLE001 - the merge itself already succeeded
        log(f"could not write manifest.json for {out}: {exc}")


def base_weights_hash(base: Path) -> str:
    """A stable hash for a base folder: one file, or a shard set's index."""

    single = base / "model.safetensors"
    if single.is_file():
        return sha256_file(single)
    index = base / "model.safetensors.index.json"
    if index.is_file():
        return sha256_file(index)
    shards = sorted(base.glob("*.safetensors"))
    if shards:
        return sha256_file(shards[0])
    raise ExportError(f"base folder holds no safetensors weights: {base}")


def _safetensors_files(directory: Path) -> list[Path]:
    single = directory / "model.safetensors"
    if single.is_file():
        return [single]
    index = directory / "model.safetensors.index.json"
    if index.is_file():
        data = read_json(index)
        names = sorted(set(data.get("weight_map", {}).values()))
        return [directory / name for name in names]
    found = sorted(directory.glob("*.safetensors"))
    if not found:
        raise ExportError(f"no safetensors weights in {directory}")
    return found


def _iter_tensors(directory: Path) -> Iterator[tuple[str, Any]]:
    from safetensors import safe_open

    for path in _safetensors_files(directory):
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                yield key, handle.get_tensor(key)


def _tokenizer_pre(base: Path, work: Path) -> str | None:
    """The pre-tokenizer the GGUF converter must use. None means auto-detect.

    A vendor tokenizer (v2's core tokenizer) is in llama.cpp's own table, so its own
    detection is right and pinning anything would move the token boundaries.
    The custom 65k Bubba vocabulary is not in that table, so the converter
    raises, and this names the GPT-2 regex that vocabulary was trained with.
    """

    record = read_json(base / "bubba_export.json")
    if isinstance(record, dict) and str(record.get("tokenizer_kind") or "") == "vendor":
        return None
    try:
        tokenizer_json = read_json(work / "tokenizer.json") or {}
        if (tokenizer_json.get("pre_tokenizer") or {}).get("type") != "ByteLevel":
            return "default"
    except Exception:  # noqa: BLE001 - fall back to the conservative default
        return "default"
    return "gpt-2"


def build_llama_dir(merged: Path, work: Path, base: Path) -> dict[str, Any]:
    """Write a Llama-format directory containing only the dense core."""
    from safetensors.torch import save_file

    config = read_json(merged / "config.json")
    model_config = config.get("model_config") or config
    if str(model_config.get("model_type") or "") != "bubba_core":
        raise ExportError(
            "this is the old core GGUF exporter: it keeps only the old dense "
            "bubba_core tensor names, so an LFM3 export would lose its convolution "
            "weights. Use llama.cpp's convert_hf_to_gguf.py on the merged folder. "
            "A native LFM3 GGUF path is Phase 9."
        )

    tokenizer_path = merged
    token_ids = {"bos": 1, "eos": 2, "pad": 0, "unk": 3}
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path))
        # The tokenizer's own fields first: a vendor tokenizer has no
        # ``<bos>`` or ``<pad>``, and a name lookup would quietly return its
        # unknown id instead of admitting the token is absent.
        for name, value in (
            ("bos", tokenizer.bos_token_id),
            ("eos", tokenizer.eos_token_id),
            ("pad", tokenizer.pad_token_id),
            ("unk", tokenizer.unk_token_id),
        ):
            if isinstance(value, int) and value >= 0:
                token_ids[name] = value
        vocab = tokenizer.get_vocab()
        for name, token in (("bos", "<bos>"), ("eos", "<eos>"), ("pad", "<pad>"), ("unk", "<unk>")):
            value = tokenizer.convert_tokens_to_ids(token)
            if token in vocab and isinstance(value, int) and value >= 0:
                token_ids[name] = value
        # The converter reads the tokenizer from this directory.
        for name in TOKENIZER_FILES:
            source = merged / name
            if source.is_file():
                shutil.copy2(source, work / name)
    except Exception as exc:  # noqa: BLE001 - tokenizer problems must be explicit
        raise ExportError(f"could not prepare the tokenizer for GGUF: {exc}") from exc

    kept: dict[str, Any] = {}
    dropped: list[str] = []
    dropped_params = 0
    for key, tensor in _iter_tensors(merged):
        if CORE_TENSOR.fullmatch(key):
            kept[key] = tensor
        else:
            dropped.append(key)
            dropped_params += int(tensor.numel())

    expected = expected_core_tensors(model_config)
    if len(kept) != expected:
        missing = expected - len(kept)
        raise ExportError(
            f"dense core is incomplete: kept {len(kept)} of "
            f"{expected} expected tensors ({missing} missing); "
            "refusing to write a GGUF that would silently miss weights"
        )

    save_file(kept, str(work / "model.safetensors"))

    core = _core_geometry(model_config)
    llama_config = {
        "architectures": ["LlamaForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": token_ids["bos"],
        "eos_token_id": token_ids["eos"],
        "head_dim": int(model_config.get("head_dim") or core.head_dim),
        "hidden_act": str(model_config.get("hidden_act") or "silu"),
        "hidden_size": int(model_config.get("hidden_size") or core.hidden_size),
        "initializer_range": float(model_config.get("initializer_range") or 0.02),
        "intermediate_size": int(model_config.get("intermediate_size") or core.intermediate_size),
        "max_position_embeddings": int(
            model_config.get("max_position_embeddings") or core.max_position_embeddings
        ),
        "mlp_bias": False,
        "model_type": "llama",
        "num_attention_heads": int(
            model_config.get("num_attention_heads") or core.num_attention_heads
        ),
        "num_hidden_layers": int(model_config.get("num_hidden_layers") or core.num_hidden_layers),
        "num_key_value_heads": int(
            model_config.get("num_key_value_heads") or core.num_key_value_heads
        ),
        "pad_token_id": token_ids["pad"],
        "rms_norm_eps": float(model_config.get("rms_norm_eps") or core.rms_norm_eps),
        "rope_theta": float(model_config.get("rope_theta") or core.rope_theta),
        "tie_word_embeddings": True,
        "torch_dtype": "bfloat16",
        "use_cache": True,
        "vocab_size": int(model_config.get("vocab_size") or core.vocab_size),
    }
    write_json(work / "config.json", llama_config)

    tokenizer_pre = _tokenizer_pre(base, work)

    return {
        "kept_tensors": len(kept),
        "bias_dropped": any(key.endswith(".bias") for key in dropped),
        "dropped_tensors": len(dropped),
        "dropped_parameters": dropped_params,
        "dropped_examples": dropped[:20],
        "token_ids": token_ids,
        "tokenizer_pre": tokenizer_pre,
        "config": llama_config,
    }


def find_converter() -> Path:
    root = llama_cpp_root()
    converter = root / "convert_hf_to_gguf.py"
    if not converter.is_file():
        raise ExportError(
            "llama.cpp converter not found at "
            f"{converter}. Set llama_cpp_path in configs/paths.json to a llama.cpp "
            "checkout, or clone https://github.com/ggml-org/llama.cpp into "
            f"{LLAMA_CPP} before exporting GGUF."
        )
    return converter


def find_quantizer() -> Path | None:
    root = llama_cpp_root()
    names = ("llama-quantize.exe", "llama-quantize", "quantize.exe", "quantize")
    for name in names:
        found = sorted(root.rglob(name))
        if found:
            preferred = [p for p in found if "release" in str(p).lower()]
            return (preferred or found)[0]
    return None


def _tail(text: str, limit: int = 4000) -> str:
    text = text.strip()
    return text[-limit:] if len(text) > limit else text


def convert_to_gguf(llama_dir: Path, out_file: Path, tokenizer_pre: str) -> Path:
    import importlib.util

    converter = find_converter()
    if importlib.util.find_spec("sentencepiece") is None:
        raise ExportError(
            "GGUF conversion needs the sentencepiece package (llama.cpp probes "
            "it before the BPE fallback). Install it with: "
            f'"{sys.executable}" -m pip install sentencepiece'
        )
    out_file.parent.mkdir(parents=True, exist_ok=True)
    if out_file.exists():
        out_file.unlink()
    # The converter calls get_vocab_base_pre(), which hashes a fixed probe text
    # and only recognizes shipped tokenizers. A vendor tokenizer is recognized,
    # so the converter runs plain; a custom one is pinned by the wrapper.
    tail = [str(llama_dir), "--outfile", str(out_file), "--outtype", "bf16"]
    if tokenizer_pre:
        wrapper = (
            "import runpy, sys\n"
            "from pathlib import Path\n"
            "conv = sys.argv[1]\n"
            "sys.path.insert(0, str(Path(conv).parent))\n"
            "from conversion.base import TextModel\n"
            f"TextModel.get_vocab_base_pre = lambda self, tokenizer: {tokenizer_pre!r}\n"
            "sys.argv = sys.argv[1:]\n"
            "runpy.run_path(conv, run_name='__main__')\n"
        )
        command = [sys.executable, "-c", wrapper, str(converter), *tail]
    else:
        command = [sys.executable, str(converter), *tail]
    log("running: " + " ".join(f'"{part}"' if " " in part else part for part in command))
    # llama.cpp b13132 calls ``GGUFWriter(tensor_filter=...)`` and
    # ``gguf.LazyChunkedTensor``. The PyPI 0.19.0 the console pins has neither,
    # so the converter's own gguf (``converter_path`` in configs/paths.json)
    # must come first on its import path, or the run dies before any model code.
    env = dict(os.environ)
    from app import config as site_config

    converter_path = str(getattr(site_config, "CONVERTER_PATH", "") or "").strip()
    if converter_path:
        existing = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
        if converter_path not in existing:
            env["PYTHONPATH"] = os.pathsep.join([converter_path, *existing])
    result = subprocess.run(
        command,
        cwd=str(converter.parent),
        text=True,
        capture_output=True,
        check=False,
        env=env,
    )
    if result.returncode != 0 or not out_file.is_file():
        raise ExportError(
            "llama.cpp conversion failed:\n"
            + _tail((result.stdout or "") + "\n" + (result.stderr or ""))
        )
    return out_file


def quantize_gguf(source: Path, target: Path, quant: str) -> tuple[Path, bool, str]:
    label = QUANT_TARGET[quant]
    if label is None:
        if target != source:
            if target.exists():
                target.unlink()
            shutil.move(str(source), str(target))
        return target, False, "bf16"
    exe = find_quantizer()
    if exe is None:
        if target != source:
            if target.exists():
                target.unlink()
            shutil.move(str(source), str(target))
        return (
            target,
            False,
            "bf16 (llama-quantize not found; kept BF16 instead of "
            f"{label}. Build llama.cpp or drop a release binary into tools/llama.cpp)",
        )
    if target.exists():
        target.unlink()
    result = subprocess.run(
        [str(exe), str(source), str(target), label],
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0 or not target.is_file():
        raise ExportError(
            f"llama-quantize failed for {label}:\n"
            + _tail((result.stdout or "") + "\n" + (result.stderr or ""))
        )
    source.unlink(missing_ok=True)
    return target, True, label


def sidecar_logit_delta(model, input_ids) -> dict[str, Any]:
    """Max logit change caused by the open sidecars: what a core-only GGUF drops.

    The GGUF keeps only the dense core, so the honest number to publish is the
    difference the dropped sidecars make on a fixed prompt. A zero delta means
    the drop is a no-op for this checkpoint (FS-24).
    """

    import torch

    bus = getattr(getattr(model, "model", model), "bus", None)
    if bus is None:
        return {"status": "skipped", "reason": "the model has no sidecar bus"}

    def logits_for(ids):
        output = model(input_ids=ids)
        return output.logits if hasattr(output, "logits") else output

    state = bus.state()
    with torch.no_grad():
        open_logits = logits_for(input_ids)
        bus.close_all()
        try:
            closed_logits = logits_for(input_ids)
        finally:
            bus.load_state(state)
    delta = float((open_logits - closed_logits).abs().max().item())
    return {
        "status": "compared",
        "open_sidecars": int(state.get("open_count") or 0),
        "max_abs_logit_delta": delta,
        "note": (
            "0.0 means the open sidecars do not change the logits, so the "
            "core-only GGUF is faithful for this checkpoint"
        ),
    }


def sidecar_logit_delta_from_dir(
    merged: Path, *, max_parameters: int = 400_000_000
) -> dict[str, Any]:
    """Load a merged export and measure the sidecar contribution, or skip it."""

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained(str(merged))
        ids = tokenizer("The quick brown fox", return_tensors="pt", add_special_tokens=False)[
            "input_ids"
        ]
        model = AutoModelForCausalLM.from_pretrained(
            str(merged),
            trust_remote_code=True,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
        ).eval()
    except Exception as exc:  # noqa: BLE001 - a probe must not fail the export
        return {"status": "skipped", "reason": f"could not load the merged model: {exc}"}
    total = sum(parameter.numel() for parameter in model.parameters())
    if total > max_parameters:
        return {
            "status": "skipped",
            "reason": f"{total} parameters is too large for an in-process comparison",
        }
    return sidecar_logit_delta(model, ids)


def _core_geometry(model_config: dict[str, Any]) -> Any:
    """The geometry a GGUF needs, read from the export itself.

    The old presets (``CORE_1_785B`` and family) described the old decoder and
    are not in this build. A field the folder does not state is refused, not
    guessed: a guessed head count writes a GGUF that loads and answers badly.
    """

    required = (
        "hidden_size",
        "num_attention_heads",
        "num_hidden_layers",
        "intermediate_size",
        "vocab_size",
        "max_position_embeddings",
    )
    missing = [key for key in required if not model_config.get(key)]
    if missing:
        raise ExportError(
            "the export's config.json is missing the geometry a GGUF needs: "
            + ", ".join(missing)
        )
    hidden = int(model_config["hidden_size"])
    heads = int(model_config["num_attention_heads"])
    return SimpleNamespace(
        head_dim=int(model_config.get("head_dim") or hidden // heads),
        hidden_size=hidden,
        intermediate_size=int(model_config["intermediate_size"]),
        max_position_embeddings=int(model_config["max_position_embeddings"]),
        num_attention_heads=heads,
        num_hidden_layers=int(model_config["num_hidden_layers"]),
        num_key_value_heads=int(model_config.get("num_key_value_heads") or heads),
        rms_norm_eps=float(model_config.get("rms_norm_eps") or 1e-6),
        rope_theta=float(model_config.get("rope_theta") or 10000.0),
        vocab_size=int(model_config["vocab_size"]),
    )


def export_gguf(
    run_dir: Path,
    checkpoint: Path,
    base: Path,
    merged: Path,
    meta: dict[str, Any],
    quant: str,
    keep_work: bool,
) -> Path:
    run_out = EXPORTS / run_dir.name
    gguf_dir = run_out / "gguf"
    gguf_dir.mkdir(parents=True, exist_ok=True)

    work = Path(tempfile.mkdtemp(prefix="llama-core-", dir=str(run_out)))
    try:
        log("building a Llama-format directory from the dense core")
        stats = build_llama_dir(merged, work, base)
        logit_check = sidecar_logit_delta_from_dir(merged)
        log(f"sidecar logit check: {logit_check.get('status')}")

        temp_gguf = work / f"{run_dir.name}-core-bf16.gguf"
        convert_to_gguf(work, temp_gguf, stats["tokenizer_pre"])
        log(f"BF16 GGUF written: {human_bytes(temp_gguf.stat().st_size)}")

        # Never label a BF16 file as Q4 just because the quantizer is absent.
        effective = quant
        if quant != "bf16" and find_quantizer() is None:
            effective = "bf16"
        label = QUANT_TARGET[effective] or "BF16"
        target = gguf_dir / f"{run_dir.name}-core-{effective}.gguf"
        target, quantized, note = quantize_gguf(temp_gguf, target, effective)
        log(f"GGUF ready: {target} ({human_bytes(target.stat().st_size)}) - {note}")

        base_hash = base_weights_hash(base)
        depth = int(stats["config"].get("num_hidden_layers") or 0)
        bias_note = (
            " The q/k/v projection biases were dropped too: llama.cpp's Llama "
            "architecture has no place for them, so a biased core is approximate."
            if bool(stats.get("bias_dropped"))
            else ""
        )
        warning = (
            f"CORE-ONLY: this GGUF contains the {depth} dense blocks remapped to the "
            "Llama architecture. Every model.bus.* tensor (engram, hypernetwork, "
            "looped_depth, cross_attention, concept, diffusion, jepa, liquid, "
            "recurrent and, when present, MoE/LatentMoE) was dropped. The file "
            "runs in llama.cpp/Ollama/LM Studio, but its outputs are NOT the "
            f"full Bubba model. Use the merged HF export for the faithful model.{bias_note}"
        )
        payload = {
            "kind": "gguf",
            "fidelity": "core-only",
            "warning": warning,
            "created_at": now(),
            "run_id": run_dir.name,
            "checkpoint": checkpoint.name,
            "adapter_step": int(meta.get("step") or 0),
            "base_model": str(base),
            "base_sha256": base_hash,
            "quant": label,
            "requested_quant": QUANT_TARGET[quant] or "BF16",
            "quantized": quantized,
            "quant_note": note,
            "core_tensors": stats["kept_tensors"],
            "dropped_tensors": stats["dropped_tensors"],
            "dropped_parameters": stats["dropped_parameters"],
            "dropped_examples": stats["dropped_examples"],
            "dropped_prefixes": ["model.bus.*"],
            "logit_check": logit_check,
            "tokenizer_pre": stats["tokenizer_pre"] or "auto",
            "tokenizer_note": (
                "This export carries the source tokenizer with "
                f"{stats['config'].get('vocab_size')} rows. llama.cpp reads its "
                "pre-tokenizer from tokenizer.json; "
                + (
                    f"the exporter pinned {stats['tokenizer_pre']}."
                    if stats["tokenizer_pre"]
                    else "the converter detected the family itself."
                )
                + " Verify token boundaries against the HF tokenizer before release."
            ),
            "llama_cpp": str(LLAMA_CPP),
            "files": [
                {
                    "name": target.name,
                    "path": str(target),
                    "bytes": target.stat().st_size,
                }
            ],
        }
        write_json(gguf_dir / "manifest.json", payload)
        return target
    finally:
        if keep_work:
            log(f"kept working directory: {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Export a TrainWebsite checkpoint to a merged bf16 HF model or a "
            "core-only GGUF. GGUF drops every sidecar; see trainer/export.py."
        )
    )
    parser.add_argument("--run-dir", required=True, help="runs/<run_id>")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="checkpoint directory, step number, or step_XXXXXX (default: latest)",
    )
    parser.add_argument("--kind", choices=("merged", "gguf"), required=True)
    parser.add_argument("--quant", choices=tuple(QUANT_TARGET), default="q4_k_m")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="allow replacing an existing merged directory",
    )
    parser.add_argument(
        "--keep-work",
        action="store_true",
        help="keep the temporary Llama-format directory for debugging",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="write the merged folder here instead of exports/<run_id>/merged",
    )
    parser.add_argument(
        "--tokens-total",
        type=int,
        default=None,
        help="tokens this model has seen across every run, for the merge record",
    )
    args = parser.parse_args(argv)

    try:
        run_dir = resolve_run_dir(args.run_dir)
        checkpoint = resolve_checkpoint(run_dir, args.checkpoint)
        meta, modules, scaling = load_adapter(checkpoint)
        run_config_path = run_dir / "config.json"
        run_config = read_json(run_config_path) if run_config_path.is_file() else {}
        base = resolve_base_model(meta, run_config)
        log(f"run {run_dir.name} | checkpoint {checkpoint.name} | base {base.name}")

        merged_dir = Path(args.out_dir) if args.out_dir else EXPORTS / run_dir.name / "merged"
        # A caller that names the output folder expects a fresh merge there.
        merged_ready = (
            not args.out_dir
            and (merged_dir / "config.json").is_file()
            and (merged_dir / "export.json").is_file()
        )
        merged_checkpoint = None
        if merged_ready:
            try:
                merged_checkpoint = read_json(merged_dir / "export.json").get("checkpoint")
            except Exception:  # noqa: BLE001 - rebuild an unreadable export
                merged_checkpoint = None
        same_checkpoint = merged_ready and merged_checkpoint == checkpoint.name

        if args.kind == "merged" and same_checkpoint and not args.overwrite:
            raise ExportError(
                f"{merged_dir} already holds {checkpoint.name}; pass --overwrite to replace it"
            )
        if not same_checkpoint:
            if merged_ready:
                log(
                    f"merged export is from {merged_checkpoint or 'an unknown checkpoint'}; "
                    f"re-merging {checkpoint.name}"
                )
            merge_checkpoint(
                run_dir,
                checkpoint,
                base,
                meta,
                modules,
                scaling,
                out_dir=merged_dir,
                tokens_total=args.tokens_total,
            )
        else:
            log(f"reusing merged model: {merged_dir}")

        if args.kind == "gguf":
            target = export_gguf(
                run_dir,
                checkpoint,
                base,
                merged_dir,
                meta,
                args.quant,
                args.keep_work,
            )
            print(json.dumps({"ok": True, "kind": "gguf", "file": str(target)}))
        else:
            print(json.dumps({"ok": True, "kind": "merged", "dir": str(merged_dir)}))
        return 0
    except ExportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("error: interrupted", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - surface the real failure
        traceback.print_exc()
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
