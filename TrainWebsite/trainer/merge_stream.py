"""Merge one run's adapter into a folder on disk, one shard at a time.

``export.py`` loads the whole base in bf16 on the host. That is 14 GB for the
7B model, and the host ran out of memory at a 512 MB concat inside transformers.
This script never loads the base as a model: it opens each shard, adds the
adapter delta to the few tensors the adapter touched, and writes fresh shards.
Peak memory is one expert tensor, not the whole model.

    python trainer/merge_stream.py --run-dir runs/<id> --base exports/<folder> --out <staging>

The last line of stdout is a JSON report, which the console stores with the
promoted weights.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

TRAINER = Path(__file__).resolve().parent
sys.path.insert(0, str(TRAINER))

from export import load_adapter  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

# Files a merged folder needs beside the weights.
AUX = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
)


def log(message: str) -> None:
    print(message, flush=True)


def newest_checkpoint(run_dir: Path, name: str | None = None) -> Path:
    """The named checkpoint, or the newest one that holds a full adapter."""

    root = run_dir / "checkpoints"
    if name:
        found = root / name
        if not (found / "adapter.safetensors").is_file():
            raise SystemExit(f"checkpoint {name} holds no adapter in {root}")
        return found
    folders = sorted(path for path in root.iterdir() if path.is_dir()) if root.is_dir() else []
    for folder in reversed(folders):
        if (folder / "adapter.safetensors").is_file() and (folder / "adapter.json").is_file():
            return folder
    raise SystemExit(f"no checkpoint with a full adapter under {root}")


def adapter_targets(modules: dict, meta: dict[str, Any]) -> dict[str, tuple]:
    """``{base tensor name: (A, B, scale, dtype)}`` — the delta is built on use.

    A whole-expert delta in fp32 is 1.07 GB, and sixteen of them do not fit in
    RAM next to the base shard. So each delta is computed on demand, in the
    block's own dtype, and dropped as soon as it is added.
    """

    import torch

    scaling = float(meta.get("scaling") or 1.0)
    expert_scaling = meta.get("expert_scaling")
    out: dict[str, tuple] = {}
    for name, pair in modules.items():
        a = pair["A"]
        b = pair["B"]
        if "::" in name:
            # The base keeps one tensor per expert (Mixtral style), so a delta
            # for the whole stack becomes one entry per expert tensor.
            module_name, _, suffix = name.rpartition("::")
            scale = float(scaling if expert_scaling is None else expert_scaling)
            for index in range(a.shape[0]):
                if suffix == "down":
                    out[f"{module_name}.{index}.down_proj.weight"] = (
                        a[index],
                        b[index],
                        scale,
                        torch.bfloat16,
                    )
                    continue
                # The block keeps gate_proj and up_proj apart, and its gate_up_proj
                # is the two stacked, so the delta rows split the same way.
                half = b.shape[1] // 2
                out[f"{module_name}.{index}.gate_proj.weight"] = (
                    a[index],
                    b[index][:half],
                    scale,
                    torch.bfloat16,
                )
                out[f"{module_name}.{index}.up_proj.weight"] = (
                    a[index],
                    b[index][half:],
                    scale,
                    torch.bfloat16,
                )
        else:
            out[f"{name}.weight"] = (a, b, scaling, torch.float32)
    return out


def weight_map(base: Path) -> dict[str, str]:
    index_path = base / "model.safetensors.index.json"
    if index_path.is_file():
        payload = json.loads(index_path.read_text(encoding="utf-8"))
        return dict(payload["weight_map"])
    single = base / "model.safetensors"
    if not single.is_file():
        raise SystemExit(f"{base} holds neither an index nor model.safetensors")
    return {key: single.name for key in load_file(str(single))}


def merge(run_dir: Path, base: Path, out: Path, checkpoint: Path) -> dict[str, Any]:
    import torch

    if not (base / "config.json").is_file():
        raise SystemExit(f"{base} has no config.json")
    meta, modules, _ = load_adapter(checkpoint)
    wanted = adapter_targets(modules, meta)
    log(f"merge {run_dir.name}: {len(wanted)} tensors get a delta, step {meta.get('step')}")

    mapping = weight_map(base)
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob("*.safetensors"):
        stale.unlink()

    shards = sorted(set(mapping.values()))
    new_map: dict[str, str] = {}
    missing = set(wanted)
    changed = 0
    for shard in shards:
        tensors = load_file(str(base / shard))
        merged_here = 0
        for key, tensor in list(tensors.items()):
            target = wanted.get(key)
            if target is None:
                continue
            a, b, scale, dtype = target
            a = a.to(dtype)
            b = b.to(dtype)
            delta = (torch.bmm(b, a) if a.dim() == 3 else b @ a) * scale
            if tuple(delta.shape) != tuple(tensor.shape):
                raise SystemExit(
                    f"shape {tuple(delta.shape)} does not match {key} {tuple(tensor.shape)}"
                )
            tensor.add_(delta.to(tensor.dtype))
            del delta, a, b
            missing.discard(key)
            merged_here += 1
        name = f"{out.name}-{shard}" if len(shards) > 1 else "model.safetensors"
        save_file(tensors, str(out / name), metadata={"format": "pt"})
        for key in tensors:
            new_map[key] = name
        del tensors
        changed += merged_here
        log(f"  {shard} -> {name} ({merged_here} tensors changed)")

    if missing:
        raise SystemExit(
            f"{len(missing)} adapted tensors are not in the base, "
            f"e.g. {sorted(missing)[:3]}. The merge was not kept."
        )
    if set(new_map) != set(mapping):
        raise SystemExit(
            f"the merged folder holds {len(new_map)} tensors and the base holds "
            f"{len(mapping)}. The merge was not kept."
        )
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": new_map}, indent=2),
        encoding="utf-8",
    )
    for name in AUX:
        source = base / name
        if source.is_file():
            shutil.copy2(source, out / name)
    report = {
        "tensors": len(mapping),
        "tensors_changed": changed,
        "shards": len(shards),
        "checkpoint": checkpoint.name,
        "base": str(base),
        "merge": "stream",
    }
    (out / "merge_record.json").write_text(
        json.dumps({"run": run_dir.name, **report}, indent=2), encoding="utf-8"
    )
    # The promoted folder records the hash of the index it just wrote, so the
    # next load passes the same trust check a single-file export does.
    import hashlib

    digest = hashlib.sha256((out / "model.safetensors.index.json").read_bytes()).hexdigest()
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "kind": "merged",
                "base": str(base),
                "run": run_dir.name,
                "files": {"model.safetensors.index.json": digest},
                **report,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    log("MERGED " + json.dumps(report))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="merge a run's adapter into on-disk shards")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()
    checkpoint = newest_checkpoint(args.run_dir, args.checkpoint)
    merge(args.run_dir, args.base, args.out, checkpoint)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
