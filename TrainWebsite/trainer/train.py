"""Train one Bubba export with 4-bit QLoRA and no Unsloth.

The loop is deliberately explicit: load the export, freeze it, wrap every
Linear with a hand-rolled LoRA, enable the model's own per-block gradient
checkpointing, and compute the language-model loss in sequence chunks so a
4096-token step never materializes a 4096 x 65536 logits tensor.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import logging.handlers
import math
import os
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
# The block is split by the sys.path bootstrap above, so isort must not merge it.
from compat import patch_quantizer_parallel_plan  # noqa: E402, I001
from data import estimate_steps, make_batches, prefetched, token_cache_dir  # noqa: E402
from expert_kernel import take_expert_counts  # noqa: E402
import kvgen  # noqa: E402
from baseguard import check_unchanged, combined, hash_folder  # noqa: E402
from lora import inject_lora, load_adapter_into, save_adapter, trainable_parameters  # noqa: E402
from model_profile import adapter_coverage, per_type_groups, read_profile  # noqa: E402
from runresult import RunResult  # noqa: E402
from memory_limit import apply_ram_limit  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from app.atomicio import atomic_write_json  # noqa: E402
from app.config import require_verified_export  # noqa: E402
from app.lockfile import file_lock  # noqa: E402

LOG = logging.getLogger("trainer")
STOP = "STOP"


# --------------------------------------------------------------------- status
def host_quantised_experts(model: torch.nn.Module) -> list[torch.nn.Module]:
    """The stock-MoE expert blocks that hold their experts as 3-D tensors.

    The expert block keeps ``gate_up_proj`` and ``down_proj`` as one parameter
    each, so it is a candidate for int8 storage. The check reads the shape, not
    the class name, so a sibling checkpoint works the same way.
    """

    found: list[torch.nn.Module] = []
    for _, module in model.named_modules():
        gate_up = getattr(module, "gate_up_proj", None)
        down = getattr(module, "down_proj", None)
        if (
            isinstance(gate_up, torch.nn.Parameter)
            and isinstance(down, torch.nn.Parameter)
            and gate_up.dim() == 3
            and down.dim() == 3
        ):
            found.append(module)
    return found


ACTIVE_STATES = {"queued", "starting", "running", "stopping"}


def _this_process_and_its_launchers() -> set[int]:
    """This process, plus every process that started it.

    On Windows the venv ``Scripts\\python.exe`` is a launcher: it starts the
    real interpreter as a child with the same command line, and the child is the
    trainer. Both name ``train.py`` and both are this run, so neither may be
    counted as another training run (that false count refused every start).
    """

    import psutil

    pids = {os.getpid()}
    try:
        parent = psutil.Process(os.getpid()).parent()
        while parent is not None and parent.pid not in pids:
            pids.add(parent.pid)
            parent = parent.parent()
    except (psutil.Error, OSError):
        pass
    return pids


def _runs_trainer(args: list[str]) -> bool:
    """True when the command line runs ``train.py``, not merely mentions it."""

    for arg in args:
        name = Path(str(arg).strip().strip('"').replace("\\", "/")).name
        if name == "train.py":
            return True
    return False


def training_processes() -> list[dict[str, Any]]:
    """Every other process on this machine that is running the trainer.

    Two trainers on one card do not add up: they share 12 GB and both slow down.
    Each entry says the run id and the step it reached, so a person can see what
    to stop instead of guessing in Task Manager.

    A process is this run, and not another one, when it is this process or one of
    its launchers. A process is not a running trainer when its run already ended:
    a wrapper left behind by a finished run holds no model.
    """

    import psutil

    found: list[dict[str, Any]] = []
    launchers = _this_process_and_its_launchers()
    for process in psutil.process_iter(["pid", "cmdline"]):
        pid = process.info["pid"]
        if pid in launchers:
            continue
        args = [str(arg) for arg in (process.info.get("cmdline") or [])]
        if not _runs_trainer(args):
            continue
        run_id = None
        for index, arg in enumerate(args):
            if arg == "--config" and index + 1 < len(args):
                run_id = Path(args[index + 1]).parent.name
        step = None
        state = None
        if run_id:
            status = Path(__file__).resolve().parent.parent / "runs" / run_id / "status.json"
            try:
                data = json.loads(status.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                data = {}
            step = data.get("step")
            state = data.get("state")
            if state and state not in ACTIVE_STATES:
                continue
        found.append(
            {
                "pid": pid,
                "run_id": run_id or "unknown",
                "step": step,
                "state": state,
            }
        )
    return found


def refuse_second_trainer(run_id: str, run_dir: Path) -> None:
    """Stop before loading a second model on the same card."""

    if os.environ.get("BUBBA_ALLOW_PARALLEL") == "1":
        return
    others = training_processes()
    if not others:
        return
    lines = [
        f"pid {item['pid']} run {item['run_id']} step {item['step']} ({item['state']})"
        for item in others
    ]
    _print_and_exit(run_id, run_dir, lines)


def _print_and_exit(run_id: str, run_dir: Path, lines: list[str]) -> int:
    reason = "another training run is active, so this run did not start: " + "; ".join(lines)
    LOG.error("%s", reason)
    for line in lines:
        LOG.error("  %s", line)
    LOG.error("stop it first: TrainWebsite > Runs > stop, or taskkill /PID <pid> /T /F")
    # The page shows this sentence: a refusal must say what it found, and not
    # leave the run looking as if it simply closed.
    set_status(run_dir, "failed", reason, run_id=run_id, error=reason)
    raise SystemExit(2)


def now() -> float:
    return time.time()


def seconds_since_start() -> float:
    """How long this process has been alive, cold import included.

    The page shows the wait before the first step; this makes the log say where
    that wait went instead of leaving it to guesswork.
    """

    try:
        import psutil

        return max(0.0, time.time() - psutil.Process(os.getpid()).create_time())
    except Exception:  # noqa: BLE001 - a timing line must never stop a run
        return 0.0


def iso() -> str:
    import datetime

    # datetime.UTC is 3.11+; the project still supports 3.10.
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")  # noqa: UP017


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    # The server reads this file every second; a retry loop here means a reader
    # holding it open for a moment does not lose a status write.
    atomic_write_json(path, payload)


def read_status(run_dir: Path) -> dict[str, Any]:
    try:
        return json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def set_status(run_dir: Path, state: str, message: str, **fields: Any) -> None:
    # The server merges the same file from another process. Without the lock a
    # read-modify-write here can drop ``best_eval``/``step`` or revert a
    # terminal state (TW-06, T-16).
    path = run_dir / "status.json"
    with file_lock(path.with_suffix(path.suffix + ".lock")):
        current = read_status(run_dir)
        current.update(fields)
        current.update(state=state, message=message, updated_at=iso())
        current.setdefault("pid", os.getpid())
        current.setdefault("started_at", iso())
        if state in {"completed", "failed", "stopped"}:
            current.setdefault("finished_at", iso())
        atomic_json(path, current)


METRIC_TYPES = {"status", "step", "eval"}


def append_metric(run_dir: Path, payload: dict[str, Any]) -> None:
    """Append one validated metrics record (T-26).

    A malformed record is a programmer error, not a data condition: it is
    rejected here so the reader never has to guess what a line means.
    """

    kind = payload.get("type")
    if kind not in METRIC_TYPES:
        raise ValueError(f"metrics record has unknown type {kind!r}")
    step = payload.get("step")
    if step is not None and (not isinstance(step, (int, float)) or isinstance(step, bool)):
        raise ValueError(f"metrics record has a non-numeric step {step!r}")
    if kind in {"step", "eval"} and step is None:
        raise ValueError(f"a {kind} metrics record needs a step")
    with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")
        handle.flush()


# --------------------------------------------------------------- step signals
def finite_numbers(*values: Any) -> bool:
    """True when every value is a real number, so a NaN never reaches a record."""

    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(number):
            return False
    return True


def step_is_writable(loss: Any, grad_norm: Any) -> bool:
    """False when the step's numbers are not real, so no record is written."""

    return finite_numbers(loss, grad_norm)


def is_loss_spike(loss: float, ema: float | None, history: int) -> bool:
    """True when a step's loss is more than twice the average so far.

    Five steps of history first: the first steps of a run fall fast, and
    calling that a spike would flag every run at birth.
    """

    return bool(ema and ema > 0 and history >= 5 and loss > 2 * ema)


def areas_of(batch: Any) -> list[str] | None:
    """The data area of each sequence in one batch, when the data names one.

    The training rows do not carry an area label yet. This reads it when it
    appears and returns None today, so the loss-per-area field stays absent
    instead of being invented.
    """

    if not isinstance(batch, dict):
        return None
    area = batch.get("area")
    if isinstance(area, str):
        return [area] if area else None
    if isinstance(area, (list, tuple)) and area and all(isinstance(item, str) for item in area):
        return [str(item) for item in area]
    return None


def note_areas(
    seen: dict[str, dict[str, float]], areas: list[str] | None, loss: float, tokens: int
):
    """Add one batch's loss to every area it carries.

    The loss is one number for the whole batch, so it is split evenly between
    the areas present: this is the loss of the batches an area appears in, and
    the page says so. Per-area loss needs a per-sequence loss, which the
    chunked loss does not produce yet.
    """

    if not areas or tokens <= 0:
        return
    share = float(tokens) / len(areas)
    for name in areas:
        entry = seen.setdefault(name, {"weighted": 0.0, "tokens": 0.0})
        entry["weighted"] += float(loss) * share
        entry["tokens"] += share


def area_summary(seen: dict[str, dict[str, float]]) -> dict[str, dict[str, Any]]:
    """``{area: {loss, tokens}}`` from what ``note_areas`` collected."""

    out: dict[str, dict[str, Any]] = {}
    for name, entry in seen.items():
        tokens = float(entry.get("tokens") or 0.0)
        weighted = float(entry.get("weighted") or 0.0)
        out[name] = {
            "loss": round(weighted / tokens, 5) if tokens else None,
            "tokens": int(tokens),
        }
    return out


def adapter_snapshot(named: list[tuple[str, torch.Tensor]]) -> dict[str, torch.Tensor] | None:
    """A CPU copy of the adapter parameters, taken at a signal boundary."""

    if not named:
        return None
    return {name: param.detach().to("cpu", copy=True) for name, param in named}


def update_size(
    before: dict[str, torch.Tensor] | None, named: list[tuple[str, torch.Tensor]]
) -> tuple[float, int] | None:
    """The L2 size and the changed count of what the optimiser moved since ``before``.

    This is the change in the weights, not the gradient: the gradient says how
    steep the slope was, this says how far the adapter actually went.
    """

    if not before or not named:
        return None
    total = 0.0
    changed = 0
    for name, param in named:
        old = before.get(name)
        if old is None or old.shape != param.shape:
            continue
        delta = param.detach().to("cpu", dtype=torch.float32) - old.to(torch.float32)
        total += float(delta.pow(2).sum())
        changed += int(torch.count_nonzero(delta))
    return math.sqrt(total), changed


class _RunFilter(logging.Filter):
    """Stamp every line with the run id so a shared log is readable (TW-37)."""

    def __init__(self, run_id: str) -> None:
        super().__init__()
        self.run_id = run_id

    def filter(self, record: logging.LogRecord) -> bool:
        record.run_id = self.run_id
        return True


def setup_logging(run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    LOG.setLevel(logging.INFO)
    LOG.handlers.clear()
    # Level and run id on every line (TW-37).
    fmt = logging.Formatter(
        "%(asctime)s %(levelname)s [%(run_id)s] %(message)s", datefmt="%H:%M:%S"
    )
    run_filter = _RunFilter(run_dir.name)
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    stream.addFilter(run_filter)
    # 10 MB x 3, so a long run cannot fill the disk (TW-09, T-04).
    file = logging.handlers.RotatingFileHandler(
        run_dir / "train.log",
        maxBytes=10 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file.setFormatter(fmt)
    file.addFilter(run_filter)
    LOG.addHandler(stream)
    LOG.addHandler(file)


# ----------------------------------------------------------------------- gpu
def gpu_stats() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {}
    try:
        raw = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        ).stdout.strip()
        first = raw.splitlines()[0] if raw else ""
        values = [part.strip() for part in first.split(",")]
        if len(values) >= 5:
            return {
                "gpu_util": float(values[0]),
                "gpu_mem_used_mb": float(values[1]),
                "gpu_mem_total_mb": float(values[2]),
                "gpu_temp": float(values[3]),
                "gpu_power": float(values[4]),
            }
    except (OSError, ValueError, subprocess.SubprocessError):
        LOG.debug("nvidia-smi query failed in the trainer", exc_info=True)
    return {}


# --------------------------------------------------------------------- losses
def chunked_loss(
    model: Any,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    chunk: int = 512,
) -> tuple[torch.Tensor, float, int]:
    """Cross-entropy + top-1 accuracy without a full-vocabulary logits tensor."""

    hidden = model.model(input_ids, attention_mask=None, return_hidden_states=True)
    # A stock model ignores ``return_hidden_states`` and hands back an output
    # object. Take the last hidden state so the loss math is the same.
    if hasattr(hidden, "last_hidden_state"):
        hidden = hidden.last_hidden_state
    elif hasattr(hidden, "hidden_states") and hidden.hidden_states:
        hidden = hidden.hidden_states[-1]
    weight = model.model.embed_tokens.weight
    # A stock model can keep an untied LM head; scoring its hidden states with
    # the embedding matrix would report a loss for a head the model never uses.
    head = getattr(model, "lm_head", None)
    if head is not None and not getattr(model.config, "tie_word_embeddings", True):
        weight = head.weight
    total = hidden.new_zeros(())
    correct = 0
    count = 0
    for start in range(0, hidden.shape[1], chunk):
        end = min(start + chunk, hidden.shape[1])
        logits = F.linear(hidden[:, start:end], weight)
        targets = labels[:, start:end]
        mask = targets.ne(-100)
        if not bool(mask.any()):
            continue
        loss = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        total = total + loss
        count += int(mask.sum().item())
        predictions = logits.argmax(dim=-1)
        correct += int(((predictions == targets) & mask).sum().item())
    if count == 0:
        raise RuntimeError("batch contained no target tokens")
    return total / count, correct / count, count


def archive_sidecar_names(model_path: Path) -> list[str]:
    """Every gated sidecar declared by the export's architecture manifest."""

    try:
        payload = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    architecture = payload.get("architecture") or {}
    return [
        str(module["name"])
        for module in architecture.get("modules", [])
        if isinstance(module, dict) and module.get("name")
    ]


def lr_at(step: int, config: dict[str, Any], total: int) -> float:
    base = float(config.get("lr") or 2e-4)
    warmup = max(0, int(config.get("warmup_steps") or 0))
    if warmup and step < warmup:
        return base * float(step + 1) / float(warmup)
    kind = str(config.get("lr_scheduler") or "linear")
    if kind == "constant" or total <= warmup:
        return base
    progress = min(1.0, max(0.0, (step - warmup) / float(total - warmup)))
    if kind == "cosine":
        return base * (0.5 * (1.0 + math.cos(math.pi * progress)))
    return base * (1.0 - progress)


# ------------------------------------------------------------------ checkpoint
def save_checkpoint(
    model: Any,
    optimizer: torch.optim.Optimizer,
    step: int,
    run_dir: Path,
    config: dict[str, Any],
    elapsed: float,
    best_eval: float | None,
    best_step: int | None,
) -> Path:
    folder = run_dir / "checkpoints" / f"step_{step:06d}"
    folder.mkdir(parents=True, exist_ok=True)
    save_adapter(
        model,
        folder,
        base_model=str(config.get("model_path") or ""),
        step=step,
        extra={
            "run_id": run_dir.name,
            "model_folder": config.get("model_folder"),
            "train_mode": config.get("train_mode"),
            "disabled_sidecars": list(config.get("disabled_sidecars") or []),
        },
    )
    torch.save(optimizer.state_dict(), folder / "optimizer.pt")
    atomic_json(
        folder / "state.json",
        {
            "step": step,
            "elapsed": round(elapsed, 3),
            "best_eval": best_eval,
            "best_step": best_step,
            "tokens_seen": int(config.get("_tokens_seen") or 0),
            "own_tokens": int(config.get("_tokens_seen") or 0),
            "base_tokens": int(config.get("base_tokens") or 0),
            "tokens_total": int(config.get("base_tokens") or 0)
            + int(config.get("_tokens_seen") or 0),
            "base_model": config.get("base_model"),
            "base_tokens_kind": config.get("base_tokens_kind"),
            "base_tokens_source": config.get("base_tokens_source"),
            "config": {key: value for key, value in config.items() if not key.startswith("_")},
        },
    )
    return folder


# ------------------------------------------------------------------------ main
def main() -> int:
    """Run the trainer and always leave a ``result.json`` behind.

    The site launches this file and reads that one file when the process ends,
    so every way out of the run - a clean finish, a failure, an out-of-memory
    stop, Ctrl-C - passes through here before the exit code is returned.
    """

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="runs/<run_id>/config.json")
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    result = RunResult(config_path.parent, config_path)
    code = 1
    try:
        code = _run(config_path, result)
    except KeyboardInterrupt:
        LOG.error("interrupted before the loop recorded it")
        code = 130
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
    except BaseException as exc:  # noqa: BLE001 - no exit without a result file
        LOG.error("the run stopped before it could finish: %s", exc)
        LOG.error("%s", traceback.format_exc())
        code = 1
        # The inner handlers only cover the loop. A preflight failure (a bad
        # base, a missing dataset) lands here, and the status file must say why
        # instead of leaving the last "starting" line as the reason.
        try:
            reason = f"{type(exc).__name__}: {exc}"
            set_status(config_path.parent, "failed", reason, error=reason)
        except Exception:  # noqa: BLE001 - the result file still gets the log tail
            LOG.debug("could not record the failure in status.json", exc_info=True)
    finally:
        try:
            path = result.write(code)
            LOG.info("result file: %s", path)
        except Exception:  # noqa: BLE001 - never hide the run behind a failed write
            LOG.error("could not write result.json", exc_info=True)
    return int(code)


def _run(config_path: Path, result: RunResult) -> int:
    patch_quantizer_parallel_plan()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    run_dir = config_path.parent
    run_id = config.get("run_id") or run_dir.name
    setup_logging(run_dir)
    LOG.info("imports done %.1f s after this process started", seconds_since_start())
    result.note(
        run_id=run_id,
        model_path=str(config.get("model_path")),
        seq_len=config.get("seq_len"),
        batch_size=config.get("batch_size"),
        grad_accum=config.get("grad_accum", 1),
    )
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    set_status(run_dir, "starting", "reading configuration", run_id=run_id)
    # A limit written into the config is not a limit: set the real one before
    # anything large is allocated. It raises when it cannot be applied.
    ram_line = apply_ram_limit(config.get("ram_percent") or 0)
    LOG.info("%s", ram_line)
    # One trainer at a time: two on one card share 12 GB and both crawl.
    refuse_second_trainer(run_id, run_dir)
    set_status(run_dir, "starting", ram_line, run_id=run_id)
    if (run_dir / STOP).exists():
        set_status(run_dir, "stopped", "stop requested before start", run_id=run_id)
        return 0

    seed = int(config.get("seed") or 3407)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # TF32 is free on Ampere and off by default in torch 2.x. It changes nothing
    # about the data path, only how fast a matmul runs on the tensor cores.
    if torch.cuda.is_available():
        allow_tf32 = bool(config.get("allow_tf32", True))
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
        LOG.info("tf32 %s", "on" if allow_tf32 else "off")

    model_path = Path(str(config.get("model_path") or "")).resolve()
    if not (model_path / "config.json").is_file():
        raise FileNotFoundError(f"model folder is missing config.json: {model_path}")
    # The export runs its own Python (trust_remote_code), so verify it first.
    # The geometry comes from this folder, never from a count in this file.
    profile = read_profile(model_path)
    LOG.info(
        "base %s | %s layers (%s) | hidden %s | %s heads, %s KV heads of %s | context %s | window %s",
        profile.model_type,
        profile.num_hidden_layers,
        ", ".join(f"{count} {name}" for name, count in profile.counts_by_type().items()),
        profile.hidden_size,
        profile.num_attention_heads,
        profile.num_key_value_heads,
        profile.head_dim,
        profile.max_position_embeddings,
        profile.sliding_window,
    )
    seq_len = int(config.get("seq_len") or 0)
    if seq_len and profile.max_position_embeddings and seq_len > profile.max_position_embeddings:
        LOG.warning(
            "seq_len %s is longer than the context this base was trained at (%s)",
            seq_len,
            profile.max_position_embeddings,
        )
    result.note(layer_types=list(profile.layer_types), layer_counts=profile.counts_by_type())
    # Expert adapters belong to a stock Mixture-of-Experts base whose experts
    # are 3-D tensors. LFM3 has no expert block, so every expert key here is
    # dead. One flag guards them, it is off by default, and this base refuses it
    # so a stray config cannot half-enable a path the model cannot run.
    legacy_moe = bool(config.get("legacy_moe_adapters"))
    expert_keys = ("expert_lora_r", "expert_lora_int8", "expert_host_quantise")
    expert_wanted = any(config.get(key) not in (None, False, "") for key in expert_keys)
    if expert_wanted and not legacy_moe:
        raise RuntimeError(
            "expert adapters are off: set legacy_moe_adapters true only for a stock MoE base. "
            "LFM3 has no expert block, so no run here can use " + ", ".join(expert_keys) + "."
        )
    if legacy_moe and profile.model_type == "lfm3":
        raise RuntimeError(
            "legacy_moe_adapters is not allowed for this base (model_type lfm3): "
            "LFM3 has conv and attention layers and no expert block. Leave the flag false."
        )
    if legacy_moe:
        LOG.warning("legacy_moe_adapters is on: the expert adapters are for a stock MoE base")
    # Hash the frozen base before anything loads it. The same hash is taken
    # after the last checkpoint and a difference stops the run.
    base_hash_before = hash_folder(model_path)
    result.note(
        base_hash=combined(base_hash_before),
        base_hash_files={name: item["sha256"] for name, item in base_hash_before.items()},
    )
    LOG.info(
        "base hash before the run: %s (%s weight files)",
        combined(base_hash_before),
        len(base_hash_before),
    )
    verify_note = require_verified_export(
        model_path,
        allow_unverified=os.environ.get("TRAINWEBSITE_ALLOW_UNVERIFIED") == "1",
    )
    dataset_path = Path(str(config.get("dataset_path") or "")).resolve()
    if not dataset_path.is_dir():
        raise FileNotFoundError(f"dataset shards are missing: {dataset_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_4bit = bool(config.get("load_in_4bit", True))
    if use_4bit and device != "cuda":
        raise RuntimeError("4-bit loading needs CUDA; disable it or install a CUDA GPU")
    LOG.info("run %s | model %s | dataset %s", run_id, model_path.name, dataset_path)
    # The console sets this; read it so the log says who launched the run (TW-23).
    LOG.info("mode=%s", "trainwebsite" if os.environ.get("TRAINWEBSITE") == "1" else "cli")
    LOG.info("export check: %s", verify_note)
    LOG.info(
        "device %s | 4-bit %s | seq %s | batch %s x accum %s",
        device,
        use_4bit,
        config.get("seq_len"),
        config.get("batch_size"),
        config.get("grad_accum"),
    )

    set_status(run_dir, "starting", "loading tokenizer", run_id=run_id)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    set_status(run_dir, "starting", "loading the export (4-bit)", run_id=run_id)
    load_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "dtype": torch.bfloat16 if device == "cuda" else torch.float32,
        # Plain torch kernels: the Triton kernels these configs ask for are not
        # installed here, and a failed auto-load stops the whole run.
        "use_kernels": False,
    }
    if use_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        load_kwargs["device_map"] = {"": 0}
    else:
        load_kwargs["device_map"] = {"": device}
    started_load = now()
    model = AutoModelForCausalLM.from_pretrained(str(model_path), **load_kwargs)
    LOG.info("weights loaded in %.1f s", now() - started_load)
    set_status(
        run_dir,
        "starting",
        f"weights loaded in {now() - started_load:.0f} s; preparing the adapters",
        run_id=run_id,
    )
    model.config.use_cache = False
    if bool(config.get("gradient_checkpointing", True)):
        model.gradient_checkpointing_enable()
        if hasattr(model, "model"):
            model.model.gradient_checkpointing = True
    model.train()
    # Loading a stock MoE to int8 passes through a bf16 copy of the experts, which
    # pushes the reserved figure to the card limit (12.94 GB of 12.88 measured).
    # The cached blocks are dead weight from then on: every step would spill into
    # shared memory. Release them before the first step, and say what is left.
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    # This is the load transient, not the footprint: the experts are bf16 here
    # and become int8 further down. The footprint is logged after that store.
    LOG.info(
        "after load: %.2f GB allocated, %.2f GB reserved (experts still bf16)",
        torch.cuda.memory_allocated() / 1e9,
        torch.cuda.memory_reserved() / 1e9,
    )
    LOG.info("model loaded in %.1fs", now() - started_load)

    # The liquid and recurrent sidecars step once per token in Python. At 4096
    # tokens that is thousands of tiny GPU launches and the CPU becomes the
    # bottleneck, even though every tensor is on CUDA. Fast mode keeps every
    # other sidecar (including MoE/LatentMoE) and skips only those two.
    train_mode = str(config.get("train_mode") or "fast").lower()
    if train_mode not in {"full", "fast", "core"}:
        train_mode = "fast"
    # A stock model (a pretrained MoE, for one) has no sidecar bus at all. The
    # bus only selects our own optional blocks, so nothing to select is not an
    # error: it just means no sidecar is disabled.
    bus = getattr(getattr(model, "model", None), "bus", None)
    disabled_sidecars: list[str] = []
    if bus is None:
        LOG.info("no sidecar bus on this model; the sidecar step is skipped")
    elif train_mode == "core":
        # Export must reproduce this graph: record every sidecar, not just the
        # two skipped by fast mode, and keep the bus itself disabled.
        disabled_sidecars = archive_sidecar_names(model_path)
        bus.enabled = False
        bus.disabled.update(disabled_sidecars)
    elif train_mode == "fast":
        disabled_sidecars = ["liquid", "recurrent"]
        bus.enabled = True
        bus.disabled.update(disabled_sidecars)
    # A small export has no sidecars at all. Recording a name it does not have
    # would make the merge claim to close something that is not there, and the
    # sidecar check would then fail on a folder that is correct.
    present = set(getattr(bus, "names", None) or [])
    disabled_sidecars = [name for name in disabled_sidecars if name in present]
    config["train_mode"] = train_mode
    config["disabled_sidecars"] = disabled_sidecars
    LOG.info(
        "train mode %s%s | all math on %s",
        train_mode,
        f" (disabled: {', '.join(disabled_sidecars)})" if disabled_sidecars else "",
        next(model.parameters()).device,
    )

    # A stock MoE keeps its routed experts in one 3-D tensor, not in `nn.Linear`,
    # so the expert block takes its own adapter. The three keys below let a run
    # ask for it, and keep every other run on attention only.
    expert_r = config.get("expert_lora_r")
    # Storing the experts as int8 is what makes a 7B MoE fit. Done on the card,
    # the block is materialised in bf16 first and the load peak is the whole
    # model twice over (13.98 GB measured on a 12 GB card). So the expert blocks
    # step out to the host one at a time, are quantised there, and come back as
    # int8: the card never holds the bf16 experts and the int8 copy together.
    offloaded: list[Any] = []
    if (
        expert_r
        and bool(config.get("expert_lora_int8"))
        and bool(config.get("expert_host_quantise"))
    ):
        for module in host_quantised_experts(model):
            module.to("cpu")
            offloaded.append(module)
        if offloaded:
            LOG.info("expert blocks off to the host for int8 storage: %s", len(offloaded))
    lora_info = inject_lora(
        model,
        r=int(config.get("lora_r") or 16),
        alpha=int(config.get("lora_alpha") or 32),
        dropout=float(config.get("lora_dropout") or 0.05),
        expert_r=(int(expert_r) if expert_r not in (None, "") else None),
        expert_alpha=(
            int(config["expert_lora_alpha"]) if config.get("expert_lora_alpha") else None
        ),
        expert_int8=bool(config.get("expert_lora_int8")),
        expert_kernel=bool(config.get("expert_kernel", False)),
    )
    for module in offloaded:
        # The quantised weights are plain int8 tensors on the host; moving them
        # back is what the step needs, and the bf16 originals are gone.
        module.to(device)
    if expert_r and bool(config.get("expert_lora_int8")):
        # The bf16 transient is gone once the int8 buffers are in place, but the
        # allocator keeps its pool. Give it back and state the one-copy figure.
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        LOG.info(
            "one copy live: %.2f GB allocated, %.2f GB reserved",
            torch.cuda.memory_allocated() / 1e9,
            torch.cuda.memory_reserved() / 1e9,
        )
    elif not expert_r:
        # Attention-only runs leave the experts as they loaded them, so nothing
        # quantises the load transient away. The pool is still held; without this
        # the first batch of an attention-only run asks for memory that is free
        # and gets an OOM at 15.43 GB on a 12 GB card.
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        LOG.info(
            "attention only, load transient freed: %.2f GB allocated, %.2f GB reserved",
            torch.cuda.memory_allocated() / 1e9,
            torch.cuda.memory_reserved() / 1e9,
        )
    if offloaded:
        torch.cuda.empty_cache()
        LOG.info(
            "experts as int8: %.2f GB allocated, %.2f GB reserved; load transient peaked at %.2f GB",
            torch.cuda.memory_allocated() / 1e9,
            torch.cuda.memory_reserved() / 1e9,
            torch.cuda.max_memory_allocated() / 1e9,
        )
        # The bf16 transient leaves a large reserved pool behind. Holding it
        # starves a bigger batch: 12.9 GB reserved against 7.1 GB live is why
        # batch 4 died at 16.6 GB. Give it back, then take a clean peak.
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        LOG.info(
            "one copy live: %.2f GB allocated, %.2f GB reserved",
            torch.cuda.memory_allocated() / 1e9,
            torch.cuda.memory_reserved() / 1e9,
        )
    # Every layer type the config names must carry an adapter, or the run
    # would train a partial adapter without saying so.
    coverage = adapter_coverage(model, profile)
    LOG.info(
        "adapter covers %s | %s modules | no adapter on: %s",
        ", ".join(f"{count} {name}" for name, count in coverage["by_type"].items()),
        coverage["modules"],
        ", ".join(
            f"{count} {name}" for name, count in sorted(coverage["unwrapped_leaves"].items())
        )
        or "nothing",
    )
    result.note(
        adapter_modules=coverage["modules"],
        adapter_by_type=coverage["by_type"],
        adapter_missing_types=coverage["missing_types"],
    )
    params = trainable_parameters(model)
    # The base must be frozen, and that is a fact to check, not to assume: every
    # trainable tensor has to be an adapter tensor.
    leaked = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and "lora_" not in name
    ]
    if leaked:
        raise RuntimeError(
            f"{len(leaked)} trainable tensor(s) are not adapter weights, so the base is not frozen: "
            + ", ".join(leaked[:3])
        )
    LOG.info(
        "LoRA: %s modules, %.2fM trainable params (r=%s alpha=%s scaling=%.2f)",
        lora_info["modules"],
        lora_info["parameters"] / 1e6,
        lora_info["r"],
        lora_info["alpha"],
        lora_info["scaling"],
    )
    if lora_info["expert_modules"]:
        LOG.info(
            "expert LoRA: %s modules, %.2fM params (attention %.2fM, int8 %s)",
            lora_info["expert_modules"],
            lora_info["expert_parameters"] / 1e6,
            lora_info["attention_parameters"] / 1e6,
            lora_info["expert_int8"],
        )
    if not params:
        raise RuntimeError("LoRA injection produced no trainable parameters")

    set_status(
        run_dir,
        "starting",
        f"preparing the first step ({seconds_since_start():.0f} s since launch)",
        run_id=run_id,
    )
    groups, lr_table = per_type_groups(model, profile, config)
    grouped = sum(len(group["params"]) for group in groups)
    if grouped != len(params):
        raise RuntimeError(
            f"the learning-rate groups hold {grouped} of {len(params)} trainable tensors"
        )
    result.note(learning_rates=lr_table)
    LOG.info(
        "learning rates: %s",
        ", ".join(f"{name} {rate:g}" for name, rate in lr_table.items()),
    )
    optimizer = torch.optim.AdamW(
        groups,
        betas=(0.9, 0.95),
        weight_decay=float(config.get("weight_decay") or 0.01),
    )
    total_steps = int(config.get("max_steps") or 0)
    steps_per_epoch = max(1, estimate_steps(config))
    if total_steps <= 0:
        total_steps = max(
            1, math.ceil(steps_per_epoch * max(0.01, float(config.get("epochs") or 1)))
        )
        LOG.warning(
            "max_steps is 0; %s steps is an estimate derived from the dataset row count. "
            "Set max_steps for an exact run length.",
            total_steps,
        )
    result.note(total_steps=total_steps)
    dataset_train_tokens = int(config.get("dataset_train_tokens") or 0)
    if dataset_train_tokens > 0:
        planned_tokens = (
            total_steps
            * max(1, int(config.get("batch_size") or 1))
            * max(1, int(config.get("grad_accum") or 1))
            * max(1, int(config.get("seq_len") or 4096))
        )
        planned_epochs = planned_tokens / dataset_train_tokens
        LOG.info(
            "budget: up to %.1f epochs over %s estimated train tokens (%s planned token positions)",
            planned_epochs,
            f"{dataset_train_tokens:,}",
            f"{planned_tokens:,}",
        )
        if planned_epochs > 10:
            LOG.warning(
                "this run will make many passes over a small dataset; expect memorization, not generalization. "
                "Lower max_steps or use a larger dataset slice."
            )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: lr_at(int(step), config, total_steps) / float(config.get("lr") or 2e-4),
    )
    start_step = 0
    resume_best_eval: float | None = None
    resume_best_step: int | None = None
    resume = config.get("resume_from")
    if resume:
        checkpoint = Path(str(resume))
        if not checkpoint.is_absolute():
            checkpoint = (run_dir / checkpoint).resolve()
        checkpoint = checkpoint.resolve()
        checkpoints_root = (run_dir / "checkpoints").resolve()
        if not (checkpoint / "adapter.json").is_file():
            raise FileNotFoundError(f"resume checkpoint has no adapter: {checkpoint}")
        if not checkpoint.is_relative_to(checkpoints_root):
            # Continuing from another run's checkpoint is allowed and recorded:
            # load_adapter_into refuses a shape that does not fit this model, so
            # a foreign adapter cannot load silently. The log says where it came from.
            LOG.warning(
                "resuming from a checkpoint outside this run: %s (the shapes are checked on load)",
                checkpoint,
            )
        meta = load_adapter_into(model, checkpoint)
        result.note(resumed_from=str(checkpoint))
        start_step = int(meta.get("step") or 0)
        optimizer_path = checkpoint / "optimizer.pt"
        if optimizer_path.is_file():
            optimizer.load_state_dict(
                torch.load(optimizer_path, map_location=device, weights_only=False)
            )
        for _ in range(start_step):
            scheduler.step()
        # A resumed run must keep the best checkpoint it already found. Older
        # checkpoints may predate best_step, so fall back to the run status.
        resumed_state: dict[str, Any] = {}
        try:
            resumed_state = json.loads((checkpoint / "state.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
        prior_status = read_status(run_dir)
        for source in (resumed_state, prior_status):
            if not isinstance(source, dict):
                continue
            value_eval = source.get("best_eval")
            value_step = source.get("best_step")
            if (
                isinstance(value_eval, (int, float))
                and not isinstance(value_eval, bool)
                and isinstance(value_step, int)
                and not isinstance(value_step, bool)
            ):
                resume_best_eval = float(value_eval)
                resume_best_step = value_step
                break
        if resume_best_eval is None and isinstance(resumed_state, dict):
            # A legacy checkpoint may have the loss without the step. Keep the
            # loss for the display, but do not invent a step from another source.
            value_eval = resumed_state.get("best_eval")
            if isinstance(value_eval, (int, float)) and not isinstance(value_eval, bool):
                resume_best_eval = float(value_eval)
        LOG.info("resumed from %s at step %s", checkpoint.name, start_step)

    set_status(
        run_dir, "running", "training", run_id=run_id, max_steps=total_steps, step=start_step
    )
    append_metric(
        run_dir, {"type": "status", "state": "running", "message": "training", "step": start_step}
    )

    eval_batches: list[dict[str, torch.Tensor]] = []
    try:
        eval_stream = make_batches(config, tokenizer, split="eval", shuffle=False)
        for _ in range(int(config.get("eval_max_batches") or 24)):
            eval_batches.append(next(eval_stream))
    except StopIteration:
        pass
    LOG.info("eval cache: %s batches", len(eval_batches))

    cache_folder = token_cache_dir(config)
    LOG.info(
        "data: token cache %s | workers %s",
        cache_folder or "off (parquet rows)",
        config.get("data_workers", 2),
    )
    train_stream = prefetched(
        make_batches(config, tokenizer, split="train", shuffle=True),
        workers=int(config.get("data_workers") or 0),
        pin=bool(config.get("pin_memory", True)),
    )
    grad_accum = max(1, int(config.get("grad_accum") or 1))
    save_steps = int(config.get("save_steps") or 0)
    eval_steps = int(config.get("eval_steps") or 0)
    max_grad_norm = float(config.get("max_grad_norm") or 1.0)
    batch_size = max(1, int(config.get("batch_size") or 1))

    tokens_seen = int(config.get("_tokens_seen") or 0)
    # Tokens the current weights already had before this run. The total only
    # ever goes up: a new run adds to it and never starts again at zero.
    base_tokens = max(0, int(config.get("base_tokens") or 0))
    if base_tokens:
        LOG.info("tokens carried forward from the base: %s", base_tokens)
    best_eval: float | None = resume_best_eval
    best_step: int | None = resume_best_step
    started = now()
    losses: list[float] = []
    step_time_avg = 0.0
    data_seconds = 0.0
    profile_run = os.environ.get("BUBBA_PROFILE") == "1"
    profiler = None
    last_metrics: dict[str, Any] = {}
    # Step signals. One CPU read every ``signal_steps`` steps, never per step:
    # expert load and the weight-update size are both cheap to keep and
    # expensive to read.
    signal_steps = max(1, int(config.get("signal_steps") or 50))
    named_adapter = [
        (name, param) for name, param in model.named_parameters() if param.requires_grad
    ]
    update_before = adapter_snapshot(named_adapter)
    skipped_steps = 0
    spikes = 0
    loss_ema: float | None = None
    seen_areas: dict[str, dict[str, float]] = {}

    try:
        for step in range(start_step, total_steps):
            if (run_dir / STOP).exists():
                LOG.info("stop requested at step %s", step)
                append_metric(
                    run_dir,
                    {
                        "type": "status",
                        "state": "stopped",
                        "message": "stop requested",
                        "step": step,
                    },
                )
                if step > 0:
                    save_checkpoint(
                        model,
                        optimizer,
                        step,
                        run_dir,
                        config,
                        now() - started,
                        best_eval,
                        best_step,
                    )
                set_status(
                    run_dir,
                    "stopped",
                    "stopped by user",
                    run_id=run_id,
                    step=step,
                    max_steps=total_steps,
                    best_eval=best_eval,
                    best_step=best_step,
                )
                return 0

            step_started = now()
            if profile_run and profiler is None and step == 2:
                profiler = torch.profiler.profile(
                    activities=[
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ]
                )
                profiler.start()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            optimizer.zero_grad(set_to_none=True)
            loss_total = 0.0
            tokens_this_step = 0
            correct_this_step = 0.0
            for _ in range(grad_accum):
                fetch_started = now()
                batch = next(train_stream)
                data_seconds += now() - fetch_started
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)
                loss, acc, count = chunked_loss(model, input_ids, labels)
                (loss / grad_accum).backward()
                loss_total += float(loss.detach().item())
                tokens_this_step += count
                correct_this_step += acc * count
                tokens_seen += count
                # Only touch the loss when the batch names an area: a read of a
                # GPU scalar is a synchronise, and today no row has a label.
                batch_areas = areas_of(batch)
                if batch_areas:
                    note_areas(seen_areas, batch_areas, float(loss.detach()), int(count))

            grad_norm = torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
            optimizer.step()
            scheduler.step()
            if profile_run and profiler is not None and step == 7:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                profiler.stop()
                table = profiler.key_averages().table(sort_by="self_cuda_time_total", row_limit=18)
                LOG.info("profile (steps 3-8):\n%s", table)
                (run_dir / "profile.txt").write_text(table, encoding="utf-8")
                profiler = None

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            step_seconds = max(1e-6, now() - step_started)
            step_time_avg = (
                step_seconds if step_time_avg == 0 else 0.9 * step_time_avg + 0.1 * step_seconds
            )
            mean_loss = loss_total / grad_accum
            # A NaN or an inf never becomes a record. An old point drawn as
            # nothing used to look like a gap in the chart; a step that says
            # it was skipped says what happened.
            if not step_is_writable(mean_loss, grad_norm):
                skipped_steps += 1
                LOG.warning(
                    "step %s skipped: loss %r, |g| %r", step + 1, mean_loss, float(grad_norm)
                )
                set_status(
                    run_dir,
                    "running",
                    f"step {step + 1} skipped: loss or gradient was not a real number",
                    run_id=run_id,
                    step=step,
                    max_steps=total_steps,
                    tokens_seen=tokens_seen,
                    tokens_total=base_tokens + tokens_seen,
                    skipped_steps=skipped_steps,
                )
                continue
            spike = is_loss_spike(mean_loss, loss_ema, len(losses))
            if spike:
                spikes += 1
                LOG.warning(
                    "step %s loss spike: %.5f against a %.5f average",
                    step + 1,
                    mean_loss,
                    loss_ema,
                )
            loss_ema = mean_loss if loss_ema is None else 0.9 * loss_ema + 0.1 * mean_loss
            losses.append(mean_loss)
            if len(losses) > 50:
                losses.pop(0)
            elapsed = now() - started
            remaining = max(0, total_steps - (step + 1))
            current = {
                "type": "step",
                "step": step + 1,
                "loss": round(mean_loss, 5),
                "loss_avg": round(sum(losses) / len(losses), 5),
                "lr": scheduler.get_last_lr()[0],
                "grad_norm": float(grad_norm),
                "tok_s": round(tokens_this_step / step_seconds, 1),
                "samples_s": round((batch_size * grad_accum) / step_seconds, 3),
                "tokens": tokens_this_step,
                "data_s": round(data_seconds / max(1, step + 1 - start_step), 3),
                "elapsed": round(elapsed, 2),
                "eta": round(step_time_avg * remaining, 1),
                "vram_alloc_gb": round(torch.cuda.memory_allocated() / 1e9, 2)
                if torch.cuda.is_available()
                else 0,
                "vram_reserved_gb": round(torch.cuda.memory_reserved() / 1e9, 2)
                if torch.cuda.is_available()
                else 0,
                "token_acc": round(correct_this_step / max(1, tokens_this_step), 5),
                "skipped_steps": skipped_steps,
                "spikes": spikes,
            }
            if spike:
                current["loss_spike"] = True
            if seen_areas:
                current["loss_by_area"] = area_summary(seen_areas)
                seen_areas = {}
            if (step + 1) % signal_steps == 0 or (step + 1) == total_steps:
                experts = take_expert_counts()
                if experts:
                    current["expert_counts"] = experts
                size = update_size(update_before, named_adapter)
                if size is not None:
                    current["update_norm"] = round(size[0], 6)
                    current["update_changed"] = int(size[1])
                update_before = adapter_snapshot(named_adapter)
            gpu = gpu_stats()
            if gpu:
                current.update(gpu)
            append_metric(run_dir, current)
            last_metrics = current

            LOG.info(
                "step %s/%s  loss %.5f  lr %.2e  |g| %.2f  %s tok/s  %.1fs  vr %.1fGB",
                step + 1,
                total_steps,
                mean_loss,
                current["lr"],
                current["grad_norm"],
                current["tok_s"],
                step_seconds,
                current["vram_alloc_gb"],
            )
            set_status(
                run_dir,
                "running",
                "training",
                run_id=run_id,
                step=step + 1,
                max_steps=total_steps,
                loss=current["loss"],
                tok_s=current["tok_s"],
                elapsed=current["elapsed"],
                eta=current["eta"],
                tokens_seen=tokens_seen,
                tokens_total=base_tokens + tokens_seen,
            )

            if eval_steps and eval_batches and ((step + 1) % eval_steps == 0):
                set_status(
                    run_dir,
                    "running",
                    "evaluating",
                    run_id=run_id,
                    step=step + 1,
                    max_steps=total_steps,
                )
                eval_started = now()
                eval_loss = 0.0
                eval_tokens = 0
                eval_correct = 0
                model.eval()
                with torch.no_grad():
                    for batch in eval_batches:
                        ids = batch["input_ids"].to(device)
                        labels = batch["labels"].to(device)
                        loss, acc, count = chunked_loss(model, ids, labels)
                        eval_loss += float(loss.item()) * count
                        eval_tokens += count
                        eval_correct += acc * count
                model.train()
                eval_loss = eval_loss / max(1, eval_tokens)
                payload = {
                    "type": "eval",
                    "step": step + 1,
                    "eval_loss": round(eval_loss, 5),
                    "ppl": round(math.exp(min(eval_loss, 20.0)), 3),
                    "token_acc": round(eval_correct / max(1, eval_tokens), 5),
                    "elapsed": round(now() - eval_started, 2),
                }
                append_metric(run_dir, payload)
                LOG.info(
                    "eval at %s: loss %.5f  ppl %.1f  acc %.3f",
                    step + 1,
                    eval_loss,
                    payload["ppl"],
                    payload["token_acc"],
                )
                if best_eval is None or eval_loss < best_eval:
                    best_eval = eval_loss
                    best_step = step + 1
                set_status(
                    run_dir,
                    "running",
                    "training",
                    run_id=run_id,
                    step=step + 1,
                    max_steps=total_steps,
                    loss=current["loss"],
                    eval_loss=round(eval_loss, 5),
                    token_acc=payload["token_acc"],
                    best_eval=round(best_eval, 5),
                    best_step=best_step,
                )

            if save_steps and ((step + 1) % save_steps == 0) and (step + 1) < total_steps:
                config["_tokens_seen"] = tokens_seen
                folder = save_checkpoint(
                    model,
                    optimizer,
                    step + 1,
                    run_dir,
                    config,
                    now() - started,
                    best_eval,
                    best_step,
                )
                LOG.info("checkpoint %s", folder.name)

        config["_tokens_seen"] = tokens_seen
        final = save_checkpoint(
            model, optimizer, total_steps, run_dir, config, now() - started, best_eval, best_step
        )
        # Record where the adapter is before the last check: a run that fails
        # that check still tells a reader what it wrote to disk.
        result.note(adapter_path=str(final))
        # The base was frozen for the whole run. Prove it, not just claim it.
        base_hash_after = hash_folder(model_path)
        check_unchanged(base_hash_before, base_hash_after)
        LOG.info("base hash after the run: %s (unchanged)", combined(base_hash_after))
        if bool(config.get("answer_check")):
            # The only generation the trainer does. kvgen refuses the cache by
            # default, so this path cannot hit the base's repeat loop.
            prompts = config.get("answer_prompts") or [
                "The capital of France is",
                "Write a Python function that adds two numbers.\n\n",
            ]
            answers: list[dict[str, Any]] = []
            model.eval()
            for prompt in prompts:
                answer = kvgen.generate_text(model, tokenizer, prompt, max_new_tokens=48)
                answers.append(
                    {
                        "prompt": prompt,
                        "text": answer["text"],
                        "new_tokens": answer["new_tokens"],
                        "eos": answer["eos"],
                        "collapse": answer["collapse"],
                    }
                )
            model.train()
            result.note(answers=answers)
            for answer in answers:
                LOG.info(
                    "answer check: %s tokens, end of text %s, loop %s | %s",
                    answer["new_tokens"],
                    answer["eos"],
                    answer["collapse"],
                    answer["text"][:120].replace("\n", " "),
                )
        append_metric(
            run_dir,
            {
                "type": "status",
                "state": "completed",
                "message": f"saved {final.name}",
                "step": total_steps,
            },
        )
        set_status(
            run_dir,
            "completed",
            f"finished {total_steps} steps",
            run_id=run_id,
            step=total_steps,
            max_steps=total_steps,
            loss=last_metrics.get("loss"),
            elapsed=round(now() - started, 1),
            best_eval=round(best_eval, 5) if best_eval is not None else None,
            best_step=best_step,
            tokens_seen=tokens_seen,
            tokens_total=base_tokens + tokens_seen,
        )
        LOG.info("done: %s (%s tokens seen in total)", final, base_tokens + tokens_seen)
        return 0
    except KeyboardInterrupt:
        LOG.info("interrupted")
        set_status(
            run_dir,
            "stopped",
            "interrupted by user",
            run_id=run_id,
            best_eval=best_eval,
            best_step=best_step,
        )
        return 130
    except torch.cuda.OutOfMemoryError as exc:
        LOG.error("CUDA out of memory: %s", exc)
        append_metric(
            run_dir, {"type": "status", "state": "failed", "message": "CUDA out of memory"}
        )
        set_status(
            run_dir,
            "failed",
            "CUDA out of memory",
            run_id=run_id,
            error="Reduce seq_len (4096 -> 2048 -> 1024) or grad_accum, then retry.",
        )
        return 2
    except Exception as exc:
        LOG.error("training failed: %s", exc)
        LOG.error("%s", traceback.format_exc())
        append_metric(run_dir, {"type": "status", "state": "failed", "message": str(exc)})
        set_status(run_dir, "failed", str(exc), run_id=run_id, error=f"{type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
