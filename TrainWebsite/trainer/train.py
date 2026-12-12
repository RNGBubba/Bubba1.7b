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
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import psutil
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
# The block is split by the sys.path bootstrap above, so isort must not merge it.
from compat import patch_quantizer_parallel_plan  # noqa: E402, I001
from data import estimate_steps, make_batches, prefetched, token_cache_dir  # noqa: E402
import kvgen  # noqa: E402
from baseguard import check_unchanged, combined, hash_folder  # noqa: E402
from continuation import apply as apply_continuation  # noqa: E402
from lora import inject_lora, load_adapter_into, save_adapter, trainable_parameters  # noqa: E402
from model_profile import adapter_coverage, per_type_groups, read_profile  # noqa: E402
from runresult import RunResult  # noqa: E402
from memory_limit import apply_ram_limit  # noqa: E402
from preflight import PreflightError, check_gate, live_rate, run_preflight  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from app.atomicio import atomic_write_json  # noqa: E402
from app.config import require_verified_export  # noqa: E402
from app.lockfile import file_lock  # noqa: E402

LOG = logging.getLogger("trainer")
STOP = "STOP"
# A run that asked for no interval still needs checkpoints: an overnight run
# that dies at hour four must not lose every step. 50 steps is about 3 GB of
# tokens at 4096 and a few minutes on this card.
DEFAULT_SAVE_STEPS = 50
# Keep the last N complete checkpoints. The newest (the final one at the end)
# is never pruned.
DEFAULT_KEEP_CHECKPOINTS = 5


# --------------------------------------------------------------------- status
ACTIVE_STATES = {"queued", "starting", "running", "stopping"}


HEARTBEAT_SECONDS = 5.0
HEARTBEAT_STALE_SECONDS = 30.0
RUN_LOCK_NAME = "run.lock"
OWNER_NAME = "owner.json"
HEARTBEAT_NAME = "heartbeat.json"


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _python_executable(name: str) -> bool:
    base = Path(name).name.lower()
    return base.startswith("python") or base in {"py", "py.exe"}


def _trainer_config_arg(args: list[str]) -> str | None:
    """The --config value, but only when this process runs our trainer.

    A command that merely names train.py (an editor, a shell, a text search) is
    not a trainer. The first word must be Python, the script must be train.py,
    and --config must follow the script. This is an identity check, not a
    substring check; it keeps a reused pid from blocking a run.
    """

    if not args or not _python_executable(str(args[0])):
        return None
    script = None
    for index, arg in enumerate(args[1:], start=1):
        text = str(arg)
        if text in {"-c", "-m"}:
            return None
        if text.startswith("-"):
            continue
        if Path(text).name != "train.py":
            return None
        script = index
        break
    if script is None:
        return None
    for index in range(script + 1, len(args) - 1):
        if str(args[index]) == "--config":
            return str(args[index + 1])
    return None


def _run_lock_is_held(run_dir: Path) -> bool:
    path = run_dir / RUN_LOCK_NAME
    if not path.exists():
        return False
    try:
        with file_lock(path, timeout=0):
            return False
    except TimeoutError:
        return True
    except OSError:
        return False


def _heartbeat_is_fresh(run_dir: Path) -> bool:
    beat = _read_json(run_dir / HEARTBEAT_NAME)
    try:
        age = time.time() - float(beat.get("epoch"))
    except (TypeError, ValueError):
        return False
    return 0 <= age <= HEARTBEAT_STALE_SECONDS


def _owner_is_our_trainer(owner: dict[str, Any], run_dir: Path) -> bool:
    """True when the owner pid is still the same process, running our trainer."""

    import psutil

    try:
        pid = int(owner.get("pid") or 0)
        created = float(owner.get("pid_create_time") or 0)
    except (TypeError, ValueError):
        return False
    expected = (run_dir / "config.json").resolve()
    try:
        if Path(str(owner.get("config_path") or "")).resolve() != expected:
            return False
        process = psutil.Process(pid)
        if created and abs(float(process.create_time()) - created) > 0.5:
            return False
        args = [str(arg) for arg in process.cmdline()]
    except (psutil.Error, OSError, ValueError):
        return False
    config_arg = _trainer_config_arg(args)
    if not config_arg:
        return False
    try:
        return Path(config_arg).resolve() == expected
    except OSError:
        return False


def _run_dirs(current_run_dir: Path | None) -> list[Path]:
    """This run's neighbours, plus any trainer process in another run root.

    The run list under one root is the fast path.  A trainer can be started by
    hand, or with another ``BUBBA_RUNS`` root; its command line still names the
    config, so the process scan finds it and the same checks decide if it is
    alive.  A process that merely mentions train.py is not a candidate.
    """

    import psutil

    seen: dict[Path, Path] = {}
    runs_root = current_run_dir.parent if current_run_dir else ROOT / "runs"
    if runs_root.is_dir():
        for run_dir in sorted(runs_root.iterdir()):
            if run_dir.is_dir():
                seen[run_dir.resolve()] = run_dir
    try:
        for process in psutil.process_iter(["pid", "cmdline"]):
            args = [str(arg) for arg in (process.info.get("cmdline") or [])]
            config_arg = _trainer_config_arg(args)
            if not config_arg:
                continue
            run_dir = Path(config_arg).resolve().parent
            if (run_dir / "config.json").is_file():
                seen.setdefault(run_dir, run_dir)
    except psutil.Error:
        pass
    return sorted(seen.values())


def training_processes(current_run_dir: Path | None = None) -> list[dict[str, Any]]:
    """Every other run that is alive now, with the start time to name it.

    Two trainers on one card do not add up: they share 12 GB and both slow down.
    A run is alive only when all three agree: its run lock is held, its
    heartbeat is fresh, and its owner pid is still our trainer for that run.
    A dead pid, a reused pid, a stale heartbeat or a finished run does not block.
    """

    found: list[dict[str, Any]] = []
    for run_dir in _run_dirs(current_run_dir):
        if not run_dir.is_dir():
            continue
        owner = _read_json(run_dir / OWNER_NAME)
        if not owner:
            continue
        try:
            pid = int(owner.get("pid") or 0)
        except (TypeError, ValueError):
            continue
        if pid <= 0 or pid == os.getpid():
            continue
        if not _run_lock_is_held(run_dir):
            continue
        if not _heartbeat_is_fresh(run_dir):
            continue
        if not _owner_is_our_trainer(owner, run_dir):
            continue
        status = _read_json(run_dir / "status.json")
        state = status.get("state")
        if state and state not in ACTIVE_STATES:
            continue
        found.append(
            {
                "pid": pid,
                "run_id": run_dir.name,
                "step": status.get("step"),
                "state": state,
                "started_at": str(owner.get("started_at") or "unknown"),
            }
        )
    return found


def _write_owner(run_dir: Path, run_id: str) -> None:
    import psutil

    pid = os.getpid()
    try:
        created = float(psutil.Process(pid).create_time())
    except (psutil.Error, OSError, ValueError):
        created = 0.0
    atomic_write_json(
        run_dir / OWNER_NAME,
        {
            "run_id": run_id,
            "pid": pid,
            "pid_create_time": created,
            "started_at": iso(),
            "config_path": str((run_dir / "config.json").resolve()),
        },
    )


def _write_heartbeat(run_dir: Path, run_id: str) -> None:
    atomic_write_json(
        run_dir / HEARTBEAT_NAME,
        {"run_id": run_id, "pid": os.getpid(), "epoch": time.time(), "at": iso()},
    )


def _start_heartbeat(run_dir: Path, run_id: str, stop: threading.Event) -> None:
    _write_heartbeat(run_dir, run_id)

    def beat() -> None:
        while not stop.wait(HEARTBEAT_SECONDS):
            try:
                _write_heartbeat(run_dir, run_id)
            except Exception:  # noqa: BLE001 - a missed beat is not a crash
                LOG.debug("could not write the run heartbeat", exc_info=True)

    threading.Thread(target=beat, name="trainer-heartbeat", daemon=True).start()


def refuse_second_trainer(run_id: str, run_dir: Path) -> None:
    """Stop before loading a second model on the same card."""

    if os.environ.get("BUBBA_ALLOW_PARALLEL") == "1":
        return
    others = training_processes(run_dir)
    if not others:
        return
    lines = [
        f"run {item['run_id']} has been training since {item['started_at']} "
        f"(pid {item['pid']}, step {item['step']}, {item['state']})"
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
        if state in {"starting", "running", "stopping"}:
            # A new process owns the run again after a resume.
            current["pid"] = os.getpid()
        else:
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
def _checkpoint_complete(folder: Path) -> bool:
    return all(
        (folder / name).is_file()
        for name in ("adapter.json", "adapter.safetensors", "optimizer.pt", "state.json")
    )


def _fsync_folder(folder: Path) -> None:
    """Flush every file in a checkpoint, so a power cut cannot leave a page."""

    for path in sorted(folder.iterdir()):
        if not path.is_file():
            continue
        try:
            with path.open("rb") as handle:
                os.fsync(handle.fileno())
        except OSError:  # pragma: no cover - a filesystem that cannot fsync
            LOG.debug("fsync failed for %s", path, exc_info=True)


def _rng_snapshot() -> dict[str, Any]:
    """The random state a resume needs: dropout and any sampled path."""

    snapshot: dict[str, Any] = {"python": random.getstate(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        snapshot["cuda"] = torch.cuda.get_rng_state_all()
    return snapshot


def restore_rng(checkpoint: Path) -> bool:
    """Put the saved random state back; True when a state file existed."""

    path = checkpoint / "rng.pt"
    if not path.is_file():
        LOG.warning("checkpoint %s holds no random state; the resumed losses may differ", checkpoint.name)
        return False
    try:
        state = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:  # noqa: BLE001 - a bad rng file is a warning, not a crash
        LOG.warning("could not read %s; the resumed losses may differ", path, exc_info=True)
        return False
    try:
        random.setstate(state["python"])
    except (KeyError, TypeError, ValueError):
        LOG.warning("the checkpoint has no python random state")
    if "torch" in state:
        torch.set_rng_state(state["torch"].cpu())
    cuda_states = state.get("cuda")
    if cuda_states and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([item.cpu() if hasattr(item, "cpu") else item for item in cuda_states])
    LOG.info("restored the random state from %s", checkpoint.name)
    return True


def _keep_count(config: dict[str, Any]) -> int:
    raw = config.get("keep_checkpoints")
    keep = DEFAULT_KEEP_CHECKPOINTS if raw is None else int(raw)
    return max(0, keep)


def prune_checkpoints(run_dir: Path, keep: int) -> list[str]:
    """Delete the oldest complete checkpoints above ``keep``; 0 keeps all."""

    if keep <= 0:
        return []
    root = run_dir / "checkpoints"
    complete = sorted(
        (path for path in root.glob("step_*") if path.is_dir() and _checkpoint_complete(path)),
        key=lambda path: path.name,
    )
    removed: list[str] = []
    while len(complete) > keep:
        old = complete.pop(0)
        shutil.rmtree(old)
        removed.append(old.name)
        LOG.info("pruned the oldest checkpoint %s (keeping %s)", old.name, keep)
    return removed


def _losses_through(run_dir: Path, step: int) -> list[float]:
    """The step losses already recorded up to ``step``, for a continuous curve."""

    out: list[float] = []
    try:
        lines = (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    except OSError:
        return out
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("type") != "step":
            continue
        value = row.get("loss")
        record_step = row.get("step")
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            continue
        if isinstance(record_step, (int, float)) and float(record_step) <= float(step):
            out.append(float(value))
    return out[-50:]


def clean_stale_temps(run_dir: Path) -> int:
    """Remove half-written checkpoint folders; they are never a checkpoint."""

    removed = 0
    root = run_dir / "checkpoints"
    if not root.is_dir():
        return 0
    for pattern in (".step_*.tmp-*", "step_*.broken-*"):
        for path in root.glob(pattern):
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
                removed += 1
    if removed:
        LOG.warning("removed %s half-written or broken checkpoint folder(s)", removed)
    return removed


def missing_base_file(model_path: Path) -> str | None:
    """The weight file this run needs, when it is no longer on disk.

    The base is memory-mapped, so the run keeps going after the file is
    renamed or removed.  Check the path the weights came from before every
    step: a vanished file must stop the run with a plain reason, not a later
    read error or a half-written checkpoint.
    """

    index = model_path / "model.safetensors.index.json"
    if index.is_file():
        try:
            payload = json.loads(index.read_text(encoding="utf-8"))
            names = (payload.get("weight_map") or {}).values()
            for name in names:
                candidate = model_path / str(name)
                if not candidate.is_file():
                    return str(candidate)
        except (OSError, ValueError):
            return str(index)
        return None
    single = model_path / "model.safetensors"
    return None if single.is_file() else str(single)


def stop_if_base_missing(
    run_dir: Path,
    model_path: Path,
    step: int,
    run_id: str,
    total_steps: int,
) -> bool:
    """Stop before a step when the weights are gone; write the plain reason."""

    missing = missing_base_file(model_path)
    if not missing:
        return False
    reason = f"the model file {missing} is gone at step {step}; the run stopped"
    LOG.error("%s", reason)
    append_metric(
        run_dir,
        {"type": "status", "state": "failed", "message": reason, "step": step},
    )
    set_status(
        run_dir,
        "failed",
        reason,
        run_id=run_id,
        step=step,
        max_steps=total_steps,
        error=reason,
    )
    return True


def save_checkpoint(
    model: Any,
    optimizer: torch.optim.Optimizer,
    step: int,
    run_dir: Path,
    config: dict[str, Any],
    elapsed: float,
    best_eval: float | None,
    best_step: int | None,
    scheduler: Any | None = None,
    losses: list[float] | None = None,
) -> Path:
    """Write a whole checkpoint to a temporary folder, then rename it.

    A reader never sees a half-written checkpoint: the ``step_*`` name appears
    only after every file is flushed and the rename is done. The last N are
    kept; the oldest above N is deleted by the same rule each time.
    """

    root = run_dir / "checkpoints"
    root.mkdir(parents=True, exist_ok=True)
    folder = root / f"step_{step:06d}"
    if _checkpoint_complete(folder):
        LOG.info("checkpoint %s is already complete; kept as is", folder.name)
        prune_checkpoints(run_dir, _keep_count(config))
        return folder
    temp = root / f".step_{step:06d}.tmp-{os.getpid()}"
    if temp.exists():
        shutil.rmtree(temp)
    temp.mkdir(parents=True)
    try:
        save_adapter(
            model,
            temp,
            base_model=str(config.get("model_path") or ""),
            step=step,
            extra={
                "run_id": run_dir.name,
                "model_folder": config.get("model_folder"),
                "train_mode": config.get("train_mode"),
                "disabled_sidecars": list(config.get("disabled_sidecars") or []),
            },
        )
        torch.save(optimizer.state_dict(), temp / "optimizer.pt")
        if scheduler is not None:
            torch.save(
                {"last_epoch": int(getattr(scheduler, "last_epoch", step)), "state": scheduler.state_dict()},
                temp / "scheduler.pt",
            )
        torch.save(_rng_snapshot(), temp / "rng.pt")
        atomic_json(
            temp / "state.json",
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
                "losses_tail": [round(float(value), 6) for value in (losses or [])[-50:]],
                "config": {key: value for key, value in config.items() if not key.startswith("_")},
            },
        )
        _fsync_folder(temp)
        if folder.exists():
            # Only an incomplete folder gets here; keep it, out of the way.
            broken = folder.with_name(folder.name + ".broken-" + time.strftime("%Y%m%d-%H%M%S"))
            folder.rename(broken)
            LOG.warning("moved an incomplete checkpoint aside: %s", broken.name)
        os.replace(temp, folder)
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    LOG.info("checkpoint %s written atomically", folder.name)
    prune_checkpoints(run_dir, _keep_count(config))
    return folder


# ------------------------------------------------------------------------ main
def _run_locked(config_path: Path, result: RunResult) -> int:
    """Hold this run's lock and heartbeat for the whole run.

    The lock is what a second start probes.  The heartbeat says the lock holder
    is still awake, not a process that died with the lock file still present.
    The owner file names the pid and its start time, so a reused pid is not
    mistaken for the trainer.
    """

    run_dir = config_path.parent
    run_id = run_dir.name
    lock = file_lock(run_dir / RUN_LOCK_NAME, timeout=5.0)
    try:
        lock.__enter__()
    except TimeoutError:
        owner = _read_json(run_dir / OWNER_NAME)
        since = owner.get("started_at")
        reason = f"run {run_id} is already open in another process; its run lock is held"
        if since:
            reason += f" since {since}"
        LOG.error("%s", reason)
        return 2
    stop = threading.Event()
    try:
        _write_owner(run_dir, run_id)
        _start_heartbeat(run_dir, run_id, stop)
        return _run(config_path, result)
    finally:
        stop.set()
        lock.__exit__(None, None, None)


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
        code = _run_locked(config_path, result)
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
    clean_stale_temps(run_dir)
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
    if not config.get("seq_len"):
        # The page calls it context; the trainer reads seq_len. Write one value
        # into the config so the budget, the data reader and the record agree.
        config["seq_len"] = int(config.get("context") or 0) or 4096
        LOG.info("seq_len %s taken from the run's context", config["seq_len"])
    seq_len = int(config.get("seq_len") or 0)
    if seq_len and profile.max_position_embeddings and seq_len > profile.max_position_embeddings:
        LOG.warning(
            "seq_len %s is longer than the context this base was trained at (%s)",
            seq_len,
            profile.max_position_embeddings,
        )
    result.note(layer_types=list(profile.layer_types), layer_counts=profile.counts_by_type())
    # A merged export is a full model folder, not an adapter. Read its lineage
    # so the config, the log and the result all name the checkpoint this run
    # continues from instead of calling it a fresh base.
    continued = apply_continuation(config, model_path, run_dir=run_dir)
    result.note(
        continued_from=continued["continued_from"],
        merged_from=continued["merged_from"],
        continued_from_merged=continued["continued_from_merged"],
        base_step=continued["base_step"],
        base_tokens=continued["base_tokens"],
        rolled_back_to=continued["rolled_back_to"],
    )
    if continued["continued"]:
        LOG.info(
            "continuing from merged checkpoint %s (step %s, %s tokens); the new adapter is separate",
            continued["continued_from"],
            continued["base_step"],
            continued["base_tokens"],
        )
    else:
        LOG.info("starting weights are not a merged checkpoint; no continuation to record")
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
    planned_steps = int(config.get("max_steps") or 0)
    if planned_steps <= 0:
        planned_steps = max(
            1, math.ceil(estimate_steps(config) * max(0.01, float(config.get("epochs") or 1)))
        )
    # The trust record, the disk and the resume checkpoint are checked before
    # the base's own Python runs. The tokenizer below uses trust_remote_code.
    try:
        gate = check_gate(
            config=config,
            run_dir=run_dir,
            base_hash=base_hash_before,
            total_steps=planned_steps,
            allow_unverified=os.environ.get("TRAINWEBSITE_ALLOW_UNVERIFIED") == "1",
        )
    except PreflightError as exc:
        LOG.error("preflight gate refused the run: %s", exc)
        append_metric(run_dir, {"type": "status", "state": "failed", "message": f"preflight: {exc}"})
        set_status(
            run_dir,
            "failed",
            f"preflight refused the run: {exc}",
            run_id=run_id,
            error=str(exc),
        )
        result.note(preflight={"ok": False, "reason": str(exc)})
        return 2
    result.note(preflight_gate=gate)
    LOG.info(
        "preflight gate: trust %s, %.2f GB free, %s per checkpoint x %s",
        "ok" if gate["trust"].get("ok") else gate["trust"].get("allowed"),
        gate.get("free_bytes", 0) / 1e9,
        f"{(gate.get('checkpoint_bytes') or 0) / 1e6:.0f} MB",
        gate.get("keep_checkpoints"),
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

    # The rest of the preflight runs before the base is loaded: the dataset is
    # counted and the card is checked. A refusal costs seconds, not hours.
    set_status(run_dir, "starting", "preflight: checking the run can finish", run_id=run_id)
    try:
        preflight_report = run_preflight(
            config=config,
            run_dir=run_dir,
            base_hash=base_hash_before,
            tokenizer=tokenizer,
            total_steps=planned_steps,
            allow_unverified=os.environ.get("TRAINWEBSITE_ALLOW_UNVERIFIED") == "1",
        )
    except PreflightError as exc:
        LOG.error("preflight refused the run: %s", exc)
        append_metric(run_dir, {"type": "status", "state": "failed", "message": f"preflight: {exc}"})
        set_status(
            run_dir,
            "failed",
            f"preflight refused the run: {exc}",
            run_id=run_id,
            error=str(exc),
        )
        result.note(preflight={"ok": False, "reason": str(exc)})
        return 2
    result.note(preflight=preflight_report)
    estimate = preflight_report.get("estimated_minutes")
    measured_bytes = preflight_report.get("checkpoint_bytes")
    LOG.info(
        "preflight ok: %s rows, %s tokens (%s), %.2f GB free, %s per checkpoint x %s, %s",
        f"{preflight_report.get('rows'):,}",
        f"{preflight_report.get('tokens'):,}",
        preflight_report.get("tokens_how"),
        preflight_report.get("free_bytes", 0) / 1e9,
        f"{measured_bytes / 1e6:.0f} MB" if measured_bytes else "size unknown",
        preflight_report.get("keep_checkpoints"),
        f"estimated {estimate:.1f} min" if estimate is not None else "no rate measured yet",
    )
    LOG.info("plan: %s", preflight_report.get("plan_line"))
    set_status(
        run_dir,
        "starting",
        "preflight passed; loading the export",
        run_id=run_id,
        preflight=preflight_report,
    )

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
    # The load leaves cached blocks behind. They are dead weight from here on:
    # every step would spill into shared memory. Release them before the first
    # step, and say what is left.
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    LOG.info(
        "after load: %.2f GB allocated, %.2f GB reserved",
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

    lora_info = inject_lora(
        model,
        r=int(config.get("lora_r") or 16),
        alpha=int(config.get("lora_alpha") or 32),
        dropout=float(config.get("lora_dropout") or 0.05),
    )
    # The load leaves a reserved pool behind. Holding it starves the first batch:
    # 12.9 GB reserved against 7.1 GB live is why batch 4 died at 16.6 GB on a
    # 12 GB card. Give it back, then take a clean figure for the run record.
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        LOG.info(
            "load transient freed: %.2f GB allocated, %.2f GB reserved",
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
    resume_losses: list[float] = []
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
        # The result summariser must count only this segment's metrics: the
        # run's metrics.jsonl still holds the rows before the resume point.
        result.note(start_step=start_step)
        if start_step >= total_steps:
            raise ValueError(
                f"the resume checkpoint is at step {start_step}, but this run's "
                f"max_steps is {total_steps}; raise max_steps before resuming"
            )
        optimizer_path = checkpoint / "optimizer.pt"
        if optimizer_path.is_file():
            optimizer.load_state_dict(
                torch.load(optimizer_path, map_location=device, weights_only=False)
            )
        scheduler_path = checkpoint / "scheduler.pt"
        restored_epoch = start_step
        if scheduler_path.is_file():
            try:
                payload = torch.load(scheduler_path, map_location="cpu", weights_only=False)
                restored_epoch = int(payload.get("last_epoch", start_step))
            except Exception:  # noqa: BLE001 - fall back to stepping
                LOG.warning("could not read %s; stepping the scheduler instead", scheduler_path, exc_info=True)
        for _ in range(max(0, restored_epoch)):
            scheduler.step()
        if scheduler.last_epoch != start_step:
            LOG.warning(
                "scheduler is at epoch %s but the adapter says step %s",
                scheduler.last_epoch,
                start_step,
            )
        # The random state decides dropout and any sampled path; without it a
        # resumed run is a different run. Restore it before anything uses it.
        restore_rng(checkpoint)
        # A resumed run must keep the best checkpoint it already found. Older
        # checkpoints may predate best_step, so fall back to the run status.
        resumed_state: dict[str, Any] = {}
        try:
            resumed_state = json.loads((checkpoint / "state.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
        saved_config = resumed_state.get("config") if isinstance(resumed_state, dict) else None
        saved_max = int(saved_config.get("max_steps") or 0) if isinstance(saved_config, dict) else 0
        if saved_max and saved_max != total_steps:
            LOG.warning(
                "this checkpoint was saved for max_steps=%s but the config now says %s; "
                "the learning-rate curve uses the new length from here",
                saved_max,
                total_steps,
            )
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
        resume_losses = _losses_through(run_dir, start_step)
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
    train_model = model
    result.note(torch_compile=bool(config.get("torch_compile")))
    if bool(config.get("torch_compile")):
        compile_started = now()
        try:
            train_model = torch.compile(model)
        except Exception as exc:  # noqa: BLE001 - the arm must fail loudly, not silently
            LOG.error("torch.compile failed: %s", exc)
            raise
        LOG.info(
            "torch.compile wrapper built in %.2f s; the first step compiles the model",
            now() - compile_started,
        )
    grad_accum = max(1, int(config.get("grad_accum") or 1))
    # The stream is deterministic from the seed. Skip inside the reader rather
    # than consuming through the prefetch queue: on a packed cache that is an
    # index jump, not hours of re-encoding before step one.
    skip_batches = start_step * grad_accum
    train_stream = prefetched(
        make_batches(
            config,
            tokenizer,
            split="train",
            shuffle=True,
            skip_batches=skip_batches,
        ),
        workers=int(config.get("data_workers") or 0),
        pin=bool(config.get("pin_memory", True)),
    )
    step_times: list[float] = []
    save_seconds: list[float] = []
    if start_step:
        LOG.info(
            "resumed the data stream at %s batches (%s steps); the reader skips them",
            skip_batches,
            start_step,
        )
    save_steps = int(config.get("save_steps") or 0)
    if not save_steps:
        save_steps = DEFAULT_SAVE_STEPS
        LOG.info(
            "save_steps was 0; saving a checkpoint every %s steps so a crash cannot "
            "lose every step",
            save_steps,
        )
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
    losses: list[float] = list(resume_losses)[-50:]
    if losses:
        LOG.info("carried %s earlier losses into the resumed curve", len(losses))
    step_time_avg = 0.0
    data_seconds = 0.0
    profile_run = os.environ.get("BUBBA_PROFILE") == "1"
    profiler = None
    last_metrics: dict[str, Any] = {}
    # Step signals. One CPU read every ``signal_steps`` steps, never per step:
    # The weight-update size and the loss spike are both cheap to keep and
    # expensive to read.
    signal_steps = max(1, int(config.get("signal_steps") or 50))
    named_adapter = [
        (name, param) for name, param in model.named_parameters() if param.requires_grad
    ]
    update_before = adapter_snapshot(named_adapter)
    skipped_steps = 0
    spikes = 0
    loss_ema: float | None = losses[-1] if losses else None
    seen_areas: dict[str, dict[str, float]] = {}

    try:
        for step in range(start_step, total_steps):
            if stop_if_base_missing(run_dir, model_path, step, run_id, total_steps):
                return 2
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
                    # A stop checkpoint is a resume point: record the tokens
                    # this checkpoint's weights actually saw, not the last
                    # periodic save's older number.
                    config["_tokens_seen"] = tokens_seen
                    save_checkpoint(
                        model,
                        optimizer,
                        step,
                        run_dir,
                        config,
                        now() - started,
                        best_eval,
                        best_step,
                        scheduler=scheduler,
                        losses=losses,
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
                loss, acc, count = chunked_loss(train_model, input_ids, labels)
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
            step_times.append(step_seconds)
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
                "samples_s": round((batch_size * grad_accum) / step_seconds, 3),
                "tokens": tokens_this_step,
                "data_s": round(data_seconds / max(1, step + 1 - start_step), 3),
                "elapsed": round(elapsed, 2),
                "vram_alloc_gb": round(torch.cuda.memory_allocated() / 1e9, 2)
                if torch.cuda.is_available()
                else 0,
                "vram_reserved_gb": round(torch.cuda.memory_reserved() / 1e9, 2)
                if torch.cuda.is_available()
                else 0,
                "rss_gb": round(psutil.Process(os.getpid()).memory_info().rss / 1e9, 2),
                "token_acc": round(correct_this_step / max(1, tokens_this_step), 5),
                "skipped_steps": skipped_steps,
                "spikes": spikes,
            }
            # The live rate line: both numbers come from the step that just
            # finished, never from a guess.
            current.update(
                live_rate(
                    tokens=tokens_this_step,
                    seconds=step_seconds,
                    step_seconds_avg=step_time_avg,
                    remaining=remaining,
                )
            )
            if spike:
                current["loss_spike"] = True
            if seen_areas:
                current["loss_by_area"] = area_summary(seen_areas)
                seen_areas = {}
            if (step + 1) % signal_steps == 0 or (step + 1) == total_steps:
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
                        loss, acc, count = chunked_loss(train_model, ids, labels)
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
                save_started = now()
                folder = save_checkpoint(
                    model,
                    optimizer,
                    step + 1,
                    run_dir,
                    config,
                    now() - started,
                    best_eval,
                    best_step,
                    scheduler=scheduler,
                    losses=losses,
                )
                save_seconds.append(round(now() - save_started, 2))
                LOG.info("checkpoint %s in %.1f s", folder.name, save_seconds[-1])

        config["_tokens_seen"] = tokens_seen
        save_started = now()
        final = save_checkpoint(
            model,
            optimizer,
            total_steps,
            run_dir,
            config,
            now() - started,
            best_eval,
            best_step,
            scheduler=scheduler,
            losses=losses,
        )
        save_seconds.append(round(now() - save_started, 2))
        LOG.info("final checkpoint %s in %.1f s", final.name, save_seconds[-1])
        # Record where the adapter is before the last check: a run that fails
        # that check still tells a reader what it wrote to disk.
        result.note(adapter_path=str(final), save_seconds=save_seconds)
        if bool(config.get("torch_compile")) and step_times:
            rest = sorted(step_times[1:])
            baseline_step = rest[len(rest) // 2] if rest else step_times[0]
            result.note(compile_seconds=round(max(0.0, step_times[0] - baseline_step), 2))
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
