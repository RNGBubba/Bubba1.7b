"""What a run will cost, in plain words, before it starts.

A rate measured on the real base and the real packed rows turns into steps,
tokens, passes over the mix, checkpoints and disk. Every number here is
arithmetic on a measured rate and a measured checkpoint size; none is a
benchmark of its own. The preflight calls this and prints ``plan_line``.

The loss line is not arithmetic. It repeats what earlier runs on this base
actually recorded, and says so; it is an expectation, never a promise.
"""

from __future__ import annotations

from typing import Any

DEFAULT_SAVE_STEPS = 50
DEFAULT_KEEP = 5


def checkpoint_plan(
    steps: int,
    *,
    save_steps: int,
    keep: int,
    checkpoint_bytes: int | None,
) -> dict[str, int | None]:
    """How many checkpoints a run writes, keeps, and can have on disk at once.

    The trainer saves one every ``save_steps`` and one final checkpoint at the
    end. ``made`` counts both. The peak is the kept set plus the checkpoint
    being written; when the run makes no more than it keeps, the peak is just
    the number made.
    """

    steps = max(0, int(steps))
    save = max(1, int(save_steps))
    keep = max(0, int(keep))
    made = steps // save + (1 if steps and steps % save else 0)
    kept = min(made, keep) if keep else made
    if steps == 0:
        peak = 0
    elif not keep:
        peak = made + 1  # nothing is pruned, so a write adds a second copy
    elif made <= keep:
        peak = made
    else:
        peak = keep + 1
    return {
        "made": made,
        "kept": kept,
        "peak": peak,
        "disk_bytes": peak * int(checkpoint_bytes) if checkpoint_bytes else None,
    }


def plan_for_steps(
    steps: int,
    *,
    tok_s: float,
    tokens_per_step: int,
    save_steps: int,
    keep: int,
    checkpoint_bytes: int | None,
    mix_tokens: int | None = None,
    hours: float | None = None,
    export_bytes: int | None = None,
) -> dict[str, Any]:
    """Steps, tokens, passes, checkpoints and disk for a run of ``steps``."""

    steps = max(0, int(steps))
    tokens_per_step = max(1, int(tokens_per_step))
    seconds_per_step = tokens_per_step / max(1e-9, float(tok_s))
    tokens = steps * tokens_per_step
    checkpoints = checkpoint_plan(
        steps, save_steps=save_steps, keep=keep, checkpoint_bytes=checkpoint_bytes
    )
    export_bytes = max(0, int(export_bytes or 0))
    return {
        "hours": round(hours if hours is not None else seconds_per_step * steps / 3600.0, 2),
        "save_steps": max(1, int(save_steps)),
        "seconds": round(seconds_per_step * steps, 1),
        "seconds_per_step": round(seconds_per_step, 3),
        "steps": steps,
        "tokens": tokens,
        "passes": round(tokens / float(mix_tokens), 3) if mix_tokens else None,
        "checkpoints_made": checkpoints["made"],
        "checkpoints_kept": checkpoints["kept"],
        "checkpoints_peak": checkpoints["peak"],
        "checkpoint_bytes": checkpoint_bytes,
        "disk_bytes": checkpoints["disk_bytes"],
        "export_bytes": export_bytes or None,
        "disk_total_bytes": (
            (checkpoints["disk_bytes"] or 0) + export_bytes
            if checkpoints["disk_bytes"] is not None
            else None
        ),
    }


def plan_for(
    hours: float,
    *,
    tok_s: float,
    tokens_per_step: int,
    save_steps: int,
    keep: int,
    checkpoint_bytes: int | None,
    mix_tokens: int | None = None,
    export_bytes: int | None = None,
) -> dict[str, Any]:
    """Steps, tokens, passes, checkpoints and disk for a run of ``hours``."""

    seconds_per_step = max(1, int(tokens_per_step)) / max(1e-9, float(tok_s))
    steps = int(float(hours) * 3600.0 / seconds_per_step)
    return plan_for_steps(
        steps,
        tok_s=tok_s,
        tokens_per_step=tokens_per_step,
        save_steps=save_steps,
        keep=keep,
        checkpoint_bytes=checkpoint_bytes,
        mix_tokens=mix_tokens,
        hours=float(hours),
        export_bytes=export_bytes,
    )


def _gb(value: int | None) -> str:
    return f"{value / 1e9:.2f} GB" if value else "unknown"


def format_line(
    plan: dict[str, Any],
    *,
    free_bytes: int | None = None,
    loss: dict[str, Any] | None = None,
    mix_tokens: int | None = None,
) -> str:
    """The plain sentence a person reads before pressing start."""

    hours = plan["hours"]
    steps = plan["steps"]
    tokens = plan["tokens"]
    passes = plan.get("passes")
    if passes is None:
        pass_text = ""
    elif passes >= 1:
        pass_text = f" ({passes:.2f} passes over the mix)"
    elif passes >= 0.01:
        pass_text = f" ({passes:.2f} of one pass over the mix)"
    else:
        pass_text = " (less than 0.01 of one pass over the mix)"
    size_text = f"{tokens / 1e9:.2f}B" if tokens >= 1_000_000_000 else f"{tokens / 1e6:.1f}M"
    parts = [
        f"About {hours:g} h: {steps:,} steps, {size_text} tokens{pass_text}",
        f"a checkpoint every {plan.get('save_steps') or DEFAULT_SAVE_STEPS} steps ({plan['checkpoints_made']:,} made, "
        f"{plan['checkpoints_kept']} kept, {_gb(plan['disk_bytes'])} on disk)",
    ]
    export_bytes = int(plan.get("export_bytes") or 0)
    if export_bytes:
        # The merged folder is a second copy of the weights on disk, not part
        # of the checkpoint set. A night plan that leaves it out undercounts
        # by the size of the whole model.
        parts.append(f"plus {export_bytes / 1e9:.2f} GB for the merged export")
    if passes is not None and passes < 1 and mix_tokens and plan.get("seconds"):
        rate = plan["tokens"] / plan["seconds"]
        if rate > 0:
            full = mix_tokens / rate / 3600.0
            length = f"about {full:.0f} h" if full < 48 else f"about {full / 24:.1f} days"
            parts.append(f"a full pass would take {length}")
    if free_bytes is not None:
        parts.append(f"{free_bytes / 1e9:.1f} GB free")
    if loss and loss.get("loss_first") is not None and loss.get("loss_last") is not None:
        steps_seen = loss.get("loss_steps") or loss.get("steps_done") or "?"
        if isinstance(steps_seen, (int, float)):
            steps_seen = int(steps_seen)
        parts.append(
            f"earlier runs on this base went {loss['loss_first']:.2f} -> {loss['loss_last']:.2f} "
            f"over {steps_seen} steps; expect a similar line, not a promise"
        )
    if mix_tokens:
        if mix_tokens >= 1_000_000_000:
            mix_text = f"{mix_tokens / 1e9:.3f}B tokens"
        else:
            mix_text = f"{mix_tokens:,} tokens"
        parts.append(f"mix count used: {mix_text}")
    return "; ".join(parts) + "."
