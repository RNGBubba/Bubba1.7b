"""Tests for the trainer build: geometry, adapter coverage, hashes, result file.

The real model is used when it is present; the rest builds small stand-ins, so
the suite still runs on a machine with no 12 GB card and no LFM3 folder.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TRAINER = ROOT / "TrainWebsite" / "trainer"
if str(TRAINER) not in sys.path:
    sys.path.insert(0, str(TRAINER))

import baseguard  # noqa: E402
import kvgen  # noqa: E402
import model_profile  # noqa: E402
import rollback  # noqa: E402
import runresult  # noqa: E402

# `bubba/serving/safe_gen.py` loads this same kvgen.py under its own name and
# its test asserts that the loaded module is the trainer's file. A second
# module named `kvgen` left in sys.modules by this file would make that check
# depend on test order, so the import above is kept as a reference only.
sys.modules.pop("kvgen", None)

MODEL = Path(os.environ.get("BUBBA_LFM3_MODEL") or r"F:/bubba-cache/lfm3")
needs_model = pytest.mark.skipif(
    not (MODEL / "config.json").is_file(), reason="no LFM3 model folder"
)


def profile(layer_types: tuple[str, ...]) -> model_profile.ModelProfile:
    return model_profile.ModelProfile(
        path=Path("."),
        model_type="lfm3",
        hidden_size=32,
        num_hidden_layers=len(layer_types),
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        intermediate_size=64,
        max_position_embeddings=4096,
        sliding_window=8,
        vocab_size=128,
        tie_word_embeddings=True,
        layer_types=layer_types,
    )


# --------------------------------------------------------------- the real base
@needs_model
def test_real_config_is_lfm3_with_the_expected_geometry() -> None:
    read = model_profile.read_profile(MODEL)
    assert read.model_type == "lfm3"
    assert read.num_hidden_layers == 24
    assert read.counts_by_type() == {"conv": 13, "full_attention": 6, "sliding_attention": 5}
    assert read.hidden_size == 2048
    assert read.num_attention_heads == 16
    assert read.num_key_value_heads == 4
    assert read.head_dim == 128
    assert read.max_position_embeddings == 262144
    assert read.sliding_window == 256
    assert read.intermediate_size == 7680


@needs_model
def test_real_config_carries_no_old_base_marker() -> None:
    assert model_profile.stale_markers(model_profile.read_config(MODEL)) == []


# ------------------------------------------------------------------- refusals
@pytest.mark.parametrize(
    "config, needle",
    [
        ({"model_type": "olmoe", "num_hidden_layers": 1}, "olmoe"),
        ({"model_type": "lfm3", "moe_intermediate_size": 512}, "moe_intermediate_size"),
        ({"model_type": "llama", "num_hidden_layers": 1}, "model_type"),
        ({"model_type": "lfm3", "num_hidden_layers": 2}, "layer_types"),
    ],
)
def test_old_or_unreadable_configs_are_refused(tmp_path: Path, config: dict, needle: str) -> None:
    folder = tmp_path / "base"
    folder.mkdir()
    base = {
        "hidden_size": 32,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "layer_types": ["conv"],
    }
    base.update(config)
    (folder / "config.json").write_text(json.dumps(base), encoding="utf-8")
    with pytest.raises(model_profile.ModelMismatch) as caught:
        model_profile.read_profile(folder)
    assert needle.lower() in str(caught.value).lower()


def test_layer_types_longer_than_the_model_is_refused(tmp_path: Path) -> None:
    folder = tmp_path / "base"
    folder.mkdir()
    (folder / "config.json").write_text(
        json.dumps(
            {
                "model_type": "lfm3",
                "hidden_size": 32,
                "num_attention_heads": 2,
                "head_dim": 16,
                "num_hidden_layers": 2,
                "layer_types": ["conv", "conv", "conv"],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(model_profile.ModelMismatch, match="names 3 layers"):
        model_profile.read_profile(folder)


def test_unknown_layer_type_is_refused(tmp_path: Path) -> None:
    folder = tmp_path / "base"
    folder.mkdir()
    (folder / "config.json").write_text(
        json.dumps(
            {
                "model_type": "lfm3",
                "hidden_size": 32,
                "num_attention_heads": 2,
                "head_dim": 16,
                "num_hidden_layers": 1,
                "layer_types": ["mamba"],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(model_profile.ModelMismatch, match="unknown type"):
        model_profile.read_profile(folder)


# ------------------------------------------------------------------ adapter
def _toy_model(layer_types: tuple[str, ...], wrap: tuple[str, ...]):
    torch = pytest.importorskip("torch")
    from torch import nn

    from lora import LoRALinear

    class Block(nn.Module):
        def __init__(self, kind: str) -> None:
            super().__init__()
            self.conv = nn.ModuleDict(
                {"in_proj": nn.Linear(8, 8, bias=False), "out_proj": nn.Linear(8, 8, bias=False)}
            )
            self.feed_forward = nn.ModuleDict({"w1": nn.Linear(8, 16, bias=False)})
            self.self_attn = nn.ModuleDict({"q_proj": nn.Linear(8, 8, bias=False)})

    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([Block(kind) for kind in layer_types])

    model = Model()
    for index, kind in enumerate(layer_types):
        if kind not in wrap:
            continue
        block = model.layers[index]
        block.conv["in_proj"] = LoRALinear(block.conv["in_proj"], 2, 4, 0.0)
        block.conv["out_proj"] = LoRALinear(block.conv["out_proj"], 2, 4, 0.0)
        block.feed_forward["w1"] = LoRALinear(block.feed_forward["w1"], 2, 4, 0.0)
        block.self_attn["q_proj"] = LoRALinear(block.self_attn["q_proj"], 2, 4, 0.0)
    return model, torch


def test_coverage_counts_each_layer_type() -> None:
    types = ("conv", "full_attention", "sliding_attention")
    model, _ = _toy_model(types, types)
    report = model_profile.adapter_coverage(model, profile(types))
    assert report["modules"] == 12
    assert report["by_type"] == {"conv": 4, "full_attention": 4, "sliding_attention": 4}
    assert report["missing_types"] == []
    # The real invariant behind "the base is frozen": every trainable tensor is
    # an adapter tensor. The trainer checks the same thing at run time.
    leaked = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and "lora_" not in name
    ]
    assert leaked == []


def test_an_uncovered_layer_type_stops_the_run() -> None:
    model, _ = _toy_model(("conv", "full_attention"), wrap=("full_attention",))
    with pytest.raises(model_profile.AdapterCoverageError, match="conv"):
        model_profile.adapter_coverage(model, profile(("conv", "full_attention")))


def test_a_new_layer_type_getting_no_adapter_is_named() -> None:
    model, _ = _toy_model(("conv", "sliding_attention"), wrap=("conv",))
    with pytest.raises(model_profile.AdapterCoverageError) as caught:
        model_profile.adapter_coverage(model, profile(("conv", "sliding_attention")))
    assert "sliding_attention" in str(caught.value)


# ------------------------------------------------------------ per-type rates
def test_per_type_learning_rates_build_three_groups() -> None:
    types = ("conv", "full_attention", "sliding_attention")
    model, _ = _toy_model(types, types)
    config = {"lr": 2e-4, "lr_conv": 1e-4, "lr_attention": 3e-4, "lr_ffn": 6e-4}
    groups, table = model_profile.per_type_groups(model, profile(types), config)
    by_name = {group["name"]: group for group in groups}
    assert set(by_name) == {"lora_conv", "lora_attention", "lora_ffn"}
    assert table == {"conv": 1e-4, "attention": 3e-4, "ffn": 6e-4}
    assert by_name["lora_conv"]["lr"] == 1e-4
    assert all(group["params"] for group in groups)


def test_per_type_rates_fall_back_to_the_single_rate() -> None:
    types = ("conv", "full_attention")
    model, _ = _toy_model(types, types)
    groups, table = model_profile.per_type_groups(model, profile(types), {"lr": 5e-5})
    assert table == {"conv": 5e-5, "attention": 5e-5, "ffn": 5e-5}


def test_a_zero_rate_is_refused() -> None:
    types = ("conv", "full_attention")
    model, _ = _toy_model(types, types)
    with pytest.raises(ValueError, match="above zero"):
        model_profile.per_type_groups(model, profile(types), {"lr": 2e-4, "lr_conv": 0})


# --------------------------------------------------------------- base hashes
def test_base_hash_detects_a_changed_weight(tmp_path: Path) -> None:
    folder = tmp_path / "base"
    folder.mkdir()
    (folder / "model.safetensors").write_bytes(b"one")
    (folder / "notes.txt").write_bytes(b"not a weight")
    before = baseguard.hash_folder(folder)
    assert set(before) == {"model.safetensors"}
    after = baseguard.hash_folder(folder)
    assert baseguard.compare(before, after) == {"changed": [], "added": [], "removed": []}
    (folder / "model.safetensors").write_bytes(b"two")
    after = baseguard.hash_folder(folder)
    with pytest.raises(baseguard.BaseChanged, match="model.safetensors"):
        baseguard.check_unchanged(before, after)


def test_base_hash_reports_a_new_or_missing_file(tmp_path: Path) -> None:
    folder = tmp_path / "base"
    folder.mkdir()
    (folder / "a.safetensors").write_bytes(b"a")
    before = baseguard.hash_folder(folder)
    (folder / "b.safetensors").write_bytes(b"b")
    (folder / "a.safetensors").unlink()
    after = baseguard.hash_folder(folder)
    assert baseguard.compare(before, after) == {
        "changed": [],
        "added": ["b.safetensors"],
        "removed": ["a.safetensors"],
    }


# ------------------------------------------------------------- result file
def _metrics(rows: list[dict]) -> str:
    return "\n".join(json.dumps(row) for row in rows) + "\n"


def test_sustained_speed_skips_the_first_step(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "metrics.jsonl").write_text(
        _metrics(
            [
                {"type": "step", "step": 1, "loss": 4.0, "tokens": 100, "elapsed": 2.0},
                {"type": "step", "step": 2, "loss": 2.0, "tokens": 900, "elapsed": 3.0},
                {"type": "step", "step": 3, "loss": 1.0, "tokens": 900, "elapsed": 5.0},
            ]
        ),
        encoding="utf-8",
    )
    summary = runresult.summarise_metrics(run)
    assert summary["tokens_per_second"] == 600.0
    assert summary["steps_done"] == 3
    assert summary["loss_first"] == 4.0
    assert summary["loss_last"] == 1.0
    assert summary["loss_drop"] == 3.0


def test_peak_rss_is_the_highest_host_reading(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "metrics.jsonl").write_text(
        _metrics(
            [
                {"type": "step", "step": 1, "loss": 4.0, "tokens": 10, "elapsed": 1.0,
                 "rss_gb": 2.1},
                {"type": "step", "step": 2, "loss": 3.0, "tokens": 10, "elapsed": 2.0,
                 "rss_gb": 3.4},
            ]
        ),
        encoding="utf-8",
    )
    assert runresult.summarise_metrics(run)["peak_rss_gib"] == 3.4


def test_peak_vram_is_the_highest_card_reading(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "metrics.jsonl").write_text(
        _metrics(
            [
                {"type": "step", "step": 1, "loss": 4.0, "tokens": 10, "elapsed": 1.0,
                 "gpu_mem_used_mb": 3000.0},
                {"type": "step", "step": 2, "loss": 3.0, "tokens": 10, "elapsed": 2.0,
                 "gpu_mem_used_mb": 3947.0},
            ]
        ),
        encoding="utf-8",
    )
    assert runresult.summarise_metrics(run)["peak_vram_gib"] == round(3947 / 1024, 3)


def test_result_file_is_written_when_the_run_fails(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "status.json").write_text(
        json.dumps({"state": "failed", "message": "CUDA out of memory", "error": "RuntimeError: boom"}),
        encoding="utf-8",
    )
    (run / "train.log").write_text("line one\nline two\n", encoding="utf-8")
    result = runresult.RunResult(run, run / "config.json")
    result.note(run_id="r1", total_steps=10, model_path="M")
    path = result.write(1)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["status"] == "failed"
    assert payload["error"] == "RuntimeError: boom"
    assert payload["exit_code"] == 1
    assert payload["total_steps"] == 10
    assert payload["model_path"] == "M"
    assert payload["log_tail"] == ["line one", "line two"]
    assert payload["schema"] == runresult.SCHEMA


def test_result_file_is_written_when_nothing_else_did(tmp_path: Path) -> None:
    run = tmp_path / "run"
    result = runresult.RunResult(run, run / "config.json")
    payload = json.loads(result.write(0).read_text(encoding="utf-8"))
    assert payload["status"] == "completed"
    assert payload["steps_done"] == 0
    assert payload["error"] is None
    assert payload["base_hash"] is None


def test_a_stopped_run_is_not_reported_as_failed(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "status.json").write_text(
        json.dumps({"state": "stopped", "message": "interrupted by user"}), encoding="utf-8"
    )
    payload = json.loads(runresult.RunResult(run).write(130).read_text(encoding="utf-8"))
    assert payload["status"] == "stopped"
    assert payload["error"] == "interrupted by user"


# ------------------------------------------------------------------- kv guard
def test_the_repeat_loop_is_caught() -> None:
    collapsed = [10, 20, 30, 40, 50] + [9906] * 15
    reason = kvgen.collapse_reason(collapsed)
    assert reason is not None
    assert "9906" in reason


def test_a_normal_answer_is_not_flagged() -> None:
    assert kvgen.collapse_reason(list(range(100, 140))) is None
    assert kvgen.collapse_reason([1, 2, 3]) is None


def test_a_short_restart_is_not_a_loop() -> None:
    assert kvgen.collapse_reason([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 3, 3, 4]) is None


def test_generation_refuses_an_unproven_cache() -> None:
    with pytest.raises(ValueError, match="not proven safe"):
        kvgen.generate_ids(object(), object(), "hi", use_cache=True)


def test_assert_healthy_raises_on_a_collapsed_answer() -> None:
    answer = {"ids": [7] * 20, "text": "##########"}
    with pytest.raises(kvgen.RepeatLoop):
        kvgen.assert_healthy(answer)


@pytest.mark.cuda
@pytest.mark.slow
@needs_model
def test_the_base_cache_still_loops_and_the_safe_path_does_not() -> None:
    """The defect, measured on the real base. This is why the default is off.

    A pass here says the cache is still broken: a short cached answer with the
    same prompt collapses, and the plain forward does not. When the base or
    transformers fixes the cache this test fails on purpose, so the default and
    the trainer note are changed together instead of by memory.
    """

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL),
        trust_remote_code=True,
        dtype=torch.bfloat16,
        use_kernels=False,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
        device_map={"": 0},
    )
    report = kvgen.cached_decode_is_safe(
        model, tokenizer, "The capital of France is", max_new_tokens=24
    )
    assert report["safe"] is False, f"the cache now agrees with the plain path: {report}"
    assert len(report["cached"]) >= 20, report
    assert kvgen.collapse_reason(report["cached"]) is not None, report
    assert kvgen.collapse_reason(report["uncached"]) is None, report


# ------------------------------------------------------------------ rollback
def _adapter(folder: Path, payload: bytes) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "adapter.safetensors").write_bytes(payload)
    (folder / "adapter.json").write_text('{"step": 1}', encoding="utf-8")
    return folder


def test_rollback_restores_the_previous_adapter(tmp_path: Path) -> None:
    base = tmp_path / "base"
    base.mkdir()
    (base / "model.safetensors").write_bytes(b"frozen")
    target = _adapter(tmp_path / "run" / "adapter", b"new")
    previous = _adapter(tmp_path / "run" / "checkpoints" / "step_100", b"old")
    run = tmp_path / "run"
    evidence = rollback.rollback(run, target, previous, base)
    assert evidence["base_unchanged"] is True
    assert (target / "adapter.safetensors").read_bytes() == b"old"
    assert Path(evidence["record"]).is_file()
    saved = Path(evidence["saved_previous"]) / "adapter.safetensors"
    assert saved.read_bytes() == b"new"


def test_rollback_refuses_an_empty_previous(tmp_path: Path) -> None:
    base = tmp_path / "base"
    base.mkdir()
    (base / "model.safetensors").write_bytes(b"frozen")
    target = _adapter(tmp_path / "run" / "adapter", b"new")
    empty = tmp_path / "run" / "empty"
    empty.mkdir()
    with pytest.raises(rollback.RollbackError, match="no adapter files"):
        rollback.rollback(tmp_path / "run", target, empty, base)


# ------------------------------------------------------------------ the seam
def _kill_trainers(config_path: Path) -> list[int]:
    """Kill any process still running this config, and return its pids.

    On Windows the venv ``python.exe`` is a launcher: it starts the real
    interpreter with the same command line. ``subprocess.run`` returns when the
    launcher exits, so the real trainer can outlive the test and keep the card
    busy for the next one.
    """

    try:
        import psutil
    except ImportError:
        return []
    killed: list[int] = []
    for process in psutil.process_iter(["pid", "cmdline"]):
        args = process.info.get("cmdline") or []
        if str(config_path) not in [str(arg) for arg in args]:
            continue
        try:
            process.kill()
            killed.append(int(process.info["pid"]))
        except psutil.Error:
            continue
    return killed


def _write_config(folder: Path, model: Path, dataset: Path, steps: int = 1) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": folder.name,
        "model_path": str(model),
        "dataset_path": str(dataset),
        "seq_len": 128,
        "batch_size": 1,
        "grad_accum": 1,
        "max_steps": steps,
        "lr": 1e-4,
        "save_steps": 0,
        "eval_steps": 0,
        "load_in_4bit": False,
    }
    (folder / "config.json").write_text(json.dumps(payload), encoding="utf-8")
    return folder / "config.json"


def test_the_expert_arm_is_removed() -> None:
    """One code path: no expert training branch, keys or flag survives."""

    assert not (TRAINER / "expert_kernel.py").exists()
    for name in ("train.py", "lora.py", "export.py", "merge_stream.py"):
        text = (TRAINER / name).read_text(encoding="utf-8")
        for marker in ("ExpertLoRA", "expert_lora", "legacy_moe", "expert_kernel"):
            assert marker not in text, f"{name} still mentions {marker}"
    web = str(ROOT / "TrainWebsite")
    if web not in sys.path:
        sys.path.insert(0, web)
    from app import schemas  # noqa: PLC0415

    fields = set(schemas.RunConfig.model_fields)
    assert not {field for field in fields if field.startswith("expert_")}
    assert "legacy_moe_adapters" not in fields


def test_save_load_and_merge_still_work(tmp_path: Path) -> None:
    """The kept path: save the adapter, load it back, fold it into weights."""

    torch = pytest.importorskip("torch")
    import hashlib

    import export
    from lora import inject_lora, load_adapter_into, save_adapter

    class Block(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(8, 6, bias=False)

    torch.manual_seed(0)
    source = Block()
    info = inject_lora(source, r=2, alpha=4, dropout=0.0)
    assert info["modules"] == 1
    with torch.no_grad():
        source.proj.lora_A.normal_(0.0, 0.1)
        source.proj.lora_B.normal_(0.0, 0.1)
    meta = save_adapter(source, tmp_path / "checkpoint", "unit-test", step=7)
    assert meta["step"] == 7
    assert meta["modules"] == ["proj"]

    target = Block()
    inject_lora(target, r=2, alpha=4, dropout=0.0)
    load_adapter_into(target, tmp_path / "checkpoint")
    assert torch.allclose(target.proj.lora_A, source.proj.lora_A)
    assert torch.allclose(target.proj.lora_B, source.proj.lora_B)

    adapter_meta, modules, scaling = export.load_adapter(tmp_path / "checkpoint")
    assert adapter_meta["step"] == 7
    assert set(modules) == {"proj"}

    def digest() -> str:
        weight = target.proj.base.weight.detach().numpy().tobytes()
        return hashlib.sha256(weight).hexdigest()

    before = digest()
    assert scaling > 0
    assert export.apply_adapter(target, modules, scaling) == 1
    assert digest() != before, "merge did not change the weight"


def test_a_failed_run_still_leaves_a_result_file(tmp_path: Path) -> None:
    """Launch the trainer the way the site does: a process and one config path."""

    model = tmp_path / "base"
    model.mkdir()
    # A stub weight file lets the export check reach its "records no hash"
    # branch under the opt-in, so the failure this test forces is the dataset.
    (model / "model.safetensors").write_bytes(b"stub")
    (model / "config.json").write_text(
        json.dumps(
            {
                "model_type": "lfm3",
                "hidden_size": 32,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 16,
                "num_hidden_layers": 1,
                "layer_types": ["conv"],
                "max_position_embeddings": 4096,
                "vocab_size": 128,
            }
        ),
        encoding="utf-8",
    )
    run = tmp_path / "run-fail"
    config = _write_config(run, model, tmp_path / "missing-dataset")
    env = dict(os.environ)
    env["TRAINWEBSITE_ALLOW_UNVERIFIED"] = "1"
    completed = subprocess.run(
        [sys.executable, str(TRAINER / "train.py"), "--config", str(config)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
        check=False,
    )
    _kill_trainers(config)
    result = json.loads((run / "result.json").read_text(encoding="utf-8"))
    assert completed.returncode != 0
    assert result["status"] == "failed"
    assert "dataset" in (result["error"] or "").lower()
    assert result["exit_code"] == completed.returncode


@pytest.mark.cuda
@pytest.mark.slow
def test_a_clean_run_leaves_a_result_file(tmp_path: Path) -> None:
    """A real 1-step run on the copy, launched as the site launches it."""

    if not (MODEL / "config.json").is_file():
        pytest.skip("no LFM3 model folder")
    shards = Path(os.environ.get("BUBBA_LFM3_DATA") or r"F:/bubba-cache/scratch/lfm3-gate/data")
    if not shards.is_dir():
        pytest.skip("no sample shards")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    run = tmp_path / "run-ok"
    config = _write_config(run, MODEL, shards, steps=1)
    payload = json.loads(config.read_text(encoding="utf-8"))
    payload.update(
        {"seq_len": 512, "load_in_4bit": True, "save_steps": 0, "answer_check": True}
    )
    config.write_text(json.dumps(payload), encoding="utf-8")
    env = dict(os.environ)
    env["TRAINWEBSITE_ALLOW_UNVERIFIED"] = "1"
    completed = subprocess.run(
        [sys.executable, str(TRAINER / "train.py"), "--config", str(config)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=900,
        env=env,
        check=False,
    )
    _kill_trainers(config)
    result = json.loads((run / "result.json").read_text(encoding="utf-8"))
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert result["status"] == "completed"
    assert result["steps_done"] == 1
    assert result["total_steps"] == 1
    assert result["adapter_path"]
    assert result["save_seconds"] and result["save_seconds"][0] >= 0
    assert result["torch_compile"] is False
    assert result["base_hash"]
    assert result["layer_types"].count("conv") == 13
    assert result["learning_rates"]["conv"] == 1e-4
    # The per-type counts are the gate's 65 / 48 / 40, read from the run itself.
    assert result["adapter_by_type"] == {
        "conv": 65,
        "full_attention": 48,
        "sliding_attention": 40,
    }
    assert result["adapter_modules"] == 153
    # The trainer's only generation path ran, through the cache-off helper.
    assert len(result["answers"]) == 2
    assert all(answer["collapse"] is None for answer in result["answers"])
