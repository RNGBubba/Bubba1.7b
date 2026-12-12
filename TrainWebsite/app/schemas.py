"""Pydantic request bodies. The trainer receives the same keys on disk."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .config import DEFAULT_SEQ_LEN


class RunConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str = Field(default="", max_length=120)
    model: str = Field(min_length=1, max_length=120)
    dataset_id: str = Field(min_length=1, max_length=160)
    seq_len: int = Field(default=DEFAULT_SEQ_LEN, ge=128, le=32768)
    batch_size: int = Field(default=1, ge=1, le=8)
    grad_accum: int = Field(default=1, ge=1, le=512)
    # Share of the machine's RAM the trainer may use; 0 means no cap. The
    # trainer applies this as a real process limit, not only as a number here.
    ram_percent: int = Field(default=60, ge=0, le=60)
    max_steps: int = Field(default=100, ge=0, le=10_000_000)
    epochs: float = Field(default=1.0, ge=0.0, le=1000.0)
    lr: float = Field(default=2e-4, gt=0.0, le=1.0)
    weight_decay: float = Field(default=0.01, ge=0.0, le=1.0)
    warmup_steps: int = Field(default=5, ge=0, le=100_000)
    lr_scheduler: Literal["linear", "cosine", "constant"] = "linear"
    lora_r: int = Field(default=16, ge=1, le=256)
    lora_alpha: int = Field(default=32, ge=1, le=1024)
    lora_dropout: float = Field(default=0.05, ge=0.0, le=0.9)
    max_grad_norm: float = Field(default=1.0, ge=0.0, le=100.0)
    eval_steps: int = Field(default=25, ge=0, le=100_000)
    save_steps: int = Field(default=25, ge=0, le=100_000)
    seed: int = Field(default=3407, ge=0, le=2**31 - 1)
    load_in_4bit: bool = True
    gradient_checkpointing: bool = True
    # TF32 is free on Ampere: the matmuls keep bf16 range and gain the faster
    # tensor-core path. Off only when a run must reproduce a bit-exact result.
    allow_tf32: bool = True
    # Workers only help when the CPU, not the GPU, is the bottleneck. The data
    # path is already off the critical path for a 7B MoE, so keep it small.
    data_workers: int = Field(default=2, ge=0, le=8)
    # Read packed token shards when they exist for this dataset.
    token_cache: bool = True
    # Copy batches into page-locked memory so the copy to the card can overlap.
    pin_memory: bool = True
    # One grouped multiply over all experts instead of a Python loop per expert.
    expert_kernel: bool = True
    packing: bool = True
    # full = every sidecar (slow at long context), fast = skip the two
    # per-token sequential sidecars (liquid/recurrent), core = dense core only.
    train_mode: Literal["full", "fast", "core"] = "fast"
    resume_from: str | None = Field(default=None, max_length=300)
    # Expert adapters. Missing (None) leaves the expert blocks untouched. 0
    # stores the experts as int8 and trains attention only, which is what makes
    # a 7B Mixture-of-Experts fit on a 12 GB card.
    expert_lora_r: int | None = Field(default=None, ge=0, le=256)
    expert_lora_alpha: int = Field(default=0, ge=0, le=2048)
    expert_lora_int8: bool = False
    expert_host_quantise: bool = False
    # The expert keys above belong to a stock MoE base. They do nothing on LFM3,
    # so this one flag guards them, it is off by default, and the trainer refuses
    # it on this base.
    legacy_moe_adapters: bool = False

    @model_validator(mode="after")
    def _needs_a_stop_condition(self) -> RunConfig:
        if self.max_steps == 0 and self.epochs <= 0:
            raise ValueError("set max_steps or epochs")
        return self


class DatasetDownload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    repo: str = Field(min_length=3, max_length=200)
    config: str | None = Field(default=None, max_length=120)
    split: str = Field(default="train", min_length=1, max_length=120)
    rows: int | None = Field(default=None, ge=1, le=500_000_000)
    text_field: str | None = Field(default=None, max_length=120)
    format: Literal["auto", "text", "chat"] = "auto"
    name: str | None = Field(default="", max_length=120)
    full: bool = False
    # The owner's yes to a download that leaves less than 10 GB on the drive.
    space_confirmed: bool = False

    @model_validator(mode="after")
    def _rows_for_mode(self) -> DatasetDownload:
        if self.full:
            self.rows = None
        elif self.rows is None:
            self.rows = 100_000
        return self


class DatasetPreview(BaseModel):
    repo: str = Field(min_length=3, max_length=200)
    config: str | None = Field(default=None, max_length=120)
    split: str = Field(default="train", min_length=1, max_length=120)
    rows: int = Field(default=8, ge=1, le=50)
    text_field: str | None = Field(default=None, max_length=120)
    format: Literal["auto", "text", "chat"] = "auto"


class DatasetImport(BaseModel):
    """A folder the owner already has, registered in place (never copied)."""

    model_config = ConfigDict(extra="ignore")

    path: str = Field(min_length=1, max_length=400)
    name: str | None = Field(default=None, max_length=120)
    text_field: str | None = Field(default=None, max_length=120)


class PathSetting(BaseModel):
    """One big folder from ``configs/paths.json``, changed on the page."""

    model_config = ConfigDict(extra="ignore")

    key: str = Field(min_length=1, max_length=40)
    path: str = Field(min_length=1, max_length=500)


class DownloadAll(BaseModel):
    mode: Literal["full", "slice"] = "slice"
    rows: int | None = Field(default=100_000, ge=1, le=500_000_000)


class DoctorRun(BaseModel):
    """One doctor run. An empty model keeps the doctor's own v1 default."""

    model_config = ConfigDict(extra="ignore")

    model: str | None = Field(default=None, max_length=200)


class ExportRequest(BaseModel):
    kind: Literal["merged", "gguf"] = "merged"
    # If llama-quantize is not built, export.py honestly falls back to BF16 and
    # records the requested quant in the manifest.
    quant: Literal["q4_k_m", "q5_k_m", "q8_0", "bf16"] = "q4_k_m"
    checkpoint: str | None = Field(default=None, max_length=300)
    overwrite: bool = True


class JSpaceCapture(BaseModel):
    """One J-Space capture. The caps here stop a bad request before a job starts.

    ``trainer/internals.py`` applies the same caps again, because it is the
    process that owns the model and memory.
    """

    model_config = ConfigDict(extra="ignore")

    model: str = Field(min_length=1, max_length=120)
    prompt: str = Field(min_length=1, max_length=20_000)
    layers: list[int] | None = Field(default=None, max_length=12)
    positions: list[int] | None = Field(default=None, max_length=32)
    top_k: int = Field(default=5, ge=1, le=20)
    target_token: int | None = Field(default=None, ge=0)
    jacobian_layer: int | None = Field(default=None, ge=0)
    # False turns steering off; an object sets layer, scale, seed and direction.
    steer: dict[str, Any] | bool | None = None

    @model_validator(mode="after")
    def _sane_lists(self) -> JSpaceCapture:
        # A position may be negative (``-1`` is the last token, which is the
        # default); a layer number may not.
        if self.layers and any(int(value) < 0 for value in self.layers):
            raise ValueError("layers must be zero or greater")
        for name, values in (("layers", self.layers), ("positions", self.positions)):
            if values and len(set(values)) != len(values):
                raise ValueError(f"{name} must not repeat a value")
        if (
            self.steer is not None
            and not isinstance(self.steer, bool)
            and not isinstance(self.steer, dict)
        ):
            raise ValueError("steer must be an object or a boolean")
        return self


class ChatMessage(BaseModel):
    """One turn of a chat request, in the OpenAI shape the host expects."""

    model_config = ConfigDict(extra="ignore")

    role: Literal["system", "user", "assistant"] = "user"
    content: str = Field(max_length=200_000)


class ChatTurn(BaseModel):
    """One streamed chat request from the Chat page (piece 4).

    The console turns this into a normal ``/v1/chat/completions`` request; only
    ``use_memory`` is the server's own extra field.
    """

    model_config = ConfigDict(extra="ignore")

    messages: list[ChatMessage] = Field(min_length=1, max_length=200)
    # The model the page picked. It must be the one the server is running.
    model: str | None = Field(default=None, max_length=300)
    system: str = Field(default="", max_length=8000)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    # The answer only. The prompt plus the answer must fit the model window,
    # which the server checks; the default matches the server's own default.
    max_tokens: int = Field(default=1024, ge=1, le=262144)
    use_memory: bool = False
    # The conversation this turn belongs to. The server writes the turn back
    # to memory and the graph under this id, so the panels can find it.
    session_id: str | None = Field(default=None, max_length=64)
    # Write the finished turn back to memory. On by default: a chat that is not
    # remembered leaves the store and the graph empty for this model.
    remember: bool = True
    # Send one demo tool with the request, so the tool loop can be seen end to
    # end: the schema reaches the model, and a call comes back and is shown.
    tools: bool = False


class ChatNew(BaseModel):
    model_config = ConfigDict(extra="ignore")

    title: str = Field(default="", max_length=120)
    # The model this conversation talks to, as a folder name inside exports/.
    model: str | None = Field(default=None, max_length=300)


class ChatSave(BaseModel):
    """A whole transcript, as the page holds it. The store keeps known keys."""

    model_config = ConfigDict(extra="ignore")

    title: str | None = Field(default=None, max_length=120)
    model: str | None = Field(default=None, max_length=300)
    messages: list[dict[str, Any]] = Field(default_factory=list, max_length=400)


class ServingStart(BaseModel):
    """Start the one inference server from the console (piece 3).

    ``folder`` is a model id from ``GET /api/serving/models``: a path inside the
    project with forward slashes, never a free path.
    """

    model_config = ConfigDict(extra="ignore")

    folder: str = Field(min_length=1, max_length=300)
    port: int = Field(default=8000, ge=1024, le=65535)
    # Adds --jspace: the server then reports a readout with every chat answer.
    jspace: bool = False
    # The context limit the page chose. None keeps the limit already saved.
    context_limit: int | None = Field(default=None, ge=1, le=1_048_576)
    # "bf16" (full width, exact) or "fp8" (half the memory, lossy).
    cache: str | None = Field(default=None, max_length=8)
    # "pytorch" (the default) or "llamacpp". None keeps the saved engine.
    engine: str | None = Field(default=None, max_length=20)


class ServingEngine(BaseModel):
    """Which engine the Server page starts next: pytorch (default) or llamacpp."""

    model_config = ConfigDict(extra="ignore")

    engine: str = Field(min_length=1, max_length=20)


class ServingGguf(BaseModel):
    """The derived GGUF the llama.cpp engine runs. E: or F:, never C:."""

    model_config = ConfigDict(extra="ignore")

    path: str = Field(min_length=1, max_length=500)


class TargetGoal(BaseModel):
    """The token goal, saved to ``configs/training-target.json``. 0 clears it."""

    model_config = ConfigDict(extra="ignore")

    target_tokens: int = Field(default=0, ge=0, le=1_000_000_000_000_000)


class CodeStart(BaseModel):
    """Start one Code task on one folder (piece 5).

    ``folder`` is an absolute path the owner picked in the page's folder browser.
    Every default is the owner's, and each one is a setting.
    """

    model_config = ConfigDict(extra="ignore")

    folder: str = Field(min_length=1, max_length=400)
    goal: str = Field(min_length=1, max_length=2000)
    auto_safe: bool = True
    command_timeout_s: int = Field(default=60, ge=1, le=600)
    max_steps: int = Field(default=25, ge=1, le=200)
    max_minutes: int = Field(default=8, ge=1, le=120)


class CodeSave(BaseModel):
    """Write one text file from the Code page editor. One click, one write.

    The guard still checks the path: this model only says what was asked for.
    """

    model_config = ConfigDict(extra="ignore")

    folder: str = Field(min_length=1, max_length=400)
    path: str = Field(min_length=1, max_length=400)
    text: str = Field(max_length=400_000)


class CodeRevert(BaseModel):
    """Put one change back. ``confirm`` is the owner's yes to a real write."""

    model_config = ConfigDict(extra="ignore")

    folder: str = Field(min_length=1, max_length=400)
    task: str | None = Field(default=None, max_length=64)
    step: int | None = Field(default=None, ge=0, le=10_000)
    edit: str | None = Field(default=None, max_length=64)
    # A revert without a yes is refused: the page asks first, and this is the ask.
    confirm: bool = False


class CodePropose(BaseModel):
    """Ask the model for a new whole file. Nothing is written."""

    model_config = ConfigDict(extra="ignore")

    folder: str = Field(min_length=1, max_length=400)
    path: str = Field(min_length=1, max_length=400)
    instruction: str = Field(min_length=1, max_length=2000)


class CodeApply(BaseModel):
    """Write a proposal the page showed. Only the Apply button sends this."""

    model_config = ConfigDict(extra="ignore")

    folder: str = Field(min_length=1, max_length=400)
    path: str = Field(min_length=1, max_length=400)
    text: str = Field(max_length=400_000)
    reason: str | None = Field(default=None, max_length=200)


class CodeApprove(BaseModel):
    """The owner's yes or no for one command that is waiting."""

    model_config = ConfigDict(extra="ignore")

    index: int = Field(ge=0, le=10_000)
    approve: bool


class RagTrace(BaseModel):
    """One traced retrieval. The caps stop a bad request before any work runs.

    ``deep`` needs a reason of at least 12 characters; the pack builder enforces
    that and the route turns its refusal into a 400.
    """

    model_config = ConfigDict(extra="ignore")

    query: str = Field(min_length=1, max_length=2000)
    # The budget names are the retriever's own (bubba/budgets.py).
    budget: Literal["cheap", "standard", "deep"] = "standard"
    max_tokens: int | None = Field(default=None, ge=256, le=262144)
    reason: str | None = Field(default=None, max_length=200)
    limit: int | None = Field(default=None, ge=1, le=120)
