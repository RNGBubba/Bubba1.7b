"""CLI: ``python -m bubba.serving --model <export>``."""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

from ..log import configure, get_logger, new_request_id
from . import names

# The PyTorch backend imports torch. It is loaded after the engine check, so
# ``--engine llamacpp`` runs in the site's venv, which has no torch.

LOG = get_logger("serving.cli")


def _open_fabric(store_dir: Path):
    """Open the memory fabric for a store directory (``.../store``)."""

    from ..cognition.memory import MemoryConfig, MemoryFabric

    store = store_dir.resolve()
    root = store.parent
    config = MemoryConfig(
        root=root,
        store=store,
        vault=root / "vault",
        inbox=root / "inbox",
        reports=root / "reports",
        db_path=store / "memory.sqlite3",
    )
    return MemoryFabric(config)


def _untrained_reason(path: Path) -> str | None:
    """Return a human-readable reason when an export is known not to be trained."""
    try:
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        config = {}
    if config.get("bubba_fine_tuned"):
        return None
    if config.get("bubba_untrained"):
        return "random initialization at seed 0"
    try:
        readme = " ".join(
            (path / "README.md").read_text(encoding="utf-8", errors="replace").split()
        ).lower()
    except OSError:
        readme = ""
    if "must not be presented as a trained model" in readme or "not a trained checkpoint" in readme:
        return "an early development checkpoint that is not trained for language quality"
    return None


def _serve_llamacpp(args: argparse.Namespace, requested_len: int | None) -> int:
    """Start llama-server, then the proxy the site talks to. No torch import."""

    from .llamacpp import AlreadyRunning, LlamaCppApp, LlamaCppConfig, StartupFailed

    if hasattr(signal, "SIGBREAK"):
        # Windows sends Ctrl+Break as SIGBREAK. Treat it as Ctrl+C so the child
        # is stopped on either key instead of dying with the parent.
        signal.signal(signal.SIGBREAK, signal.default_int_handler)
    if hasattr(signal, "SIGTERM"):
        # A POSIX stop sends SIGTERM; run the same finally that Ctrl+C runs.
        signal.signal(signal.SIGTERM, signal.default_int_handler)
    if args.memory_store:
        print(
            "llama.cpp: --memory-store is not read on this path; memory comes from "
            "memory_root in the engine config. Start without it.",
            file=sys.stderr,
        )
        return 2
    if args.jspace:
        print(
            "llama.cpp: --jspace needs the Python model's hidden states, so this engine "
            "cannot capture it. Start the python engine for J-space.",
            file=sys.stderr,
        )
        return 2
    try:
        engine = LlamaCppConfig.load(args.config, gguf=args.gguf)
        context = int(requested_len if requested_len is not None else engine.context)
        warnings = engine.check_context(context)
    except (OSError, ValueError) as exc:  # ContextRefused is a ValueError
        print(f"llama.cpp: {exc}", file=sys.stderr)
        return 2
    app = LlamaCppApp(engine, context, port=args.port)
    try:
        state = app.start()
    except AlreadyRunning as exc:
        print(f"llama.cpp: {exc}", file=sys.stderr)
        return 3
    except StartupFailed as exc:
        LOG.error("%s", exc)
        print(f"llama.cpp: {exc}", file=sys.stderr)
        return 1
    for line in warnings:
        LOG.warning("%s", line)
        print(f"llama.cpp: warning: {line}", file=sys.stderr)
    # The exact command goes into this banner, the log and /health.result.
    print(
        json.dumps(
            {
                "engine": "llamacpp",
                "model": engine.alias,
                "model_name": engine.model_name,
                "gguf": str(engine.gguf),
                "context": context,
                "host": engine.host,
                "port": app.port,
                "base_url": app.base_url,
                "chat": True,
                "training": False,
                "weights_written": False,
                "command": " ".join(app.manager.command),
                "result": state,
                "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "request_id": new_request_id(),
            },
            indent=2,
        ),
        flush=True,
    )
    try:
        app.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.stop()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inference-only HTTP server for a Bubba export")
    parser.add_argument(
        "--model",
        default=str(Path("exports") / "bubba-1_785b-256k-non-moe"),
        help="exported checkpoint directory",
    )
    parser.add_argument(
        "--engine",
        choices=("python", "llamacpp"),
        default="python",
        help=("python loads the model here; llamacpp starts llama-server from the GGUF "
              "and forwards the same calls (default: python)"),
    )
    parser.add_argument(
        "--config",
        default=None,
        help="engine config for --engine llamacpp (default: configs/serving-llamacpp.json)",
    )
    parser.add_argument("--gguf", default=None, help="GGUF file for --engine llamacpp")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        help=("context window; the python engine defaults to 262144, llamacpp to the "
              "config's context"),
    )
    parser.add_argument("--default-max-len", type=int, default=32768)
    parser.add_argument(
        "--default-max-tokens",
        type=int,
        default=1024,
        help="answer length when a request sends no max_tokens (default 1024)",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--quantize",
        choices=("auto", "int8", "4bit", "none"),
        default="auto",
        help=(
            "auto packs a model's 3-D experts into 8 bits when its bf16 weights "
            "do not fit the card; int8 and 4bit force a store, 4bit is smaller and "
            "slower; none refuses instead of spilling to system memory"
        ),
    )
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument(
        "--kv-cache",
        choices=("bf16", "fp8"),
        default="bf16",
        help=(
            "bf16 stores the KV cache at full width; fp8 stores it in 8 bits, "
            "about half the memory, and is lossy"
        ),
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=1,
        help="generations allowed at once; further requests queue (default 1)",
    )
    parser.add_argument(
        "--jspace",
        action="store_true",
        help="capture a J-space readout for each chat request (needs --memory-store)",
    )
    parser.add_argument(
        "--memory-store",
        default=None,
        help=(
            "store directory holding memory.sqlite3; enables use_memory/remember "
            "on /v1/chat/completions"
        ),
    )
    args = parser.parse_args(argv)
    requested_len = args.max_model_len
    args.max_model_len = 262144 if requested_len is None else requested_len
    configure(
        level=os.environ.get("BUBBA_LOG_LEVEL", "INFO"),
        path=os.environ.get("BUBBA_LOG_FILE") or None,
    )
    if args.engine == "llamacpp":
        return _serve_llamacpp(args, requested_len)
    from .backend import TransformersBackend
    from .server import (
        ALLOW_REMOTE_ENV,
        RemoteBindRefused,
        ServingConfig,
        allow_remote_bind,
        assert_loopback,
        create_server,
        serve_forever,
    )

    if args.max_concurrency < 1:
        parser.error("--max-concurrency must be at least 1")
    # AI-12 / FS-12: fail before the model loads, so a typo costs nothing.
    try:
        assert_loopback(args.host)
    except RemoteBindRefused as exc:
        parser.error(str(exc))
    # N-AI-03: --jspace without a store captures nothing; refuse instead of
    # accepting the flag and staying silent.
    if args.jspace and not args.memory_store:
        parser.error("--jspace needs --memory-store: a capture is stored as a memory record")
    if allow_remote_bind() and args.host.strip().lower() not in {
        "127.0.0.1",
        "localhost",
        "::1",
        "[::1]",
    }:
        LOG.warning(
            "binding %s with %s=1: this server has NO authentication; anyone who can "
            "reach the port can use the model and read the memory store",
            args.host,
            ALLOW_REMOTE_ENV,
        )
    path = Path(args.model).resolve()
    if not path.exists():
        parser.error(f"model directory does not exist: {path}")
    untrained_reason = _untrained_reason(path)
    if untrained_reason:
        LOG.warning(
            "this export is not a trained language model (%s); serving the base alone "
            "produces token salad, serve a merged adapter export instead",
            untrained_reason,
        )
    backend = TransformersBackend(
        path,
        device=args.device,
        dtype=args.dtype,
        max_model_len=args.max_model_len,
        kv_cache=args.kv_cache,
        quantize=args.quantize,
    )
    # Budgets and evidence packing must count real tokens, not characters.
    from ..util import set_token_counter

    set_token_counter(backend.count_tokens)
    if args.max_model_len > backend.max_model_len:
        LOG.warning(
            "--max-model-len %d exceeds the checkpoint limit %d; the server will advertise %d",
            args.max_model_len,
            backend.max_model_len,
            backend.max_model_len,
        )
    runtime = None
    if args.memory_store:
        store_dir = Path(args.memory_store).resolve()
        if not (store_dir / "memory.sqlite3").is_file():
            parser.error(f"no memory.sqlite3 in {store_dir}")
        from ..cognition.runtime import CognitionRuntime

        runtime = CognitionRuntime(fabric=_open_fabric(store_dir))
    config = ServingConfig(
        # The id a request sends; the folder keeps its own name on disk.
        model_id=names.canonical_id(path.name),
        model_path=str(path),
        max_model_len=backend.max_model_len,
        default_max_len=min(args.default_max_len, backend.max_model_len),
        default_max_tokens=args.default_max_tokens,
        model_folder=path.name,
        model_name=names.display_name(path.name),
        host=args.host,
        port=args.port,
        max_concurrency=args.max_concurrency,
        jspace=bool(args.jspace),
    )
    print(
        json.dumps(
            {
                "model": config.model_id,
                "model_name": config.model_name,
                "model_path": config.model_path,
                "max_model_len": config.max_model_len,
                "default_max_len": config.default_max_len,
                "default_max_tokens": config.default_max_tokens,
                "aliases": names.aliases_for(path.name),
                "host": config.host,
                "port": config.port,
                "training": False,
                "weights_written": False,
                "untrained": bool(untrained_reason),
                "untrained_reason": untrained_reason,
                "weights_sha256": backend.weights_sha256,
                "memory_store": str(Path(args.memory_store).resolve())
                if args.memory_store
                else None,
                "max_concurrency": config.max_concurrency,
                "device": backend.device.type,
                "device_name": backend.device_name,
                "quantized": bool(backend.quantized),
                "quantize": backend.quantize_requested,
                "vram_allocated_gb": round(backend.vram_allocated_bytes / 1e9, 2),
                "gpu_bytes": backend.gpu_bytes,
                "cpu_bytes": backend.cpu_bytes,
                "rope_scaling": backend.rope_scaling,
                "kv_cache": {
                    "enabled": backend.kv_cache_enabled,
                    "reason": backend.cache_note or backend.cache_support.reason,
                },
                "jspace": config.jspace,
                "chat": True,
                "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "request_id": new_request_id(),
            },
            indent=2,
        ),
        flush=True,
    )
    server = create_server(config, backend, runtime=runtime)
    try:
        serve_forever(server)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
