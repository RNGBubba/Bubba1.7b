"""Inference-only serving for a Bubba checkpoint.

The server never trains, never calls an optimizer and never writes to the
checkpoint directory. Two engines live here: the PyTorch one wraps
``AutoModelForCausalLM``, and the llama.cpp one runs a GGUF through
``llama-server``. The exports are lazy so the llama.cpp path imports on a
machine with no torch, which is the site's environment.

``from bubba.serving import TransformersBackend`` still works: the module
lookup below loads ``backend`` on first use.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "GenerationResult",
    "ServingBackend",
    "ServingConfig",
    "TransformersBackend",
    "create_server",
]

_LAZY = {
    "GenerationResult": ("backend", "GenerationResult"),
    "ServingBackend": ("backend", "ServingBackend"),
    "TransformersBackend": ("backend", "TransformersBackend"),
    "ServingConfig": ("server", "ServingConfig"),
    "create_server": ("server", "create_server"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(f"{__name__}.{target[0]}")
    value = getattr(module, target[1])
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
