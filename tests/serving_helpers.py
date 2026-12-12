"""Helpers shared by the serving tests.

``engine_present`` is the one check for the real llama.cpp path: the config,
the exe, the GGUF and an NVIDIA driver. Both test modules use it, so a machine
without one of them skips the real tests instead of failing them.
"""

from __future__ import annotations

import shutil

from bubba.serving.llamacpp import DEFAULT_CONFIG, LlamaCppConfig


def engine_present() -> bool:
    if not DEFAULT_CONFIG.is_file():
        return False
    try:
        config = LlamaCppConfig.load(DEFAULT_CONFIG)
    except (OSError, ValueError):
        return False
    return bool(config.exe.is_file() and config.gguf.is_file() and shutil.which("nvidia-smi"))
