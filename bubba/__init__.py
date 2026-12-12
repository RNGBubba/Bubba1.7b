"""Bubba AI: the memory and serving wrapper around a frozen base model.

This package deliberately does not import torch at import time. The model stack
imports it inside the modules that need it, so the persistent memory system
(``bubba.cognition.memory``) and the configuration helpers work on a machine
with no CUDA installation.

The base itself is not here: it is loaded from Hugging Face. The old custom
decoder stays in ``E:\\BubbaAI``.
"""

__version__ = "0.2.0"
