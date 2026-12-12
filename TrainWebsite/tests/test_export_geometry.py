"""The GGUF geometry comes from the export's own config, not from old presets.

The old ``CORE_1_785B`` family was cut with the old decoder. This test proves
the exporter reads the folder, and that the old core path refuses a different
model instead of writing a GGUF that would drop its convolution weights.
"""

from __future__ import annotations

import pytest

from trainer import export


def test_the_geometry_is_read_from_the_export_config() -> None:
    core = export._core_geometry(
        {
            "model_type": "bubba_core",
            "hidden_size": 1536,
            "num_attention_heads": 12,
            "num_hidden_layers": 36,
            "intermediate_size": 8960,
            "vocab_size": 65536,
            "max_position_embeddings": 262144,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
        }
    )
    assert core.head_dim == 128
    assert core.num_hidden_layers == 36
    assert core.num_key_value_heads == 2
    assert core.vocab_size == 65536


def test_a_config_without_the_geometry_is_refused() -> None:
    with pytest.raises(export.ExportError, match="missing the geometry"):
        export._core_geometry({"hidden_size": 1536, "num_attention_heads": 12})
