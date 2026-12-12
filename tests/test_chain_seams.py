"""The release chain's seams, checked without a full run.

These read the files the chain left on F:. When a file is absent the test skips
with a message that says how to make it: ``scripts/chain_release.py``.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHAIN = Path("F:/bubba-cache/scratch/chain")
BASE = Path("F:/bubba-models/lfm3")
MERGED = CHAIN / "merged"
GGUF = CHAIN / "lfm3-chain-f16.gguf"
SERVING = CHAIN / "serving-chain.json"
ALIAS = "lfm3-chain"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_the_merged_weights_differ_from_the_base() -> None:
    """A merge that did not change a byte would serve the base again."""

    base = BASE / "model.safetensors"
    merged = MERGED / "model.safetensors"
    if not base.is_file() or not merged.is_file():
        pytest.skip(f"no merged chain model at {MERGED}; run scripts/chain_release.py first")
    assert _sha256(merged) != _sha256(base)


def test_the_chain_gguf_is_readable_with_the_expected_tensor_count() -> None:
    """Every tensor in the merged folder must reach the file llama.cpp reads."""

    if not GGUF.is_file():
        pytest.skip(f"no chain GGUF at {GGUF}; run scripts/chain_release.py first")
    if not (MERGED / "model.safetensors").is_file():
        pytest.skip(f"no merged folder at {MERGED}; run scripts/chain_release.py first")
    gguf = pytest.importorskip("gguf")
    from safetensors import safe_open  # noqa: PLC0415

    reader = gguf.GGUFReader(str(GGUF))
    with safe_open(str(MERGED / "model.safetensors"), framework="pt") as handle:
        expected = len(list(handle.keys()))
    names = {tensor.name for tensor in reader.tensors}
    # The LFM3 converter adds one tensor the HF folder does not hold: the rope
    # frequencies it computes. Every other tensor is one HF weight.
    extra = {"rope_freqs.weight"} if "rope_freqs.weight" in names else set()
    assert len(reader.tensors) == expected + len(extra)
    assert len(names) == len(reader.tensors)
    architecture = reader.get_field("general.architecture")
    assert architecture is not None and architecture.contents() == "lfm3"


def test_a_sharded_base_counts_as_a_base_folder(tmp_path) -> None:
    """A base split over shards is still a base the merge can hash."""

    sys.path.insert(0, str(ROOT / "TrainWebsite"))
    from trainer import export as export_mod  # noqa: PLC0415

    folder = tmp_path / "base"
    folder.mkdir()
    (folder / "model-00001-of-00002.safetensors").write_bytes(b"shard-one")
    (folder / "model-00002-of-00002.safetensors").write_bytes(b"shard-two")
    (folder / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
    assert export_mod.base_weights_hash(folder)
    with pytest.raises(export_mod.ExportError):
        export_mod.base_weights_hash(tmp_path / "empty")


def test_serving_reports_the_chosen_alias() -> None:
    """The file the chain serves must name the alias the answer came from."""

    if not SERVING.is_file():
        pytest.skip(f"no chain serving config at {SERVING}; run scripts/chain_release.py first")
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from bubba.serving.llamacpp import LlamaCppConfig  # noqa: PLC0415

    config = LlamaCppConfig.load(SERVING, gguf=GGUF)
    assert config.alias == ALIAS
    assert Path(config.gguf) == GGUF
    assert config.port == 8091
