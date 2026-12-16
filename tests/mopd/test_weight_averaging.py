"""CPU unit tests for baselines/mopd/weight_averaging.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
safetensors = pytest.importorskip("safetensors")
from safetensors.torch import load_file, save_file  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "baselines" / "mopd"))
from weight_averaging import INDEX_FILE, SINGLE_FILE, average_checkpoints, main  # noqa: E402


def _make_single_ckpt(path: Path, val_a: float, val_b: float) -> None:
    path.mkdir(parents=True, exist_ok=True)
    save_file(
        {
            "layer.a": torch.full((2, 3), val_a, dtype=torch.bfloat16),
            "layer.b": torch.full((4,), val_b, dtype=torch.float32),
        },
        str(path / SINGLE_FILE),
    )
    (path / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}), encoding="utf-8")


def _make_sharded_ckpt(path: Path, val_a: float, val_b: float) -> None:
    path.mkdir(parents=True, exist_ok=True)
    save_file({"layer.a": torch.full((2, 2), val_a, dtype=torch.float16)}, str(path / "model-00001-of-00002.safetensors"))
    save_file({"layer.b": torch.full((3,), val_b, dtype=torch.bfloat16)}, str(path / "model-00002-of-00002.safetensors"))
    index = {
        "metadata": {"total_size": 14},
        "weight_map": {
            "layer.a": "model-00001-of-00002.safetensors",
            "layer.b": "model-00002-of-00002.safetensors",
        },
    }
    (path / INDEX_FILE).write_text(json.dumps(index), encoding="utf-8")
    (path / "tokenizer_config.json").write_text('{"tok": true}', encoding="utf-8")


def test_single_file_equal_and_weighted_average(tmp_path: Path):
    c1 = tmp_path / "c1"
    c2 = tmp_path / "c2"
    _make_single_ckpt(c1, 1.0, 2.0)
    _make_single_ckpt(c2, 3.0, 6.0)

    out_eq = tmp_path / "out_eq"
    summary = average_checkpoints([c1, c2], out_eq)
    assert summary["num_tensors"] == 2 and summary["num_shards"] == 1
    assert (out_eq / "config.json").is_file()
    merged = load_file(str(out_eq / SINGLE_FILE))
    assert merged["layer.a"].dtype == torch.bfloat16
    assert torch.allclose(merged["layer.a"].float(), torch.full((2, 3), 2.0))
    assert torch.allclose(merged["layer.b"], torch.full((4,), 4.0))

    out_w = tmp_path / "out_w"
    rc = main(["--checkpoints", str(c1), str(c2), "--weights", "0.25", "0.75", "--output", str(out_w)])
    assert rc == 0
    merged_w = load_file(str(out_w / SINGLE_FILE))
    assert torch.allclose(merged_w["layer.a"].float(), torch.full((2, 3), 2.5))
    assert torch.allclose(merged_w["layer.b"], torch.full((4,), 5.0))


def test_sharded_checkpoints_preserve_layout(tmp_path: Path):
    c1 = tmp_path / "s1"
    c2 = tmp_path / "s2"
    _make_sharded_ckpt(c1, 2.0, 10.0)
    _make_sharded_ckpt(c2, 6.0, 20.0)

    out = tmp_path / "merged_sharded"
    summary = average_checkpoints([c1, c2], out)
    assert summary["num_shards"] == 2
    assert (out / INDEX_FILE).is_file()
    assert (out / "tokenizer_config.json").is_file()
    s1 = load_file(str(out / "model-00001-of-00002.safetensors"))
    s2 = load_file(str(out / "model-00002-of-00002.safetensors"))
    assert s1["layer.a"].dtype == torch.float16
    assert torch.allclose(s1["layer.a"].float(), torch.full((2, 2), 4.0))
    assert torch.allclose(s2["layer.b"].float(), torch.full((3,), 15.0))


def test_rejects_key_and_shape_mismatch(tmp_path: Path):
    c1 = tmp_path / "k1"
    c2 = tmp_path / "k2"
    c1.mkdir()
    c2.mkdir()
    save_file({"a": torch.ones(2)}, str(c1 / SINGLE_FILE))
    save_file({"b": torch.ones(2)}, str(c2 / SINGLE_FILE))
    with pytest.raises(ValueError, match="mismatched parameter keys"):
        average_checkpoints([c1, c2], tmp_path / "out_bad_key")

    c3 = tmp_path / "k3"
    c3.mkdir()
    save_file({"a": torch.ones(3)}, str(c3 / SINGLE_FILE))
    with pytest.raises(ValueError, match="Shape mismatch"):
        average_checkpoints([c1, c3], tmp_path / "out_bad_shape")
