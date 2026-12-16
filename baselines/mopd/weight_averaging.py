#!/usr/bin/env python3
"""Weight Averaging (Model Soup) consolidation baseline for Robo-MOPD.

Averages two or more same-architecture HuggingFace checkpoints (single-file or
sharded ``.safetensors``) parameter-by-parameter in fp32, casts back to each
tensor's original dtype, and copies config/tokenizer/processor assets from the
first checkpoint into ``--output``.

Example (equal 0.5 / 0.5 average of two 9B domain specialists):

    python baselines/mopd/weight_averaging.py \
        --checkpoints /path/to/teacher/libero_pro /path/to/teacher/robocasa \
        --output /path/to/merged_weight_averaging
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Sequence

import torch
from safetensors import safe_open
from safetensors.torch import save_file

INDEX_FILE = "model.safetensors.index.json"
SINGLE_FILE = "model.safetensors"


def _load_weight_map(ckpt_dir: Path) -> tuple[dict[str, Path], dict | None]:
    """Return (tensor_name -> shard_path, raw_index_dict_or_None)."""
    index_path = ckpt_dir / INDEX_FILE
    single_path = ckpt_dir / SINGLE_FILE
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = {k: ckpt_dir / v for k, v in index_data["weight_map"].items()}
        return weight_map, index_data
    if single_path.is_file():
        with safe_open(str(single_path), framework="pt", device="cpu") as fh:
            weight_map = {k: single_path for k in fh.keys()}
        return weight_map, None
    raise FileNotFoundError(
        f"No {SINGLE_FILE} or {INDEX_FILE} found in checkpoint directory: {ckpt_dir}"
    )


def _normalize_weights(n: int, weights: Sequence[float] | None) -> list[float]:
    if weights is None:
        return [1.0 / n] * n
    if len(weights) != n:
        raise ValueError(f"Expected {n} weights for {n} checkpoints, got {len(weights)}")
    total = float(sum(weights))
    if total <= 0.0:
        raise ValueError(f"Sum of weights must be positive, got {total}")
    return [float(w) / total for w in weights]


def _copy_non_weight_files(src_dir: Path, dst_dir: Path) -> None:
    for item in src_dir.iterdir():
        if item.name == INDEX_FILE or item.suffix == ".safetensors":
            continue
        dst = dst_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(item, dst)


def average_checkpoints(
    checkpoints: Sequence[Path],
    output_dir: Path,
    weights: Sequence[float] | None = None,
    base: Path | None = None,
    alpha: float = 1.0,
) -> dict:
    """Average ``checkpoints`` (or apply Task Arithmetic if ``base`` is given) in fp32."""
    ckpt_dirs = [Path(p).resolve() for p in checkpoints]
    if len(ckpt_dirs) < 2:
        raise ValueError("At least two checkpoints are required for weight averaging.")
    base_dir = Path(base).resolve() if base is not None else None
    if base_dir is None:
        coeffs = _normalize_weights(len(ckpt_dirs), weights)
    else:
        if weights is None:
            coeffs = [1.0] * len(ckpt_dirs)
        else:
            if len(weights) != len(ckpt_dirs):
                raise ValueError(f"Expected {len(ckpt_dirs)} weights for {len(ckpt_dirs)} checkpoints, got {len(weights)}")
            coeffs = [float(w) for w in weights]

    maps_and_indices = [_load_weight_map(d) for d in ckpt_dirs]
    base_map = _load_weight_map(base_dir)[0] if base_dir is not None else None
    ref_map, ref_index = maps_and_indices[0]
    ref_keys = set(ref_map.keys())
    for idx, (wmap, _) in enumerate(maps_and_indices[1:], start=1):
        keys = set(wmap.keys())
        if keys != ref_keys:
            missing = sorted(ref_keys - keys)[:5]
            extra = sorted(keys - ref_keys)[:5]
            raise ValueError(
                f"Checkpoint #{idx} ({ckpt_dirs[idx]}) has mismatched parameter keys "
                f"(missing={missing}, extra={extra})"
            )
    if base_map is not None and set(base_map.keys()) != ref_keys:
        missing = sorted(ref_keys - set(base_map.keys()))[:5]
        extra = sorted(set(base_map.keys()) - ref_keys)[:5]
        raise ValueError(
            f"Base checkpoint ({base_dir}) has mismatched parameter keys "
            f"(missing={missing}, extra={extra})"
        )

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    _copy_non_weight_files(ckpt_dirs[0], output_dir)

    # Group keys by output shard filename (preserves single-file or sharded layout of ckpt 0).
    shard_to_keys: dict[str, list[str]] = {}
    if ref_index is not None:
        for key, shard_name in ref_index["weight_map"].items():
            shard_to_keys.setdefault(shard_name, []).append(key)
    else:
        shard_to_keys[SINGLE_FILE] = sorted(ref_keys)

    # Cache open safe_open handles per (ckpt_idx, shard_path) only while processing each shard.
    total_tensors = 0
    for shard_name, keys in sorted(shard_to_keys.items()):
        handles: dict[tuple[int, Path], object] = {}
        try:
            merged: dict[str, torch.Tensor] = {}
            for key in keys:
                acc: torch.Tensor | None = None
                orig_dtype: torch.dtype | None = None
                base_tensor: torch.Tensor | None = None
                if base_map is not None:
                    bpath = base_map[key]
                    bhkey = (-1, bpath)
                    if bhkey not in handles:
                        handles[bhkey] = safe_open(str(bpath), framework="pt", device="cpu")
                    bt = handles[bhkey].get_tensor(key)
                    orig_dtype = bt.dtype
                    base_tensor = bt.to(torch.float32)
                    acc = base_tensor.clone()
                for ckpt_idx, (wmap, _) in enumerate(maps_and_indices):
                    shard_path = wmap[key]
                    hkey = (ckpt_idx, shard_path)
                    if hkey not in handles:
                        handles[hkey] = safe_open(str(shard_path), framework="pt", device="cpu")
                    tensor = handles[hkey].get_tensor(key)
                    if base_tensor is not None:
                        if tensor.shape != base_tensor.shape:
                            raise ValueError(
                                f"Shape mismatch for '{key}': {base_tensor.shape} vs {tensor.shape}"
                            )
                        acc.add_(tensor.to(torch.float32) - base_tensor, alpha=float(alpha) * coeffs[ckpt_idx])
                    elif acc is None:
                        orig_dtype = tensor.dtype
                        acc = tensor.to(torch.float32) * coeffs[ckpt_idx]
                    else:
                        if tensor.shape != acc.shape:
                            raise ValueError(
                                f"Shape mismatch for '{key}': {acc.shape} vs {tensor.shape}"
                            )
                        acc.add_(tensor.to(torch.float32), alpha=coeffs[ckpt_idx])
                assert acc is not None and orig_dtype is not None
                merged[key] = acc.to(orig_dtype)
                total_tensors += 1
            save_file(merged, str(output_dir / shard_name), metadata={"format": "pt"})
        finally:
            handles.clear()

    if ref_index is not None:
        (output_dir / INDEX_FILE).write_text(
            json.dumps(ref_index, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    summary = {
        "mode": "task_arithmetic" if base_dir is not None else "weight_averaging",
        "base": str(base_dir) if base_dir is not None else None,
        "alpha": float(alpha) if base_dir is not None else None,
        "checkpoints": [str(d) for d in ckpt_dirs],
        "weights": coeffs,
        "output": str(output_dir),
        "num_tensors": total_tensors,
        "num_shards": len(shard_to_keys),
    }
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        type=Path,
        required=True,
        help="Two or more HuggingFace safetensors checkpoint directories to average.",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional non-negative averaging weights (normalized to sum to 1; default: equal).",
    )
    parser.add_argument(
        "--base",
        type=Path,
        default=None,
        help="Optional base checkpoint for Task Arithmetic: base + alpha * sum_i w_i * (ckpt_i - base).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="Scaling coefficient for Task Arithmetic when --base is set (default: 1.0).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for the merged HuggingFace checkpoint.",
    )
    args = parser.parse_args(argv)
    summary = average_checkpoints(args.checkpoints, args.output, args.weights, base=args.base, alpha=args.alpha)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
