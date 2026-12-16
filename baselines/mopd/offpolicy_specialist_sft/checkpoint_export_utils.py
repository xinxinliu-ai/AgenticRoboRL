#!/usr/bin/env python3
"""Pure-CPU utilities for parameter freeze rules, VRAM offload policy, weighted loss scaling,
teacher/student processor parity verification, DCP shard verification, and HuggingFace /
safetensors checkpoint integrity & tokenizer/processor completion.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import shutil
import struct
import time
from typing import Any, Iterable

CORE_HF_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)
PROCESSOR_ALT_FILES = (
    "preprocessor_config.json",
    "processor_config.json",
)
ALWAYS_SYNC_HF_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "processor_config.json",
)
OPTIONAL_HF_FILES = (
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
    "video_preprocessor_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
)
MANDATORY_PARITY_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "processor_config.json",
)
OPTIONAL_PARITY_FILES = (
    "preprocessor_config.json",
    "video_preprocessor_config.json",
)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_processor_parity(student_dir: str | Path, teachers: dict[str, str | Path]) -> dict[str, dict[str, str]]:
    """Verify that student pi_{theta_0} and all specialist teachers share byte-identical tokenizer,
    chat template, and processor configuration files (matching `score.check_processors`).
    Prevents offline teacher rollouts from recording `prompt_token_ids` under a mismatched template.
    """
    s_root = Path(student_dir)
    if not s_root.is_dir():
        raise FileNotFoundError(f"Student checkpoint directory not found: {s_root}")

    report: dict[str, dict[str, str]] = {"student": {}}
    for fn in MANDATORY_PARITY_FILES:
        sf = s_root / fn
        if not sf.is_file():
            raise FileNotFoundError(f"Student checkpoint missing mandatory processor file {fn}: {sf}")
        report["student"][fn] = sha256_file(sf)
    for fn in OPTIONAL_PARITY_FILES:
        sf = s_root / fn
        if sf.is_file():
            report["student"][fn] = sha256_file(sf)

    for dom, t_path in sorted(teachers.items()):
        t_root = Path(t_path)
        if not t_root.is_dir():
            raise FileNotFoundError(f"Teacher checkpoint directory for {dom} not found: {t_root}")
        report[dom] = {}
        mismatches = []
        for fn in MANDATORY_PARITY_FILES:
            tf = t_root / fn
            if not tf.is_file():
                mismatches.append(f"{fn} (missing in {dom} teacher)")
                continue
            t_sha = sha256_file(tf)
            report[dom][fn] = t_sha
            if t_sha != report["student"][fn]:
                mismatches.append(f"{fn} (student={report['student'][fn][:12]} != {dom}={t_sha[:12]})")
        for fn in OPTIONAL_PARITY_FILES:
            tf = t_root / fn
            if fn in report["student"] and tf.is_file():
                t_sha = sha256_file(tf)
                report[dom][fn] = t_sha
                if t_sha != report["student"][fn]:
                    mismatches.append(f"{fn} (student={report['student'][fn][:12]} != {dom}={t_sha[:12]})")
        if mismatches:
            raise ValueError(
                f"Processor/template parity mismatch between student and {dom} teacher: {'; '.join(mismatches)}"
            )
    return report


def verify_dcp_directory(
    dcp_dir: str | Path,
    *,
    retries: int = 1,
    retry_sleep_s: float = 5.0,
    local_ranks: list[int] | None = None,
) -> int:
    """Verify a PyTorch Distributed Checkpoint (`dcp/`) directory.

    - When `local_ranks` is provided (node-local verification before mirroring to shared storage):
      checks only that this node's own rank shard files (`__{r}_0.distcp`) exist and are non-empty,
      never requiring other nodes' shards on node-local disk.
    - When `local_ranks is None` (shared storage / single-node full verification):
      parses `.metadata`'s `storage_data` and verifies every shard file and byte range recorded at
      save time (supporting elastic world-size DCP resharding on resume), with configurable
      retry tolerance for shared-filesystem cross-node visibility lag.
    """
    root = Path(dcp_dir)
    if local_ranks is not None:
        for r in local_ranks:
            rf = root / f"__{r}_0.distcp"
            if not rf.is_file() or rf.stat().st_size <= 0:
                raise ValueError(f"Missing or empty node-local DCP shard for rank {r}: {rf}")
        return len(local_ranks)

    last_exc: Exception | None = None
    max_tries = max(1, int(retries))
    for attempt in range(max_tries):
        try:
            meta_path = root / ".metadata"
            if not meta_path.is_file():
                raise ValueError(f"Missing DCP .metadata in {root}")
            with meta_path.open("rb") as f:
                metadata = pickle.load(f)
            storage = getattr(metadata, "storage_data", None)
            if not isinstance(storage, dict) or not storage:
                raise ValueError(f"Empty or invalid DCP storage_data in {meta_path}")
            sizes: dict[str, int] = {}
            root_resolved = root.resolve()
            for item in storage.values():
                rel = getattr(item, "relative_path", None)
                offset = getattr(item, "offset", None)
                length = getattr(item, "length", None)
                if (
                    not isinstance(rel, str)
                    or not rel
                    or type(offset) is not int
                    or type(length) is not int
                    or offset < 0
                    or length <= 0
                ):
                    raise ValueError(f"Invalid DCP storage entry: rel={rel!r} offset={offset!r} length={length!r}")
                shard = (root / rel).resolve()
                if not shard.is_relative_to(root_resolved) or not shard.is_file():
                    raise ValueError(f"Missing DCP shard {rel} in {root}")
                if rel not in sizes:
                    sizes[rel] = shard.stat().st_size
                if sizes[rel] < offset + length:
                    raise ValueError(
                        f"Truncated DCP shard {rel}: size={sizes[rel]}, required={offset + length}"
                    )
            return len(sizes)
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < max_tries:
                time.sleep(retry_sleep_s)
    assert last_exc is not None
    raise last_exc


def is_trainable_param_name(name: str) -> bool:
    """Match online MOPD & Stage-1 SFT parameter freeze rule:
    ViT vision tower frozen (.visual. except .visual.merger), LLM + visual.merger trained.
    """
    return not (".visual." in name and ".merger" not in name)


def verify_trainable_parameter_freeze(param_names: Iterable[str]) -> tuple[list[str], list[str]]:
    trainable, frozen = [], []
    for name in param_names:
        if is_trainable_param_name(name):
            trainable.append(name)
        else:
            frozen.append(name)
    if not trainable:
        raise ValueError("No trainable parameters found under freeze rule")
    if not frozen:
        raise ValueError("Expected frozen ViT parameters (.visual. excluding .merger), found none")
    if not any(".merger" in n for n in trainable):
        raise ValueError("Expected visual.merger parameters to remain trainable, found none")
    if any(".merger" in n for n in frozen):
        raise ValueError("visual.merger parameter was mistakenly frozen")
    return trainable, frozen


def select_activation_offload_min_tokens(gpu_total_gb: float, env_override: str | None = None) -> int:
    """High-memory GPUs (>= 170 GB VRAM) keep activations on device rather than enabling
    CPU activation offloading (returns 0). Smaller GPUs (< 170 GB) default to 32768 tokens.
    """
    if not math.isfinite(gpu_total_gb) or gpu_total_gb <= 0:
        raise ValueError(f"Invalid GPU memory size: {gpu_total_gb}")
    if gpu_total_gb >= 170.0:
        return 0
    if env_override is not None and env_override.strip() != "":
        val = int(env_override)
        if val < 0:
            raise ValueError("Activation offload token threshold must be >= 0")
        return val
    return 32768


def compute_step_microbatch_scales(
    rows: list[dict[str, Any]],
    step_indices: list[int],
    global_batch: int,
    loss_norm: str,
    num_epochs: int = 1,
) -> dict[str, Any]:
    """Compute exact per-microbatch backward multiplier for summed token cross-entropy CE_sum(i)."""
    if not rows:
        raise ValueError("Empty dataset rows")
    if global_batch < 1 or num_epochs < 1:
        raise ValueError("global_batch and num_epochs must be >= 1")
    n_total = len(rows)
    if n_total % num_epochs != 0:
        raise ValueError(f"Schedule length {n_total} must be divisible by num_epochs {num_epochs}")
    n_per_epoch = n_total // num_epochs
    b_denom = min(global_batch, n_per_epoch)
    real_indices = [idx for idx in step_indices if 0 <= idx < n_total]
    if not real_indices:
        raise ValueError("Step has no real sample indices")

    if loss_norm in ("episode_domain_balanced", "episode_equal"):
        scales = []
        expected_weight_sum = 0.0
        for idx in step_indices:
            if idx < 0 or idx >= n_total:
                scales.append(0.0)
                continue
            r = rows[idx]
            alpha = float(r["token_weight_global"])
            n_tok = int(r["output_tokens"])
            if not math.isfinite(alpha) or alpha <= 0.0 or n_tok <= 0:
                raise ValueError(f"Invalid row weight/tokens at index {idx}: alpha={alpha}, n_tok={n_tok}")
            s = (n_per_epoch / b_denom) * alpha
            scales.append(s)
            expected_weight_sum += s * n_tok
        return {
            "loss_norm": loss_norm,
            "scales": scales,
            "n_real": len(real_indices),
            "step_denom_rows": b_denom,
            "effective_token_weight_sum": expected_weight_sum,
        }
    if loss_norm == "token_mean":
        step_tokens = sum(int(rows[idx]["output_tokens"]) for idx in real_indices)
        if step_tokens <= 0:
            raise ValueError("Step has zero total output tokens")
        scales = [(1.0 / step_tokens) if (0 <= idx < n_total) else 0.0 for idx in step_indices]
        return {
            "loss_norm": loss_norm,
            "scales": scales,
            "n_real": len(real_indices),
            "step_tokens": step_tokens,
            "effective_token_weight_sum": 1.0,
        }
    raise ValueError(f"Unsupported loss_norm: {loss_norm!r}")


def verify_safetensors_file(path: str | Path) -> dict[str, Any]:
    """Validate safetensors binary header, tensor metadata, and exact file byte length without
    loading full multi-GB weights into host RAM.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing model.safetensors: {p}")
    file_size = p.stat().st_size
    if file_size <= 8:
        raise ValueError(f"Truncated safetensors file ({file_size} bytes): {p}")
    with p.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        if header_len <= 2 or header_len > 100 * 1024 * 1024 or 8 + header_len > file_size:
            raise ValueError(f"Invalid safetensors header length {header_len} for file size {file_size}: {p}")
        header_raw = f.read(header_len)
    try:
        header = json.loads(header_raw.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Corrupt safetensors JSON header in {p}: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError(f"Safetensors header must be a JSON object: {p}")

    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    if not tensors:
        raise ValueError(f"Safetensors file contains zero tensors: {p}")

    spans = []
    total_numel = 0
    for name, info in tensors.items():
        if not isinstance(info, dict):
            raise ValueError(f"Invalid tensor entry for {name}")
        offsets = info.get("data_offsets")
        shape = info.get("shape")
        dtype = info.get("dtype")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or type(offsets[0]) is not int
            or type(offsets[1]) is not int
            or offsets[0] < 0
            or offsets[1] < offsets[0]
        ):
            raise ValueError(f"Invalid data_offsets for tensor {name}: {offsets}")
        if not isinstance(shape, list) or any(type(d) is not int or d < 0 for d in shape):
            raise ValueError(f"Invalid shape for tensor {name}: {shape}")
        if not isinstance(dtype, str) or not dtype:
            raise ValueError(f"Invalid dtype for tensor {name}: {dtype}")
        numel = 1
        for d in shape:
            numel *= d
        if numel > 0 and offsets[1] == offsets[0]:
            raise ValueError(f"Non-empty tensor {name} has zero byte length")
        total_numel += numel
        spans.append((offsets[0], offsets[1], name))

    spans.sort(key=lambda x: (x[0], x[1]))
    cursor = 0
    for start, end, name in spans:
        if start != cursor:
            raise ValueError(f"Non-contiguous safetensors byte layout at {name}: expected {cursor}, got {start}")
        cursor = end
    expected_file_size = 8 + header_len + cursor
    if file_size != expected_file_size:
        raise ValueError(
            f"Safetensors file size mismatch for {p}: actual={file_size}, expected={expected_file_size}"
        )
    return {
        "path": str(p),
        "file_size": file_size,
        "num_tensors": len(tensors),
        "total_numel": total_numel,
    }


def complete_and_verify_hf_files(export_dir: str | Path, ref_dir: str | Path) -> dict[str, Any]:
    """Ensure all required tokenizer, processor, and model config files are present and valid in
    `export_dir`, always syncing the 6 canonical files (`config.json`, `generation_config.json`,
    `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `processor_config.json`)
    from `ref_dir` so evaluation vLLM sees byte-identical templates/configs as online MOPD
    (matching `train_verl.py` lines 1142-1147).
    """
    dst = Path(export_dir)
    ref = Path(ref_dir)
    if not dst.is_dir():
        raise FileNotFoundError(f"Export directory does not exist: {dst}")
    if not ref.is_dir():
        raise FileNotFoundError(f"Reference HF directory does not exist: {ref}")

    copied = []
    always_sync = set(ALWAYS_SYNC_HF_FILES)
    candidate_files = list(dict.fromkeys([*ALWAYS_SYNC_HF_FILES, *CORE_HF_FILES, *PROCESSOR_ALT_FILES, *OPTIONAL_HF_FILES]))
    for fname in candidate_files:
        src_f = ref / fname
        dst_f = dst / fname
        if src_f.is_file() and (fname in always_sync or not dst_f.is_file() or dst_f.stat().st_size == 0):
            tmp_f = dst / f".{fname}.{os.getpid()}.tmp"
            shutil.copyfile(src_f, tmp_f)
            os.replace(tmp_f, dst_f)
            copied.append(fname)

    missing_core = [f for f in CORE_HF_FILES if not (dst / f).is_file() or (dst / f).stat().st_size <= 0]
    if missing_core:
        raise ValueError(f"Checkpoint export missing required HF files: {missing_core}")

    present_proc = [f for f in PROCESSOR_ALT_FILES if (dst / f).is_file() and (dst / f).stat().st_size > 0]
    if not present_proc:
        raise ValueError(
            f"Checkpoint export missing processor config (need at least one of {PROCESSOR_ALT_FILES})"
        )

    verified = {}
    for fname in candidate_files:
        p = dst / fname
        if not p.is_file():
            continue
        sz = p.stat().st_size
        if sz <= 0:
            raise ValueError(f"Empty HF config/tokenizer file in export: {p}")
        if fname.endswith(".json"):
            try:
                parsed = json.loads(p.read_text(encoding="utf-8"))
            except Exception as exc:
                raise ValueError(f"Invalid JSON in exported {p}: {exc}") from exc
            if not isinstance(parsed, dict) or not parsed:
                raise ValueError(f"Exported JSON file {p} must be a non-empty object")
        verified[fname] = {"size": sz, "sha256": sha256_file(p)}

    return {
        "export_dir": str(dst),
        "ref_dir": str(ref),
        "copied_from_ref": copied,
        "verified_files": verified,
        "num_verified_files": len(verified),
    }
