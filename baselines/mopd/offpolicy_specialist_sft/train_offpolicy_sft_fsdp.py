#!/usr/bin/env python3
"""Standalone FSDP2 trainer for the Offline Teacher-Trajectory Fine-Tuning Baseline
(`Teacher-rollout SFT` / `Off-Policy Finetune` / `RFT`).

Controlled single-variable parity & multi-node reliability guarantees:
1. Initializes strictly from shared Stage-1 Mixed SFT checkpoint pi_{theta_0} with a FRESH AdamW
   optimizer; freezes ViT (`.visual.` excluding `.visual.merger`) and trains Qwen3.5-9B LLM +
   `.visual.merger` under `MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32,
   cast_forward_inputs=False)`.
2. Enforces >=170 GB GPU VRAM rule (disables CPU activation offload on high-memory GPUs >= 170 GB)
   AND installs lossless `Qwen3_5MLP` sequence chunking (`> 32768` tokens) + `lm_head` chunked
   checkpointed cross-entropy (env `OFFPOLICY_SFT_CE_CHUNK`, default 2048) so 100-turn trajectories never OOM.
3. Multi-node & preemption-safe DCP checkpointing:
   - Node-local checks verify ONLY this node's own rank shards (`local_ranks`), while full
     `.metadata`-driven shard byte-range verification runs on shared `--mirror_dir` with
     visibility retries (`12 x 15s = 3 min`) and never hard-binds to current `world` size
     (supporting elastic world-size DCP resharding on resume while locking `global_batch`).
   - `checkpoint_mid` mirrors to `--mirror_dir/checkpoint_mid/step_XXXX_<nonce>` (never overwriting
     shared-filesystem paths in place), and rank 0 discovers + broadcasts the resume path over `cpu_pg`.
   - Any single-rank data/Gate-A error or rank-0 export error synchronizes across all ranks and
     aborts immediately without hanging 60 minutes in NCCL collectives.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid
from typing import Any

# Default-safe NCCL flags for multi-node containers without cross-node NVLink fabric channels
os.environ["NCCL_MNNVL_ENABLE"] = "0"
os.environ["NCCL_NVLS_ENABLE"] = "0"
os.environ["NCCL_CUMEM_ENABLE"] = "0"

from checkpoint_export_utils import (
    complete_and_verify_hf_files,
    compute_step_microbatch_scales,
    is_trainable_param_name,
    select_activation_offload_min_tokens,
    sha256_file,
    verify_dcp_directory,
    verify_safetensors_file,
    verify_trainable_parameter_freeze,
)

def _default_repo_root() -> Path:
    env_val = os.environ.get("REPO_ROOT")
    if env_val:
        return Path(env_val).resolve()
    return Path(__file__).resolve().parents[3]


LOSS_NORM_SET = ("episode_domain_balanced", "episode_equal", "token_mean")
IGNORE_INDEX = -100
DEFAULT_REPO_ROOT = _default_repo_root()


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model_path", required=True, help="Shared Stage-1 Mixed SFT checkpoint pi_{theta_0}")
    p.add_argument("--dataset_dir", required=True, help="Directory holding samples.jsonl + norm_meta.json")
    p.add_argument("--output_dir", required=True, help="Node-local fast scratch directory for local DCP/staging")
    p.add_argument("--mirror_dir", default=None, help="Durable shared-storage directory for mid-epoch and final checkpoints")
    p.add_argument("--ref_files", default=None, help="Reference HF dir for 6-file config/tokenizer/processor sync")
    p.add_argument("--loss_norm", choices=LOSS_NORM_SET, default="episode_domain_balanced",
                   help="Must match dataset norm_meta.json loss_norm")
    p.add_argument("--lr", type=float, default=1e-6, help="Peak/constant learning rate (default 1e-6 matching online MOPD)")
    p.add_argument("--lr_schedule", choices=("constant", "cosine"), default="constant",
                   help="constant (matches online MOPD train_verl.py) or cosine (matches Stage-1 SFT)")
    p.add_argument("--warmup_steps", type=int, default=0)
    p.add_argument("--min_lr_rate", type=float, default=0.1, help="Cosine final lr ratio when --lr_schedule=cosine")
    p.add_argument("--global_batch", type=int, default=128, help="Global batch size in turns/rows (default 128)")
    p.add_argument("--epochs", type=int, default=1, help="Number of passes over samples.jsonl (default 1)")
    p.add_argument("--max_steps", type=int, default=-1, help="Optional step cap for smoke/pilot runs (-1 = full)")
    p.add_argument("--gpus_per_node", type=int, default=4)
    p.add_argument("--dataloader_workers", type=int, default=4)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--save_steps", type=int, default=0, help="Periodic full export interval (0 = export at final step only)")
    p.add_argument("--save_every_step_mid", dest="save_every_step_mid", action="store_true", default=True,
                   help="Save resumable checkpoint_mid/step_XXXX after every optimizer step (default: True)")
    p.add_argument("--no_save_every_step_mid", dest="save_every_step_mid", action="store_false")
    p.add_argument("--auto_resume_mid", dest="auto_resume_mid", action="store_true", default=True,
                   help="Automatically resume from latest verified checkpoint_mid/step_XXXX if present")
    p.add_argument("--no_auto_resume_mid", dest="auto_resume_mid", action="store_false")
    p.add_argument("--resume", default=None, help="Explicit checkpoint directory containing dcp/ + trainer_state.json")
    p.add_argument("--drop_partial_last", action="store_true",
                   help="Drop trailing partial step only when 0 < (N_rows %% global_batch) < world")
    p.add_argument("--allow_synthetic_smoke", action="store_true",
                   help="Allow SYNTHETIC_SMOKE_ONLY or unverified-plan datasets for pipeline smoke tests")
    p.add_argument("--no_save", action="store_true")
    p.add_argument("--repo_root", type=Path, default=DEFAULT_REPO_ROOT)
    return p


def _prepare_messages_for_template(messages: list[dict[str, Any]], ep_root: str) -> tuple[list[dict[str, Any]], list[Any]]:
    from PIL import Image

    msgs = copy.deepcopy(messages)
    images = []
    for m in msgs:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                fn = tc.get("function") or {}
                a = fn.get("arguments")
                if isinstance(a, str):
                    try:
                        fn["arguments"] = json.loads(a)
                    except Exception:
                        fn["arguments"] = {}
            if m.get("content") is None:
                m["content"] = ""
        c = m.get("content")
        if isinstance(c, list):
            for it in c:
                if it.get("type") == "image_ref":
                    with Image.open(os.path.join(ep_root, it["path"])) as im:
                        images.append(im.convert("RGB"))
                    it.clear()
                    it["type"] = "image"
    return msgs, images


def _validate_resume_metadata(
    ckpt_dir: Path,
    *,
    expected_samples_sha: str,
    expected_global_batch: int,
    expected_epochs: int,
    expected_total_steps: int,
    expected_loss_norm: str,
) -> dict[str, Any]:
    ts_path = ckpt_dir / "trainer_state.json"
    if not ts_path.is_file():
        raise FileNotFoundError(f"Missing trainer_state.json in {ckpt_dir}")
    ts = json.loads(ts_path.read_text(encoding="utf-8"))
    if ts.get("samples_sha256") != expected_samples_sha:
        raise ValueError(
            f"Resume checkpoint {ckpt_dir} dataset sha256 mismatch: "
            f"ckpt={ts.get('samples_sha256')} vs current={expected_samples_sha}"
        )
    for key, exp in (
        ("global_batch", expected_global_batch),
        ("epochs", expected_epochs),
        ("total_steps", expected_total_steps),
        ("loss_norm", expected_loss_norm),
    ):
        if key in ts and ts[key] != exp:
            raise ValueError(f"Resume checkpoint {ckpt_dir} {key}={ts[key]!r} != current {exp!r}")
    verify_dcp_directory(ckpt_dir / "dcp", retries=2, retry_sleep_s=2.0)
    return ts


def _rank0_select_mid_checkpoint(
    mid_root: Path,
    *,
    expected_samples_sha: str,
    expected_global_batch: int,
    expected_epochs: int,
    expected_total_steps: int,
    expected_loss_norm: str,
) -> Path | None:
    if not mid_root.is_dir():
        return None
    # Directory names are either `step_0012` or `step_0012_<nonce>`; sort by step integer descending
    def _step_num(p: Path) -> int:
        parts = p.name.split("_")
        return int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else -1

    candidates = sorted(
        (p for p in mid_root.iterdir() if p.is_dir() and p.name.startswith("step_") and _step_num(p) >= 0),
        key=lambda p: (_step_num(p), p.name),
        reverse=True,
    )
    for cand in candidates:
        if not (cand / "COMPLETE").is_file() or not (cand / "trainer_state.json").is_file():
            continue
        # Note: dataset or hyperparam mismatches raise immediately rather than silently restarting from step 0!
        _validate_resume_metadata(
            cand,
            expected_samples_sha=expected_samples_sha,
            expected_global_batch=expected_global_batch,
            expected_epochs=expected_epochs,
            expected_total_steps=expected_total_steps,
            expected_loss_norm=expected_loss_norm,
        )
        return cand
    return None


def scheduled_steps(n_rows: int, global_batch: int, world: int, drop_partial_last: bool) -> int:
    """Optimizer steps for n_rows rows. A partial final step is trained unless --drop_partial_last is set
    and it has fewer rows than ranks (same rule as agenticroborl/trainer/sft/mopd/train_fsdp.py). The paper's
    run: 23,172 rows, global batch 128, 32 ranks, no flag -> 182 steps (the last step has 4 rows)."""
    total = math.ceil(n_rows / global_batch)
    if drop_partial_last and 0 < (n_rows % global_batch) < world and total > 1:
        total -= 1
    return total


def run_training(args: argparse.Namespace) -> None:
    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    import torch.distributed.distributed_c10d as _c10d
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_model_state_dict,
        get_state_dict,
        set_state_dict,
    )
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint as _ckpt
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from transformers.optimization import get_cosine_with_min_lr_schedule_with_warmup

    rl_dir = str((args.repo_root).resolve())
    if rl_dir not in sys.path:
        sys.path.insert(0, rl_dir)
    from agenticroborl.trainer.mopd.data import read_record

    if (Path(args.model_path) / "SYNTHETIC_SMOKE_ONLY.json").exists() and not args.allow_synthetic_smoke:
        raise ValueError(f"Refuse synthetic model_path without --allow_synthetic_smoke: {args.model_path}")

    dataset_dir = Path(args.dataset_dir).resolve()
    samples_path = dataset_dir / "samples.jsonl"
    meta_path = dataset_dir / "norm_meta.json"
    if not samples_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"Expected samples.jsonl and norm_meta.json inside {dataset_dir}")

    norm_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    actual_sha = sha256_file(samples_path)
    if norm_meta.get("samples_sha256") != actual_sha:
        raise ValueError(f"samples.jsonl sha256 mismatch: meta={norm_meta.get('samples_sha256')} actual={actual_sha}")
    if norm_meta.get("loss_norm") != args.loss_norm:
        raise ValueError(
            f"--loss_norm={args.loss_norm!r} disagrees with norm_meta.json loss_norm={norm_meta.get('loss_norm')!r}"
        )
    if not norm_meta.get("verified_plan_cells") and not args.allow_synthetic_smoke:
        raise ValueError(
            "Refuse dataset built without plan seed/task verification (norm_meta.verified_plan_cells is missing)"
        )
    if norm_meta.get("synthetic_smoke_only") and not args.allow_synthetic_smoke:
        raise ValueError("Refuse synthetic smoke dataset without --allow_synthetic_smoke")

    out_root = Path(args.output_dir).resolve()
    mirror_root = Path(args.mirror_dir).resolve() if args.mirror_dir else None
    if out_root == mirror_root:
        raise ValueError("--output_dir must be a node-local scratch directory distinct from --mirror_dir")
    if not args.no_save:
        if (out_root / "final" / "COMPLETE").is_file():
            raise FileExistsError(f"Refuse to overwrite completed run in {out_root / 'final'}")
        if mirror_root and (mirror_root / "final" / "COMPLETE").is_file():
            raise FileExistsError(f"Refuse to overwrite completed shared-mirror run in {mirror_root / 'final'}")

    base_rows = [json.loads(line) for line in samples_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not base_rows:
        raise ValueError(f"Empty samples.jsonl: {samples_path}")

    schedule_rows: list[dict[str, Any]] = []
    for ep_idx in range(args.epochs):
        if ep_idx == 0:
            schedule_rows.extend(base_rows)
        else:
            import random
            epoch_copy = list(base_rows)
            random.Random(int(norm_meta.get("shuffle_seed", 3407)) + ep_idx).shuffle(epoch_copy)
            schedule_rows.extend(epoch_copy)

    dist.init_process_group("nccl", timeout=timedelta(minutes=60))
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)

    G = args.gpus_per_node
    if world % G != 0 or args.global_batch % world != 0:
        raise ValueError(
            f"Require world ({world}) divisible by gpus_per_node ({G}) and global_batch ({args.global_batch}) divisible by world"
        )
    nodes, gas = world // G, args.global_batch // world
    node_idx = rank // G
    node_local_ranks = [node_idx * G + i for i in range(G)]
    if nodes > 1 and not args.no_save and mirror_root is None:
        raise ValueError("Multi-node training (nodes > 1) with saving enabled requires --mirror_dir on shared storage")

    n_sched = len(schedule_rows)
    total_steps = scheduled_steps(n_sched, args.global_batch, world, args.drop_partial_last)
    last_step = total_steps if args.max_steps < 0 else min(args.max_steps, total_steps)
    if last_step < 1:
        raise ValueError("Training schedule has 0 steps")

    nccl_timeout_s = int(os.environ.get("OFFPOLICY_SFT_NCCL_TIMEOUT_S", "180"))
    _c10d.default_pg_nccl_timeout = timedelta(seconds=nccl_timeout_s)
    mesh = init_device_mesh("cuda", (nodes, G), mesh_dim_names=("replicate", "shard"))
    cpu_pg = dist.new_group(backend="gloo", timeout=timedelta(minutes=60))
    log0 = lambda *a: print(*a, flush=True) if rank == 0 else None

    nonce_holder = [uuid.uuid4().hex[:8] if rank == 0 else ""]
    dist.broadcast_object_list(nonce_holder, src=0, group=cpu_pg)
    run_nonce = nonce_holder[0]

    _gpu_gb = torch.cuda.get_device_properties(local).total_memory / (1024 ** 3)
    offload_min_tokens = select_activation_offload_min_tokens(
        _gpu_gb, os.environ.get("OFFPOLICY_SFT_OFFLOAD_MIN_TOKENS")
    )
    ce_chunk = int(os.environ.get("OFFPOLICY_SFT_CE_CHUNK", "2048"))
    log0(
        f"[offpolicy-sft] nonce={run_nonce} rows_per_epoch={len(base_rows)} epochs={args.epochs} total_rows={n_sched} "
        f"world={world} nodes={nodes} gas={gas} total_steps={total_steps} last_step={last_step} "
        f"loss_norm={args.loss_norm} lr={args.lr:g} schedule={args.lr_schedule} "
        f"gpu_gb={_gpu_gb:.1f} offload_min_tokens={offload_min_tokens} ce_chunk={ce_chunk}"
    )

    processor = AutoProcessor.from_pretrained(args.model_path)

    class OffPolicyRolloutDataset(torch.utils.data.Dataset):
        def __init__(self, rows: list[dict[str, Any]]):
            self.rows = rows
            self._img_pad = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            r = self.rows[idx]
            sample_key = f"{r.get('data_source')}:{r.get('episode')}:{r.get('turn_file')}"
            try:
                rec = read_record(r)
                ep_dir = r["episode_dir"]
                msgs, images = _prepare_messages_for_template(rec["messages"], ep_dir)
                tools = (rec.get("request") or {}).get("tools")
                prefix = processor.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=False)
                raw_p = processor.tokenizer.encode(prefix, add_special_tokens=False)
                if [t for t in raw_p if t != self._img_pad] != [t for t in rec["prompt_token_ids"] if t != self._img_pad]:
                    for m in msgs:
                        c = m.get("content")
                        if isinstance(c, list):
                            imgs = [
                                "<|vision_start|><|image_pad|><|vision_end|>"
                                for it in c if it.get("type") in ("image", "image_ref")
                            ]
                            txts = [str(it.get("text", "")) for it in c if it.get("type") not in ("image", "image_ref")]
                            tp = "\n".join(txts)
                            m["content"] = "\n".join(imgs + ([tp] if tp else [])) if imgs else tp
                    prefix = processor.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=False)

                enc = processor(text=[prefix], images=images if images else None, return_tensors="pt")
                p_ids = enc["input_ids"][0]
                if p_ids.tolist() != rec["prompt_token_ids"]:
                    raise RuntimeError(
                        f"Gate A prompt token mismatch on {sample_key} "
                        f"(rendered={p_ids.numel()} vs recorded={len(rec['prompt_token_ids'])})"
                    )
                o_ids = torch.tensor(rec["output_token_ids"], dtype=p_ids.dtype)
                if o_ids.numel() != int(r["output_tokens"]):
                    raise RuntimeError(
                        f"Output token length mismatch on {sample_key}: "
                        f"recorded={o_ids.numel()} vs row={r['output_tokens']}"
                    )
                input_ids = torch.cat([p_ids, o_ids])
                labels = torch.cat([torch.full_like(p_ids, IGNORE_INDEX), o_ids])
                out: dict[str, Any] = {
                    "input_ids": input_ids,
                    "labels": labels,
                    "attention_mask": torch.ones_like(input_ids),
                    "sample_key": sample_key,
                    "n_output": int(o_ids.numel()),
                    "error": None,
                }
                if images:
                    out["pixel_values"] = enc["pixel_values"]
                    out["image_grid_thw"] = enc["image_grid_thw"]
                    if "mm_token_type_ids" in enc:
                        mm = enc["mm_token_type_ids"][0]
                        out["mm_token_type_ids"] = torch.cat([mm, torch.zeros_like(o_ids)])
                return out
            except Exception as exc:
                return {"sample_key": sample_key, "n_output": 0, "error": f"{type(exc).__name__}: {exc}"}

    def collate_single(batch: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, str, int, str | None]:
        assert len(batch) == 1
        b = batch[0]
        if b.get("error"):
            return None, b["sample_key"], 0, str(b["error"])
        model_inputs: dict[str, Any] = {
            "input_ids": b["input_ids"][None],
            "labels": b["labels"][None],
            "attention_mask": b["attention_mask"][None],
        }
        if "pixel_values" in b:
            model_inputs["pixel_values"] = b["pixel_values"]
            model_inputs["image_grid_thw"] = b["image_grid_thw"]
            if "mm_token_type_ids" in b:
                model_inputs["mm_token_type_ids"] = b["mm_token_type_ids"][None]
        return model_inputs, b["sample_key"], b["n_output"], None

    # Load model from shared pi_{theta_0} in fp32 master precision with ViT frozen, LLM + merger trained
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path, dtype=torch.float32, attn_implementation="sdpa"
    )
    model.config.use_cache = False
    gen_cfg = model.generation_config

    all_param_names = [n for n, _ in model.named_parameters()]
    verify_trainable_parameter_freeze(all_param_names)
    for n, prm in model.named_parameters():
        prm.requires_grad_(is_trainable_param_name(n))

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Lossless Qwen3_5MLP sequence chunking (>32768 tokens) matching train_verl.py L609-618:
    # prevents transient gate/up intermediate activation spikes on 100-turn trajectories when
    # CPU activation offload is disabled on >=170 GB GPUs.
    for _m in model.modules():
        if _m.__class__.__name__ == "Qwen3_5MLP":
            _orig_mlp_fwd = _m.forward

            def _make_chunked_mlp(_f: Any = _orig_mlp_fwd) -> Any:
                def _wrapped_mlp(x: Any, *a: Any, **k: Any) -> Any:
                    if torch.is_tensor(x) and x.ndim == 3 and x.shape[1] > 32768:
                        return torch.cat([_f(x[:, i:i + 32768], *a, **k) for i in range(0, x.shape[1], 32768)], dim=1)
                    return _f(x, *a, **k)
                return _wrapped_mlp

            _m.forward = _make_chunked_mlp()

    model.to("cuda")
    mp = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
        cast_forward_inputs=False,
    )
    for mod in model.modules():
        if type(mod).__name__ in ("Qwen3_5DecoderLayer", "Qwen3_5VisionBlock"):
            fully_shard(mod, mesh=mesh, mp_policy=mp)
    fully_shard(model, mesh=mesh, mp_policy=mp)

    trainable = [(n, prm) for n, prm in model.named_parameters() if prm.requires_grad]
    log0(f"[offpolicy-sft] trainable params: {sum(p.numel() for _, p in trainable) / 1e9:.3f}B")

    opt = torch.optim.AdamW(
        [p for _, p in trainable],
        lr=args.lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
    )
    if args.lr_schedule == "cosine":
        sched = get_cosine_with_min_lr_schedule_with_warmup(
            opt,
            num_warmup_steps=args.warmup_steps,
            num_training_steps=total_steps,
            min_lr_rate=args.min_lr_rate,
        )
    else:
        def _const_warmup_lambda(current_step: int) -> float:
            if args.warmup_steps > 0 and current_step < args.warmup_steps:
                return float(current_step + 1) / float(max(1, args.warmup_steps))
            return 1.0
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_const_warmup_lambda)

    # Dummy image pre-hook for text-only turns so FSDP2 all-gather order matches across all ranks
    from PIL import Image as _Image
    _dummy_enc = processor(
        text=["<|vision_start|><|image_pad|><|vision_end|>"],
        images=[_Image.new("RGB", (64, 64), (0, 0, 0))],
        return_tensors="pt",
    )

    def _flat_tensors(x: Any) -> list[torch.Tensor]:
        if torch.is_tensor(x):
            return [x]
        if isinstance(x, (list, tuple)):
            return [t for y in x for t in _flat_tensors(y)]
        if isinstance(x, dict):
            return [t for y in x.values() for t in _flat_tensors(y)]
        return []

    def _text_only_pre_hook(module: Any, a: Any, kw: dict[str, Any]) -> Any:
        if kw.get("pixel_values") is None and kw.get("inputs_embeds") is None and kw.get("input_ids") is not None:
            emb = module.get_input_embeddings()(kw["input_ids"])
            feats = module.get_image_features(
                _dummy_enc["pixel_values"].to(emb.device, torch.bfloat16),
                _dummy_enc["image_grid_thw"].to(emb.device),
            )
            z = sum(t.float().sum() for t in _flat_tensors(feats)) * 0.0
            kw["inputs_embeds"] = emb + z.to(emb.dtype)
            kw["input_ids"] = None
            seq_len = emb.shape[1]
            kw["position_ids"] = torch.arange(seq_len, device=emb.device).view(1, 1, -1).expand(3, 1, -1)
            return a, kw
        return None

    model.model.register_forward_pre_hook(_text_only_pre_hook, with_kwargs=True)

    # Chunked + checkpointed LM head cross-entropy
    _ce_box: dict[str, Any] = {"y": None, "loss": None}
    _head = model.lm_head
    _orig_head_forward = _head.forward

    def _ce_chunk_fn(h: torch.Tensor, w: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(F.linear(h, w).float(), y, reduction="sum")

    def _head_ce(h: torch.Tensor) -> torch.Tensor:
        y = _ce_box["y"]
        if y is None:
            return _orig_head_forward(h)
        assert h.shape[0] == 1 and h.shape[1] == y.numel() and _head.bias is None, (h.shape, y.shape)
        tot = h.new_zeros((), dtype=torch.float32)
        for s in range(0, y.numel(), ce_chunk):
            tot = tot + _ckpt(_ce_chunk_fn, h[0, s:s + ce_chunk], _head.weight, y[s:s + ce_chunk], use_reentrant=False)
        _ce_box["loss"] = tot
        return h.new_zeros((1, 1, 1))

    _head.forward = _head_ce

    # Rank-0 coordinated resume selection + broadcast over cpu_pg (never per-rank local filesystem scan!)
    local_mid_root = out_root / "checkpoint_mid"
    shared_mid_root = (mirror_root / "checkpoint_mid") if mirror_root is not None else local_mid_root

    resume_payload: list[Any] = [None, None]  # [resume_path_str | None, error_str | None]
    if rank == 0:
        try:
            chosen_dir: Path | None = None
            if args.resume:
                chosen_dir = Path(args.resume).resolve()
                _validate_resume_metadata(
                    chosen_dir,
                    expected_samples_sha=actual_sha,
                    expected_global_batch=args.global_batch,
                    expected_epochs=args.epochs,
                    expected_total_steps=total_steps,
                    expected_loss_norm=args.loss_norm,
                )
            elif args.auto_resume_mid and (mirror_root is not None or nodes == 1):
                chosen_dir = _rank0_select_mid_checkpoint(
                    shared_mid_root,
                    expected_samples_sha=actual_sha,
                    expected_global_batch=args.global_batch,
                    expected_epochs=args.epochs,
                    expected_total_steps=total_steps,
                    expected_loss_norm=args.loss_norm,
                )
            resume_payload = [str(chosen_dir) if chosen_dir is not None else None, None]
        except Exception as exc:
            resume_payload = [None, f"{type(exc).__name__}: {exc}"]

    dist.broadcast_object_list(resume_payload, src=0, group=cpu_pg)
    if resume_payload[1] is not None:
        log0(f"[offpolicy-sft] ABORT on resume validation error: {resume_payload[1]}")
        os._exit(15)

    start_step = 0
    history: list[dict[str, Any]] = []
    if resume_payload[0] is not None:
        resume_dir = Path(resume_payload[0])
        sd_m, sd_o = get_state_dict(model, opt)
        state = {"model": sd_m, "optim": sd_o}
        dcp.load(state, checkpoint_id=str(resume_dir / "dcp"), process_group=cpu_pg)
        set_state_dict(model, opt, model_state_dict=state["model"], optim_state_dict=state["optim"])
        del sd_m, sd_o, state
        ts = json.loads((resume_dir / "trainer_state.json").read_text(encoding="utf-8"))
        start_step = int(ts["global_step"])
        history = list(ts.get("log_history") or [])
        for _ in range(start_step):
            sched.step()
        log0(f"[offpolicy-sft] resumed from {resume_dir} at step {start_step}/{last_step}")
        dist.barrier()

    ds = OffPolicyRolloutDataset(schedule_rows)

    class RankStepSampler(torch.utils.data.Sampler[int]):
        def __iter__(self):
            for s in range(start_step + 1, last_step + 1):
                for k in range(gas):
                    idx = (s - 1) * args.global_batch + rank + k * world
                    if idx < n_sched:
                        yield idx

        def __len__(self) -> int:
            return sum(
                1
                for s in range(start_step + 1, last_step + 1)
                for k in range(gas)
                if (s - 1) * args.global_batch + rank + k * world < n_sched
            )

    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=1,
        sampler=RankStepSampler(),
        collate_fn=collate_single,
        num_workers=args.dataloader_workers,
        pin_memory=True,
        prefetch_factor=2 if args.dataloader_workers > 0 else None,
        persistent_workers=bool(args.dataloader_workers > 0),
    )
    loader_iter = iter(loader)

    def _broadcast_abort_if_rank0_error(err_msg: str | None, exit_code: int = 14) -> None:
        box = [err_msg if rank == 0 else None]
        dist.broadcast_object_list(box, src=0, group=cpu_pg)
        if box[0] is not None:
            log0(f"[offpolicy-sft] ABORT during checkpoint verification: {box[0]}")
            os._exit(exit_code)

    def save_mid_checkpoint(step: int) -> None:
        t0 = time.time()
        local_step_dir = local_mid_root / f"step_{step:04d}_{run_nonce}"
        if local == 0:
            shutil.rmtree(local_step_dir, ignore_errors=True)
            (local_step_dir / "dcp").mkdir(parents=True, exist_ok=True)
        dist.barrier()

        sd_m, sd_o = get_state_dict(model, opt)
        dcp.save({"model": sd_m, "optim": sd_o}, checkpoint_id=str(local_step_dir / "dcp"), process_group=cpu_pg)
        del sd_m, sd_o
        dist.barrier()

        # Verify ONLY this node's local rank shards on local disk
        local_err: str | None = None
        if local == 0:
            try:
                verify_dcp_directory(local_step_dir / "dcp", local_ranks=node_local_ranks)
            except Exception as exc:
                local_err = f"node {node_idx}: {type(exc).__name__}: {exc}"
        err_flag = torch.tensor([1 if local_err else 0], device="cuda", dtype=torch.int32)
        dist.all_reduce(err_flag, op=dist.ReduceOp.MAX)
        if int(err_flag.item()) > 0:
            if local_err:
                print(f"[offpolicy-sft] local mid DCP error: {local_err}", flush=True)
            os._exit(14)

        ts_obj = {
            "global_step": step,
            "total_steps": total_steps,
            "global_batch": args.global_batch,
            "epochs": args.epochs,
            "samples_sha256": actual_sha,
            "loss_norm": args.loss_norm,
            "world_at_save": world,
            "log_history": history,
        }

        if mirror_root is not None:
            mirror_mid_dir = mirror_root / "checkpoint_mid"
            mirror_tmp_dir = mirror_mid_dir / f".tmp_step_{step:04d}_{run_nonce}"
            mirror_final_dir = mirror_mid_dir / f"step_{step:04d}_{run_nonce}"
            if rank == 0:
                (mirror_tmp_dir / "dcp").mkdir(parents=True, exist_ok=True)
            dist.barrier()
            if local == 0:
                for fn in os.listdir(local_step_dir / "dcp"):
                    subprocess.run(["cp", str(local_step_dir / "dcp" / fn), str(mirror_tmp_dir / "dcp" / fn)], check=True)
            dist.barrier()

            r0_err: str | None = None
            if rank == 0:
                try:
                    # 12 x 15s = 3 min tolerance for shared-filesystem cross-node visibility delay
                    n_dcp = verify_dcp_directory(mirror_tmp_dir / "dcp", retries=12, retry_sleep_s=15.0)
                    (mirror_tmp_dir / "trainer_state.json").write_text(json.dumps(ts_obj, indent=1) + "\n", encoding="utf-8")
                    (mirror_tmp_dir / "COMPLETE").write_text(f"step {step} dcp_files {n_dcp}\n", encoding="utf-8")
                    os.replace(mirror_tmp_dir, mirror_final_dir)
                    # Prune older verified shared-mirror mid checkpoints (keep latest 2)
                    done_mids = sorted(
                        (
                            p for p in mirror_mid_dir.iterdir()
                            if p.is_dir() and p.name.startswith("step_") and (p / "COMPLETE").is_file()
                        ),
                        key=lambda p: (int(p.name.split("_")[1]), p.name),
                    )
                    for old_d in done_mids[:-2]:
                        shutil.rmtree(old_d, ignore_errors=True)
                    log0(f"[offpolicy-sft] mirrored mid checkpoint {mirror_final_dir.name} -> shared-mirror ({time.time() - t0:.1f}s)")
                except Exception as exc:
                    r0_err = f"{type(exc).__name__}: {exc}"
            _broadcast_abort_if_rank0_error(r0_err)
            if local == 0:
                shutil.rmtree(local_step_dir, ignore_errors=True)
        else:
            r0_err = None
            if rank == 0:
                try:
                    n_dcp = verify_dcp_directory(local_step_dir / "dcp", retries=1)
                    (local_step_dir / "trainer_state.json").write_text(json.dumps(ts_obj, indent=1) + "\n", encoding="utf-8")
                    (local_step_dir / "COMPLETE").write_text(f"step {step} dcp_files {n_dcp}\n", encoding="utf-8")
                    done_mids = sorted(
                        (
                            p for p in local_mid_root.iterdir()
                            if p.is_dir() and p.name.startswith("step_") and (p / "COMPLETE").is_file()
                        ),
                        key=lambda p: (int(p.name.split("_")[1]), p.name),
                    )
                    for old_d in done_mids[:-2]:
                        shutil.rmtree(old_d, ignore_errors=True)
                    log0(f"[offpolicy-sft] saved local mid checkpoint {local_step_dir.name} ({time.time() - t0:.1f}s)")
                except Exception as exc:
                    r0_err = f"{type(exc).__name__}: {exc}"
            _broadcast_abort_if_rank0_error(r0_err)
        dist.barrier()

    def export_evaluation_checkpoint(step: int, is_final: bool = False) -> None:
        t0 = time.time()
        sub_name = "final" if is_final else f"checkpoint-{step}"
        local_ckpt_dir = out_root / f"{sub_name}_{run_nonce}" if mirror_root is not None else (out_root / sub_name)
        if local == 0:
            if (local_ckpt_dir / "COMPLETE").is_file():
                raise FileExistsError(f"Refuse to overwrite committed checkpoint {local_ckpt_dir}")
            shutil.rmtree(local_ckpt_dir, ignore_errors=True)
            (local_ckpt_dir / "dcp").mkdir(parents=True, exist_ok=True)
        dist.barrier()

        sd_m, sd_o = get_state_dict(model, opt)
        dcp.save({"model": sd_m, "optim": sd_o}, checkpoint_id=str(local_ckpt_dir / "dcp"), process_group=cpu_pg)
        del sd_m, sd_o
        full_sd = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))

        # Check node-local DCP shards on every node first
        local_err: str | None = None
        if local == 0:
            try:
                verify_dcp_directory(local_ckpt_dir / "dcp", local_ranks=node_local_ranks)
            except Exception as exc:
                local_err = f"node {node_idx}: {type(exc).__name__}: {exc}"
        err_flag = torch.tensor([1 if local_err else 0], device="cuda", dtype=torch.int32)
        dist.all_reduce(err_flag, op=dist.ReduceOp.MAX)
        if int(err_flag.item()) > 0:
            if local_err:
                print(f"[offpolicy-sft] local export DCP error: {local_err}", flush=True)
            os._exit(14)

        ref_dir = Path(args.ref_files or args.model_path).resolve()
        r0_err: str | None = None
        if rank == 0:
            try:
                from safetensors.torch import save_file

                tmp_stage = Path(f"/tmp/offpolicy_sft_export_{os.getpid()}_{step}")
                shutil.rmtree(tmp_stage, ignore_errors=True)
                tmp_stage.mkdir(parents=True, exist_ok=True)
                try:
                    bf16_sd = {k: v.to(torch.bfloat16).contiguous() for k, v in full_sd.items()}
                    save_file(bf16_sd, str(tmp_stage / "model.safetensors"), metadata={"format": "pt"})
                    del bf16_sd
                    processor.save_pretrained(str(tmp_stage))
                    gen_cfg.save_pretrained(str(tmp_stage))
                    for fn in os.listdir(tmp_stage):
                        src_f = tmp_stage / fn
                        if src_f.is_file():
                            shutil.copyfile(src_f, local_ckpt_dir / fn)
                finally:
                    shutil.rmtree(tmp_stage, ignore_errors=True)

                hf_report = complete_and_verify_hf_files(local_ckpt_dir, ref_dir)
                st_report = verify_safetensors_file(local_ckpt_dir / "model.safetensors")

                run_summary = {
                    "global_step": step,
                    "total_steps": total_steps,
                    "is_final": is_final,
                    "run_nonce": run_nonce,
                    "initial_checkpoint": args.model_path,
                    "dataset_dir": str(dataset_dir),
                    "samples_sha256": actual_sha,
                    "filter_mode": norm_meta.get("filter_mode"),
                    "loss_norm": args.loss_norm,
                    "lr": args.lr,
                    "lr_schedule": args.lr_schedule,
                    "global_batch": args.global_batch,
                    "epochs": args.epochs,
                    "world_at_save": world,
                    "safetensors_verification": st_report,
                    "hf_files_verification": hf_report,
                    "log_history": history,
                }
                (local_ckpt_dir / "trainer_state.json").write_text(json.dumps(run_summary, indent=1) + "\n", encoding="utf-8")
                if norm_meta.get("synthetic_smoke_only") or (Path(args.model_path) / "SYNTHETIC_SMOKE_ONLY.json").exists():
                    (local_ckpt_dir / "SYNTHETIC_SMOKE_ONLY.json").write_text(
                        json.dumps({"purpose": "pipeline smoke check only; never evaluate or deploy"}) + "\n",
                        encoding="utf-8",
                    )
                if mirror_root is None:
                    n_dcp_local = verify_dcp_directory(local_ckpt_dir / "dcp", retries=1)
                    (local_ckpt_dir / "COMPLETE").write_text(f"step {step} dcp_files {n_dcp_local}\n", encoding="utf-8")
            except Exception as exc:
                r0_err = f"{type(exc).__name__}: {exc}"

        del full_sd
        _broadcast_abort_if_rank0_error(r0_err)
        dist.barrier()

        if mirror_root is not None:
            mirror_final_dst = mirror_root / sub_name
            if rank == 0 and (mirror_final_dst / "COMPLETE").is_file():
                mirror_final_dst = mirror_root / f"{sub_name}_{run_nonce}"
            dst_holder = [str(mirror_final_dst) if rank == 0 else ""]
            dist.broadcast_object_list(dst_holder, src=0, group=cpu_pg)
            mirror_final_dst = Path(dst_holder[0])
            mirror_tmp_dst = mirror_root / f".tmp_{mirror_final_dst.name}_{run_nonce}"

            if rank == 0:
                (mirror_tmp_dst / "dcp").mkdir(parents=True, exist_ok=True)
            dist.barrier()
            if local == 0:
                for fn in os.listdir(local_ckpt_dir / "dcp"):
                    subprocess.run(["cp", str(local_ckpt_dir / "dcp" / fn), str(mirror_tmp_dst / "dcp" / fn)], check=True)
            if rank == 0:
                for fn in os.listdir(local_ckpt_dir):
                    if fn not in ("dcp", "COMPLETE"):
                        subprocess.run(["cp", "-r", str(local_ckpt_dir / fn), str(mirror_tmp_dst / fn)], check=True)
            dist.barrier()

            mirror_err: str | None = None
            if rank == 0:
                try:
                    n_mirror_dcp = verify_dcp_directory(mirror_tmp_dst / "dcp", retries=12, retry_sleep_s=15.0)
                    verify_safetensors_file(mirror_tmp_dst / "model.safetensors")
                    complete_and_verify_hf_files(mirror_tmp_dst, ref_dir)
                    (mirror_tmp_dst / "COMPLETE").write_text(f"step {step} dcp_files {n_mirror_dcp}\n", encoding="utf-8")
                    os.replace(mirror_tmp_dst, mirror_final_dst)
                    log0(f"[offpolicy-sft] exported verified shared-mirror checkpoint {mirror_final_dst} ({time.time() - t0:.1f}s)")
                except Exception as exc:
                    mirror_err = f"{type(exc).__name__}: {exc}"
            _broadcast_abort_if_rank0_error(mirror_err)
            if local == 0:
                shutil.rmtree(local_ckpt_dir, ignore_errors=True)
            dist.barrier()
        else:
            log0(f"[offpolicy-sft] exported verified local checkpoint {local_ckpt_dir} ({time.time() - t0:.1f}s)")
            dist.barrier()

    model.train()
    slow_since_save = False
    for step in range(start_step + 1, last_step + 1):
        t0 = time.time()
        rank_indices = [
            ((step - 1) * args.global_batch + rank + k * world)
            if ((step - 1) * args.global_batch + rank + k * world) < n_sched
            else -1
            for k in range(gas)
        ]
        n_real_local = sum(1 for idx in rank_indices if idx >= 0)
        micro_batches = [next(loader_iter) for _ in range(n_real_local)]
        if not micro_batches:
            micro_batches = [collate_single([ds[rank % len(ds)]])]
        while len(micro_batches) < gas:
            micro_batches.append(micro_batches[0])

        # Synchronized cross-rank data/Gate-A error check BEFORE entering collective forward/backward
        data_errors = [f"{skey}: {err}" for (_b, skey, _ntok, err) in micro_batches if err is not None]
        err_tensor = torch.tensor([1 if data_errors else 0], device="cuda", dtype=torch.int32)
        dist.all_reduce(err_tensor, op=dist.ReduceOp.MAX)
        if int(err_tensor.item()) > 0:
            if data_errors:
                print(f"[offpolicy-sft] rank {rank} data/Gate-A error at step {step}: {data_errors[:3]}", flush=True)
            os._exit(12)

        all_step_indices = [
            ((step - 1) * args.global_batch + r + k * world)
            if ((step - 1) * args.global_batch + r + k * world) < n_sched
            else -1
            for k in range(gas)
            for r in range(world)
        ]
        scale_info = compute_step_microbatch_scales(
            schedule_rows,
            all_step_indices,
            args.global_batch,
            args.loss_norm,
            num_epochs=args.epochs,
        )
        rank_scales = [
            scale_info["scales"][k * world + rank]
            for k in range(gas)
        ]

        loss_numer = torch.zeros((), device="cuda", dtype=torch.float64)
        weight_denom = torch.zeros((), device="cuda", dtype=torch.float64)

        for k in range(gas):
            model.set_requires_all_reduce(k == gas - 1)
            b_cpu, _skey, n_out_tok, _err = micro_batches[k]
            assert b_cpu is not None
            b_gpu = {kk: (vv.cuda(non_blocking=True) if torch.is_tensor(vv) else vv) for kk, vv in b_cpu.items()}
            labels = b_gpu.pop("labels")
            sl = labels[:, 1:]
            mask = sl != IGNORE_INDEX
            keep = torch.nonzero(mask[0]).view(-1)
            y = sl[0][mask[0]]
            _ce_box["y"] = y
            use_offload = offload_min_tokens > 0 and b_gpu["input_ids"].shape[1] >= offload_min_tokens
            with (torch.autograd.graph.save_on_cpu(pin_memory=True) if use_offload else contextlib.nullcontext()):
                model(**b_gpu, logits_to_keep=keep, use_cache=False)
            ce_sum = _ce_box["loss"]
            _ce_box["y"] = _ce_box["loss"] = None

            s_k = rank_scales[k]
            (ce_sum * (s_k * world)).backward()
            if rank_indices[k] >= 0:
                loss_numer += ce_sum.detach().double() * s_k
                weight_denom += float(n_out_tok) * s_k

        dist.all_reduce(loss_numer)
        dist.all_reduce(weight_denom)

        gn_raw = torch.nn.utils.clip_grad_norm_([p for _, p in trainable], args.max_grad_norm)
        gn = float(gn_raw.full_tensor() if hasattr(gn_raw, "full_tensor") else gn_raw)
        step_obj = float(loss_numer.item())
        norm_ce = float((loss_numer / torch.clamp(weight_denom, min=1e-12)).item())

        if not (math.isfinite(step_obj) and math.isfinite(norm_ce) and math.isfinite(gn)):
            print(
                f"[offpolicy-sft] rank {rank}: non-finite step {step} (obj={step_obj}, ce={norm_ce}, grad={gn}); aborting",
                flush=True,
            )
            os._exit(13)

        lr_now = float(sched.get_last_lr()[0])
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)

        dt = time.time() - t0
        if dt > nccl_timeout_s - 5:
            slow_since_save = True

        peak_local_t = torch.tensor([torch.cuda.max_memory_allocated() / (1024 ** 3)], device="cuda", dtype=torch.float64)
        dist.all_reduce(peak_local_t, op=dist.ReduceOp.MAX)
        peak_gb_max = float(peak_local_t.item())
        torch.cuda.reset_peak_memory_stats()

        rec = {
            "step": step,
            "total_steps": total_steps,
            "step_objective": round(step_obj, 6),
            "weighted_token_ce": round(norm_ce, 6),
            "grad_norm": round(gn, 4),
            "lr": lr_now,
            "step_s": round(dt, 2),
            "peak_mem_gb_max": round(peak_gb_max, 2),
        }
        history.append(rec)
        log0("[offpolicy-sft] " + json.dumps(rec))

        if not args.no_save:
            need_mid = args.save_every_step_mid and step < last_step
            need_periodic = args.save_steps > 0 and (step % args.save_steps == 0) and step < last_step
            need_final = step == last_step
            if need_mid or need_periodic or need_final:
                if slow_since_save:
                    log0(
                        f"[offpolicy-sft] step since last save took >{nccl_timeout_s - 5}s; "
                        f"waiting {nccl_timeout_s + 60}s before saving step {step} to guard against timed-out collectives"
                    )
                    time.sleep(nccl_timeout_s + 60)
                    slow_since_save = False
                if need_mid:
                    save_mid_checkpoint(step)
                if need_periodic:
                    export_evaluation_checkpoint(step, is_final=False)
                if need_final:
                    export_evaluation_checkpoint(step, is_final=True)
                    if local == 0 and local_mid_root.is_dir():
                        shutil.rmtree(local_mid_root, ignore_errors=True)
                    if rank == 0 and mirror_root is not None and (mirror_root / "checkpoint_mid").is_dir():
                        shutil.rmtree(mirror_root / "checkpoint_mid", ignore_errors=True)

    dist.barrier()
    dist.destroy_process_group()


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
