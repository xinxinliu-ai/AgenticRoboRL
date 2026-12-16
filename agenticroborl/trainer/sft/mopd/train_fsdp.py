#!/usr/bin/env python3
"""Multi-node FSDP2 SFT trainer for Stage-1 RoboCasa SFT and dual-domain Mixed SFT (LIBERO-PRO + RoboCasa).

Hybrid sharding: the model is sharded over ``--gpus_per_node`` GPUs within each node and
replicated across nodes. Inside an optimizer step, every micro-batch reduce-scatters its
gradient inside the node only, and nodes all-reduce once after the last micro-batch
(``set_requires_all_reduce``).

Key features over ``agenticroborl/trainer/sft/rpent/train_fsdp.py``:
  - Chunked checkpointed cross-entropy in ``lm_head`` (``--ce_chunk`` / ``SFT_CE_CHUNK``)
    to avoid materializing full ``[n_sup, vocab]`` logits on long multi-turn trajectories.
  - Optional pinned-CPU activation offload (``--offload_min_tokens`` /
    ``SFT_OFFLOAD_MIN_TOKENS``) via ``torch.autograd.graph.save_on_cpu(pin_memory=True)``
    so long trajectories (~124k tokens) fit on 80 GB GPUs.
  - Multi-epoch continuation via ``--init_dcp`` (loads FP32 weights + Adam moments from a
    finished DCP checkpoint while starting a fresh cosine schedule from step 0 with
    configurable ``--min_lr_rate``).
  - ``--drop_partial_last`` option for partial final steps with fewer samples than ranks,
    plus safe weight-0 stand-in padding when ``n_real == 0``.
  - Non-finite loss/gradient abort guard before ``opt.step()``, configurable NCCL timeout,
    and DCP shard completeness verification before writing ``COMPLETE`` to ``--mirror_dir``.

Training definition:
  micro-batch 1 per GPU, global batch 64 (``gas = global_batch // world``), fixed
  pre-shuffled index read in order (step ``s`` = rows ``[(s-1)*B, s*B)``), AdamW
  (lr 1e-5, betas 0.9/0.999, eps 1e-8, wd 0), 10 warmup steps, cosine decay to
  ``lr * min_lr_rate`` over ``steps_per_epoch``, grad clip 1.0, fp32 master weights +
  optimizer, bf16 compute, non-reentrant gradient checkpointing, LLM + vision merger
  trained, ViT frozen, loss = CE summed over all supervised tokens of the global batch /
  their count, text-only micro-batches run the vision tower on a dummy image so FSDP
  all-gather order matches across ranks.
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[4])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="FSDP2 SFT trainer for Stage-1 RoboCasa SFT and dual-domain Mixed SFT."
    )
    p.add_argument(
        "--replay_dir",
        required=True,
        help="Root directory of replayed episodes (<episode>.json and referenced images).",
    )
    p.add_argument("--model_path", required=True, help="Base HuggingFace model checkpoint path.")
    p.add_argument("--output_dir", required=True, help="Local directory for checkpoints.")
    p.add_argument(
        "--index_file",
        required=True,
        help="Pre-shuffled JSONL index (single-domain RoboCasa or pooled mix_index.jsonl).",
    )
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--warmup_steps", type=int, default=10)
    p.add_argument("--global_batch", type=int, default=64)
    p.add_argument("--gpus_per_node", type=int, default=4)
    p.add_argument(
        "--max_steps",
        type=int,
        default=-1,
        help="Stop after this global step (the LR schedule still spans the full epoch).",
    )
    p.add_argument("--save_steps", type=int, default=10)
    p.add_argument("--keep_fraction", type=float, default=0.1)
    p.add_argument("--keep_full", type=int, default=2)
    p.add_argument(
        "--mirror_dir",
        default=None,
        help="Optional shared storage directory to mirror completed checkpoints to.",
    )
    p.add_argument("--init_universal", default=None)
    p.add_argument("--init_step", type=int, default=0)
    p.add_argument("--resume", default=None)
    p.add_argument(
        "--init_dcp",
        default=None,
        help=(
            "Multi-epoch continuation: load fp32 weights + Adam moments from "
            "<checkpoint dir>/dcp of a finished run, starting a fresh LR schedule "
            "from step 0 over --index_file (ignored when --resume is given)."
        ),
    )
    p.add_argument(
        "--min_lr_rate",
        type=float,
        default=0.1,
        help="Cosine schedule ends at lr * min_lr_rate (default: 0.1).",
    )
    p.add_argument(
        "--ce_chunk",
        type=int,
        default=None,
        help="Chunk size for checkpointed cross-entropy in lm_head (default: env SFT_CE_CHUNK or 2048).",
    )
    p.add_argument(
        "--offload_min_tokens",
        type=int,
        default=None,
        help=(
            "Offload activations to pinned CPU memory for sequences >= this token count; "
            "0 disables offload (default: env SFT_OFFLOAD_MIN_TOKENS or 32768)."
        ),
    )
    p.add_argument(
        "--nccl_timeout_s",
        type=int,
        default=None,
        help="NCCL timeout in seconds for mesh collectives (default: env SFT_NCCL_TIMEOUT_S or 150).",
    )
    p.add_argument("--grad_check_out", default=None)
    p.add_argument("--no_save", action="store_true")
    p.add_argument("--dataloader_workers", type=int, default=4)
    p.add_argument(
        "--drop_partial_last",
        action="store_true",
        help=(
            "End the epoch one step early when the partial final step has fewer samples "
            "than ranks; the LR schedule still spans steps_per_epoch."
        ),
    )
    p.add_argument(
        "--test_export",
        action="store_true",
        help="Test only: write HuggingFace evaluation weights at every save.",
    )
    p.add_argument(
        "--bf16_buffers",
        type=int,
        default=0,
        help="1 = cast floating buffers to bf16 (diagnostic option; default 0 keeps fp32 buffers).",
    )
    p.add_argument(
        "--ref_files",
        default=None,
        help=(
            "Optional legacy checkpoint dir whose config.json / generation_config.json are "
            "copied into evaluation checkpoints (defaults to --model_path)."
        ),
    )
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    import torch.distributed.distributed_c10d as _c10d
    import torch.nn.functional as F
    from PIL import Image as _Image
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_model_state_dict,
        get_state_dict,
        set_model_state_dict,
        set_optimizer_state_dict,
        set_state_dict,
    )
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    from torch.utils.checkpoint import checkpoint as _ckpt
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from transformers.optimization import get_cosine_with_min_lr_schedule_with_warmup

    import agenticroborl.data.chat_dataset as D

    # 60 min: at a start from a checkpoint, global rank 0 reads ~108 GB from shared storage while
    # the other ranks wait in the first broadcast.
    dist.init_process_group("nccl", timeout=timedelta(minutes=60))
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    G = args.gpus_per_node
    assert world % G == 0 and args.global_batch % world == 0, (world, G, args.global_batch)
    nodes, gas = world // G, args.global_batch // world

    nccl_t = (
        args.nccl_timeout_s
        if args.nccl_timeout_s is not None
        else int(os.environ.get("SFT_NCCL_TIMEOUT_S", "150"))
    )
    _c10d.default_pg_nccl_timeout = timedelta(seconds=nccl_t)
    mesh = init_device_mesh("cuda", (nodes, G), mesh_dim_names=("replicate", "shard"))
    # Checkpoint coordination (gather_object / broadcast of save/load plans) over gloo avoids
    # NCCL point-to-point host-buffer issues across nodes.
    cpu_pg = dist.new_group(backend="gloo", timeout=timedelta(minutes=60))
    log0 = lambda *a: print(*a, flush=True) if rank == 0 else None

    processor = AutoProcessor.from_pretrained(args.model_path)
    with open(args.index_file, encoding="utf-8") as f:
        index = [(r["episode"], int(r["pos"]), int(r["turn"])) for r in map(json.loads, f)]
    ds = D.SFTDataset(args.replay_dir, processor, index=index)
    steps_per_epoch = math.ceil(len(index) / args.global_batch)
    keep_steps = sorted(
        set(
            min(steps_per_epoch, round(k * args.keep_fraction * steps_per_epoch))
            for k in range(1, int(round(1 / args.keep_fraction)) + 1)
        )
    )
    last_step = steps_per_epoch if args.max_steps < 0 else min(args.max_steps, steps_per_epoch)

    final_step = steps_per_epoch
    if args.drop_partial_last and 0 < len(index) % args.global_batch < world:
        final_step = steps_per_epoch - 1
        keep_steps = sorted(set(min(s, final_step) for s in keep_steps))
        last_step = min(last_step, final_step)
        log0(
            f"[fsdp] --drop_partial_last: {len(index) % args.global_batch} samples of the last "
            f"step are not used; the run ends at step {final_step}"
        )
    log0(
        f"[fsdp] samples={len(index)} world={world} nodes={nodes} gas={gas} "
        f"steps/epoch={steps_per_epoch} keep={keep_steps}"
    )

    # ---- model: fp32 master weights, bf16 compute; LLM + merger trained, ViT frozen ----
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path, dtype=torch.float32, attn_implementation="sdpa"
    )
    model.config.use_cache = False
    gen_cfg = model.generation_config
    if args.bf16_buffers:
        nb = 0
        for mod in model.modules():
            for bn, buf in list(mod.named_buffers(recurse=False)):
                if buf is not None and buf.is_floating_point() and buf.dtype != torch.bfloat16:
                    mod._buffers[bn] = buf.to(torch.bfloat16)
                    nb += 1
        log0(f"[fsdp] {nb} floating buffers cast to bf16")
    for n, prm in model.named_parameters():
        prm.requires_grad_(not (".visual." in n and ".merger" not in n))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to("cuda")
    # cast_forward_inputs=False preserves fp32 vision rotary embeddings.
    mp = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=False
    )
    for mod in model.modules():
        if type(mod).__name__ in ("Qwen3_5DecoderLayer", "Qwen3_5VisionBlock"):
            fully_shard(mod, mesh=mesh, mp_policy=mp)
    fully_shard(model, mesh=mesh, mp_policy=mp)
    trainable = [(n, prm) for n, prm in model.named_parameters() if prm.requires_grad]
    log0(f"[fsdp] trainable params {sum(p.numel() for _, p in trainable)/1e9:.3f}B")
    opt = torch.optim.AdamW(
        [p for _, p in trainable], lr=args.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0
    )
    sched = get_cosine_with_min_lr_schedule_with_warmup(
        opt,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=steps_per_epoch,
        min_lr_rate=args.min_lr_rate,
    )

    # ---- text-only micro-batches: run vision tower on dummy image (same all-gather order) ----
    _d = processor(
        text=["<|vision_start|><|image_pad|><|vision_end|>"],
        images=[_Image.new("RGB", (64, 64), (0, 0, 0))],
        return_tensors="pt",
    )

    def _flat(x):
        if torch.is_tensor(x):
            return [x]
        if isinstance(x, (list, tuple)):
            return [t for y in x for t in _flat(y)]
        if isinstance(x, dict):
            return [t for y in x.values() for t in _flat(y)]
        return []

    def _text_only_pre_hook(module, a, kw):
        if (
            kw.get("pixel_values") is None
            and kw.get("inputs_embeds") is None
            and kw.get("input_ids") is not None
        ):
            emb = module.get_input_embeddings()(kw["input_ids"])
            feats = module.get_image_features(
                _d["pixel_values"].to(emb.device, torch.bfloat16),
                _d["image_grid_thw"].to(emb.device),
            )
            z = sum(t.float().sum() for t in _flat(feats)) * 0.0
            kw["inputs_embeds"] = emb + z.to(emb.dtype)
            kw["input_ids"] = None
            T = emb.shape[1]
            kw["position_ids"] = torch.arange(T, device=emb.device).view(1, 1, -1).expand(3, 1, -1)
            return a, kw
        return None

    model.model.register_forward_pre_hook(_text_only_pre_hook, with_kwargs=True)

    # ---- chunked checkpointed CE in lm_head + optional CPU activation offload ----
    ce_chunk = (
        args.ce_chunk
        if args.ce_chunk is not None
        else int(os.environ.get("SFT_CE_CHUNK", "2048"))
    )
    offload_min = (
        args.offload_min_tokens
        if args.offload_min_tokens is not None
        else int(os.environ.get("SFT_OFFLOAD_MIN_TOKENS", "32768"))
    )
    log0(
        f"[fsdp] ce_chunk={ce_chunk}, activation offload for samples >= {offload_min} tokens (0 = off)"
    )
    _ce: dict[str, object] = {"y": None, "loss": None}
    _head = model.lm_head
    _head_forward = _head.forward

    def _ce_chunk(h, w, y):
        return F.cross_entropy(F.linear(h, w).float(), y, reduction="sum")

    def _head_ce(h):
        y = _ce["y"]
        if y is None:
            return _head_forward(h)
        assert h.shape[0] == 1 and h.shape[1] == y.numel() and _head.bias is None, (
            h.shape,
            y.shape,
        )
        tot = h.new_zeros((), dtype=torch.float32)
        for s in range(0, y.numel(), ce_chunk):
            tot = tot + _ckpt(
                _ce_chunk, h[0, s : s + ce_chunk], _head.weight, y[s : s + ce_chunk], use_reentrant=False
            )
        _ce["loss"] = tot
        return h.new_zeros((1, 1, 1))

    _head.forward = _head_ce

    # ---- start point ----
    start_step, history = 0, []
    if args.resume:
        sd_m, sd_o = get_state_dict(model, opt)
        state = {"model": sd_m, "optim": sd_o}
        dcp.load(state, checkpoint_id=os.path.join(args.resume, "dcp"), process_group=cpu_pg)
        set_state_dict(model, opt, model_state_dict=state["model"], optim_state_dict=state["optim"])
        with open(os.path.join(args.resume, "trainer_state.json"), encoding="utf-8") as f:
            ts = json.load(f)
        start_step, history = int(ts["global_step"]), ts.get("log_history", [])
        log0(f"[fsdp] resumed from {args.resume} at step {start_step}")
        dist.barrier()
        if (
            local == 0
            and args.mirror_dir
            and os.path.exists(os.path.join(args.mirror_dir, f"checkpoint-{start_step}", "COMPLETE"))
            and os.path.realpath(args.resume).startswith(os.path.realpath(args.output_dir) + os.sep)
        ):
            shutil.rmtree(args.resume, ignore_errors=True)
    elif args.init_dcp:
        # Load FP32 weights + Adam moments from a finished run, resetting step counter and LR schedule to 0.
        sd_m, sd_o = get_state_dict(model, opt)
        state = {"model": sd_m, "optim": sd_o}
        dcp.load(state, checkpoint_id=os.path.join(args.init_dcp, "dcp"), process_group=cpu_pg)
        set_state_dict(model, opt, model_state_dict=state["model"], optim_state_dict=state["optim"])
        del sd_m, sd_o, state
        for g in opt.param_groups:
            g["initial_lr"] = args.lr
            g["lr"] = args.lr * sched.lr_lambdas[0](0)
        sched.base_lrs = [args.lr for _ in opt.param_groups]
        sched._last_lr = [g["lr"] for g in opt.param_groups]
        log0(
            f"[fsdp] initialised from {args.init_dcp} (weights + Adam moments), new schedule from step 0: "
            f"lr {args.lr:g} -> {args.lr * args.min_lr_rate:g}, lr now {opt.param_groups[0]['lr']:g}"
        )
        dist.barrier()
    elif args.init_universal:
        Z = os.path.join(args.init_universal, "zero")
        full_m, full_o = {}, {}
        if rank == 0:
            for n, prm in trainable:
                shape = prm.shape
                full_m[n] = torch.load(os.path.join(Z, n, "fp32.pt"), weights_only=False).view(shape)
                full_o[n] = {
                    "step": torch.tensor(float(args.init_step)),
                    "exp_avg": torch.load(os.path.join(Z, n, "exp_avg.pt"), weights_only=False).view(shape),
                    "exp_avg_sq": torch.load(os.path.join(Z, n, "exp_avg_sq.pt"), weights_only=False).view(shape),
                }
        o = StateDictOptions(full_state_dict=True, broadcast_from_rank0=True, strict=False)
        set_model_state_dict(model, full_m, options=o)
        pg = [
            {
                **{k: v for k, v in opt.param_groups[0].items() if k != "params"},
                "params": [n for n, _ in trainable],
            }
        ]
        set_optimizer_state_dict(
            model, opt, optim_state_dict={"state": full_o, "param_groups": pg} if rank == 0 else {}, options=o
        )
        del full_m, full_o
        start_step = args.init_step
        log0(
            f"[fsdp] initialised from universal checkpoint {args.init_universal} "
            f"(weights + Adam moments) at step {start_step}"
        )
    for _ in range(start_step):
        sched.step()
    log0(f"[fsdp] start at step {start_step}, lr now {sched.get_last_lr()[0]:.4g}")

    # ---- data: this rank's micro-batches of step s are index rows (s-1)*B + rank + k*world ----
    class StepSampler(torch.utils.data.Sampler):
        def __iter__(self):
            for s in range(start_step + 1, last_step + 1):
                for k in range(gas):
                    i = (s - 1) * args.global_batch + rank + k * world
                    if i < len(index):
                        yield i

        def __len__(self):
            return (last_step - start_step) * gas

    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=1,
        sampler=StepSampler(),
        collate_fn=lambda b: (D.collate_single(b), b[0]["sample_key"]),
        num_workers=args.dataloader_workers,
        pin_memory=True,
        prefetch_factor=2 if args.dataloader_workers else None,
        persistent_workers=bool(args.dataloader_workers),
    )
    it = iter(loader)

    def grad_sketch(out_path: str) -> None:
        sketch = {}
        tot = torch.zeros((), dtype=torch.float64, device="cuda")
        proj_total = torch.zeros(16, dtype=torch.float64, device="cuda")
        for n, prm in trainable:
            if prm.grad is None:
                continue
            g = prm.grad.full_tensor().detach().float().flatten()
            gen = torch.Generator(device="cuda")
            gen.manual_seed(int(hashlib.md5(n.encode()).hexdigest()[:8], 16))
            pr = torch.zeros(16, dtype=torch.float64, device="cuda")
            chunk = 1 << 24
            for off in range(0, g.numel(), chunk):
                gc_ = g[off : off + chunk]
                R = (
                    torch.randint(0, 2, (16, gc_.numel()), generator=gen, device="cuda", dtype=torch.int8).float()
                    * 2
                    - 1
                )
                pr += (R @ gc_).double()
                del R
            proj_total += pr
            sq = (g.double() ** 2).sum()
            tot += sq
            sketch[n] = {"norm": float(sq.sqrt()), "sum": float(g.double().sum()), "proj": pr.tolist()}
        if rank == 0:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(
                    {"global_norm": float(tot.sqrt()), "proj_total": proj_total.tolist(), "params": sketch},
                    f,
                )
            print("[gradcheck] wrote", out_path, "global_norm", float(tot.sqrt()), flush=True)

    def save(step: int) -> None:
        d = os.path.join(args.output_dir, f"checkpoint-{step}")
        os.makedirs(d, exist_ok=True)
        t0 = time.time()
        sd_m, sd_o = get_state_dict(model, opt)
        dcp.save({"model": sd_m, "optim": sd_o}, checkpoint_id=os.path.join(d, "dcp"), process_group=cpu_pg)
        if step in keep_steps or args.test_export:
            full = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
            if rank == 0:
                from safetensors.torch import save_file

                save_file(
                    {k: v.to(torch.bfloat16).contiguous() for k, v in full.items()},
                    os.path.join(d, "model.safetensors"),
                    metadata={"format": "pt"},
                )
                processor.save_pretrained(d)
                src_dir = args.ref_files or args.model_path
                shutil.copy(os.path.join(src_dir, "config.json"), d)
                for fname in (
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "chat_template.jinja",
                    "processor_config.json",
                    "preprocessor_config.json",
                ):
                    if os.path.exists(os.path.join(src_dir, fname)) and not os.path.exists(
                        os.path.join(d, fname)
                    ):
                        shutil.copy(os.path.join(src_dir, fname), d)
                if args.ref_files and os.path.exists(os.path.join(args.ref_files, "generation_config.json")):
                    shutil.copy(os.path.join(args.ref_files, "generation_config.json"), d)
                else:
                    gen_cfg.save_pretrained(d)
            del full
        if rank == 0:
            with open(os.path.join(d, "trainer_state.json"), "w", encoding="utf-8") as f:
                json.dump({"global_step": step, "log_history": history}, f)
        dist.barrier()
        if args.mirror_dir:
            dst = os.path.join(args.mirror_dir, f"checkpoint-{step}")
            if rank == 0:
                os.makedirs(args.mirror_dir, exist_ok=True)
                shutil.rmtree(dst, ignore_errors=True)
                os.makedirs(os.path.join(dst, "dcp"))
            dist.barrier()
            if local == 0:
                for fname in os.listdir(os.path.join(d, "dcp")):
                    subprocess.run(
                        ["cp", os.path.join(d, "dcp", fname), os.path.join(dst, "dcp", fname)],
                        check=True,
                    )
            if rank == 0:
                for fname in os.listdir(d):
                    if fname != "dcp":
                        subprocess.run(
                            ["cp", "-r", os.path.join(d, fname), os.path.join(dst, fname)],
                            check=True,
                        )
            dist.barrier()
            if rank == 0:
                def _miss() -> list[int]:
                    return [
                        r
                        for r in range(world)
                        if not (
                            os.path.exists(os.path.join(dst, "dcp", f"__{r}_0.distcp"))
                            and os.path.getsize(os.path.join(dst, "dcp", f"__{r}_0.distcp")) > 0
                        )
                    ]

                miss = _miss()
                for _ in range(6):
                    if not miss:
                        break
                    time.sleep(30)
                    miss = _miss()
                n_files = len(os.listdir(os.path.join(dst, "dcp")))
                if miss or not os.path.exists(os.path.join(dst, "dcp", ".metadata")):
                    print(
                        f"[mirror] checkpoint-{step} INCOMPLETE on mirror (missing shard files of "
                        f"ranks {miss[:8]}, metadata {os.path.exists(os.path.join(dst, 'dcp', '.metadata'))}) "
                        f"-> no COMPLETE, abort",
                        flush=True,
                    )
                    os._exit(14)
                with open(os.path.join(dst, "COMPLETE"), "w", encoding="utf-8") as f:
                    f.write(f"step {step} dcp_files {n_files}\n")
                rem = sorted(
                    (
                        x
                        for x in glob.glob(os.path.join(args.mirror_dir, "checkpoint-*"))
                        if os.path.exists(os.path.join(x, "COMPLETE"))
                    ),
                    key=lambda x: int(x.rsplit("-", 1)[1]),
                )
                for x in rem[: -args.keep_full]:
                    s = int(x.rsplit("-", 1)[1])
                    if s in keep_steps:
                        shutil.rmtree(os.path.join(x, "dcp"), ignore_errors=True)
                        shutil.rmtree(os.path.join(x, f"global_step{s}"), ignore_errors=True)
                    elif os.path.exists(os.path.join(x, "trainer_state.json")):
                        shutil.rmtree(x, ignore_errors=True)
                print(
                    f"[mirror] checkpoint-{step} -> mirror ({n_files} dcp files), "
                    f"save+copy {time.time()-t0:.0f}s",
                    flush=True,
                )
        dist.barrier()
        if local == 0:
            loc = sorted(
                glob.glob(os.path.join(args.output_dir, "checkpoint-*")),
                key=lambda x: int(x.rsplit("-", 1)[1]),
            )
            for x in loc if args.mirror_dir else loc[:-2]:
                shutil.rmtree(x, ignore_errors=True)
        dist.barrier()

    model.train()
    times: list[float] = []
    slow_since_save = False
    for step in range(start_step + 1, last_step + 1):
        t0 = time.time()
        # Handle partial final step safely: every rank runs exactly ``gas`` micro-batches so
        # FSDP collectives stay in lockstep; any padding micro-batch carries weight 0.
        n_real = sum(1 for k in range(gas) if (step - 1) * args.global_batch + rank + k * world < len(index))
        micro = [next(it) for _ in range(n_real)]
        pad_item = micro[0] if micro else (D.collate_single([ds[rank % len(ds)]]), "stand-in")
        weights = [1.0] * n_real + [0.0] * (gas - n_real)
        micro += [pad_item] * (gas - n_real)
        n_local = sum(int((b["labels"][:, 1:] != D.IGNORE).sum()) * w for (b, _), w in zip(micro, weights))
        N = torch.tensor(float(n_local), device="cuda")
        dist.all_reduce(N)
        loss_sum = torch.zeros((), device="cuda", dtype=torch.float64)
        for k, (b, _key) in enumerate(micro):
            model.set_requires_all_reduce(k == gas - 1)
            b = {kk: (v.cuda(non_blocking=True) if torch.is_tensor(v) else v) for kk, v in b.items()}
            labels = b.pop("labels")
            sl = labels[:, 1:]
            mask = sl != D.IGNORE
            keep = torch.nonzero(mask[0]).squeeze(1)
            y = sl[0][mask[0]]
            _ce["y"] = y
            use_offload = offload_min > 0 and b["input_ids"].shape[1] >= offload_min
            with (
                torch.autograd.graph.save_on_cpu(pin_memory=True)
                if use_offload
                else contextlib.nullcontext()
            ):
                model(**b, logits_to_keep=keep, use_cache=False)
            ce = _ce["loss"]
            _ce["y"] = _ce["loss"] = None
            (ce * weights[k] / N * world).backward()
            loss_sum += ce.detach().double() * weights[k]
        dist.all_reduce(loss_sum)
        if args.grad_check_out:
            grad_sketch(args.grad_check_out)
            break
        gn = torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0)
        gn = float(gn.full_tensor() if hasattr(gn, "full_tensor") else gn)
        if not (math.isfinite(float(loss_sum / N)) and math.isfinite(gn)):
            print(
                f"[fsdp] rank {rank}: non-finite loss/grad at step {step} "
                f"(loss {float(loss_sum / N)}, grad {gn}) -> abort before the update",
                flush=True,
            )
            os._exit(13)
        lr = sched.get_last_lr()[0]
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        dt = time.time() - t0
        times.append(dt)
        if dt > nccl_t - 5:
            slow_since_save = True
        rec = {
            "loss": f"{float(loss_sum / N):.4f}",
            "grad_norm": f"{gn:.4g}",
            "learning_rate": f"{lr:.4g}",
            "epoch": f"{step/steps_per_epoch:.4g}",
            "step": step,
            "step_s": round(dt, 1),
        }
        history.append(rec)
        log0(str(rec))
        if not args.no_save and (step % args.save_steps == 0 or step in keep_steps or step == final_step):
            if slow_since_save:
                print(
                    f"[fsdp] rank {rank}: a step since the last save took > {nccl_t - 5}s; "
                    f"waiting {nccl_t + 60}s before saving step {step}",
                    flush=True,
                )
                time.sleep(nccl_t + 60)
            save(step)
            slow_since_save = False
    if rank == 0:
        w = times[2:] if len(times) > 4 else times
        print(
            json.dumps(
                {
                    "steps": len(times),
                    "mean_step_s_after_warmup": sum(w) / max(len(w), 1),
                    "all_step_s": [round(t, 1) for t in times],
                    "peak_mem_GB": torch.cuda.max_memory_allocated() / 2**30,
                }
            ),
            flush=True,
        )
    dist.barrier()
    dist.destroy_process_group()
    # Rank 0 publishes after the process group is gone, so the other ranks never wait on the copy.
    if not args.no_save and not args.grad_check_out and last_step == final_step and rank == 0 and args.mirror_dir:
        from agenticroborl.trainer.sft.publish_last import publish_last

        try:  # verified copy, swapped in place of the previous last/ (see agenticroborl/trainer/sft/publish_last.py)
            publish_last(os.path.join(args.mirror_dir, f"checkpoint-{final_step}"), args.mirror_dir)
        except Exception as e:
            print(f"[fsdp] last/ NOT updated: {e!r}", flush=True)
            sys.exit(1)


if __name__ == "__main__":
    main()
