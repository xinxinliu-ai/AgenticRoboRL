#!/usr/bin/env python3
"""Policy update for one RL round on verl's own training engine (verl main 7e14b6be, FSDP2 engine, no Ray).

Same input and output as the paper's rl/train_rl.py (branch v0.1): samples.jsonl of agenticroborl/trainer/rl/build_round.py -> new HF weights. The model forward,
log-probabilities, PPO loss, loss aggregation, gradient clipping, optimizer step and HF export are verl's
(verl.workers.engine.fsdp.FSDPEngineWithLMHead + verl.workers.utils.losses.ppo_loss). What stays ours:

  - reading the recorded calls: prompt re-rendered with the HF processor and checked token-identical to vLLM's ids
    (gate A, every sample; a mismatch gets weight 0; with --mopd_config a miss is first re-rendered images-before-text
    once, see --gate_a_rerender), images through the same processor call as the paper's trainer;
  - the Qwen3.5 3-D rope positions (Qwen3_5Model.get_rope_index, the function HF itself calls when position_ids is
    None), with verl's extra text row in front -> position_ids (4, L);
  - two settings verl does not expose: ViT frozen except the merger (ActorConfig.freeze_vision_tower is never read
    in verl main), and FSDP2 MixedPrecisionPolicy(cast_forward_inputs=False) (hard-coded True in verl);
  - the per-sample weighting. verl's loss is taken with loss_agg_mode="token-sum" on advantages pre-multiplied by a
    per-sample coefficient c_s. PPO / dual-clip loss terms are linear in A for a given sign of A, so this is exact:
      --loss_norm turn          c_s = w_s / (T_s * D_step)          = the paper's trainer: sum_s w_s mean_t(l) / sum_s w_s
      --loss_norm episode_token c_s = 1 / (N_ep(s) * E_step)         every episode of the step weighs the same, every
                                                                      token inside an episode weighs the same
                                                                      (N_ep = this episode's output tokens in the
                                                                      round, counted over every rank's rows including
                                                                      padding rows; E_step = n_real(step) * M / N);
                                                                      both exactly as the paper's RoboCasa trainer
  - TIS: rollout_is_weights = min(exp(logp_old - logp_vllm), tis_cap), passed to verl's vanilla PPO loss.
  - MOPD (--mopd_config): verl's native k1 + policy-gradient distillation objective. --loss_norm episode_token
    becomes a per-token weight in rollout_is_weights (losses.episode_token_weight: 1/T_episode scaled by the
    step's own token count to cancel verl's batch_num_tokens division, and by the original pipeline's per-step
    episode estimate B_real*M/N -- so an episode's weight never depends on its batch mates). --success_reward COEF
    fills the advantages column with COEF * (R_e - the leave-one-out mean of the SAME task's other episodes),
    R_e = 1[task solved], and opens verl's task channel (use_task_rewards=True). The task channel is used only
    with --distillation_coef 0 (multi-domain online RL); with teachers (--distillation_coef 1.0, Robo-MOPD) it
    must stay off, so a round optimises either the teacher term or the task term, never their sum. The per-step
    log reports loss_task and loss_distillation beside the optimised total.
    With THIS SCRIPT's own defaults (--loss_norm turn, no --success_reward) all of it is off
    and the objective matches the previous MOPD trainer exactly; agenticroborl/trainer/mopd/round.py passes --loss_norm
    episode_token by default, which is a deliberate objective change at that entry (episodes weigh the same
    there, so a round's domain mix is its EPISODE counts, not its call counts).

Plan: step s uses rows [s*B, (s+1)*B) of samples.jsonl in file order, rank r takes rows s*B + r + k*W (the paper
trainer's stride plan, tail 'own'); padding entries repeat a real row with weight 0.

--max_train_output M (0 = off): an output longer than M tokens is cut to its first M tokens and still trained (the
episode's advantage applies to the kept tokens); without it build_round.py's --max-output-tokens would have dropped
the whole turn.

--dump_dir: optional diagnostic dumps (pi_old per sample, per-step metrics, a few fp32 parameters before and
after step 1).
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parents[2])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
import argparse, functools, gc, gzip, json, math, os, sys, time, types
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.distributed as dist

p = argparse.ArgumentParser()
p.add_argument("--samples", required=True)
p.add_argument("--model_path", required=True)
p.add_argument("--output_dir", required=True)
p.add_argument("--lr", type=float, default=1e-6)
p.add_argument("--global_batch", type=int, default=128)
p.add_argument("--eps_low", type=float, default=0.2)
p.add_argument("--eps_high", type=float, default=0.28)
p.add_argument("--dual_clip", type=float, default=3.0)
p.add_argument("--tis_cap", type=float, default=2.0)
p.add_argument("--loss_norm", default="turn", choices=("auto", "turn", "episode_token"))
p.add_argument("--gate_a_rerender", default="auto", choices=("auto", "on", "off"),
               help="on a gate-A miss, re-render images before text once more; auto = on with --mopd_config, off without "
                    "(the paper's single-domain trainers gave a mismatch weight 0 directly)")
p.add_argument("--max_train_output", type=int, default=0)
p.add_argument("--max_steps", type=int, default=-1)
p.add_argument("--no_save", action="store_true")
p.add_argument("--dump_dir", default=None)
p.add_argument("--attn", default="sdpa")
# Launcher contract: resume state, HF reference files, shared-storage mirror
p.add_argument("--ref_files", default=None, help="dir whose config.json / generation_config.json go into the output")
p.add_argument("--resume", default=None, help="previous round's output dir: dcp/ with model + optimizer")
p.add_argument("--mirror_dir", default=None, help="mirror of the output dir; COMPLETE written last")
for _a in ("--expect_intermediate", "--expect_alpha", "--expect_s_clip", "--expect_rules_version", "--mid_every",
           "--mid_dir", "--mid_mirror", "--mid_resume", "--plan", "--tail_batch", "--gpus_per_node"):
    p.add_argument(_a, default=None, help="CLI compatibility flags validated below")
p.add_argument("--no_fused_kernels", action="store_true", help="test only: plain lm_head + log_softmax instead of verl's fused head")
p.add_argument("--diag_groups", action="store_true", help="test only: log gradient norms per parameter group")
p.add_argument("--mopd_config", help="enable verl k1/PG distillation with these frozen teachers")
p.add_argument("--teacher_scores", help="directory of validated mopd/score.py per-call outputs")
p.add_argument("--distillation_coef", type=float, default=1.0,
               help="MOPD only: coefficient on the teacher k1 term (default 1.0; 0.0 = Mix-RL without teacher scoring)")
p.add_argument("--micro_batch", type=int, default=1, help="rows per forward/backward per GPU; must divide "
               "gas = global_batch/world. Larger fills the card without changing the gradient: verl takes the "
               "token-mean denominator from the whole global batch before splitting, and every micro-batch "
               "reduce-scatters, so one step is the same sum over the same tokens either way.")
p.add_argument("--no_grad_ckpt", action="store_true", help="disable gradient checkpointing (more memory, less recompute)")
p.add_argument("--success_reward", default="", help="MOPD only: the positive task coefficient, e.g. 1.0. "
               "Advantages then carry COEF * (R_e - leave-one-out mean of the same task's other "
               "episodes), R_e = 1[task solved]. '' = off")
p.add_argument("--opd_adv_min_clamp", type=float, default=-3.0,
               help="MOPD only: lower clamp on per-token teacher advantage log p_T - log p_S (default -3.0)")
p.add_argument("--opd_adv_max_clamp", type=float, default=5.0,
               help="MOPD only: upper clamp on per-token teacher advantage log p_T - log p_S (default +5.0)")
args = p.parse_args()

import hashlib  # noqa: E402
_samples_sha = hashlib.sha256(open(args.samples, "rb").read()).hexdigest() if os.path.isfile(args.samples) else ""

mopd_cfg = None
if args.mopd_config:
    from agenticroborl.trainer.mopd.data import load_config, read_record, read_scores
    from agenticroborl.trainer.losses import (create_loss, add_teacher_tensors, episode_token_weight, task_advantages,
                           group_outcome_stats, non_all_success_keep, domain_balanced_episode_denominators)
    if not (math.isfinite(args.distillation_coef) and args.distillation_coef >= 0.0):
        p.error("--distillation_coef must be a finite non-negative number")
    mopd_use_teachers = args.distillation_coef > 0.0
    if mopd_use_teachers and not args.teacher_scores:
        p.error("--mopd_config requires --teacher_scores when --distillation_coef > 0")
    if not mopd_use_teachers and not args.success_reward:
        p.error("--distillation_coef 0 requires --success_reward")
    if mopd_use_teachers and args.success_reward:
        p.error("teacher distillation (--distillation_coef > 0) cannot be combined with --success_reward: "
                "use --distillation_coef 1.0 alone (Robo-MOPD) or --distillation_coef 0 with --success_reward "
                "(multi-domain online RL)")
    if os.path.isfile(os.path.join(args.model_path, "SYNTHETIC_SMOKE_ONLY.json")):
        p.error("Synthetic smoke weights cannot be used to continue MOPD")
    if args.max_train_output:
        p.error("MOPD first version requires full scored responses; truncation is not enabled")
    for destination in (args.output_dir, args.mirror_dir):
        if destination and os.path.exists(destination):
            p.error("MOPD requires a fresh checkpoint output directory")
    if args.resume:
        previous = json.load(open(os.path.join(args.resume, "round_log.json")))
        if previous.get("trainer") != "verl_mopd":
            p.error("MOPD may resume only a MOPD optimizer; load initial student weights with --model_path")
        if previous.get("synthetic_smoke_only"):
            p.error("Synthetic smoke optimizer cannot be resumed")
    mopd_cfg = load_config(args.mopd_config)
    if args.loss_norm == "auto":
        args.loss_norm = "episode_token"
    if os.path.realpath(args.model_path) != os.path.realpath(mopd_cfg["student_model"]):
        p.error("--model_path must match this round's student_model in --mopd_config")
    if args.resume and os.path.realpath(args.resume) != os.path.realpath(args.model_path):
        p.error("--resume must match --model_path (student_model) in MOPD mode")
    preflight = [json.loads(line) for line in open(args.samples) if line.strip()]
    if not preflight or len({r["policy_version"] for r in preflight}) != 1:
        p.error("MOPD requires nonempty samples from exactly one student policy")
    if len({r["sample_id"] for r in preflight}) != len(preflight):
        p.error("MOPD sample IDs must be unique")
    if len({bool(r.get("synthetic_smoke_only")) for r in preflight}) != 1:
        p.error("Do not mix synthetic smoke calls with real robot data")
    mopd_ep_weighted = args.loss_norm == "episode_token"
    if mopd_ep_weighted and any("episode_output_tokens" not in r for r in preflight):
        p.error("samples.jsonl lacks episode_output_tokens; rebuild it with agenticroborl/trainer/mopd/data.py")
    mopd_sr = float(args.success_reward) if args.success_reward else None
    if mopd_sr is not None:
        if not (math.isfinite(mopd_sr) and mopd_sr > 0):
            p.error("--success_reward must be a finite positive coefficient")
        if any(r.get("task_key") is None for r in preflight):
            bad = next(r["episode"] for r in preflight if r.get("task_key") is None)
            p.error(f"--success_reward needs task_key on every call ({bad} has none); "
                    "rebuild samples.jsonl with the current agenticroborl/trainer/mopd/data.py")
        if any(type(r.get("task_success")) is not bool for r in preflight):
            p.error("--success_reward needs an explicit boolean task_success on every call")
    if not mopd_sr and float(args.distillation_coef) != 1.0:
        p.error("--distillation_coef != 1.0 requires --success_reward")
    # Pre-compute group retention flags so preflight never requires teacher score files on dropped groups.
    _pf_keep = non_all_success_keep(preflight) if mopd_use_teachers else [True] * len(preflight)
    if not any(_pf_keep):
        _pf_keep = [True] * len(preflight)
    # Validate on every rank before any distributed collectives or GPU loading.
    from concurrent.futures import ThreadPoolExecutor
    _ep_scored, _row_lens = {}, []
    def _preflight_n_out(item):
        row, keep = item
        if mopd_use_teachers and keep:
            return len(read_scores(row, mopd_cfg, args.teacher_scores, _check_len_only=True))
        if "output_tokens" in row and type(row["output_tokens"]) is int and row["output_tokens"] > 0:
            return row["output_tokens"]
        return len(read_record(row)["output_token_ids"])
    _pf_cache = (os.path.join(args.teacher_scores, f".preflight_lens_{preflight[0]['policy_version']}_{len(preflight)}_{_samples_sha[:16]}.json")
                 if (mopd_use_teachers and int(os.environ.get("WORLD_SIZE", "1")) > 1) else None)
    if _pf_cache and int(os.environ.get("RANK", "0")) != 0 and not os.path.isfile(_pf_cache):
        for _ in range(360):
            if os.path.isfile(_pf_cache):
                break
            time.sleep(0.5)
    if _pf_cache and os.path.isfile(_pf_cache):
        try:
            _row_lens = json.load(open(_pf_cache))
            if not isinstance(_row_lens, list) or len(_row_lens) != len(preflight):
                _row_lens = []
        except Exception:  # noqa: BLE001
            _row_lens = []
    if not _row_lens:
        with ThreadPoolExecutor(max_workers=16) as _ex:
            _row_lens = list(_ex.map(_preflight_n_out, zip(preflight, _pf_keep)))
        if _pf_cache and int(os.environ.get("RANK", "0")) == 0:
            try:
                _pf_tmp = f"{_pf_cache}.{os.getpid()}.tmp"
                json.dump(_row_lens, open(_pf_tmp, "w"))
                os.replace(_pf_tmp, _pf_cache)
            except OSError:
                pass
    for row, n_out in zip(preflight, _row_lens):
        key = (row["data_source"], row["episode"])
        _ep_scored[key] = _ep_scored.get(key, 0) + n_out
    for row in preflight:
        if "episode_output_tokens" in row and row["episode_output_tokens"] != _ep_scored[(row["data_source"], row["episode"])]:
            p.error(f"episode_output_tokens is stale for {row['episode']}; rebuild samples.jsonl")
    mopd_episodes = len(_ep_scored)
    # Per-row inputs of the episode_token weights, finished below once the step plan exists.
    mopd_ep_tokens = [_ep_scored[(r["data_source"], r["episode"])] for r in preflight]
    mopd_row_tokens = _row_lens
    mopd_adv = [0.0] * len(preflight)
    mopd_sr_log = None
    mopd_keep_idx = None
    if mopd_sr is not None:
        # Multi-domain online RL (no teachers): only mixed-outcome groups carry an RLOO signal.
        mopd_adv, mopd_sr_log, _keep = task_advantages(preflight, mopd_sr, return_keep=True)
        mopd_keep_idx = [j for j, k in enumerate(_keep) if k]
        if not mopd_keep_idx:
            p.error("every group of this round is all-success or all-failure, so no episode carries a "
                    "training signal; re-sample this round instead of training on zero signal")
        if len(mopd_keep_idx) != len(_keep):
            kept = {(preflight[j]["data_source"], preflight[j]["episode"]) for j in mopd_keep_idx}
            mopd_adv = [mopd_adv[j] for j in mopd_keep_idx]
            mopd_ep_tokens = [mopd_ep_tokens[j] for j in mopd_keep_idx]
            mopd_row_tokens = [mopd_row_tokens[j] for j in mopd_keep_idx]
            mopd_episodes = len(kept)
            mopd_sr_log["calls_dropped_without_signal"] = len(_keep) - len(mopd_keep_idx)
    elif mopd_use_teachers:
        # Pure distillation: drop all-success groups, keep mixed + all-failure groups.
        _keep_k1 = non_all_success_keep(preflight)
        if not any(_keep_k1):
            p.error("every group of this round is all-success, leaving no episodes for distillation; "
                    "re-sample this round instead of training on zero signal")
        if not all(_keep_k1):
            mopd_keep_idx = [j for j, k in enumerate(_keep_k1) if k]
            kept = {(preflight[j]["data_source"], preflight[j]["episode"]) for j in mopd_keep_idx}
            mopd_adv = [mopd_adv[j] for j in mopd_keep_idx]
            mopd_ep_tokens = [mopd_ep_tokens[j] for j in mopd_keep_idx]
            mopd_row_tokens = [mopd_row_tokens[j] for j in mopd_keep_idx]
            mopd_episodes = len(kept)
    # Reward-independent: the k1 control run (no --success_reward) reports the same per-domain
    # scene-group outcome counts as the reward line, so reward-signal density stays comparable.
    mopd_group_log = group_outcome_stats(preflight)
    mopd_rows_expected = len(preflight)
    del preflight, _ep_scored
elif args.teacher_scores:
    p.error("--teacher_scores requires --mopd_config")
if args.success_reward and not args.mopd_config:
    p.error("--success_reward is MOPD-only; the original pipeline carries task advantages in agenticroborl/trainer/rl/build_round.py")

from agenticroborl.data.chat_dataset import prepare_messages  # noqa: E402
import agenticroborl.trainer.loss_norm as _ln  # noqa: E402

# ---- verl settings that are not configurable: cast_forward_inputs=False (vision rotary embedding stays fp32) ----
try:
    import liger_kernel.ops as _lk_ops
    if not hasattr(_lk_ops, "LigerFusedLinearScaledCrossEntropyFunction"):
        _lk_ops.LigerFusedLinearScaledCrossEntropyFunction = None
except Exception:  # noqa: BLE001
    pass
import verl.workers.engine.fsdp.transformer_impl as _ti  # noqa: E402
_MPP = _ti.MixedPrecisionPolicy


def _mpp_no_cast(*a, **kw):
    kw["cast_forward_inputs"] = False
    return _MPP(*a, **kw)


_ti.MixedPrecisionPolicy = _mpp_no_cast

# ---- verl's Qwen3.5 fused head (models/transformers/qwen3_5.py:612-615) takes lm_head.weight.full_tensor(): the
# fp32 MASTER weight, not FSDP's bf16 compute copy. Its forward runs under autocast (bf16 logits) but its backward
# recomputes the logits without autocast (fp32), so log p and its gradient come from different logits; on confident
# tokens (1 - p small) the gradient was off by up to 34% on text-only turns. Pin both passes to bf16,
# as the paper's trainer and the plain HF model compute them.
import verl.utils.experimental.torch_functional as _tf  # noqa: E402
_fwd0, _bwd0 = _tf._fused_linear_for_ppo_fwd, _tf._fused_linear_for_ppo_bwd


def _fwd_bf16(hidden_states, vocab_weights, input_ids, temperature=1.0):
    return _fwd0(hidden_states.to(torch.bfloat16), vocab_weights.to(torch.bfloat16), input_ids, temperature)


def _bwd_bf16(dlog_probs, dentropy, hidden_states, vocab_weights, input_ids, temperature=1.0):
    h, v = _bwd0(dlog_probs, dentropy, hidden_states.to(torch.bfloat16), vocab_weights.to(torch.bfloat16), input_ids, temperature)
    return h.to(hidden_states.dtype), v.to(vocab_weights.dtype)


_tf._fused_linear_for_ppo_fwd, _tf._fused_linear_for_ppo_bwd = _fwd_bf16, _bwd_bf16

# ---- verl's Qwen3.5 fused head (models/transformers/qwen3_5.py:615) calls self.lm_head.weight.full_tensor() with
# grad_placements=None, which wraps each rank's local gradient as Replicate() and slices it locally without any
# reduce-scatter/all-reduce across the 1D or 2D FSDP2 mesh. Passing grad_placements=(Partial(),)*ndim ensures exact
# sum-reduction across all data-parallel ranks (subsequently divided by the data-parallel size: the lm_head .div_ in the training loop).
from torch.distributed.tensor import DTensor as _DTensor, Partial as _DTPartial  # noqa: E402
_orig_full_tensor = _DTensor.full_tensor


def _full_tensor_grad_partial(self, *, grad_placements=None):
    if grad_placements is None and self.requires_grad and torch.is_grad_enabled():
        grad_placements = tuple(_DTPartial() for _ in range(self.device_mesh.ndim))
    return _orig_full_tensor(self, grad_placements=grad_placements)


_DTensor.full_tensor = _full_tensor_grad_partial

from tensordict import TensorDict  # noqa: E402,F401
from transformers import AutoProcessor, AutoConfig  # noqa: E402
import transformers.models.qwen3_5.modeling_qwen3_5 as _mq  # noqa: E402
import transformers.integrations.sdpa_attention as _sa  # noqa: E402
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model, Qwen3_5TextModel, ALL_ATTENTION_FUNCTIONS  # noqa: E402

try:
    import causal_conv1d as _cc1d  # noqa: F401
except ImportError:
    _mq.causal_conv1d_fn = None

_orig_sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]


def _packed_sdpa(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kwargs):
    if isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 1:
        offsets = attention_mask.tolist()
        if len(offsets) <= 2:
            return _orig_sdpa(module, query, key, value, None, dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs)
        outs = [
            _orig_sdpa(module, query[:, :, s:e], key[:, :, s:e], value[:, :, s:e], None,
                       dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs)[0]
            for s, e in zip(offsets[:-1], offsets[1:]) if e > s
        ]
        return torch.cat(outs, dim=1), None
    return _orig_sdpa(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs)


ALL_ATTENTION_FUNCTIONS["sdpa"] = _packed_sdpa
_sa.sdpa_attention_forward = _packed_sdpa
_orig_text_fwd = Qwen3_5TextModel.forward


def _packed_text_fwd(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                     inputs_embeds=None, use_cache=None, **kwargs):
    if attention_mask is None and kwargs.get("cu_seqlens") is not None:
        cu = kwargs.get("cu_seqlens_cpu") if kwargs.get("cu_seqlens_cpu") is not None else kwargs.get("cu_seqlens")
        attention_mask = {"full_attention": cu, "linear_attention": None}
    return _orig_text_fwd(self, input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                          past_key_values=past_key_values, inputs_embeds=inputs_embeds, use_cache=use_cache, **kwargs)


Qwen3_5TextModel.forward = _packed_text_fwd
from verl import DataProto  # noqa: E402
from verl.trainer.config import CheckpointConfig  # noqa: E402
from verl.utils import tensordict_utils as tu  # noqa: E402
from verl.utils.distributed import initialize_global_process_group  # noqa: E402
from verl.workers.config import ActorConfig, FSDPEngineConfig, FSDPOptimizerConfig, HFModelConfig  # noqa: E402
from verl.workers.engine import EngineRegistry  # noqa: E402
from verl.workers.engine.base import maybe_fix_3d_position_ids  # noqa: E402
from verl.workers.utils.losses import ppo_loss  # noqa: E402
from verl.workers.utils.padding import left_right_2_no_padding, no_padding_2_padding  # noqa: E402

from datetime import timedelta  # noqa: E402
import torch.distributed.distributed_c10d as _c10d  # noqa: E402
_c10d.default_pg_nccl_timeout = timedelta(seconds=int(os.environ.get("MOPD_NCCL_TIMEOUT_S", "300")))
initialize_global_process_group()
rank, world = dist.get_rank(), dist.get_world_size()
dev = torch.device("cuda", torch.cuda.current_device())


def log0(*a):
    if rank == 0:
        print(*a, flush=True)


rows = [json.loads(l) for l in open(args.samples)]
_single_norm_meta = None
if mopd_cfg:
    assert len(rows) == mopd_rows_expected, "samples.jsonl changed between validation and loading"
    if mopd_keep_idx is not None:
        rows = [rows[j] for j in mopd_keep_idx]
else:
    if args.tail_batch not in (None, "own"):
        p.error(f"--tail_batch {args.tail_batch!r} is a flag of the paper's rl/train_rl.py (branch v0.1); agenticroborl/trainer/train_verl.py always uses own")
    if args.plan not in (None, "stride"):
        p.error(f"--plan {args.plan!r} is a flag of the paper's rl/train_rl.py (branch v0.1); agenticroborl/trainer/train_verl.py always uses stride")
    if args.mid_resume is not None:
        p.error("--mid_resume is a flag of the paper's rl/train_rl.py (branch v0.1); agenticroborl/trainer/train_verl.py writes mid-round checkpoints only with "
                "--mopd_config (<output_dir>_mid/step_NNNN) and resumes from them automatically")
    _tm_path = os.path.join(os.path.dirname(os.path.abspath(args.samples)), "turn_meta.json")
    _single_turn_meta = json.load(open(_tm_path)) if os.path.exists(_tm_path) else None
    _single_round_mean_w = None
    if _single_turn_meta is not None or (args.expect_intermediate not in (None, "off")) or (args.expect_alpha not in (None, "0", "0.0")):
        if os.environ.get('RPENT_DIR') and os.environ['RPENT_DIR'] not in sys.path:
            sys.path.insert(0, os.environ['RPENT_DIR'])
        from rpent.reward.turn_advantage import check_turn_meta  # noqa: E402
        _tm_norm = check_turn_meta(
            rows, _single_turn_meta, expect_mode=args.expect_intermediate or "off",
            expect_alpha=float(args.expect_alpha or 0.0),
            expect_s_clip=(float(args.expect_s_clip) if args.expect_s_clip is not None else None),
            expect_rules_version=args.expect_rules_version,
        )
        if _tm_norm == "round_mean" and rows:
            _single_round_mean_w = sum(float(r.get("weight", 1.0)) for r in rows) / len(rows)
    _single_norm_meta = _ln.load_meta(args.samples)
    if args.loss_norm == "auto":
        args.loss_norm = "episode_token" if _single_norm_meta is not None else "turn"
    if args.loss_norm == "episode_token" and _single_norm_meta is not None:
        if _single_turn_meta is not None:
            raise ValueError("--loss_norm episode_token with turn_meta.json is not supported")
        _ln.check_episode_token(rows, _single_norm_meta)
    elif args.loss_norm != "episode_token" and _single_norm_meta is not None:
        raise ValueError("norm_meta.json requires --loss_norm episode_token")
N, B = len(rows), args.global_batch
n_steps = -(-N // B)
if args.max_steps > 0:
    n_steps = min(n_steps, args.max_steps)
assert B % world == 0, f"--global_batch {B} must be a multiple of the world size {world} (as in the paper's trainer)"
gas = B // world
plan = [[[min(s * B + r + k * world, N) for k in range(gas)] for r in range(world)] for s in range(n_steps)]
if torch.cuda.is_available():
    _gpu_gb = torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3)
    _local_gpus = int(args.gpus_per_node or os.environ.get("LOCAL_WORLD_SIZE") or torch.cuda.device_count())
else:
    _gpu_gb, _local_gpus = 80.0, 1
_fsdp_sz = _local_gpus if (_gpu_gb >= 100.0 and world > _local_gpus and _local_gpus > 0 and world % _local_gpus == 0) else -1
if _gpu_gb >= 230.0:
    _mb_cands, _pmb_cands, _sub_ckpt_thresh = (4, 2, 1), (8, 4, 2, 1), 120000
elif _gpu_gb >= 170.0:
    _mb_cands, _pmb_cands, _sub_ckpt_thresh = (2, 1), (4, 2, 1), 65000
elif _gpu_gb >= 100.0:
    _mb_cands, _pmb_cands, _sub_ckpt_thresh = (2, 1), (4, 2, 1), 45000
else:
    _mb_cands, _pmb_cands, _sub_ckpt_thresh = (1,), (1,), 0
if args.micro_batch == 1 and not args.dump_dir:
    args.micro_batch = next((c for c in _mb_cands if gas % c == 0), 1)
if args.micro_batch < 1 or gas % args.micro_batch:
    p.error(f"--micro_batch {args.micro_batch} must be >= 1 and divide gas = global_batch/world = {gas}")
prepass_mb = next((c for c in _pmb_cands if c >= args.micro_batch and gas % c == 0), args.micro_batch)
log0(f"[verl] samples={N} world={world} B={B} gas={gas} gpu_gb={_gpu_gb:.1f} fsdp_size={_fsdp_sz} micro_batch={args.micro_batch} prepass_mb={prepass_mb} sub_ckpt_thresh={_sub_ckpt_thresh} steps={n_steps} loss_norm={args.loss_norm} lr={args.lr}")

# MOPD episode_token weights (losses.episode_token_weight): every row belongs to exactly one step,
# so the weight is fixed per row once the plan is known. The step's own token total cancels verl's
# division by batch_num_tokens, so an episode's contribution never depends on its batch mates.
# Domain-balanced effective episode count (len(domains) * M_domain) ensures 50:50 LIBERO:RoboCasa weight
# even when Mix-RL prunes different numbers of uniform groups per domain, and equals mopd_episodes
# identically whenever both domains have equal episode counts.
mopd_w = None
if mopd_cfg and mopd_ep_weighted:
    _active_doms = sorted({r["data_source"] for r in rows})
    if len(_active_doms) < len(mopd_cfg.get("teachers", {})):
        log0(f"[verl] WARNING: only {len(_active_doms)} domain(s) retained after group filtering: {_active_doms}")
    _ep_denom = domain_balanced_episode_denominators(rows)
    _step_denom_rows = min(B, N)
    mopd_w = [None] * N
    for _s in range(n_steps):
        _step_rows = list(range(_s * B, min((_s + 1) * B, N)))
        _S = sum(mopd_row_tokens[i] for i in _step_rows)
        for i in _step_rows:
            mopd_w[i] = episode_token_weight(_S, mopd_ep_tokens[i], _step_denom_rows, N, _ep_denom[i])

processor = AutoProcessor.from_pretrained(args.model_path)
hf_cfg = AutoConfig.from_pretrained(args.model_path)
# an empty Qwen3_5Model shell (no layers, no weights) carrying the config: its own get_rope_index and the helpers it
# calls (get_vision_position_ids, ...) work unchanged
_rope_holder = Qwen3_5Model.__new__(Qwen3_5Model)
torch.nn.Module.__init__(_rope_holder)
_rope_holder.config = hf_cfg
get_rope_index = _rope_holder.get_rope_index

# episode token totals (episode_token mode): sampled output tokens of each episode in the round
_ep_tok = {}
_gate_a_rerender = _ln.gate_a_rerender(args.gate_a_rerender, bool(mopd_cfg))


def load_sample(i):
    r = rows[i]
    ep = r["episode_dir"]
    rec = json.loads(gzip.decompress(open(os.path.join(ep, "rl_turns", r["turn_file"]), "rb").read()))
    msgs, images = prepare_messages({"messages": rec["messages"]}, root=ep)
    tools = rec["request"].get("tools")
    prefix = processor.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=False)
    _img_pad = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    _raw_p = processor.tokenizer.encode(prefix, add_special_tokens=False)
    if _gate_a_rerender and [t for t in _raw_p if t != _img_pad] != [t for t in rec["prompt_token_ids"] if t != _img_pad]:
        for _m in msgs:
            _c = _m.get("content")
            if isinstance(_c, list):
                _imgs = ["<|vision_start|><|image_pad|><|vision_end|>" for _it in _c if _it.get("type") in ("image", "image_ref")]
                _txts = [str(_it.get("text", "")) for _it in _c if _it.get("type") not in ("image", "image_ref")]
                _tp = "\n".join(_txts)
                _m["content"] = "\n".join(_imgs + ([_tp] if _tp else [])) if _imgs else _tp
        prefix = processor.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=False)
    enc = processor(text=[prefix], images=images if images else None, return_tensors="pt")
    p_ids = enc["input_ids"][0]
    ok = p_ids.tolist() == rec["prompt_token_ids"]
    o_ids = torch.tensor(rec["output_token_ids"], dtype=torch.long)
    lp_v = torch.tensor(rec["output_logprobs"], dtype=torch.float32)
    if args.max_train_output and o_ids.numel() > args.max_train_output:
        o_ids, lp_v = o_ids[: args.max_train_output], lp_v[: args.max_train_output]
    elif not mopd_cfg and args.loss_norm == "episode_token" and _single_norm_meta is not None and ok:
        _ln.check_row_tokens(r, o_ids.numel())
    full = torch.cat([p_ids, o_ids])[None]
    L = full.shape[1]
    mmt = enc.get("mm_token_type_ids")
    mmt_full = torch.cat([mmt[0], torch.zeros(o_ids.numel(), dtype=mmt.dtype)])[None] if mmt is not None else torch.zeros_like(full)
    pos3, _ = get_rope_index(input_ids=full, mm_token_type_ids=mmt_full, image_grid_thw=enc.get("image_grid_thw"),
                             attention_mask=torch.ones_like(full))
    pos = torch.cat([torch.arange(L).view(1, 1, L), pos3.view(3, 1, L).transpose(0, 1)], dim=1)[0]  # (4, L)
    mm = None
    if "pixel_values" in enc:
        mm = {"pixel_values": enc["pixel_values"], "image_grid_thw": enc["image_grid_thw"]}
        thw = enc["image_grid_thw"]
        mm["images_seqlens"] = torch.repeat_interleave(thw[:, 1] * thw[:, 2], thw[:, 0])
    sample = {"i": i, "p_ids": p_ids, "o_ids": o_ids, "lp_vllm": lp_v, "pos": pos, "mm": mm, "ok": ok,
              "task_success": bool(r.get("task_success")),
              "adv": 0.0 if mopd_cfg else float(r["advantage"]),
              "w": (1.0 if mopd_cfg else float(r["weight"])) if ok else 0.0, "ep": r["episode"]}
    if mopd_cfg and mopd_use_teachers:
        if mopd_sr is not None and r.get("task_success") is True:
            sample["teacher_lp"] = [0.0] * o_ids.numel()
        else:
            sample["teacher_lp"] = read_scores(r, mopd_cfg, args.teacher_scores, _rec=rec)
    return sample


def make_batch(samples, adv_coef, old_lp=None, is_w=None, active=None):
    """padded verl batch (left-padded prompts, right-padded responses) -> no-padding TensorDict"""
    P = max(s["p_ids"].numel() for s in samples)
    R = max(s["o_ids"].numel() for s in samples)
    n = len(samples)
    input_ids = torch.zeros(n, P + R, dtype=torch.long)
    attn = torch.zeros(n, P + R, dtype=torch.long)
    pos = torch.zeros(n, 4, P + R, dtype=torch.long)
    resp = torch.zeros(n, R, dtype=torch.long)
    rmask = torch.zeros(n, R, dtype=torch.long)
    oldt = torch.zeros(n, R)
    advt = torch.zeros(n, R)
    isw = torch.zeros(n, R)
    for j, s in enumerate(samples):
        pl, ol = s["p_ids"].numel(), s["o_ids"].numel()
        input_ids[j, P - pl:P] = s["p_ids"]; input_ids[j, P:P + ol] = s["o_ids"]
        attn[j, P - pl:P + ol] = 1
        pos[j, :, P - pl:P + ol] = s["pos"]
        resp[j, :ol] = s["o_ids"]; rmask[j, :ol] = 1
        advt[j, :ol] = adv_coef[j]
        if old_lp is not None:
            oldt[j, :ol] = old_lp[j]
        if is_w is not None:
            isw[j, :ol] = is_w[j]
    d = {"input_ids": input_ids, "prompts": input_ids[:, :P], "attention_mask": attn, "position_ids": pos,
         "responses": resp, "response_mask": rmask, "old_log_probs": oldt, "advantages": advt}
    if is_w is not None:
        d["rollout_is_weights"] = isw
    if mopd_cfg:
        if mopd_use_teachers:
            add_teacher_tensors(d, samples, P, R, active if active is not None else [True] * n)
        elif active is not None:
            for j, enabled in enumerate(active):
                if not enabled:
                    d["response_mask"][j].zero_()
    mm = np.empty(n, dtype=object)
    for j, s in enumerate(samples):
        mm[j] = s["mm"]
    data = DataProto.from_dict(tensors=d, non_tensors={"multi_modal_inputs": mm}, meta_info={"temperature": 1.0})
    td = left_right_2_no_padding(data.to_tensordict())
    # torch 2.13: as_nested_tensor on a single (4, L) component picks the 4-row dim as the ragged one (ragged_idx 1), so
    # the engine's position_ids.values() comes out transposed for one-sample micro-batches. Rebuild it with the
    # sequence dim ragged (jagged_dim 2), identical to what verl gets for >= 2 samples of different lengths.
    vals = torch.cat([s["pos"] for s in samples], dim=1)
    td["position_ids"] = torch.nested.nested_tensor_from_jagged(vals, td["input_ids"].offsets(), jagged_dim=2)
    _mb = prepass_mb if old_lp is None else args.micro_batch
    if old_lp is not None:
        _pair_cap = 220000 if _gpu_gb >= 230.0 else (140000 if _gpu_gb >= 170.0 else 95000)
        while True:
            _loc_max = max(sum(s["p_ids"].numel() + s["o_ids"].numel() for s in samples[_i:_i + _mb])
                           for _i in range(0, len(samples), _mb))
            _t_max = torch.tensor([_loc_max], device=dev, dtype=torch.long)
            if dist.is_initialized():
                dist.all_reduce(_t_max, op=dist.ReduceOp.MAX)
            if _mb <= 1 or _t_max.item() <= _pair_cap:
                break
            _mb //= 2
        if _gpu_gb >= 230.0 and not args.no_grad_ckpt:
            _tok_k = max(_t_max.item() / 1000.0, 1.0)
            _unckpt_n = max(0, min(32, int((205.0 - 13.0 - 0.95 * _tok_k) // (0.26 * _tok_k))))
            for _li, _lyr in enumerate(engine.module.model.language_model.layers):
                _lyr.gradient_checkpointing = (_li >= _unckpt_n)
    tu.assign_non_tensor(td, global_batch_size=B, use_remove_padding=True, use_dynamic_bsz=False,
                         max_token_len_per_gpu=None, micro_batch_size_per_gpu=_mb, use_fused_kernels=not args.no_fused_kernels,
                         calculate_entropy=False)
    return td.to(dev)


# ---- engine ----
model_cfg = HFModelConfig(path=args.model_path, load_tokenizer=False, use_remove_padding=True,
                          enable_gradient_checkpointing=not args.no_grad_ckpt, use_fused_kernels=not args.no_fused_kernels,
                          fused_kernel_options={"impl_backend": "torch"},   # chunked head + log p (the paper's trainer: --ce_chunk)
                          override_config={"attn_implementation": args.attn})
eng_cfg = FSDPEngineConfig(strategy="fsdp2", fsdp_size=_fsdp_sz, model_dtype="fp32",
                           mixed_precision={"param_dtype": "bf16", "reduce_dtype": "fp32", "buffer_dtype": "fp32"},
                           use_dynamic_bsz=False, micro_batch_size_per_gpu=args.micro_batch, use_fused_kernels=not args.no_fused_kernels,
                           use_remove_padding=True, use_torch_compile=False, forward_only=False)
# Gradient accumulation with deferred sync (FSDP2 no-sync on non-final micro-batches) crashes in post_backward
# ("'FSDPParam' object has no attribute '_unsharded_param'" with >= 2 micro-batches per rank): the fused head reads
# lm_head.weight outside FSDP's unshard. Reduce-scatter on every micro-batch instead (sharded grads accumulate).
try:
    object.__setattr__(eng_cfg, "use_no_sync_for_gradient_accumulation", False)
except Exception:  # noqa: BLE001
    setattr(eng_cfg, "use_no_sync_for_gradient_accumulation", False)
opt_cfg = FSDPOptimizerConfig(lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0, clip_grad=1.0,
                              lr_scheduler_type="constant", lr_warmup_steps=0, total_training_steps=max(n_steps, 1))
ckpt_cfg = CheckpointConfig(save_contents=["hf_model"])
engine = EngineRegistry.new(model_type="language_model", backend="fsdp2", model_config=model_cfg,
                            engine_config=eng_cfg, optimizer_config=opt_cfg, checkpoint_config=ckpt_cfg)
engine.initialize()
if not args.no_grad_ckpt:
    for _m in engine.module.modules():
        if _m.__class__.__name__ == "Qwen3_5MLP":
            _f = _m.forward
            def _wrap_mlp(_f=_f):
                def _wrapped(x, *a, **k):
                    if isinstance(x, torch.Tensor) and x.ndim == 3 and x.shape[1] > 32768:
                        return torch.cat([_f(x[:, _i:_i + 32768], *a, **k)
                                          for _i in range(0, x.shape[1], 32768)], dim=1)
                    return _f(x, *a, **k)
                return _wrapped
            _m.forward = _wrap_mlp()
    if _gpu_gb < 170.0:
        from verl.utils.activation_offload import enable_activation_offloading  # noqa: E402
        enable_activation_offloading(engine.module.model.language_model, "fsdp2", True)
n_frozen = n_train = 0
for name, prm in engine.module.named_parameters():
    frz = ".visual." in name and ".merger" not in name
    prm.requires_grad_(not frz)
    if frz:
        n_frozen += prm.numel()
    else:
        n_train += prm.numel()
log0(f"[verl] engine ready: trainable {n_train / 1e9:.3f} B (local shards), frozen {n_frozen / 1e9:.3f} B")

# ---- model + optimizer state: torch DCP, same layout as the paper's trainer ({"model", "optim"}); independent of world size
import shutil, subprocess  # noqa: E401,E402
import torch.distributed.checkpoint as dcp  # noqa: E402
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict, get_model_state_dict, StateDictOptions  # noqa: E402
if args.resume:
    sd_m, sd_o = get_state_dict(engine.module, engine.optimizer)
    state = {"model": sd_m, "optim": sd_o}
    dcp.load(state, checkpoint_id=os.path.join(args.resume, "dcp"))
    set_state_dict(engine.module, engine.optimizer, model_state_dict=state["model"], optim_state_dict=state["optim"])
    del state, sd_m, sd_o
    log0(f"[verl] resumed weights + optimizer from {args.resume}")
else:
    log0(f"[verl] fresh optimizer, weights from {args.model_path}")

_lm_head_w0_local = None
for _n, _p in engine.module.named_parameters():
    if _n.endswith("lm_head.weight"):
        _lm_head_w0_local = (_p.to_local() if hasattr(_p, "to_local") else _p).detach().float().cpu().clone()
        break


def _check_lm_head_health(tag, check_weight_delta=False):
    _max_r = 0.0
    _max_dw = 0.0
    for _n, _p in engine.module.named_parameters():
        if not _n.endswith("lm_head.weight"):
            continue
        _st = engine.optimizer.state.get(_p)
        if _st and "exp_avg" in _st and "exp_avg_sq" in _st:
            _ea, _eq = _st["exp_avg"], _st["exp_avg_sq"]
            _ea_l = (_ea.to_local() if hasattr(_ea, "to_local") else _ea).detach().float()
            _eq_l = (_eq.to_local() if hasattr(_eq, "to_local") else _eq).detach().float()
            if _ea_l.numel() > 0:
                _r = (_ea_l.abs() / (_eq_l.clamp_min(0.0).sqrt() + 1e-8)).max().item()
                _max_r = max(_max_r, float(_r))
        if check_weight_delta and _lm_head_w0_local is not None:
            _w_l = (_p.to_local() if hasattr(_p, "to_local") else _p).detach().float().cpu()
            if _w_l.shape == _lm_head_w0_local.shape and _w_l.numel() > 0:
                _max_dw = max(_max_dw, float((_w_l - _lm_head_w0_local).abs().max().item()))
    _t = torch.tensor([_max_r, _max_dw], device=dev, dtype=torch.float64)
    if dist.is_initialized():
        dist.all_reduce(_t, op=dist.ReduceOp.MAX)
    _glob_r, _glob_dw = float(_t[0].item()), float(_t[1].item())
    _dw_lim = max(10.0 * max(n_steps, 1) * float(args.lr), 4e-4)
    log0(f"[lm_head_guard] tag={tag} max_m_over_sqrt_v={_glob_r:.4f} max_abs_dw={_glob_dw:.6f} dw_limit={_dw_lim:.6f}")
    if not math.isfinite(_glob_r) or _glob_r > 50.0:
        raise RuntimeError(f"Training stopped ({tag}): lm_head optimizer state corrupted: max |m|/(sqrt(v)+1e-8) = {_glob_r:.2f} > 50.0")
    if check_weight_delta and (not math.isfinite(_glob_dw) or _glob_dw > _dw_lim):
        raise RuntimeError(f"Training stopped ({tag}): lm_head weight delta {_glob_dw:.6f} > {_dw_lim:.6f}")
    return {"max_m_over_sqrt_v": _glob_r, "max_abs_dw": _glob_dw, "dw_limit": _dw_lim}


if args.resume:
    _check_lm_head_health("after_resume_load", check_weight_delta=False)

actor_cfg = ActorConfig(strategy="fsdp2", rollout_n=1, ppo_micro_batch_size_per_gpu=args.micro_batch, ppo_mini_batch_size=B,
                        clip_ratio_low=args.eps_low, clip_ratio_high=args.eps_high, clip_ratio_c=args.dual_clip,
                        loss_agg_mode="token-sum", use_kl_loss=False, entropy_coeff=0.0)
_active_distill_coef = 1.0 if (mopd_cfg and mopd_use_teachers) else 0.0
loss_fn = create_loss(actor_cfg, use_task_rewards=bool(mopd_cfg and mopd_sr),
                      distillation_loss_coef=args.distillation_coef,
                      adv_min_clamp=args.opd_adv_min_clamp,
                      adv_max_clamp=args.opd_adv_max_clamp) if mopd_cfg \
    else functools.partial(ppo_loss, config=actor_cfg)

# PROBE names for the parity dump: fp32 values of a few parameters before and after step 1
PROBE = ["model.language_model.layers.0.mlp.down_proj.weight", "model.language_model.layers.3.self_attn.q_proj.weight",
         "model.language_model.layers.1.linear_attn.in_proj_qkv.weight", "model.language_model.layers.31.mlp.up_proj.weight",
         "model.visual.merger.linear_fc1.weight", "model.language_model.norm.weight"]


def probe_params():
    out = {}
    for name, prm in engine.module.named_parameters():
        if name in PROBE:
            full = prm.full_tensor() if hasattr(prm, "full_tensor") else prm
            if rank == 0:
                out[name] = full.detach().float().cpu().clone()
    return out


# ---- pre-pass: pi_old under the starting weights + gate-B statistics ----
t0 = time.time()
# padding entries (index N) train a real row of their step with weight 0, so every rank runs the same collectives
mine_real, pad_row, mine = _ln.rank_rows(plan, rank, N, B)
mine_real_set = set(mine_real)
cache = {}
old = {}
gb = {"n_tok": 0, "sum_abs": 0.0, "max_abs": 0.0, "gate_a_bad": 0, "n": 0}
prepass_dir = (args.output_dir + "_prepass") if (mopd_cfg and args.output_dir and not args.dump_dir) else None
mid_dir = (args.output_dir + "_mid") if (mopd_cfg and args.output_dir and not args.dump_dir) else None
restored = {}
if prepass_dir:
    _pp_meta = {"N": N, "B": B, "samples_sha256": _samples_sha, "model_path": os.path.realpath(args.model_path),
                "resume": os.path.realpath(args.resume) if args.resume else None, "max_train_output": args.max_train_output}
    if rank == 0:
        os.makedirs(prepass_dir, exist_ok=True)
        _pp_meta_path = os.path.join(prepass_dir, "meta.json")
        _pp_valid = False
        if os.path.isfile(_pp_meta_path):
            try:
                _pp_valid = (json.load(open(_pp_meta_path)) == _pp_meta)
            except Exception:  # noqa: BLE001
                _pp_valid = False
        if not _pp_valid:
            for _cf in os.listdir(prepass_dir):
                if _cf.startswith("chunk_") and _cf.endswith(".pt"):
                    try:
                        os.remove(os.path.join(prepass_dir, _cf))
                    except OSError:
                        pass
            json.dump(_pp_meta, open(_pp_meta_path, "w"))
        for _cf in sorted(os.listdir(prepass_dir)):
            if _cf.startswith("chunk_") and _cf.endswith(".pt"):
                try:
                    restored.update(torch.load(os.path.join(prepass_dir, _cf), map_location="cpu", weights_only=False))
                except Exception:  # noqa: BLE001
                    pass
    _bcast = [restored]
    dist.broadcast_object_list(_bcast, src=0)
    restored = _bcast[0]
    for i in mine:
        if i in restored:
            _lp, _nt, _sa, _ma, _bad = restored[i]
            old[i] = _lp
            if i in mine_real_set:
                gb["n_tok"] += _nt; gb["sum_abs"] += _sa; gb["max_abs"] = max(gb["max_abs"], _ma)
                gb["gate_a_bad"] += _bad; gb["n"] += 1
log0("[prepass] " + json.dumps({"event": "start", "batches": n_steps, "local_samples": len(mine),
                                "restored_global": len(restored)}))
# One infer_batch per optimizer step with this rank's gas entries (padding -> the step's pad row): every rank makes
# exactly n_steps calls with gas micro-batches each, so the FSDP collectives stay aligned. (A per-row loop over the
# de-duplicated set deadlocks when a rank whose real row is also the tail step's pad row makes one call
# fewer than the others.)
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
_pending_chunk = {}
with engine.eval_mode(), ThreadPoolExecutor(max_workers=4) as _load_pool:
    _pp_futs = {}

    def _pp_submit(step_idx):
        if step_idx >= n_steps:
            return
        _step_g = {i if i < N else step_idx * B for r in range(world) for i in plan[step_idx][r]}
        if restored and all(i in restored for i in _step_g):
            return
        for _i in dict.fromkeys(i if i < N else pad_row[step_idx] for i in plan[step_idx][rank]):
            if _i not in cache and _i not in _pp_futs:
                _pp_futs[_i] = _load_pool.submit(load_sample, _i)

    _pp_submit(0)
    for s_ in range(n_steps):
        _step_global = {i if i < N else s_ * B for r in range(world) for i in plan[s_][r]}
        if restored and all(i in restored for i in _step_global):
            _pp_submit(s_ + 1)
            continue
        batch_t0 = time.time()
        _pp_submit(s_)
        _pp_submit(s_ + 1)
        rows_s = [i if i < N else pad_row[s_] for i in plan[s_][rank]]
        for i in dict.fromkeys(rows_s):
            if i not in cache:
                cache[i] = _pp_futs.pop(i).result() if i in _pp_futs else load_sample(i)
        smp_s = [cache[i] for i in rows_s]
        td = make_batch(smp_s, [0.0] * len(smp_s))
        out = engine.infer_batch(td)
        lps = no_padding_2_padding(out["model_output"]["log_probs"], td)
        for j, (i, s) in enumerate(zip(rows_s, smp_s)):
            lp = lps[j, : s["o_ids"].numel()].float().cpu()
            d = (lp - s["lp_vllm"]).abs()
            _nt, _sa, _ma, _bad = int(d.numel()), float(d.sum()), float(d.max()), int(not s["ok"])
            _pending_chunk[i] = (lp, _nt, _sa, _ma, _bad)
            if i in old:
                continue
            old[i] = lp
            if i in mine_real_set:
                gb["n_tok"] += _nt; gb["sum_abs"] += _sa; gb["max_abs"] = max(gb["max_abs"], _ma)
                gb["gate_a_bad"] += _bad; gb["n"] += 1
        del td, out, lps
        # Keep the earliest steps in cache so updates (which start at step 0) hit cache immediately;
        # only drop tail steps beyond 512 entries when CPU memory is tight.
        if len(cache) > 512 and not args.dump_dir and mopd_cfg:
            _keep_next = set(dict.fromkeys(i if i < N else pad_row[s_ + 1] for i in plan[s_ + 1][rank])) if (s_ + 1) < n_steps else set()
            for _ev in list(cache.keys())[512:]:
                if _ev not in _keep_next:
                    cache.pop(_ev, None)
        log0("[prepass] " + json.dumps({"event": "batch_done", "batch": s_ + 1, "batches": n_steps,
                                        "local_samples_done": len(old), "local_tokens_done": gb["n_tok"],
                                        "batch_s": round(time.time() - batch_t0, 1),
                                        "elapsed_s": round(time.time() - t0, 1)}))
        if prepass_dir and _pending_chunk and ((s_ + 1) % 4 == 0 or s_ == n_steps - 1):
            _all_c = [None] * world
            dist.all_gather_object(_all_c, _pending_chunk)
            _pending_chunk.clear()
            if rank == 0:
                _merged = {k: v for c in _all_c if c for k, v in c.items()}
                _cf_tmp = os.path.join(prepass_dir, f"chunk_{s_:04d}.pt.tmp")
                torch.save(_merged, _cf_tmp)
                os.replace(_cf_tmp, os.path.join(prepass_dir, f"chunk_{s_:04d}.pt"))
    if prepass_dir and _pending_chunk:
        _all_c = [None] * world
        dist.all_gather_object(_all_c, _pending_chunk)
        _pending_chunk.clear()
        if rank == 0:
            _merged = {k: v for c in _all_c if c for k, v in c.items()}
            _cf_tmp = os.path.join(prepass_dir, f"chunk_{n_steps:04d}.pt.tmp")
            torch.save(_merged, _cf_tmp)
            os.replace(_cf_tmp, os.path.join(prepass_dir, f"chunk_{n_steps:04d}.pt"))
del restored
torch.cuda.empty_cache()
allg = [None] * world
dist.all_gather_object(allg, gb)
gate_b = {"samples": sum(g["n"] for g in allg), "gate_a_bad": sum(g["gate_a_bad"] for g in allg),
          "tokens": sum(g["n_tok"] for g in allg),
          "mean_abs_dlogp": sum(g["sum_abs"] for g in allg) / max(sum(g["n_tok"] for g in allg), 1),
          "max_abs_dlogp": max(g["max_abs"] for g in allg), "prepass_s": round(time.time() - t0, 1)}
log0("[gateB] " + json.dumps(gate_b))
if mopd_cfg and gate_b["gate_a_bad"]:
    raise ValueError("Training stopped: student prompt replay did not match recorded rollout tokens")
if args.dump_dir:
    os.makedirs(args.dump_dir, exist_ok=True)
    torch.save({"old": old, "vllm": {i: cache[i]["lp_vllm"] for i in mine}}, os.path.join(args.dump_dir, f"old_rank{rank}.pt"))

# episode token totals over the whole round (episode_token mode)
if not mopd_cfg and args.loss_norm == "episode_token":
    loc = _ln.local_episode_tokens(mine, lambda i: rows[i]["episode"], lambda i: old[i].numel())
    allt = [None] * world
    dist.all_gather_object(allt, loc)
    for t in allt:
        for k, v in t.items():
            _ep_tok[k] = _ep_tok.get(k, 0) + v
M_EP = len({r["episode"] for r in rows})

# ---- updates ----
history = []
start_step = 0
if mid_dir:
    _rmid = [None, None]
    if rank == 0 and os.path.isdir(mid_dir):
        for _sd in sorted(os.listdir(mid_dir), reverse=True):
            _sp = os.path.join(mid_dir, _sd)
            if _sd.startswith("step_") and os.path.isfile(os.path.join(_sp, "COMPLETE")) and os.path.isfile(os.path.join(_sp, "meta.json")) and os.path.isfile(os.path.join(_sp, "dcp", ".metadata")):
                try:
                    _m = json.load(open(os.path.join(_sp, "meta.json")))
                    if (_m.get("N") == N and _m.get("global_batch") == B and _m.get("n_steps") == n_steps
                            and _m.get("samples_sha256") in (None, _samples_sha)):
                        _rmid = [_sp, _m]
                        break
                except Exception:  # noqa: BLE001
                    pass
    dist.broadcast_object_list(_rmid, src=0)
    if _rmid[0] is not None:
        sd_m, sd_o = get_state_dict(engine.module, engine.optimizer)
        _st = {"model": sd_m, "optim": sd_o}
        dcp.load(_st, checkpoint_id=os.path.join(_rmid[0], "dcp"))
        set_state_dict(engine.module, engine.optimizer, model_state_dict=_st["model"], optim_state_dict=_st["optim"])
        del _st, sd_m, sd_o
        start_step = int(_rmid[1]["step"])
        history = list(_rmid[1]["history"])
        _check_lm_head_health(f"after_mid_load_step_{start_step}", check_weight_delta=True)
        log0(f"[verl] resumed mid-round checkpoint from {_rmid[0]} at step {start_step}/{n_steps}")
p_before = probe_params() if args.dump_dir else {}
with ThreadPoolExecutor(max_workers=4) as _update_load_pool:
    _upd_futs = {}

    def _upd_submit(step_idx):
        if step_idx >= n_steps:
            return
        for _i in dict.fromkeys(i if i < N else pad_row[step_idx] for i in plan[step_idx][rank]):
            if _i not in cache and _i not in _upd_futs:
                _upd_futs[_i] = _update_load_pool.submit(load_sample, _i)

    _upd_submit(start_step)
    for s_ in range(start_step, n_steps):
        ts = time.time()
        _upd_submit(s_)
        _upd_submit(s_ + 1)
        idx = plan[s_][rank]
        for i in dict.fromkeys(i if i < N else pad_row[s_] for i in idx):
            if i not in cache:
                cache[i] = _upd_futs.pop(i).result() if i in _upd_futs else load_sample(i)
        if not args.dump_dir and len(idx) >= 4 and len(idx) % 2 == 0:
            _srt = sorted(idx, key=lambda i: (
                cache[i if i < N else pad_row[s_]]["p_ids"].numel()
                + cache[i if i < N else pad_row[s_]]["o_ids"].numel()
            ))
            idx = [x for pair in zip(_srt[:len(_srt) // 2], reversed(_srt[len(_srt) // 2:])) for x in pair]
        real = [i < N for i in idx]
        _rows_u = [i if i < N else pad_row[s_] for i in idx]
        smp = [cache[i] for i in _rows_u]
        oldl = [old[s["i"]] for s in smp]
        if mopd_cfg:
            # No old task advantages or legacy TIS clipping enter the MOPD objective; the advantages
            # column carries only this round's task advantage (the baselined success reward, zeros
            # without --success_reward) and rollout_is_weights only
            # the episode_token weights (absent in turn mode). Mask repeated tail rows out of BOTH the
            # loss and token-mean denominator.
            adv = [mopd_adv[i] if i < N else 0.0 for i in idx]
            isw = [torch.tensor([mopd_w[i if i < N else pad_row[s_]]]) for i in idx] if mopd_w else None
            td = make_batch(smp, adv, oldl, isw, active=[rl and s["ok"] for s, rl in zip(smp, real)])
        else:
            step_rows = list(range(s_ * B, min((s_ + 1) * B, N)))
            # Original pipeline normalization and rollout correction belong only to its PPO branch.
            Dt = torch.tensor([sum(s["w"] for s, rl in zip(smp, real) if rl)], device=dev, dtype=torch.float64)
            dist.all_reduce(Dt)
            D = max(float(len(step_rows) * _single_round_mean_w if _single_round_mean_w is not None else Dt), 1e-8)
            coef = []
            for s, rl in zip(smp, real):
                if not rl or s["w"] == 0.0:
                    coef.append(0.0); continue
                if args.loss_norm == "turn":
                    c = s["w"] / (s["o_ids"].numel() * D)
                else:
                    c = _ln.episode_token_coef(_ep_tok[s["ep"]], s_, B, N, M_EP)
                coef.append(s["adv"] * c)
            isw = [torch.clamp(torch.exp(old[s["i"]] - s["lp_vllm"]), max=args.tis_cap) for s in smp]
            td = make_batch(smp, coef, oldl, isw)
        # engine.train_batch (verl/workers/engine/base.py:113-132) split open for one fix:
        # verl's Qwen3.5 fused head (models/transformers/qwen3_5.py:613-615) reads lm_head.weight.full_tensor() outside
        # FSDP's own unshard/reduce, so that gradient arrives SUMMED over the data-parallel ranks while every other
        # parameter is AVERAGED (lm_head gradient scales by world_size on 2+ GPUs while all other groups match within 0.1%).
        # Divide it by the dp size before clipping.
        with engine.train_mode():
            maybe_fix_3d_position_ids(td)
            engine.optimizer_zero_grad()
            out = engine.forward_backward_batch(td, loss_fn, forward_only=False)
            if not args.no_fused_kernels:   # the plain head goes through FSDP and is averaged already
                for _n, _p in engine.module.named_parameters():
                    if _p.grad is not None and _n.endswith("lm_head.weight"):
                        _p.grad.div_(engine.get_data_parallel_size())
            gn = engine.optimizer_step()
            out["metrics"]["grad_norm"] = float(gn)
        m = out.get("metrics", {}) if isinstance(out, dict) else {}
        rec = {"step": s_ + 1, "step_s": round(time.time() - ts, 1)}
        loc = {}
        for k, v in m.items():
            try:
                if hasattr(v, "aggregate"):
                    x = v.aggregate()
                elif isinstance(v, (list, tuple)):
                    _vals = [float(z.item() if torch.is_tensor(z) else z) for z in v]
                    x = (min(_vals) if k.endswith("_min") else (max(_vals) if k.endswith("_max") else sum(_vals) / len(_vals))) if _vals else None
                else:
                    x = v
                loc[k] = float(x.item() if torch.is_tensor(x) else x)
            except Exception:  # noqa: BLE001
                loc[k] = None
        if torch.cuda.is_available():
            # _max/_min suffixes are reduced by max/min below, so these stay per-step worst cases.
            loc["mem_peak_gb_max"] = torch.cuda.max_memory_allocated() / 2 ** 30
            loc["mem_reserved_gb_max"] = torch.cuda.max_memory_reserved() / 2 ** 30
            loc["mem_resident_gb_max"] = torch.cuda.memory_allocated() / 2 ** 30
            loc["mem_total_gb_max"] = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / 2 ** 30
            loc["tok_max"] = float(max((s["o_ids"].numel() + s["p_ids"].numel()) for s in smp))
            torch.cuda.reset_peak_memory_stats()
        for _ri in _rows_u:
            cache.pop(_ri, None)
        allm = [None] * world
        dist.all_gather_object(allm, loc)
        for k in sorted(set().union(*(d.keys() for d in allm))):
            xs = [d.get(k) for d in allm if d.get(k) is not None]
            if xs:
                summed = k.endswith("pg_loss") or (mopd_cfg and k == "distillation/loss")
                if mopd_cfg and k.endswith("_min"):
                    rec[k] = min(xs)
                elif mopd_cfg and k.endswith("_max"):
                    rec[k] = max(xs)
                else:
                    rec[k] = sum(xs) if summed else (xs[0] if k == "grad_norm" else sum(xs) / len(xs))
        # the paper trainer's field names (its loss = verl's token-sum pg_loss / dp size)
        if mopd_cfg:
            # verl computes its task PG term even with the task channel shut (losses.py:248-255) and only
            # then discards it, so "actor/pg_loss" is reported either way. Count it in the optimised total
            # ONLY when the channel is actually open, otherwise "loss" would not be what is minimised.
            rec["loss_distillation"] = (rec.get("distillation/loss") or 0.0) / world if mopd_use_teachers else 0.0
            rec["loss_task"] = (rec.get("actor/pg_loss") or 0.0) / world if mopd_sr else 0.0
            rec["loss"] = _active_distill_coef * rec["loss_distillation"] + rec["loss_task"]
        elif "actor/pg_loss" in rec:
            rec["loss"] = rec["actor/pg_loss"] / world
        metric_prefix = "distillation" if (mopd_cfg and mopd_use_teachers) else "actor"
        rec["clipfrac"] = rec.get(f"{metric_prefix}/pg_clipfrac")
        rec["approx_kl"] = rec.get(f"{metric_prefix}/ppo_kl")
        if not mopd_cfg:
            rec["isw_mean_local"] =float(torch.cat([w for w, rl in zip(isw, real) if rl]).mean()) if any(real) else None
        history.append(rec)
        log0("[verl] " + json.dumps(rec))
        if s_ == 0 and args.dump_dir:
            p_after = probe_params()
            if rank == 0:
                torch.save({"before": p_before, "after": p_after}, os.path.join(args.dump_dir, "probe_step1.pt"))
        if mid_dir and rank == 0:
            try:
                json.dump({"step": s_ + 1, "n_steps": n_steps, "N": N, "global_batch": B, "history": history},
                          open(os.path.join(mid_dir, "latest_history.json"), "w"))
            except Exception:
                pass
        if mid_dir and (s_ + 1) < n_steps:
            _m_t0 = time.time()
            _check_lm_head_health(f"before_mid_save_step_{s_ + 1}", check_weight_delta=True)
            _m_step_dir = os.path.join(mid_dir, f"step_{s_ + 1:04d}")
            if rank == 0:
                shutil.rmtree(_m_step_dir, ignore_errors=True)
                os.makedirs(os.path.join(_m_step_dir, "dcp"), exist_ok=True)
            dist.barrier()
            sd_m, sd_o = get_state_dict(engine.module, engine.optimizer)
            dcp.save({"model": sd_m, "optim": sd_o}, checkpoint_id=os.path.join(_m_step_dir, "dcp"))
            del sd_m, sd_o
            dist.barrier()
            if rank == 0:
                json.dump({"step": s_ + 1, "n_steps": n_steps, "N": N, "global_batch": B,
                           "samples_sha256": _samples_sha, "history": history},
                          open(os.path.join(_m_step_dir, "meta.json"), "w"))
                open(os.path.join(_m_step_dir, "COMPLETE"), "w").write(f"step {s_ + 1}\n")
                for _old_sd in sorted(d for d in os.listdir(mid_dir) if d.startswith("step_"))[:-2]:
                    shutil.rmtree(os.path.join(mid_dir, _old_sd), ignore_errors=True)
                print(f"[verl] mid checkpoint step {s_ + 1}/{n_steps} saved ({time.time() - _m_t0:.1f}s)", flush=True)
            dist.barrier()

if rank == 0 and args.dump_dir:
    json.dump({"gate_b": gate_b, "history": history, "args": vars(args)}, open(os.path.join(args.dump_dir, "verl_log.json"), "w"), indent=1)
NORMALIZATION = args.loss_norm
round_log = {"samples": N, "steps": n_steps, "gate_b": gate_b, "history": history, "args": vars(args),
             "normalization": NORMALIZATION, "trainer": "verl"}
if mopd_cfg:
    round_log.update(trainer="verl_mopd",
                     normalization="episode_token" if mopd_w else "token-mean",
                     teachers=mopd_cfg["teachers"],
                     synthetic_smoke_only=bool(rows[0].get("synthetic_smoke_only")),
                     student_policy_version=rows[0]["policy_version"],
                     episodes=mopd_episodes,
                     success_reward=mopd_sr_log,
                     group_outcomes=mopd_group_log,
                     episode_weights={"min": min(w for w in mopd_w if w is not None),
                                      "max": max(w for w in mopd_w if w is not None)} if mopd_w else None,
                     distillation={"loss_mode": "k1" if mopd_use_teachers else "none",
                                   "use_policy_gradient": True,
                                   "use_task_rewards": bool(mopd_sr),
                                   "distillation_loss_coef": float(args.distillation_coef),
                                   "effective_distillation_loss_coef": float(_active_distill_coef),
                                   "task_loss_coef": mopd_sr or None,
                                   "opd_adv_min_clamp": float(args.opd_adv_min_clamp),
                                   "opd_adv_max_clamp": float(args.opd_adv_max_clamp),
                                   "loss_max_clamp": 10.0, "log_prob_min_clamp": -10.0})


def save():
    """same output as the paper trainer's save(): dcp/ (model + optimizer), model.safetensors (bf16, one file), processor,
    config.json, generation_config.json, round_log.json; shared-storage mirror with COMPLETE written last"""
    round_log["lm_head_guard"] = _check_lm_head_health("before_final_save", check_weight_delta=True)
    d = args.output_dir
    os.makedirs(d, exist_ok=True)
    t0 = time.time()
    sd_m, sd_o = get_state_dict(engine.module, engine.optimizer)
    dcp.save({"model": sd_m, "optim": sd_o}, checkpoint_id=os.path.join(d, "dcp"))
    del sd_m, sd_o
    full = get_model_state_dict(engine.module, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if rank == 0:
        from safetensors.torch import save_file
        _tmp_d = f"/tmp/verl_save_{os.getpid()}"
        shutil.rmtree(_tmp_d, ignore_errors=True)
        os.makedirs(_tmp_d, exist_ok=True)
        save_file({k: v.to(torch.bfloat16).contiguous() for k, v in full.items()}, os.path.join(_tmp_d, "model.safetensors"), metadata={"format": "pt"})
        processor.save_pretrained(_tmp_d)
        for _fn in os.listdir(_tmp_d):
            _src_f = os.path.join(_tmp_d, _fn)
            if os.path.isfile(_src_f):
                shutil.copyfile(_src_f, os.path.join(d, _fn))
        shutil.rmtree(_tmp_d, ignore_errors=True)
        ref = args.ref_files or args.model_path
        for f in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "processor_config.json"):
            if os.path.exists(os.path.join(ref, f)):
                shutil.copy(os.path.join(ref, f), d)
        for f in ("vocab.json", "merges.txt", "preprocessor_config.json", "video_preprocessor_config.json"):
            if not os.path.exists(os.path.join(d, f)) and os.path.exists(os.path.join(ref, f)):
                shutil.copy(os.path.join(ref, f), d)
        json.dump(round_log, open(os.path.join(d, "round_log.json"), "w"), indent=1)
        if round_log.get("synthetic_smoke_only"):
            json.dump({"purpose": "model wiring check only; do not use these weights for training or evaluation"},
                      open(os.path.join(d, "SYNTHETIC_SMOKE_ONLY.json"), "w"))
    del full
    dist.barrier()
    local = int(os.environ.get("LOCAL_RANK", 0))
    if args.mirror_dir:
        if rank == 0:
            shutil.rmtree(args.mirror_dir, ignore_errors=True)
            os.makedirs(os.path.join(args.mirror_dir, "dcp"))
        dist.barrier()
        if local == 0:
            for f in os.listdir(os.path.join(d, "dcp")):
                subprocess.run(["cp", os.path.join(d, "dcp", f), os.path.join(args.mirror_dir, "dcp", f)], check=True)
        if rank == 0:
            for f in os.listdir(d):
                if f != "dcp":
                    subprocess.run(["cp", "-r", os.path.join(d, f), os.path.join(args.mirror_dir, f)], check=True)
        dist.barrier()
        if rank == 0:
            open(os.path.join(args.mirror_dir, "COMPLETE"), "w").write(f"steps {n_steps} dcp_files {len(os.listdir(os.path.join(args.mirror_dir, 'dcp')))}\n")
    if rank == 0:
        for _ in range(60):
            if all(os.path.isfile(os.path.join(d, "dcp", f"__{r}_0.distcp")) for r in range(world)):
                break
            time.sleep(2)
        open(os.path.join(d, "COMPLETE"), "w").write(f"steps {n_steps} dcp_files {len(os.listdir(os.path.join(d, 'dcp')))}\n")
        if prepass_dir:
            shutil.rmtree(prepass_dir, ignore_errors=True)
        if mid_dir:
            shutil.rmtree(mid_dir, ignore_errors=True)
        print(f"[verl] saved {d} ({time.time() - t0:.0f}s)", flush=True)
    dist.barrier()


if not args.no_save:
    save()
elif rank == 0:
    os.makedirs(args.output_dir, exist_ok=True)
    json.dump(round_log, open(os.path.join(args.output_dir, "round_log.json"), "w"), indent=1)
dist.barrier()
dist.destroy_process_group()
