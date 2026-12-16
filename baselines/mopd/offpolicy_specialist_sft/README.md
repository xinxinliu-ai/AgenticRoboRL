# Off-Policy Specialist SFT Baseline

This directory implements the **Off-Policy Specialist SFT** consolidation baseline under
strict rollout-budget, scene-schedule, turn-subsampling, and loss-normalization parity
with Robo-MOPD:

1. **`collect_teacher_rollouts.py`**: Rolls out the frozen 9B domain specialists
   ($\pi_d^{\mathrm{tea}}$) closed-loop without prior task logs on the exact Stage-2
   8-round training task-seed schedule (`sampling_seed: 2000`, 32 groups $\times$ 6
   attempts = 192 episodes per domain per round across seeds 11..44).
2. **`build_offpolicy_dataset.py`**: Applies post-completion turn trimming
   (`drop_post_success=True`), chronological subsampling of at most $L = 16$ planning
   turns per episode, and precomputes exact episode-token & domain-balanced loss scales
   $1 / (|\mathcal{D}| \cdot |\mathcal{E}_d^{\mathrm{off}}| \cdot T_e)$.
3. **`train_offpolicy_sft_fsdp.py`**: Updates the shared SFT initialization
   ($\pi_{\theta_0}$) for one pass at global batch size 128 turns and constant learning
   rate $10^{-6}$ using PyTorch FSDP2 (`fully_shard`), freezing the vision tower while
   updating the language backbone and visual merger.
4. **`checkpoint_export_utils.py`**: Distributed checkpoint (`dcp`) shard verification
   and merged HuggingFace `model.safetensors` + processor export utilities.
5. **`plan_offpolicy_specialist_sft.json`**: Template configuration aligned with
   `experiments/mopd/robo_mopd_plan.json`.
6. **`test_smoke_cpu.py`**: Standalone CPU unit and parity test suite (verifying exact
   task-seed schedule parity against `experiments/mopd/robo_mopd_plan.json`, turn
   trimming, loss scaling, and checkpoint verification).

## Quick Verification (CPU)

```bash
python baselines/mopd/offpolicy_specialist_sft/test_smoke_cpu.py
```

## Three-Stage Reproduction Pipeline

### 1. Closed-Loop Specialist Rollout Collection
First update `initial_checkpoint` and `teachers` in `plan_offpolicy_specialist_sft.json` to your local
Stage-1 Mixed SFT and domain specialist checkpoint paths.
```bash
# Dry-run schedule & provenance verification (no GPUs required):
python baselines/mopd/offpolicy_specialist_sft/collect_teacher_rollouts.py \
  --plan baselines/mopd/offpolicy_specialist_sft/plan_offpolicy_specialist_sft.json \
  --out-dir /path/to/offpolicy_rollouts \
  --libero-robot-code /path/to/RPent_f70d720_rl_patched \
  --robocasa-robot-code /path/to/RPent_v2_19d4079_patched

# Execute one domain per GPU slice on worker nodes (3,072 specialist episodes across rounds 2-9):
python baselines/mopd/offpolicy_specialist_sft/collect_teacher_rollouts.py \
  --plan baselines/mopd/offpolicy_specialist_sft/plan_offpolicy_specialist_sft.json \
  --out-dir /path/to/offpolicy_rollouts --domains libero_pro --gpus 0,1,2,3 \
  --libero-robot-code /path/to/RPent_f70d720_rl_patched --execute
python baselines/mopd/offpolicy_specialist_sft/collect_teacher_rollouts.py \
  --plan baselines/mopd/offpolicy_specialist_sft/plan_offpolicy_specialist_sft.json \
  --out-dir /path/to/offpolicy_rollouts --domains robocasa --gpus 4,5,6,7 \
  --robocasa-robot-code /path/to/RPent_v2_19d4079_patched --execute
```

### 2. Post-Completion Trimming, $L=16$ Subsampling & Balanced Loss Weights
```bash
# Default --filter-mode is rft_success_only (keeps solved episodes, matching paper Table 1;
# pass --filter-mode all_valid to retain failed episodes as well).
# Default --persist-root writes completed episodes under <out-dir>/rollouts/<domain>:
python baselines/mopd/offpolicy_specialist_sft/build_offpolicy_dataset.py \
  --domain-root libero_pro=/path/to/offpolicy_rollouts/rollouts/libero_pro \
  --domain-root robocasa=/path/to/offpolicy_rollouts/rollouts/robocasa \
  --plan baselines/mopd/offpolicy_specialist_sft/plan_offpolicy_specialist_sft.json \
  --out-dir /path/to/offpolicy_dataset
```

### 3. Single-Pass FSDP2 Consolidation Training
```bash
torchrun --nproc_per_node 8 baselines/mopd/offpolicy_specialist_sft/train_offpolicy_sft_fsdp.py \
  --model_path /path/to/shared_sft/checkpoint \
  --dataset_dir /path/to/offpolicy_dataset \
  --output_dir /path/to/offpolicy_ckpt \
  --ref_files /path/to/shared_sft/checkpoint \
  --loss_norm episode_domain_balanced \
  --global_batch 128 --lr 1e-6 --epochs 1 --gpus_per_node 8
```
