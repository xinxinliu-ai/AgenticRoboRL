# `agenticroborl/trainer/`

Unified training pipelines for **AgenticRoboRL** (single-domain RL) and **Robo-MOPD** (multi-teacher on-policy distillation).

| Method | Paper | Entry Point | Core Modules |
| :--- | :--- | :--- | :--- |
| **Stage 1: SFT** | AgenticRoboRL & Robo-MOPD | `torchrun -m agenticroborl.trainer.sft.{rpent,capx,mopd}.train_fsdp` | `trainer/sft/` |
| **Stage 2: Single-Domain RL** | AgenticRoboRL | `python -m agenticroborl.trainer.rl.local train ...` | `trainer/rl/` + `trainer/train_verl.py` |
| **Multi-Teacher OPD** | Robo-MOPD | `python -m agenticroborl.trainer.mopd.multi_round ...` | `trainer/mopd/` + `trainer/train_verl.py` |

## Shared Core

- `train_verl.py`: Unified `verl` FSDP2 trainer shared by single-domain RL (`--mopd_config` omitted) and Robo-MOPD / multi-domain RL (`--mopd_config` passed).
- `losses.py`: Loss factory wrapping `verl`'s `ppo_loss` (pure RL) and `distillation_ppo_loss` (reverse-KL OPD).
- `loss_norm.py`: Episode-token and domain-balanced normalization checks.
