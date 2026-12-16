# Documentation

| Page | What it covers |
|---|---|
| [Installation](getting_started/installation.md) | versions, the training environment and verl, environment variables, RPent and CaP-X |
| [Quick Start](getting_started/quickstart.md) | the whole loop on a laptop, on one machine, on several machines |
| [Supervised Fine-Tuning](sft.md) | from teacher trajectories to the SFT checkpoint |
| [Reinforcement Learning](rl.md) | one RL round, the paper's settings, the paper's trainer and this one |
| [Evaluation](evaluation.md) | initial-state splits, the three benchmarks, GPU speed and the episode time limit |
| [Robo-MOPD](mopd.md) | multi-teacher on-policy distillation across harnesses |
| [Known install issues](install_known_issues.md) | fixes a fresh RPent install needs |

## Repository layout

```
pyproject.toml                     installable `agenticroborl` package definition
agenticroborl/
  rollout/                         recording proxy (`proxy.py`), sampling (`sampling.py`), request trace (`request_trace.py`)
  data/                            template rendering (`chat_dataset.py`), sample validation (`validate_samples.py`), harness adapters (`adapters/`)
  configs/                         cluster (`cluster.example.yaml`) and MOPD (`mopd_config.example.json`) templates
  trainer/                         unified training pipelines (see `agenticroborl/trainer/README.md`)
    train_verl.py                  shared verl FSDP2 policy trainer (single-domain RL and Robo-MOPD)
    losses.py  loss_norm.py        PPO / reverse-KL distillation losses and episode-token normalization
    rl/                            single-domain RL controllers (`local.py`, `multi_node.py`), `harness_config.py`, `build_round.py`
    mopd/                          Robo-MOPD multi-round orchestrator (`multi_round.py`), rollouts, pool, specialist scoring, data builder
    sft/                           Stage-1 SFT for RPent (`rpent/`), CaP-X (`capx/`), and Robo-MOPD / RoboCasa (`mopd/`)
teacher_rewrite/                   removing references to teacher-only memory from teacher reasoning (LIBERO)
harnesses/
  minimal/                         a toy harness with a fake model server and trainer: the whole loop on a laptop
  rpent_libero/  capx_libero/      the two harnesses of the paper
3rdparty/verl/UPSTREAM             the verl commit `agenticroborl/trainer/train_verl.py` runs on (installed by `scripts/install_verl.sh`)
patches/rpent/                     our changes to RPent (planner switches, `proven` profile, verdict fields), and a
                                   backport of the upstream concurrency fix
runner/                            LIBERO-PRO & LIBERO-Plus multi-GPU rollout and evaluation drivers
scripts/                           verl install (`install_verl.sh`), throughput check (`speed_check.py`),
                                   RPent post-install fixer (`fix_rpent_install.sh`)
experiments/mopd/                  8-round plans & deployment template for Robo-MOPD and Multi-Domain Online RL
baselines/mopd/                    Robo-MOPD baselines (`offpolicy_specialist_sft/`, `weight_averaging.py`)
docs/                              this documentation and the project page (`index.html`)
assets/                            images used by the README
tests/                             CPU unit tests (RL controllers, CaP-X adapter, and Robo-MOPD)
```
