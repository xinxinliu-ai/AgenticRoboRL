<div align="center">

<img src="assets/logo.png" alt="" width="20%">

<img src="assets/wordmark.png" alt="AgenticRoboRL" width="52%">

<h3>A Unified Post-Training Framework for ANY Robot Harness</h3>

[Docs](docs/README.md) · [AgenticRoboRL Paper](https://arxiv.org/abs/2610.28589) · [Robo-MOPD Paper](https://arxiv.org/abs/2611.30997) · [Checkpoints](https://huggingface.co/ciciciciliu/AgenticRoboRL-Qwen3.5-9B)

</div>

<br>

> <small>This repository was refactored onto [verl](https://github.com/volcengine/verl) in v0.2 to support both AgenticRoboRL and Robo-MOPD. For the legacy v0.1 release (original AgenticRoboRL paper code), see [this branch](https://github.com/xinxinliu-ai/AgenticRoboRL/tree/v0.1).</small>

---

## 📰 News

- **[2026/12]** We open-source AgenticRoboRL v0.2 on a unified [verl](https://github.com/volcengine/verl) training stack, integrating AgenticRoboRL and Robo-MOPD!
- **[2026/11]** The [Robo-MOPD paper](https://arxiv.org/abs/2611.30997) (Generalizing Robot-Use Agents via Multi-Teacher On-Policy Distillation) is released on arXiv!
- **[2026/10]** The [AgenticRoboRL paper](https://arxiv.org/abs/2610.28589) (Bringing Coding-Agent Post-Training to Agentic Robotics) is released on arXiv!
- **[2026/10]** We open-source AgenticRoboRL v0.1 (code and [9B checkpoints](https://huggingface.co/ciciciciliu/AgenticRoboRL-Qwen3.5-9B))!

## ✨ About

AgenticRoboRL is a unified post-training framework for agentic robotics: it trains planners with **ANY** robot harness, supporting SFT, multi-turn RL, and multi-teacher on-policy distillation.

AgenticRoboRL is the training infrastructure behind:

- [Bringing Coding-Agent Post-Training to Agentic Robotics](https://arxiv.org/abs/2610.28589) (**AgenticRoboRL**), which introduces a unified post-training framework for **ANY** robot harness. We evaluate it on two distinct harnesses in the paper: VLA-as-tool (RPent) and code-as-policy (CaP-X).
- [Generalizing Robot-Use Agents via Multi-Teacher On-Policy Distillation](https://arxiv.org/abs/2611.30997) (**Robo-MOPD**), which consolidates domain-specialist planners across distinct robot embodiments and harnesses into a single generalist planner, paving a practical path toward general-purpose robot planners in agentic robotics.

AgenticRoboRL trains with:

- Unified [verl](https://github.com/volcengine/verl) training backend for multi-turn RL (AgenticRoboRL) and Robo-MOPD
- SFT on teacher trajectories (with log-free rewriting for RPent)
- Multi-turn RL (AgenticRoboRL) with dual-clip PPO and truncated importance sampling
- Multi-teacher on-policy distillation (Robo-MOPD) with domain-routed, per-token reverse KL across harnesses
- Exact multi-turn proxy between the harness and [vLLM](https://github.com/vllm-project/vllm), logging token IDs and log-probabilities and verifying before training that recorded prompts re-render to the exact tokens vLLM saw

AgenticRoboRL connects to:

- **ANY** robot harness through a short adapter and `harness.yaml`, keeping its tools, prompts, and control loop intact
- VLA-as-tool harness: [RPent](https://github.com/RLinf/RPent) (Harness VLA), calling frozen VLA policies (pi0.5 on LIBERO-PRO; RLDX-1 on RoboCasa365 for Robo-MOPD)
- Code-as-policy harness: [CaP-X](https://github.com/capgym/cap-x), where the planner writes Python against robot APIs

## 🚀 Installation

The whole loop runs on a laptop with a toy harness, a fake model server and a fake trainer:

```bash
git clone https://github.com/xinxinliu-ai/AgenticRoboRL.git && cd AgenticRoboRL
pip install pyyaml fastapi uvicorn httpx requests pytest
python -m agenticroborl.trainer.rl.local train --config harnesses/minimal/harness.yaml --run-dir /tmp/minimal_run --weights w0 --rounds 2 --groups 6
```

For training on GPUs, put verl at its pinned commit into the training environment:

```bash
export TRAIN_ENV=/path/to/train_env
bash scripts/install_verl.sh
```

See [Installation](docs/getting_started/installation.md) for the harnesses and the model server, then
[Quick Start](docs/getting_started/quickstart.md).

## 📦 Checkpoints

Released Qwen3.5-9B checkpoints from the **AgenticRoboRL** paper (RPent harness on LIBERO-PRO; trained with the original `v0.1` trainer):

| Checkpoint | Training | LIBERO-PRO | LIBERO-Plus | Download |
|---|---|---|---|---|
| SFT, step 563 | SFT on the teacher's trajectories | 65.1 | 66.7 | [`sft/`](https://huggingface.co/ciciciciliu/AgenticRoboRL-Qwen3.5-9B/tree/main/sft) |
| RL, round 6 (v006) | 6 RL rounds from the SFT checkpoint | 71.0 | 72.2 | [`rl-v006/`](https://huggingface.co/ciciciciliu/AgenticRoboRL-Qwen3.5-9B/tree/main/rl-v006) |

## 📚 Documentation

| Section | Content |
|---|---|
| [Installation](docs/getting_started/installation.md) | versions, the training environment and verl, environment variables, RPent and CaP-X |
| [Quick Start](docs/getting_started/quickstart.md) | the whole loop on a laptop, on one machine, on several machines |
| [Supervised Fine-Tuning](docs/sft.md) | from teacher trajectories to the SFT checkpoint |
| [Reinforcement Learning](docs/rl.md) | one RL round, the paper's settings, the paper's trainer and this one |
| [Evaluation](docs/evaluation.md) | initial-state splits, the three benchmarks, GPU speed and the episode time limit |
| [Robo-MOPD](docs/mopd.md) | multi-teacher on-policy distillation across harnesses |
| [Repository layout](docs/README.md#repository-layout) | what each folder holds |

## 🧩 Harnesses and Examples

| Example | Description |
|---|---|
| [`harnesses/minimal/`](harnesses/minimal/) | a toy harness with a fake model server and trainer: the whole loop on a laptop |
| [`harnesses/rpent_libero/`](harnesses/rpent_libero/) | [RPent](https://github.com/RLinf/RPent) (Harness VLA) on LIBERO-PRO: the planner calls tools, including a frozen VLA policy |
| [`harnesses/capx_libero/`](harnesses/capx_libero/) | [CaP-X](https://github.com/capgym/cap-x) on LIBERO-PRO: the planner writes Python against the harness's robot APIs |
| [`experiments/mopd/`](experiments/mopd/) | Robo-MOPD across LIBERO-PRO (RPent with pi0.5 tools) and RoboCasa365 (RPent with RLDX-1 tools) |
| [`harnesses/README.md`](harnesses/README.md) | how to connect a new harness |

## 🙌 Acknowledgements

This repository trains and evaluates models inside two existing robot harnesses. CaP-X is used unchanged, and our
changes to RPent are listed in [`patches/rpent/README.md`](patches/rpent/README.md). We thank the authors of the following projects for releasing
their code and models, and ask you to cite their papers if you use the corresponding parts of this repository.

- Harnesses: [RPent](https://github.com/RLinf/RPent) (Harness VLA) and [CaP-X](https://github.com/capgym/cap-x)
- Benchmarks: [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO), [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus), and [RoboCasa365](https://github.com/robocasa/robocasa)
- Models: pi0.5 ([openpi](https://github.com/Physical-Intelligence/openpi)), [RLDX-1](https://github.com/RLWRLD/RLDX-1), [SAM 3](https://github.com/facebookresearch/sam3), and [Qwen](https://github.com/QwenLM)
- Serving and training: [verl](https://github.com/volcengine/verl) and [vLLM](https://github.com/vllm-project/vllm)

## 📝 Citation

If you find AgenticRoboRL or Robo-MOPD useful, please cite our papers:

```bibtex
@article{liu2026agenticroborl,
  title   = {AgenticRoboRL: Bringing Coding-Agent Post-Training to Agentic Robotics},
  author  = {Liu, Xinxin and Xu, Bingxin and Bao, Wenrui and Li, Ming and Bao, Wentao and Chen, Chen and Shang, Yuzhang},
  journal = {arXiv preprint arXiv:2610.28589},
  year    = {2026}
}
```

```bibtex
@article{liu2026robomopd,
  title   = {Generalizing Robot-Use Agents via Multi-Teacher On-Policy Distillation},
  author  = {Liu, Xinxin and Dao, Anh and Bao, Wenrui and Ahmed, Rafid and Xu, Bingxin and Li, Ming and Chen, Chen and Shang, Yuzhang},
  journal = {arXiv preprint arXiv:2611.30997},
  year    = {2026}
}
```

## 📜 License

Apache License 2.0 ([`LICENSE`](LICENSE)). Third-party code and its licenses are listed in [`NOTICE`](NOTICE).
