"""Plan or execute ONE MOPD update round from completed, recorded robot rollouts.

Defaults to printing commands. --execute runs sequential stages on explicitly assigned GPUs.
Does not launch robot environments, deploy code, select machines or start a background loop.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parents[3])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
import argparse
import json
import math
import os
from pathlib import Path
import shlex
import subprocess

from agenticroborl.trainer.mopd.data import atomic_json, load_config


def commands(a):
    code = Path(__file__).resolve().parent
    run = a.output.resolve()
    cfg = load_config(a.config)
    resume = getattr(a, "resume", None)
    if resume is not None:
        resume = resume.resolve()
        if resume != Path(cfg["student_model"]).resolve():
            raise ValueError("Resume checkpoint must be the student used for this round's rollouts")
        if not (resume / "COMPLETE").is_file() or not (resume / "dcp/.metadata").is_file():
            raise ValueError("Resume requires a complete model and optimizer checkpoint")
        previous = json.loads((resume / "round_log.json").read_text())
        if previous.get("trainer") != "verl_mopd" or previous.get("synthetic_smoke_only"):
            raise ValueError("Resume requires a real MOPD checkpoint")
    samples = str(run / "samples.jsonl")
    scores = str(run / "teacher_scores")
    gpus = a.gpus.split(",")
    if any(not gpu or gpu != gpu.strip() or gpu == "-1" for gpu in gpus) or len(set(gpus)) != len(gpus):
        raise ValueError("--gpus must explicitly name distinct CUDA devices")
    if a.tensor_parallel < 1 or len(gpus) % a.tensor_parallel:
        raise ValueError("Teacher tensor parallel size must divide the assigned GPU count")
    if a.batch < 1 or a.batch % len(gpus) or a.steps < 1 or a.max_model_len < 2 or a.lr <= 0:
        raise ValueError("Require positive batch/steps/lr/context; batch must be divisible by GPU count")
    # Callers that build the Namespace by hand (agenticroborl/trainer/mopd/multi_round.py) may leave these options out;
    # getattr gives them exactly the CLI defaults instead of an AttributeError.
    loss_norm = getattr(a, "loss_norm", "episode_token")
    success_reward = getattr(a, "success_reward", "off")
    raw_distill_coef = getattr(a, "distillation_coef", 1.0)
    distill_coef = 1.0 if raw_distill_coef is None else float(raw_distill_coef)
    if not (math.isfinite(distill_coef) and distill_coef >= 0.0):
        raise ValueError("distillation_coef must be a finite non-negative number")
    raw_micro_batch = getattr(a, "micro_batch", 1)
    # `or 1` would silently turn 0 into 1, so an invalid value would reach the trainer as the
    # default instead of being refused here (caught by test_round_entry.py).
    micro_batch = 1 if raw_micro_batch is None else int(raw_micro_batch)
    if micro_batch < 1:
        raise ValueError("micro_batch must be a positive number of rows per forward")
    if loss_norm not in ("turn", "episode_token"):
        raise ValueError(f"loss_norm must be turn or episode_token, got {loss_norm!r}")
    if success_reward != "off" and not (math.isfinite(float(success_reward)) and float(success_reward) > 0):
        raise ValueError("success_reward must be 'off' or a finite positive task coefficient")
    if distill_coef == 0.0 and success_reward == "off":
        raise ValueError("distillation_coef=0.0 requires success_reward")
    if distill_coef not in (0.0, 1.0):
        raise ValueError("distillation_coef must be 1.0 (Robo-MOPD) or 0.0 (multi-domain online RL)")
    if distill_coef > 0.0 and success_reward != "off":
        raise ValueError("teacher distillation cannot be combined with success_reward; "
                         "use distillation_coef=0.0 for a task-reward run")
    raw_tpe = getattr(a, "turns_per_episode", 0)
    turns_per_episode = 0 if raw_tpe is None else int(raw_tpe)
    if turns_per_episode < 0:
        raise ValueError("turns_per_episode must be a non-negative integer")
    drop_post_success = bool(getattr(a, "drop_post_success", False))
    data_cmd = [a.train_python, str(code / "data.py"),
                "--domain-root", f"libero_pro={a.libero_root.resolve()}",
                "--domain-root", f"robocasa={a.robocasa_root.resolve()}",
                "--policy-version", a.policy_version, "--out", samples]
    if turns_per_episode > 0:
        data_cmd += ["--turns-per-episode", str(turns_per_episode)]
    if drop_post_success:
        data_cmd += ["--drop-post-success"]
    result = [data_cmd]
    if distill_coef > 0.0:
        for domain in ("libero_pro", "robocasa"):
            score_cmd = [a.teacher_python, str(code / "score.py"), "--config", str(a.config.resolve()),
                         "--samples", samples, "--domain", domain, "--out-dir", scores,
                         "--tensor-parallel", str(a.tensor_parallel), "--max-model-len", str(a.max_model_len),
                         "--drop-all-success-groups"]
            result.append(score_cmd)
    train_cmd = [a.train_python, "-m", "torch.distributed.run", "--standalone",
                 "--nproc_per_node", str(len(gpus)), str(code.parent / "train_verl.py"),
                 "--samples", samples, "--model_path", cfg["student_model"],
                 "--mopd_config", str(a.config.resolve())]
    if distill_coef > 0.0:
        train_cmd += ["--teacher_scores", scores]
    if distill_coef != 1.0:
        train_cmd += ["--distillation_coef", str(distill_coef)]
    train_cmd += ["--output_dir", str(run / "checkpoint"), "--global_batch", str(a.batch),
                  "--max_steps", str(a.steps), "--lr", str(a.lr), "--loss_norm", loss_norm]
    result.append(train_cmd)
    if micro_batch != 1:
        result[-1] += ["--micro_batch", str(micro_batch)]
    if success_reward != "off":
        result[-1] += ["--success_reward", str(success_reward)]
    if resume is not None:
        result[-1] += ["--resume", str(resume)]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    _default_cfg = Path(__file__).resolve().parents[2] / "configs" / "mopd_config.json"
    if not _default_cfg.exists():
        _default_cfg = Path(__file__).resolve().parents[2] / "configs" / "mopd_config.example.json"
    p.add_argument("--config", type=Path, default=_default_cfg)
    p.add_argument("--libero-root", type=Path, required=True)
    p.add_argument("--robocasa-root", type=Path, required=True)
    p.add_argument("--policy-version", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--verl-src", type=Path, required=True)
    p.add_argument("--teacher-python", required=True)
    p.add_argument("--train-python", required=True)
    p.add_argument("--gpus", required=True, help="explicit CUDA_VISIBLE_DEVICES, e.g. 0,1")
    p.add_argument("--tensor-parallel", type=int, required=True)
    p.add_argument("--max-model-len", type=int, required=True)
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--steps", type=int, default=1, help="pilot defaults to one optimizer update")
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--loss-norm", choices=("turn", "episode_token"), default="episode_token",
                   help="episode_token (round-1 recipe): episodes weigh the same, tokens inside an "
                        "episode the same; turn = the previous plain token-mean")
    p.add_argument("--micro-batch", type=int, default=1,
                   help="rows per forward per GPU; must divide global_batch/world. Does not change the objective.")
    p.add_argument("--distillation-coef", type=float, default=1.0,
                   help="1.0 (default) or 0.0 (Mix-RL without teacher scoring)")
    p.add_argument("--success-reward", default="off",
                   help="'off' or the positive task coefficient, e.g. 1.0: the episode's task advantage "
                        "becomes COEF * (1[solved] - the same task's leave-one-out mean)")
    p.add_argument("--turns-per-episode", type=int, default=0,
                   help="if > 0, deterministically subsample at most K turns per episode for training")
    p.add_argument("--drop-post-success", action="store_true",
                   help="drop redundant turns after confirmed success boundary + first finish call")
    p.add_argument("--resume", type=Path, help="previous real round checkpoint; restores model and optimizer")
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    cmds = commands(a)
    for cmd in cmds:
        print(shlex.join(cmd), flush=True)
    if not a.execute:
        print("Plan only: no files written and no GPU processes started.")
        return
    if not (a.verl_src / "verl/trainer/distillation/losses.py").is_file():
        p.error("--verl-src must point to the verified verl source checkout")
    # A fresh run directory prevents collision with other experiments or a partial round.
    a.output.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = a.gpus
    env["PYTHONPATH"] = os.pathsep.join(p for p in [str(a.verl_src.resolve()), _REPO_ROOT, env.get("PYTHONPATH", "")] if p)
    manifest = {"commands": cmds, "gpus": a.gpus, "status": "running", "finished_stages": 0}
    atomic_json(a.output / "round_status.json", manifest)
    try:
        for stage, cmd in enumerate(cmds):
            stage_env = env.copy()
            # Inference and optimization may use different Torch/CUDA wheels.
            # Never inject the training environment's libtorch into vLLM.
            python = Path(cmd[0])
            libraries = sorted((python.parent.parent / "lib").glob("python*/site-packages/torch/lib"))
            if libraries:
                stage_env["LD_LIBRARY_PATH"] = str(libraries[0]) + ":/usr/local/cuda/lib64"
            stage_env.pop("LD_PRELOAD", None)
            subprocess.run(cmd, env=stage_env, check=True)
            manifest["finished_stages"] = stage + 1
            atomic_json(a.output / "round_status.json", manifest)
        if not (a.output / "checkpoint/COMPLETE").is_file():
            raise RuntimeError("Trainer returned without a COMPLETE checkpoint")
    except BaseException as exc:
        manifest.update(status="failed", error=str(exc))
        atomic_json(a.output / "round_status.json", manifest)
        raise
    manifest["status"] = "complete"
    atomic_json(a.output / "round_status.json", manifest)
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
