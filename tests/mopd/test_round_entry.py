import argparse
import subprocess
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def test_default_entry_prints_plan_without_writes_or_gpu_processes(tmp_path):
    output = tmp_path / "round"
    result = subprocess.run([sys.executable, str(ROOT / "agenticroborl/trainer/mopd/round.py"),
        "--libero-root", str(tmp_path / "libero"), "--robocasa-root", str(tmp_path / "casa"),
        "--policy-version", "v000", "--output", str(output), "--verl-src", str(ROOT.parent / "verl"),
        "--teacher-python", "/does-not-exist/teacher-python", "--train-python", "/does-not-exist/train-python",
        "--gpus", "0,1", "--tensor-parallel", "2", "--max-model-len", "16384", "--batch", "2"],
        capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert "Plan only" in result.stdout
    assert "--domain libero_pro" in result.stdout and "--domain robocasa" in result.stdout
    assert "--max_steps 1" in result.stdout
    assert not output.exists()


def test_recipe_training_flags_reach_the_trainer_command(tmp_path):
    base = [sys.executable, str(ROOT / "agenticroborl/trainer/mopd/round.py"),
        "--libero-root", str(tmp_path / "libero"), "--robocasa-root", str(tmp_path / "casa"),
        "--policy-version", "v000", "--output", str(tmp_path / "round"),
        "--verl-src", str(ROOT.parent / "verl"), "--teacher-python", "/does-not-exist/teacher-python",
        "--train-python", "/does-not-exist/train-python", "--gpus", "0,1",
        "--tensor-parallel", "2", "--max-model-len", "16384", "--batch", "2"]
    plain = subprocess.run(base, capture_output=True, text=True, timeout=10)
    assert plain.returncode == 0, plain.stderr
    assert "--loss_norm episode_token" in plain.stdout      # round-1 recipe default
    # The task signal rides only on the teacher-free path (distillation_coef 0).
    rl = base + ["--distillation-coef", "0.0"]
    assert "--success_reward" not in plain.stdout           # switch defaults to off
    reward = subprocess.run(rl + ["--success-reward", "1.0"], capture_output=True, text=True, timeout=10)
    assert reward.returncode == 0, reward.stderr
    assert "--success_reward 1.0" in reward.stdout
    for refused in ("0", "-1", "yes", "inf", "1e309", "nan"):
        assert subprocess.run(rl + ["--success-reward", refused], capture_output=True,
                              text=True, timeout=10).returncode != 0
    # Teacher distillation never mixes with a task signal, and only 0.0 / 1.0 are valid coefficients.
    for mixed in (["--success-reward", "1.0"], ["--distillation-coef", "0.5", "--success-reward", "1.0"]):
        res = subprocess.run(base + mixed, capture_output=True, text=True, timeout=10)
        assert res.returncode != 0, mixed


def test_hand_built_namespace_without_new_fields_still_plans(tmp_path):
    # agenticroborl/trainer/mopd/multi_round.py builds this Namespace by hand (no loss_norm attribute);
    # commands() must give it the CLI defaults instead of an AttributeError.
    import agenticroborl.trainer.mopd.round as mopd_round
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"student_model": "/abs/student",
                               "teachers": {"libero_pro": "/teacher/libero", "robocasa": "/teacher/casa"}}))
    ns = argparse.Namespace(config=cfg, output=tmp_path / "round", resume=None,
        libero_root=tmp_path, robocasa_root=tmp_path, policy_version="v001",
        train_python="/py/train", teacher_python="/py/teach", gpus="0,1,2,3",
        tensor_parallel=1, max_model_len=262144, batch=4, steps=10, lr=1e-6)
    train = mopd_round.commands(ns)[-1]
    assert train[train.index("--loss_norm") + 1] == "episode_token"
    assert "--success_reward" not in train


def test_resume_requires_matching_real_complete_checkpoint(tmp_path):
    checkpoint = tmp_path / "previous"
    (checkpoint / "dcp").mkdir(parents=True)
    (checkpoint / "COMPLETE").write_text("complete")
    (checkpoint / "dcp/.metadata").write_bytes(b"test metadata")
    log = checkpoint / "round_log.json"
    log.write_text(json.dumps({"trainer": "verl_mopd", "synthetic_smoke_only": False}))
    config = tmp_path / "config.json"
    cfg = {"student_model": str(checkpoint), "teachers": {
        "libero_pro": "/teacher/libero", "robocasa": "/teacher/casa"}}
    config.write_text(json.dumps(cfg))
    cmd = [sys.executable, str(ROOT / "agenticroborl/trainer/mopd/round.py"),
        "--config", str(config), "--resume", str(checkpoint),
        "--libero-root", str(tmp_path / "libero"), "--robocasa-root", str(tmp_path / "casa"),
        "--policy-version", "v001", "--output", str(tmp_path / "round"),
        "--verl-src", str(ROOT.parent / "verl"), "--teacher-python", "/unused/inference",
        "--train-python", "/unused/train", "--gpus", "0,1,2,3", "--tensor-parallel", "1",
        "--max-model-len", "262144", "--batch", "4"]
    def run():
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    result = run()
    assert result.returncode == 0, result.stderr
    training = next(line for line in result.stdout.splitlines() if "torch.distributed.run" in line)
    assert f"--resume {checkpoint}" in training
    assert not (tmp_path / "round").exists()
    cfg["student_model"] = "/different/student"
    config.write_text(json.dumps(cfg))
    assert "student used" in run().stderr
    cfg["student_model"] = str(checkpoint)
    config.write_text(json.dumps(cfg))
    log.write_text(json.dumps({"trainer": "verl_mopd", "synthetic_smoke_only": True}))
    assert "real MOPD" in run().stderr
    (checkpoint / "dcp/.metadata").unlink()
    assert "complete model and optimizer" in run().stderr


def test_micro_batch_reaches_the_trainer_and_bad_values_are_refused(tmp_path):
    """plan.micro_batch -> train_verl --micro_batch, so filling the card needs no code change."""
    base = [sys.executable, str(ROOT / "agenticroborl/trainer/mopd/round.py"),
        "--libero-root", str(tmp_path / "libero"), "--robocasa-root", str(tmp_path / "casa"),
        "--policy-version", "v000", "--output", str(tmp_path / "round"),
        "--verl-src", str(ROOT.parent / "verl"), "--teacher-python", "/does-not-exist/teacher-python",
        "--train-python", "/does-not-exist/train-python", "--gpus", "0,1",
        "--tensor-parallel", "2", "--max-model-len", "16384", "--batch", "2"]
    plain = subprocess.run(base, capture_output=True, text=True, timeout=10)
    assert plain.returncode == 0 and "--micro_batch" not in plain.stdout   # default: one row
    on = subprocess.run(base + ["--micro-batch", "4"], capture_output=True, text=True, timeout=10)
    assert on.returncode == 0, on.stderr
    assert "--micro_batch 4" in on.stdout
    bad = subprocess.run(base + ["--micro-batch", "0"], capture_output=True, text=True, timeout=10)
    assert bad.returncode != 0 and "micro_batch" in (bad.stderr + bad.stdout)


def test_distillation_coef_zero_skips_teacher_scoring_stages_and_requires_task_signal(tmp_path):
    """Mix-RL (distillation_coef=0.0) runs only mopd/data.py + train_verl.py (2 stages, no teacher scoring)."""
    base = [sys.executable, str(ROOT / "agenticroborl/trainer/mopd/round.py"),
        "--libero-root", str(tmp_path / "libero"), "--robocasa-root", str(tmp_path / "casa"),
        "--policy-version", "v000", "--output", str(tmp_path / "round"),
        "--verl-src", str(ROOT.parent / "verl"), "--teacher-python", "/does-not-exist/teacher-python",
        "--train-python", "/does-not-exist/train-python", "--gpus", "0,1",
        "--tensor-parallel", "2", "--max-model-len", "16384", "--batch", "2"]
    no_signal = subprocess.run(base + ["--distillation-coef", "0.0"], capture_output=True, text=True, timeout=10)
    assert no_signal.returncode != 0 and "requires success_reward" in (no_signal.stderr + no_signal.stdout)
    mix_rl = subprocess.run(base + ["--distillation-coef", "0.0", "--success-reward", "1.0"],
                            capture_output=True, text=True, timeout=10)
    assert mix_rl.returncode == 0, mix_rl.stderr
    lines = [l for l in mix_rl.stdout.splitlines() if not l.startswith("Plan only")]
    assert len(lines) == 2
    assert "score.py" not in mix_rl.stdout
    assert "--teacher_scores" not in mix_rl.stdout
    assert "--distillation_coef 0.0" in mix_rl.stdout and "--success_reward 1.0" in mix_rl.stdout


def test_turns_per_episode_and_drop_post_success_reach_data_command(tmp_path):
    base = [sys.executable, str(ROOT / "agenticroborl/trainer/mopd/round.py"),
        "--libero-root", str(tmp_path / "libero"), "--robocasa-root", str(tmp_path / "casa"),
        "--policy-version", "v000", "--output", str(tmp_path / "round"),
        "--verl-src", str(ROOT.parent / "verl"), "--teacher-python", "/does-not-exist/teacher-python",
        "--train-python", "/does-not-exist/train-python", "--gpus", "0,1",
        "--tensor-parallel", "2", "--max-model-len", "16384", "--batch", "2"]
    res = subprocess.run(base + ["--turns-per-episode", "16", "--drop-post-success"],
                         capture_output=True, text=True, timeout=10)
    assert res.returncode == 0, res.stderr
    first_line = res.stdout.splitlines()[0]
    assert "--turns-per-episode 16" in first_line and "--drop-post-success" in first_line
    bad = subprocess.run(base + ["--turns-per-episode", "-1"], capture_output=True, text=True, timeout=10)
    assert bad.returncode != 0

