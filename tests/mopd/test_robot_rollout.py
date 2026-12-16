"""Bounded launch safety checks without loading models or simulators."""
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "rl"))
from agenticroborl.trainer.mopd.robot_rollout import Processes, environment


def test_cleanup_does_not_stop_unrelated_process(tmp_path):
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    manager = Processes(tmp_path)
    try:
        own = manager.start("own", [sys.executable, "-c", "import time; time.sleep(60)"], os.environ.copy(), tmp_path)
        manager.close()
        assert own.poll() is not None
        assert unrelated.poll() is None
    finally:
        unrelated.terminate()
        unrelated.wait(timeout=5)


def test_environment_excludes_system_torch_libraries(tmp_path, monkeypatch):
    monkeypatch.setenv("LD_LIBRARY_PATH", "/system/python3.12/torch/lib")
    monkeypatch.setenv("LD_PRELOAD", "/system/nccl.so")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7")
    python = tmp_path / "venv/bin/python"
    torch_lib = tmp_path / "venv/lib/python3.10/site-packages/torch/lib"
    torch_lib.mkdir(parents=True)
    env = environment(python, tmp_path / "code", tmp_path / "harness", tmp_path / "cache")
    assert env["LD_LIBRARY_PATH"].split(":")[0] == str(torch_lib)
    assert "python3.12" not in env["LD_LIBRARY_PATH"]
    assert "LD_PRELOAD" not in env and "CUDA_VISIBLE_DEVICES" not in env


def test_dry_run_does_not_start_services_or_create_output(tmp_path):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"student_model": "/models/student_init", "teachers": {
        "libero_pro": "/models/libero_teacher", "robocasa": "/models/robocasa_teacher"}}))
    root = Path(__file__).resolve().parents[2]
    output = tmp_path / "episodes"
    result = subprocess.run([sys.executable, str(root / "agenticroborl/trainer/mopd/robot_rollout.py"),
        "--config", str(cfg), "--domain", "robocasa", "--gpu", "1", "--output", str(output),
        "--policy-version", "student_init", "--planner-python", "/planner/python", "--robot-python", "/robot/python",
        "--robot-code", "/robot/code", "--seed", "11"], text=True, capture_output=True, check=True)
    plan = json.loads(result.stdout)
    assert plan["status"] == "plan_only" and not output.exists()
    assert "--seed" in plan["episodes"][0][1]


def test_episodes_per_gpu_sets_max_num_seqs_and_isolated_memory_dirs(tmp_path):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"student_model": "/models/student_init", "teachers": {
        "libero_pro": "/models/libero_teacher", "robocasa": "/models/robocasa_teacher"}}))
    root = Path(__file__).resolve().parents[2]
    output = tmp_path / "episodes"
    result = subprocess.run([sys.executable, str(root / "agenticroborl/trainer/mopd/robot_rollout.py"),
        "--config", str(cfg), "--domain", "robocasa", "--gpu", "1", "--output", str(output),
        "--policy-version", "student_init", "--planner-python", "/planner/python", "--robot-python", "/robot/python",
        "--robot-code", "/robot/code", "--seed", "11", "--seed", "12", "--episodes-per-gpu", "2"],
        text=True, capture_output=True, check=True)
    plan = json.loads(result.stdout)
    assert plan["planner"][plan["planner"].index("--max-num-seqs") + 1] == "2"
    mem_dirs = {cmd[cmd.index("--memory-dir") + 1] for _, cmd in plan["episodes"]}
    assert len(mem_dirs) == 2


def test_image_limit_is_128_for_evaluation_and_512_for_training(tmp_path):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"student_model": "/models/student_init", "teachers": {
        "libero_pro": "/models/libero_teacher", "robocasa": "/models/robocasa_teacher"}}))
    root = Path(__file__).resolve().parents[2]

    def image_limit(domain, seed, *extra):
        result = subprocess.run([sys.executable, str(root / "agenticroborl/trainer/mopd/robot_rollout.py"),
            "--config", str(cfg), "--domain", domain, "--gpu", "1", "--output", str(tmp_path / "episodes"),
            "--policy-version", "student_init", "--planner-python", "/planner/python", "--robot-python", "/robot/python",
            "--robot-code", "/robot/code", "--seed", str(seed), *extra], text=True, capture_output=True, check=True)
        planner = json.loads(result.stdout)["planner"]
        return planner[planner.index("--limit-mm-per-prompt.image") + 1]

    for domain in ("robocasa", "libero_pro"):
        assert image_limit(domain, 1, "--evaluation") == "128"
        assert image_limit(domain, 11) == "512"
