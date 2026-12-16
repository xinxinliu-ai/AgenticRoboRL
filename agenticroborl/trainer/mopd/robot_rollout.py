"""Run bounded, recorded real robot episodes using the existing RPent services.

One domain per invocation. No cluster controller or implicit retries. Evaluation
seeds and recovery of retained cells each require an explicit separate flag.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parents[3])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request

from agenticroborl.trainer.mopd.data import (
    atomic_json, build_samples, episode_agent_error, load_config, validate_eval_episode,
)
from agenticroborl.trainer.mopd.sampling import cell_identity, episode_name


class Processes:
    """Own only process groups created by this invocation, including descendants."""

    def __init__(self, logs):
        self.logs, self.children = Path(logs), []

    def start(self, name, command, env, cwd):
        with (self.logs / f"{name}.log").open("a") as log:
            p = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        self.children.append((name, p))
        atomic_json(self.logs / "processes.json", {name: p.pid for name, p in self.children})
        return p

    def close(self, grace=5):
        # A service can exit before its child. The recorded group still belongs
        # to this invocation; never select processes by a shared name or GPU.
        for sig in (signal.SIGTERM, signal.SIGKILL):
            for _, p in self.children:
                try:
                    os.killpg(p.pid, sig)
                except ProcessLookupError:
                    pass
            if sig == signal.SIGTERM:
                deadline = time.monotonic() + grace
                for _, p in self.children:
                    try:
                        p.wait(timeout=max(0, deadline - time.monotonic()))
                    except subprocess.TimeoutExpired:
                        pass
        for _, p in self.children:
            p.wait(timeout=10)


def environment(python, code, harness, hf_home):
    env = os.environ.copy()
    env.pop("LD_PRELOAD", None)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    root = Path(python).parent.parent
    libs = list(dict.fromkeys([*(root / "lib").glob("python*/site-packages/torch/lib"),
                               *(root / "lib64").glob("python*/site-packages/torch/lib")]))
    if len(libs) == 1:
        torch_lib = libs[0]
    elif Path(python).is_file():
        from agenticroborl.trainer.mopd.multi_round import torch_library_dir
        torch_lib = torch_library_dir(python)
    else:
        raise ValueError(f"Expected exactly one Torch library directory for {python}: {libs}")
    env.update(PYTHONPATH=str(code), LD_LIBRARY_PATH=":".join(map(str, [torch_lib,
        harness / "libstdcxx", harness / "egl/lib", Path("/usr/local/cuda/lib64")])),
        MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl",
        HF_HOME=str(hf_home), HF_HUB_CACHE=str(hf_home / "hub"), HF_HUB_OFFLINE="1",
        OPENAI_API_KEY="EMPTY", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="8",
        NO_PROXY="localhost,127.0.0.1", no_proxy="localhost,127.0.0.1")
    if (harness / "egl/10_nvidia.json").is_file():
        env["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(harness / "egl/10_nvidia.json")
    return env


def wait_ready(process, url, timeout, rpc=False, policy=None, model=None):
    deadline = time.monotonic() + timeout
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Service exited with {process.returncode}: {url}")
        try:
            body = json.dumps({"method": "healthz", "args": [], "kwargs": {}}).encode() if rpc else None
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
            with opener.open(req, timeout=3) as response:
                result = json.load(response)
            if rpc and result.get("ok") is not True:
                raise ValueError("RPC not ready")
            if policy and result.get("policy_version") != policy:
                raise ValueError("Proxy policy mismatch")
            if model and model not in [x.get("id") for x in result.get("data", [])]:
                raise ValueError("Served model mismatch")
            return
        except (OSError, ValueError):
            time.sleep(1)
    raise TimeoutError(f"Service not ready within {timeout}s: {url}")


def validate_cells(cells, domain, evaluation=False):
    if not isinstance(cells, list) or not cells:
        raise ValueError("Require a nonempty ordered cell plan")
    keys = []
    grouped = ["attempt" in c or "group_size" in c for c in cells]
    if any(grouped) and not all(grouped):
        raise ValueError("Do not mix grouped and legacy cells")
    for cell in cells:
        seed = cell.get("seed")
        lo, hi = ((1, 5) if domain == "robocasa" else (1, 10)) if evaluation else (11, 44)
        if type(seed) is not int or not lo <= seed <= hi:
            raise ValueError("Training and evaluation seeds must remain disjoint")
        if domain == "libero_pro":
            if not isinstance(cell.get("suite"), str) or type(cell.get("task")) is not int or not 0 <= cell["task"] <= 9:
                raise ValueError("Invalid LIBERO cell")
        else:
            if not isinstance(cell.get("task_name"), str) or not cell["task_name"]:
                raise ValueError("Invalid RoboCasa cell")
        if "attempt" in cell or "group_size" in cell:
            attempt, size = cell.get("attempt"), cell.get("group_size")
            if (evaluation or type(attempt) is not int or type(size) is not int
                    or size < 2 or not 0 <= attempt < size):
                raise ValueError("Invalid grouped training attempt")
        keys.append(cell_identity(cell, domain))
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate task/seed/attempt cell")
    return cells


def completed_episode(root, domain, policy, returncode=0):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "runner"))
    from cells import classify_failure
    if returncode:
        transcripts = list(Path(root).glob("transcript_*.json"))
        if len(transcripts) != 1:
            raise RuntimeError("Episode exited without a unique final transcript")
        error = episode_agent_error(root, json.loads(transcripts[0].read_text()))
        if not error or classify_failure(error) not in ("agent", "context_overflow"):
            raise RuntimeError(f"Episode infrastructure/process failure: exit {returncode}, {error}")
    rows, excluded = build_samples({domain: root}, policy, classify_failure)
    if excluded:
        raise RuntimeError(f"Invalid episode: {excluded}")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--domain", choices=["libero_pro", "robocasa"], required=True)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--policy-version", required=True)
    p.add_argument("--planner-python", required=True)
    p.add_argument("--robot-python", required=True)
    p.add_argument("--robot-code", type=Path, required=True)
    p.add_argument("--harness-root", type=Path,
                   default=Path(os.environ.get("HARNESS_VLA_ROOT", str(Path.home() / ".local/share/harness_vla"))))
    p.add_argument("--robocasa-root", type=Path,
                   default=Path(os.environ.get("ROBOCASA_WORK_ROOT", str(Path.home() / "robocasa_work"))))
    p.add_argument("--seed", type=int, action="append")
    p.add_argument("--cells", type=Path, help="Explicit ordered task/seed plan; mutually exclusive with --seed")
    p.add_argument("--evaluation", action="store_true",
                   help="Held-out evaluation (direct vLLM with eval sampling; seeds 1..5 for robocasa, 1..10 for libero_pro)")
    p.add_argument("--resume-output", action="store_true", help="Explicit recovery after previous owned processes stopped")
    p.add_argument("--persist-output", type=Path, help="Publish each complete local episode to this durable directory")
    p.add_argument("--generation-seed", type=int, default=3407)
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--task", type=int, default=0)
    p.add_argument("--task-name", default="KettleBoiling")
    p.add_argument("--max-turns", type=int, default=100)
    p.add_argument("--max-tokens", type=int, default=32768)
    p.add_argument("--max-model-len", type=int, default=262144)
    p.add_argument("--service-timeout", type=int, default=900)
    p.add_argument("--episode-timeout", type=int, default=7200)
    p.add_argument("--episodes-per-gpu", type=int, default=1,
                   help="concurrent robot episodes sharing one GPU's vLLM + VLA services (default 1)")
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    if bool(a.seed) == bool(a.cells) or a.gpu < 0 or a.episodes_per_gpu < 1:
        p.error("Use one of --seed or --cells, an explicit GPU, and --episodes-per-gpu >= 1")
    cells = json.loads(a.cells.read_text()) if a.cells else [
        {"seed": s, "suite": a.suite, "task": a.task, "task_name": a.task_name} for s in a.seed]
    validate_cells(cells, a.domain, a.evaluation)
    if min(a.max_turns, a.max_tokens, a.service_timeout, a.episode_timeout) <= 0 or a.max_model_len <= a.max_tokens:
        p.error("Require positive limits and context larger than the response limit")
    cfg = load_config(a.config)
    model = cfg["student_model"]
    if (Path(model) / "SYNTHETIC_SMOKE_ONLY.json").exists():
        p.error("Synthetic test weights cannot generate real training rollouts")
    a.output, a.robot_code = a.output.resolve(), a.robot_code.resolve()
    own_code = Path(__file__).resolve().parents[3]
    qp, pp, vp, sp = [19100 + a.gpu * 10 + i for i in range(4)]
    sampling_args = (["--temperature", "1.0", "--top-p", "0.95", "--top-k", "20", "--presence-penalty", "1.5"]
                     if a.evaluation else ["--temperature", "1.0", "--top-p", "1.0", "--presence-penalty", "0.0"])
    common = ["--planner", "api", "--model", "openai-chat:" + model, "--reasoning-effort", "low",
              "--no-send-back-thinking", *sampling_args, "--max-turns", str(a.max_turns), "--max-tokens", str(a.max_tokens),
              "--planner-timeout-s", str(a.episode_timeout), "--cuda-device", str(a.gpu)]
    rldx = a.robocasa_root / "checkpoints/rldx-1-ft-rc365"
    # The paper's exams served at most 128 images per request (LIBERO-PRO and RoboCasa alike);
    # its training rollouts served 512.
    max_images = 128 if a.evaluation else 512
    robot = (["--robot", "libero", "--libero-type", "pro", "--suite", a.suite, "--task", str(a.task),
              "--knowledge-profile", "proven", "--finish-rule", "direct", "--sam3-endpoint", f"http://127.0.0.1:{sp}"]
             if a.domain == "libero_pro" else ["--robot", "robocasa", "--split", "target", "--task-name", a.task_name,
              "--vla-model-path", str(rldx), "--memory-profile", "local", "--memory-dir", str(a.output / "_empty_memory")])
    planner = [a.planner_python, "-m", "vllm.entrypoints.cli.main", "serve", model, "--served-model-name", model,
               "--host", "127.0.0.1", "--port", str(qp), "--tensor-parallel-size", "1",
               "--max-num-seqs", str(a.episodes_per_gpu),
               "--max-model-len", str(a.max_model_len), "--gpu-memory-utilization", "0.55",
               "--limit-mm-per-prompt.video", "0", "--limit-mm-per-prompt.image", str(max_images), "--enable-prefix-caching",
               "--enable-auto-tool-choice", "--generation-config", "auto", "--tool-call-parser", "qwen3_coder",
               "--reasoning-parser", "qwen3"]
    episodes = []
    for index, cell in enumerate(cells):
        seed = cell["seed"]
        if "attempt" in cell:
            key = episode_name(cell, a.domain)
        elif a.evaluation and a.cells:
            digest = hashlib.sha256(json.dumps(cell_identity(cell, a.domain), sort_keys=True).encode()).hexdigest()[:16]
            key = f"eval_{digest}_seed_{seed:03d}"
        else:
            key = f"cell_{index:04d}_seed_{seed:03d}" if a.cells else f"seed_{seed:03d}"
        generation_seed = (a.generation_seed + cell.get("attempt", 0)) % (2 ** 32)
        task_robot = robot.copy()
        for flag, field in (("--suite", "suite"), ("--task", "task"), ("--task-name", "task_name")):
            if flag in task_robot:
                task_robot[task_robot.index(flag) + 1] = str(cell[field])
        if a.episodes_per_gpu > 1 and "--memory-dir" in task_robot:
            task_robot[task_robot.index("--memory-dir") + 1] = str(a.output / f"_empty_memory_{key}")
        base_url = f"http://127.0.0.1:{qp}/v1" if a.evaluation else f"http://127.0.0.1:{pp}/ep/{key}/v1"
        command = [a.robot_python, "-m", "rpent.cli.main", *task_robot, *common, "--seed", str(seed),
                   "--generation-seed", str(generation_seed), "--output-dir", str(a.output / key),
                   "--base-url", base_url, "--vla-endpoint", f"http://127.0.0.1:{vp}"]
        episodes.append((key, command))
    plan = {"domain": a.domain, "model": model, "policy_version": a.policy_version, "gpu": a.gpu,
            "evaluation": a.evaluation, "cells": cells,
            "limits": {"turns": a.max_turns, "tokens": a.max_tokens, "context": a.max_model_len},
            "planner": planner, "episodes": episodes, "status": "plan_only"}
    print(json.dumps(plan), flush=True)
    if not a.execute:
        return
    if not (a.robot_code / "rpent").is_dir():
        p.error(f"--robot-code {a.robot_code} does not contain rpent/; pass a patched RPent checkout (see patches/rpent/README.md)")
    if a.domain == "robocasa" and not (a.robot_code / "robots/robocasa/vla_server.py").is_file():
        p.error(f"--robot-code {a.robot_code} lacks robots/robocasa/vla_server.py; apply patches/rpent/rpent_v2_19d4079.patch")
    for code in {own_code, a.robot_code}:
        if subprocess.check_output(["git", "-C", str(code), "status", "--porcelain"], text=True).strip():
            raise ValueError(f"Refuse uncommitted source: {code}")
    recovery_status = (a.persist_output or a.output) / "rollout_status.json"
    if recovery_status.exists():
        if not a.resume_output:
            raise FileExistsError(a.output)
        previous = json.loads(recovery_status.read_text())
        for key in ("domain", "model", "policy_version", "gpu", "evaluation", "cells", "limits", "planner", "episodes"):
            # JSON normalizes episode tuples into lists.
            if previous.get(key) != json.loads(json.dumps(plan[key])):
                raise ValueError(f"Recovery plan mismatch: {key}")
    if a.domain == "libero_pro" and (a.robot_code / "resources/libero").exists():
        raise ValueError("No-memory rollout requires resources/libero to be absent")
    ports = [qp, vp] + ([] if a.evaluation else [pp]) + ([sp] if a.domain == "libero_pro" else [])
    for port in ports:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", port))
    planner_env = environment(a.planner_python, own_code, a.harness_root, a.harness_root / "cache/huggingface")
    robot_env = environment(a.robot_python, a.robot_code, a.harness_root,
                            a.robocasa_root / "hf_cache" if a.domain == "robocasa" else a.harness_root / "cache/huggingface")
    planner_env["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    if a.domain == "libero_pro":
        robot_env.pop("ROBOT_PLATFORM", None)
        robot_env.update(PI05_CHECKPOINT_PATH=str(a.harness_root / "checkpoints/RLinf-Pi05-LIBERO-130-fullshot-SFT"),
                         SAM3_CHECKPOINT_PATH=str(a.harness_root / "checkpoints/sam3/sam3.pt"))
    else:
        robot_env.update(ROBOCASA_ASSETS_PATH=str(a.robocasa_root / "assets"), ROBOT_PLATFORM="ROBOCASA",
                         RPENT_ROBOCASA_ZERO_SHOT="1", RLDX_RESET_SEED="", RLDX_MAX_CHUNKS="40",
                         RLDX_SETTLE_PATIENCE="999", RLDX_ACTION_STEPS_PER_CHUNK="8", NO_ALBUMENTATIONS_UPDATE="1")
        if a.evaluation:
            # RoboCasa exams kept at most the 120 newest history images (rpent_v2 patch), below the 128 limit.
            robot_env.update(PLANNER_MAX_HISTORY_IMAGES="120", QWEN_MAX_IMAGES=str(max_images))
    a.output.mkdir(parents=True, exist_ok=a.resume_output)
    (a.output / "_empty_memory").mkdir(exist_ok=True)
    logs = a.output / f"_logs_{time.time_ns()}"; logs.mkdir()
    processes = Processes(logs)
    plan["commits"] = {str(code): subprocess.check_output(["git", "-C", str(code), "rev-parse", "HEAD"], text=True).strip()
                       for code in {own_code, a.robot_code}}
    def status(stage, **values):
        plan.update(status=stage, updated_unix=time.time(), **values)
        atomic_json(a.output / "rollout_status.json", plan)
        if a.persist_output:
            atomic_json(a.persist_output / "rollout_status.json", plan)
    def interrupted(signum, frame):
        raise InterruptedError(f"Received signal {signum}")
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupted)
    try:
        status("starting_planner")
        q = processes.start("planner", planner, planner_env, own_code)
        wait_ready(q, f"http://127.0.0.1:{qp}/v1/models", a.service_timeout, model=model)
        if not a.evaluation:
            proxy_cmd = [a.planner_python, str(own_code / "agenticroborl/rollout/proxy.py"), "--port", str(pp),
                "--upstream", f"http://127.0.0.1:{qp}", "--out-root", str(a.output), "--policy-version", a.policy_version]
            if a.persist_output:
                proxy_cmd.extend(["--persist-root", str(a.persist_output)])
            proxy = processes.start("proxy", proxy_cmd, planner_env, own_code)
            wait_ready(proxy, f"http://127.0.0.1:{pp}/healthz", 60, policy=a.policy_version)
        status("starting_robot_services")
        endpoint = ["--transport", "http", "--host", "127.0.0.1", "--port", str(vp), "--cuda-device", str(a.gpu)]
        vla_command = ([a.robot_python, "-m", "rpent.robots.components.pi05_vla_server", *endpoint]
                       if a.domain == "libero_pro" else [a.robot_python, str(a.robot_code / "robots/robocasa/vla_server.py"),
                                                        "--model-path", str(rldx), *endpoint])
        vla = processes.start("vla", vla_command, robot_env, a.robot_code)
        wait_ready(vla, f"http://127.0.0.1:{vp}/call", a.service_timeout, rpc=True)
        if a.domain == "libero_pro":
            sam = processes.start("sam3", [a.robot_python, "-m", "rpent.robots.components.sam3_server",
                "--transport", "http", "--host", "127.0.0.1", "--port", str(sp), "--cuda-device", str(a.gpu)], robot_env, a.robot_code)
            wait_ready(sam, f"http://127.0.0.1:{sp}/call", a.service_timeout, rpc=True)
        services = list(processes.children)
        sys.path.insert(0, str(own_code / "runner"))
        from cells import classify_failure
        import collections

        def _existing_completed_calls(key, expected_cell):
            cands = [(a.persist_output or a.output) / key / "CELL_COMPLETE.json"]
            if a.persist_output and a.persist_output.name.startswith("pool_slot_"):
                cands.extend(sorted(a.persist_output.parent.glob(f"pool_slot_*/{key}/CELL_COMPLETE.json")))
            for comp in cands:
                try:
                    if not comp.is_file():
                        continue
                    marker = json.loads(comp.read_text())
                except (OSError, json.JSONDecodeError):
                    continue
                if marker.get("cell") != expected_cell or marker.get("policy_version") != a.policy_version:
                    raise ValueError(f"Completed episode identity changed: {key}")
                vcache = comp.parent / ".verified_cell.json"
                expected_v = {"policy_version": a.policy_version,
                              "recorded_calls": marker.get("recorded_calls"), "cell": expected_cell}
                if vcache.is_file():
                    try:
                        if json.loads(vcache.read_text()) == expected_v:
                            return int(marker["recorded_calls"])
                    except Exception:
                        pass
                if a.evaluation:
                    if marker.get("recorded_calls") != 0:
                        raise ValueError(f"Previously completed evaluation episode has nonzero recorded_calls: {key}")
                    try:
                        validate_eval_episode(comp.parent, a.domain, 0, classify_failure)
                    except (FileNotFoundError, OSError):
                        if not comp.is_file():
                            continue
                        raise
                    except (RuntimeError, ValueError) as exc:
                        raise ValueError(f"Previously completed evaluation episode failed verification: {key}: {exc}") from exc
                    try:
                        atomic_json(vcache, expected_v)
                    except OSError:
                        pass
                    return 0
                try:
                    rows_c, excl_c = build_samples({a.domain: comp.parent}, a.policy_version, classify_failure)
                except (FileNotFoundError, OSError):
                    if not comp.is_file():
                        continue
                    raise
                if excl_c or marker.get("recorded_calls") != len(rows_c):
                    raise ValueError(f"Previously completed episode failed verification: {key}")
                try:
                    atomic_json(vcache, expected_v)
                except OSError:
                    pass
                return len(rows_c)
            return None

        todo = collections.deque()
        total_recorded_calls = 0
        for idx, (key, command) in enumerate(episodes):
            done_calls = _existing_completed_calls(key, cells[idx])
            if done_calls is not None:
                total_recorded_calls += done_calls
                continue
            todo.append((idx, key, command, 0))

        active = {}
        while todo or active:
            while todo and len(active) < a.episodes_per_gpu:
                idx, key, command, tries = todo.popleft()
                done_calls = _existing_completed_calls(key, cells[idx])
                if done_calls is not None:
                    total_recorded_calls += done_calls
                    continue
                if (a.output / key).exists():
                    (a.output / key).rename(a.output / f".stale_{key}_{time.time_ns()}")
                (a.output / key).mkdir(parents=True, exist_ok=True)
                if a.episodes_per_gpu > 1 and a.domain == "robocasa":
                    (a.output / f"_empty_memory_{key}").mkdir(parents=True, exist_ok=True)
                proc_name = key if tries == 0 else f"{key}_retry{tries}"
                proc = processes.start(proc_name, command, robot_env, a.robot_code)
                active[key] = {"idx": idx, "command": command, "proc": proc,
                               "deadline": time.monotonic() + a.episode_timeout + 60, "tries": tries}
                status("sampling", episode=key, active_episodes=list(active.keys()))
            if any(proc.poll() is not None for _, proc in services):
                raise RuntimeError("A required service exited during the episode")
            for key, info in list(active.items()):
                if info["proc"].poll() is None:
                    if time.monotonic() > info["deadline"]:
                        raise TimeoutError(f"Episode {key} exceeded its time limit")
                    continue
                active.pop(key)
                cell = cells[info["idx"]]
                ep_dir = a.output / key
                try:
                    if a.evaluation:
                        validate_eval_episode(ep_dir, a.domain, info["proc"].returncode, classify_failure)
                        atomic_json(ep_dir / "CELL_COMPLETE.json", {
                            "recorded_calls": 0, "policy_version": a.policy_version, "cell": cell})
                        (ep_dir / "COMPLETE").write_text("Validated evaluation episode\n")
                        rows = []
                    else:
                        n_turns = len(list((ep_dir / "rl_turns").glob("turn_*.json.gz")))
                        atomic_json(ep_dir / "CELL_COMPLETE.json", {
                            "recorded_calls": n_turns, "policy_version": a.policy_version, "cell": cell})
                        (ep_dir / "COMPLETE").write_text("Validated real episode\n")
                        rows = completed_episode(ep_dir, a.domain, a.policy_version, info["proc"].returncode)
                except (RuntimeError, ValueError):
                    for fn in ("COMPLETE", "CELL_COMPLETE.json", f".cached_rows_{a.policy_version}.json"):
                        (ep_dir / fn).unlink(missing_ok=True)
                    if info["tries"] < 2:
                        if ep_dir.exists():
                            ep_dir.rename(a.output / f".stale_{key}_{time.time_ns()}")
                        todo.appendleft((info["idx"], key, info["command"], info["tries"] + 1))
                        continue
                    raise
                atomic_json(ep_dir / "CELL_COMPLETE.json", {
                    "recorded_calls": len(rows), "policy_version": a.policy_version, "cell": cell})
                atomic_json(ep_dir / ".verified_cell.json", {
                    "policy_version": a.policy_version, "recorded_calls": len(rows), "cell": cell})
                if a.persist_output:
                    import shutil
                    from agenticroborl.trainer.mopd.first_round import persist
                    dest_ep = a.persist_output / key
                    dest_partial = dest_ep.with_name(dest_ep.name + ".partial")
                    if dest_partial.exists():
                        shutil.rmtree(dest_partial, ignore_errors=True)
                    if dest_ep.exists():
                        if not ((dest_ep / "COMPLETE").is_file() and (dest_ep / "CELL_COMPLETE.json").is_file()):
                            shutil.rmtree(dest_ep, ignore_errors=True)
                    if not dest_ep.exists():
                        persist(ep_dir, dest_ep)
                    p_root = a.persist_output.parent if a.persist_output.name.startswith("pool_slot_") else a.persist_output
                    shutil.rmtree(p_root / ".partial_turns" / key, ignore_errors=True)
                total_recorded_calls += len(rows)
            if active:
                time.sleep(1)
        status("samples_complete", recorded_calls=total_recorded_calls, episodes_completed=len(episodes))
    except BaseException as exc:
        status("failed", error=repr(exc))
        raise
    finally:
        try:
            processes.close()
        except BaseException as exc:
            status("failed", error=f"Process cleanup failed: {exc!r}")
            raise
    status("complete")


if __name__ == "__main__":
    main()
