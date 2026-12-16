"""Bounded multi-round MOPD with disjoint evaluation and durable stage recovery.

No platform actions or retry loop. Run only after verifying the allocated pod.
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parents[3])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import socket
import subprocess
import sys
import time

from agenticroborl.trainer.mopd.data import (
    atomic_json, build_samples, digest, load_config, select_training_rows, summarize_eval_episodes,
)
from agenticroborl.trainer.mopd.first_round import verify_checkpoint
from agenticroborl.trainer.mopd.robot_rollout import Processes, validate_cells
from agenticroborl.trainer.mopd.round import commands
from agenticroborl.trainer.mopd.sampling import grouped_cells, group_identity, task_identity

CODE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CODE / "runner"))
from cells import classify_failure


def task_cells(plan, round_number, domain, evaluation=False):
    tasks = plan["evaluation_tasks" if evaluation else "training_tasks"][domain]
    if evaluation:
        selected, seeds = tasks, plan["evaluation_seeds"]
    elif plan.get("sampling_strategy") == "random_task_groups":
        return validate_cells(grouped_cells(plan, round_number, domain), domain)
    else:
        if plan.get("sampling_strategy") not in (None, "legacy_task_windows"):
            raise ValueError("Unknown sampling_strategy")
        count = plan["tasks_per_domain_per_round"]
        offset = (round_number - 2) * count
        selected = [tasks[(offset + i) % len(tasks)] for i in range(count)]
        seeds = [11 + 2 * (round_number - 2), 12 + 2 * (round_number - 2)]
    return validate_cells([dict(t, seed=s) for t in selected for s in seeds], domain, evaluation)


def sampling_summary(cells_by_domain):
    return {domain: {"episodes": len(cells),
                     "groups": len({group_identity(c, domain) for c in cells}),
                     "tasks": len({task_identity(c, domain) for c in cells})}
            for domain, cells in cells_by_domain.items()}


def outcome(rows):
    episodes = {}
    for row in rows:
        if row.get("synthetic_smoke_only"):
            raise ValueError("Synthetic data cannot enter continuation")
        key = (row["data_source"], row["episode_dir"])
        if key in episodes and episodes[key] != row["task_success"]:
            raise ValueError("Inconsistent episode outcome")
        episodes[key] = row["task_success"]
    return {domain: {"episodes": sum(k[0] == domain for k in episodes),
                     "successes": sum(v for k, v in episodes.items() if k[0] == domain)}
            for domain in ("libero_pro", "robocasa")}


def immutable_json(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Existing plan changed: {path}")
    else:
        atomic_json(path, value)


def torch_library_dir(python, stage_env=None):
    libraries = sorted(p for p in (Path(python).parent.parent / "lib").glob("python*/site-packages/torch/lib")
                       if any(p.iterdir()))
    if not libraries:
        torch_lib = Path(subprocess.check_output(
            [str(python), "-c", "import pathlib, torch; print(pathlib.Path(torch.__file__).resolve().parent / 'lib')"],
            env=stage_env, text=True).strip())
        if not torch_lib.is_dir() or not any(torch_lib.iterdir()):
            raise ValueError(f"Missing Torch library directory for {python}: {torch_lib}")
        libraries = [torch_lib]
    return libraries[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--deployment", type=Path, required=True)
    p.add_argument("--resume-run", action="store_true")
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    plan = json.loads(a.plan.read_text())
    deployment = json.loads(a.deployment.read_text())
    if plan.get("schema") == 2 and plan.get("sampling_strategy") != "random_task_groups":
        raise ValueError("Schema 2 requires explicit random_task_groups sampling")
    # Validate the entire bounded schedule before any GPU launch.
    if not 2 <= plan["last_round"] <= 18 or plan["batch"] % 4 or plan["batch"] < 4:
        raise ValueError("Invalid round/batch schedule")
    # The objective lives in the plan file only. Reject a bad one here, before any sampling GPU
    # starts, instead of at the first training stage hours later.
    if plan.get("loss_norm", "episode_token") not in ("turn", "episode_token"):
        raise ValueError("plan.loss_norm must be turn or episode_token")
    if plan.get("success_reward", "off") != "off" and not (
            math.isfinite(float(plan["success_reward"])) and float(plan["success_reward"]) > 0):
        raise ValueError("plan.success_reward must be 'off' or a finite positive task coefficient")
    distill_coef = plan.get("distillation_coef", 1.0)
    if not (isinstance(distill_coef, (int, float)) and not isinstance(distill_coef, bool)
            and math.isfinite(float(distill_coef)) and float(distill_coef) >= 0.0):
        raise ValueError("plan.distillation_coef must be a finite non-negative number")
    has_task_signal = plan.get("success_reward", "off") != "off"
    if float(distill_coef) not in (0.0, 1.0):
        raise ValueError("plan.distillation_coef must be 1.0 (Robo-MOPD) or 0.0 (multi-domain online RL)")
    if float(distill_coef) == 0.0 and not has_task_signal:
        raise ValueError("plan.distillation_coef=0.0 requires success_reward")
    if float(distill_coef) > 0.0 and has_task_signal:
        raise ValueError("plan.distillation_coef > 0 cannot be combined with success_reward")
    if type(plan.get("micro_batch", 1)) is not int or plan.get("micro_batch", 1) < 1:
        raise ValueError("plan.micro_batch must be a positive integer")
    turns_per_episode = plan.get("turns_per_episode", 16)
    if type(turns_per_episode) is not int or turns_per_episode < 0:
        raise ValueError("plan.turns_per_episode must be a non-negative integer")
    drop_post_success = plan.get("drop_post_success", True)
    if type(drop_post_success) is not bool:
        raise ValueError("plan.drop_post_success must be a boolean")
    for number in range(2, plan["last_round"] + 1):
        for domain in ("libero_pro", "robocasa"):
            task_cells(plan, number, domain)
            task_cells(plan, number, domain, True)
    if not a.execute:
        schedule = {str(n): sampling_summary({d: task_cells(plan, n, d)
                    for d in ("libero_pro", "robocasa")}) for n in range(2, plan["last_round"] + 1)}
        print(json.dumps({"plan": plan, "status": "plan_only", "sampling": schedule}))
        return
    pod_id = deployment.get("pod") or os.environ.get("MOPD_NODE_ID") or "node-0"
    if os.environ.get("MOPD_NODE_ID") and deployment.get("pod") and os.environ.get("MOPD_NODE_ID") != deployment["pod"]:
        raise ValueError("Allocated pod changed; verify ownership before recovery")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=CODE, text=True).strip()
    expected_commit = head if deployment.get("commit") in (None, "HEAD", "<40-char-git-commit-sha>") else deployment["commit"]
    if head != expected_commit or subprocess.check_output(["git", "status", "--porcelain"], cwd=CODE, text=True).strip():
        raise ValueError("Unverified runtime code")
    deployment["commit"] = expected_commit
    root = Path(plan["output"]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = Path(deployment.get("lock") or (root / ".mopd_continue.lock")).open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (root / "status.json").exists() and not a.resume_run:
        raise FileExistsError("Use explicit recovery after checking the previous controller")
    if a.resume_run and (root / "plan.json").exists():
        atomic_json(root / "plan.json", plan)
    else:
        immutable_json(root / "plan.json", plan)
    logs = root / f"logs_{time.time_ns()}"
    logs.mkdir()
    manager = Processes(logs)
    env = os.environ.copy()
    env.update(deployment["environment"])
    for k in ("NCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME"):
        if k in env and not Path(f"/sys/class/net/{env[k]}").exists() and Path("/sys/class/net/eth0").exists():
            sys.stderr.write(f"[mopd_continue] {k}={env[k]!r} missing; falling back to eth0\n")
            env[k] = "eth0"
    env["PYTHONPATH"] = deployment["verl_src"] + ":" + str(CODE)
    env.pop("LD_PRELOAD", None)
    state = {"pid": os.getpid(), "pod": pod_id, "commit": head,
             "completed_rounds": [], "initial_checkpoint": plan["initial_checkpoint"]}

    def status(stage, **values):
        state.update(stage=stage, updated_unix=time.time(), **values)
        atomic_json(root / "status.json", state)

    def interrupted(signum, frame):
        raise InterruptedError(f"Signal {signum}; preserve durable completed stages")
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupted)

    def run(name, cmd, seconds, stage_env=None):
        child = manager.start(name + "_" + str(time.time_ns()), cmd, stage_env or env, CODE)
        if child.wait(timeout=seconds):
            raise RuntimeError(f"{name} failed; inspect its retained log")

    def sampling(number, config, policy, evaluation=False):
        kind = "evaluation" if evaluation else "training"
        base = root / f"r{number:03d}" / kind
        domains = ("libero_pro", "robocasa")
        roots = {domain: base / domain for domain in domains}
        cells_by_domain = {d: task_cells(plan, number, d, evaluation) for d in domains}
        immutable_json(base / "sampling_manifest.json", {"policy_version": policy,
                       "cells": cells_by_domain, "summary": sampling_summary(cells_by_domain)})
        summary_file = base / "summary.json"
        samples_file = base.parent / "update/samples.jsonl"
        stats_file = base.parent / "update/samples.stats.json"
        if not evaluation and summary_file.is_file():
            saved_summary = json.loads(summary_file.read_text())
            if (saved_summary.get("policy_version") == policy
                    and saved_summary.get("model") == load_config(config)["student_model"]):
                raw_file = base.parent / "update/raw_samples.jsonl"
                if raw_file.is_file() and samples_file.is_file() and stats_file.is_file():
                    try:
                        saved_stats = json.loads(stats_file.read_text())
                        raw_loaded = [json.loads(line) for line in raw_file.read_text().splitlines() if line.strip()]
                        if len(raw_loaded) == saved_stats.get("raw_calls"):
                            return roots, raw_loaded
                    except Exception:
                        pass
                if samples_file.is_file() and stats_file.is_file():
                    try:
                        saved_stats = json.loads(stats_file.read_text())
                        rows = [json.loads(line) for line in samples_file.read_text().splitlines() if line.strip()]
                        if (saved_stats.get("turns_per_episode") == turns_per_episode
                                and saved_stats.get("drop_post_success") == drop_post_success
                                and len(rows) == saved_stats.get("calls")
                                and saved_stats.get("samples_sha256") == digest(samples_file)):
                            return roots, rows
                    except Exception:
                        pass
                rows, excluded = build_samples(roots, policy, classify_failure)
                result = outcome(rows)
                if not excluded and all(result[d]["episodes"] == len(cells_by_domain[d]) for d in domains):
                    return roots, rows
        if deployment.get("sampling_pool"):
            from agenticroborl.trainer.mopd.pool import dispatch
            status("evaluating" if evaluation else "sampling", round=number, policy_version=policy)
            roots = dispatch(root, base, cells_by_domain, policy, config, deployment, status,
                             plan=(None if evaluation else plan))
            if evaluation:
                result, excluded = summarize_eval_episodes(roots, classify_failure)
                rows = []
            else:
                rows, excluded = build_samples(roots, policy, classify_failure)
                result = outcome(rows)
            if excluded or any(result[d]["episodes"] != len(cells_by_domain[d]) for d in domains):
                raise ValueError("Invalid distributed samples")
            atomic_json(base / "summary.json", {"evaluation": evaluation, "policy_version": policy,
                "model": load_config(config)["student_model"], "domains": result, "calls": len(rows)})
            return roots, rows
        pending = []
        expected = {}
        alloc_gpus = [x.strip() for x in str(deployment.get("gpus", "0,1,2,3")).split(",") if x.strip()]
        if len(alloc_gpus) < 2:
            raise ValueError("Single-node sampling requires at least 2 GPUs in deployment['gpus']")
        half = len(alloc_gpus) // 2
        dom_gpus = {"libero_pro": alloc_gpus[:half], "robocasa": alloc_gpus[half:2 * half]}
        for di, domain in enumerate(domains):
            cells = cells_by_domain[domain]
            expected[domain] = len(cells)
            d_gpus = dom_gpus[domain]
            for shard, gpu in enumerate(d_gpus):
                part = cells[shard::len(d_gpus)]
                cell_file = base / f"cells_{gpu}.json"
                immutable_json(cell_file, part)
                output = roots[domain] / f"worker_{gpu}"
                status_file = output / "rollout_status.json"
                if status_file.exists() and json.loads(status_file.read_text())["status"] == "complete":
                    saved = json.loads(status_file.read_text())
                    if saved["cells"] != part or saved["policy_version"] != policy or saved["model"] != load_config(config)["student_model"]:
                        raise ValueError("Completed sampler provenance mismatch")
                    continue
                cmd = [deployment["train_python"], str(CODE / "agenticroborl/trainer/mopd/robot_rollout.py"),
                       "--config", str(config), "--domain", domain, "--gpu", str(gpu),
                       "--cells", str(cell_file), "--output", str(output), "--policy-version", policy,
                       "--planner-python", deployment["inference_python"],
                       "--robot-python", deployment[domain + "_python"],
                       "--robot-code", str(deployment.get("libero_code") or os.environ.get("RPENT_DIR") or "") if domain == "libero_pro" else deployment["robocasa_code"],
                       "--max-turns", "100", "--episode-timeout", "7200", "--execute"]
                ep_per_gpu = int(deployment.get(f"{domain}_episodes_per_gpu", deployment.get("episodes_per_gpu", 1)))
                if ep_per_gpu > 1:
                    cmd.extend(["--episodes-per-gpu", str(ep_per_gpu)])
                if evaluation:
                    cmd.append("--evaluation")
                if output.exists():
                    cmd.append("--resume-output")
                pending.append(manager.start(f"r{number}_{kind}_{gpu}", cmd, env, CODE))
        status("evaluating" if evaluation else "sampling", round=number, policy_version=policy,
               planned_episodes=expected, progress_root=str(base))
        deadline = time.monotonic() + 3600 + max(expected.values()) / 2 * 7260
        while any(c.poll() is None for c in pending):
            if any(c.poll() not in (None, 0) for c in pending):
                raise RuntimeError(f"r{number} {kind} failed; completed cells remain reusable")
            if time.monotonic() > deadline:
                raise TimeoutError(f"r{number} {kind} exceeded per-episode bound")
            time.sleep(5)
        if any(c.returncode for c in pending):
            raise RuntimeError(f"r{number} {kind} failed")
        if evaluation:
            result, excluded = summarize_eval_episodes(roots, classify_failure)
            rows = []
        else:
            rows, excluded = build_samples(roots, policy, classify_failure)
            result = outcome(rows)
        if excluded or any(result[d]["episodes"] != expected[d] for d in domains):
            raise ValueError(f"Missing or invalid {kind} episodes: {result} {excluded}")
        atomic_json(base / "summary.json", {"evaluation": evaluation, "policy_version": policy,
                    "model": load_config(config)["student_model"], "domains": result, "calls": len(rows),
                    "scope": "fixed sentinel, not the full benchmark" if evaluation else f"{sum(expected.values())} training episodes"})
        return roots, rows

    try:
        status("verifying_previous_checkpoint")
        previous = Path(plan["initial_checkpoint"])
        # initial_is_raw_student: the schedule starts from the mixed-SFT weights, which carry no MOPD
        # round_log and no optimizer to continue. That first round trains with a fresh optimizer; every
        # later round still resumes and is checked for optimizer continuity and ancestry as before.
        raw_start = bool(plan.get("initial_is_raw_student"))
        previous_log = None if raw_start else verify_checkpoint(previous)
        evaluation_every = plan.get("evaluation_every", 2)
        for number in range(2, plan["last_round"] + 1):
            base = root / f"r{number:03d}"
            config = base / "config.json"
            checkpoint = base / "update/checkpoint"
            cfg = {"student_model": str(previous), "teachers": plan["teachers"]}
            if (checkpoint / "COMPLETE").exists() and config.is_file():
                cfg = json.loads(config.read_text())
            elif config.exists() and a.resume_run:
                atomic_json(config, cfg)
            else:
                immutable_json(config, cfg)
            policy = f"mopd-input-r{number:03d}"
            if not (checkpoint / "COMPLETE").exists():
                roots, raw_rows = sampling(number, config, policy)
                rows = select_training_rows(raw_rows, turns_per_episode=turns_per_episode,
                                            drop_post_success=drop_post_success, seed=3407)
                # Measure the starting checkpoint on the exact same held-out cells.
                if number == 2 and evaluation_every:
                    sampling(1, config, "mopd-eval-round1", True)
                update = base / "update"
                update.mkdir(exist_ok=True)
                gpus = "0,1,2,3,4,5,6,7" if int(deployment.get("gpus_per_node", 8)) == 8 else ",".join(
                    str(i) for i in range(int(deployment["gpus_per_node"])))
                from agenticroborl.trainer.losses import non_all_success_keep
                ns = argparse.Namespace(config=config, output=update,
                    resume=None if previous_log is None else previous,
                    libero_root=roots["libero_pro"], robocasa_root=roots["robocasa"], policy_version=policy,
                    train_python=deployment["train_python"], teacher_python=deployment["inference_python"],
                    gpus=gpus, tensor_parallel=1, max_model_len=262144, batch=plan["batch"],
                    steps=math.ceil(len(rows) / plan["batch"]), lr=plan["lr"],
                    # The plan file is the only place these are set, so a run cannot carry two
                    # conflicting objectives; commands() validates them before any stage starts.
                    loss_norm=plan.get("loss_norm", "episode_token"),
                    success_reward=plan.get("success_reward", "off"),
                    distillation_coef=float(distill_coef),
                    micro_batch=plan.get("micro_batch", 1),
                    turns_per_episode=turns_per_episode,
                    drop_post_success=drop_post_success)
                cmds = commands(ns)
                atomic_json(update / "commands.json", cmds)
                samples_path = update / "samples.jsonl"
                stats_path = update / "samples.stats.json"
                stats_ok = False
                if samples_path.is_file() and stats_path.is_file():
                    try:
                        st_cur = json.loads(stats_path.read_text())
                        disk_lines = sum(1 for line in samples_path.read_text().splitlines() if line.strip())
                        stats_ok = (st_cur.get("policy_version") == policy
                                    and st_cur.get("turns_per_episode") == turns_per_episode
                                    and st_cur.get("drop_post_success") == drop_post_success
                                    and st_cur.get("calls") == len(rows)
                                    and disk_lines == len(rows)
                                    and st_cur.get("samples_sha256") == digest(samples_path))
                    except Exception:
                        stats_ok = False
                raw_path = update / "raw_samples.jsonl"
                if not raw_path.is_file():
                    tmp_r = raw_path.with_suffix(".jsonl.tmp")
                    tmp_r.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in raw_rows))
                    tmp_r.replace(raw_path)
                if not stats_ok:
                    shuffled = list(rows)
                    random.Random(3407).shuffle(shuffled)
                    tmp_s = samples_path.with_suffix(".jsonl.tmp")
                    tmp_s.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in shuffled))
                    tmp_s.replace(samples_path)
                    atomic_json(stats_path, {"calls": len(shuffled), "raw_calls": len(raw_rows),
                                "turns_per_episode": turns_per_episode, "drop_post_success": drop_post_success,
                                "excluded": [], "policy_version": policy, "shuffle_seed": 3407,
                                "samples_sha256": digest(samples_path)})
                _keep_as = non_all_success_keep(rows)
                _scored_rows = [r for r, k in zip(rows, _keep_as) if k] if any(_keep_as) else list(rows)
                for index, cmd in enumerate(cmds):
                    is_train = index == len(cmds) - 1
                    status("training" if is_train else "preparing_teacher_scores", round=number,
                           stage_index=index, recorded_calls=len(rows), planned_steps=ns.steps)
                    if index == 0 and samples_path.is_file() and stats_path.is_file():
                        continue
                    if not is_train and index >= 1:
                        dom = cmd[cmd.index("--domain") + 1]
                        scores_dir = Path(cmd[cmd.index("--out-dir") + 1])
                        manifest_f = scores_dir / f"{dom}.teacher.json"
                        if manifest_f.is_file():
                            try:
                                saved_m = json.loads(manifest_f.read_text())
                            except Exception:
                                saved_m = {}
                            if saved_m.get("teacher_model") != cfg["teachers"][dom]:
                                stale_dir = scores_dir.with_name(f"teacher_scores.stale_{dom}_{time.time_ns()}")
                                stale_dir.mkdir(parents=True, exist_ok=True)
                                manifest_f.rename(stale_dir / manifest_f.name)
                                for pf in scores_dir.glob(".preflight_lens_*.json"):
                                    pf.unlink(missing_ok=True)
                                for r_dom in raw_rows:
                                    if r_dom.get("data_source") == dom:
                                        sf = scores_dir / f"{r_dom['sample_id']}.json"
                                        if sf.is_file():
                                            sf.rename(stale_dir / sf.name)
                                if deployment.get("sampling_pool"):
                                    p_dir = Path(deployment["sampling_pool"])
                                    for pat in (f"r{number:03d}_score_{dom}_*.json", f"r{number:03d}_prescore_{dom}_*.json"):
                                        for qf in [*(p_dir / "requests").glob(pat), *(p_dir / "results").glob(pat)]:
                                            qf.unlink(missing_ok=True)
                            else:
                                existing_scores = set(os.listdir(scores_dir))
                                dom_rows = [r for r in _scored_rows if r["data_source"] == dom]
                                if not dom_rows or all(f"{r['sample_id']}.json" in existing_scores for r in dom_rows):
                                    continue
                    stage_env = env.copy()
                    stage_env["CUDA_VISIBLE_DEVICES"] = gpus
                    stage_env["LD_LIBRARY_PATH"] = str(torch_library_dir(cmd[0], stage_env)) + ":/usr/local/cuda/lib64"
                    if deployment.get("sampling_pool"):
                        from agenticroborl.trainer.mopd.pool import run_pool_jobs
                        pool_dir = Path(deployment["sampling_pool"])
                        per_node = int(deployment.get("gpus_per_node", 8))
                        nodes = deployment["sampling_nodes"]
                        sampling_commit = deployment.get("sampling_commit", deployment["commit"])
                        if not is_train and index >= 1:
                            # Multi-GPU / multi-node teacher scoring across all n_slots GPUs in the pool
                            from agenticroborl.trainer.mopd.score import check_processors
                            dom = cmd[cmd.index("--domain") + 1]
                            scores_dir = Path(cmd[cmd.index("--out-dir") + 1])
                            scores_dir.mkdir(parents=True, exist_ok=True)
                            teacher = cfg["teachers"][dom]
                            check_processors(cfg["student_model"], teacher)
                            manifest_path = scores_dir / f"{dom}.teacher.json"
                            if not manifest_path.exists():
                                atomic_json(manifest_path, {"teacher_model": teacher,
                                            "teacher_model_sha256": digest(Path(teacher) / "model.safetensors")})
                            n_slots = per_node * len(nodes)
                            existing_req = sorted((pool_dir / "requests").glob(f"r{number:03d}_score_{dom}_00_*.json"))
                            ts_id = int(existing_req[-1].stem.rsplit("_", 1)[-1]) if existing_req else int(time.time())
                            score_jobs = []
                            for slot in range(n_slots):
                                req_file = pool_dir / "requests" / f"r{number:03d}_score_{dom}_00_{ts_id}.json".replace("_00_", f"_{slot:02d}_")
                                if req_file.is_file():
                                    score_jobs.append(json.loads(req_file.read_text()))
                                    continue
                                s_env = stage_env.copy()
                                s_env["CUDA_VISIBLE_DEVICES"] = str(slot % per_node)
                                s_cmd = [*cmd, "--shard-id", str(slot), "--num-shards", str(n_slots),
                                         "--drop-all-success-groups"]
                                score_jobs.append({
                                    "id": f"r{number:03d}_score_{dom}_{slot:02d}_{ts_id}",
                                    "kind": "score", "slot": slot, "pod": nodes[slot // per_node],
                                    "commit": sampling_commit,
                                    "command": s_cmd,
                                    "env": s_env, "output": str(scores_dir), "timeout": 12 * 3600})
                            run_pool_jobs(pool_dir, score_jobs, per_node, nodes, sampling_commit, status,
                                          "preparing_teacher_scores", round=number, stage_index=index,
                                          domain=dom, recorded_calls=len(rows), planned_steps=ns.steps)
                            continue
                        if is_train and len(nodes) > 1:
                            n_nodes = next(k for k in (len(nodes), 8, 4, 2, 1)
                                           if k <= len(nodes) and plan["batch"] % (k * per_node) == 0)
                            if n_nodes > 1:
                                if checkpoint.exists() and not (checkpoint / "COMPLETE").exists():
                                    checkpoint.rename(checkpoint.with_name(f"checkpoint.incomplete_{time.time_ns()}"))
                                m_host = nodes[0]
                                master_addr = deployment.get("master_addr") or socket.getaddrinfo(m_host, None)[0][4][0]
                                if ":" in master_addr:
                                    with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as s_port:
                                        s_port.bind(("::", 0))
                                        master_port = s_port.getsockname()[1]
                                    if deployment.get("nccl_env"):
                                        stage_env.update({str(k): str(v) for k, v in deployment["nccl_env"].items()})
                                else:
                                    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s_port:
                                        s_port.bind(("", 0))
                                        master_port = s_port.getsockname()[1]
                                script_idx = next(i for i, tok in enumerate(cmd) if tok.endswith("train_verl.py"))
                                train_tail = cmd[script_idx:]
                                ts_id = int(time.time())
                                train_jobs = []
                                for node_rank in range(n_nodes):
                                    slot = node_rank * per_node
                                    node_cmd = [deployment["train_python"], "-m", "torch.distributed.run",
                                                "--nnodes", str(n_nodes), "--node_rank", str(node_rank),
                                                "--nproc_per_node", str(per_node),
                                                "--master_addr", master_addr, "--master_port", str(master_port),
                                                *train_tail]
                                    train_jobs.append({
                                        "id": f"r{number:03d}_train_node_{node_rank:02d}_{ts_id}",
                                        "kind": "train", "slot": slot, "pod": nodes[node_rank],
                                        "commit": sampling_commit, "command": node_cmd,
                                        "env": stage_env, "output": str(checkpoint), "timeout": 24 * 3600})
                                run_pool_jobs(pool_dir, train_jobs, per_node, nodes, sampling_commit, status,
                                              "training", round=number, stage_index=index,
                                              nnodes=n_nodes, world_size=n_nodes * per_node,
                                              recorded_calls=len(rows), planned_steps=ns.steps)
                                continue
                    if is_train and checkpoint.exists() and not (checkpoint / "COMPLETE").exists():
                        checkpoint.rename(checkpoint.with_name(f"checkpoint.incomplete_{time.time_ns()}"))
                    # Data export is deterministic; score sidecars already validate and reuse completed calls.
                    # An incomplete training output requires inspection, never automatic overwrite/retraining.
                    run(f"r{number}_stage{index}", cmd, 24 * 3600, stage_env)
            status("verifying_checkpoint", round=number)
            log = verify_checkpoint(checkpoint)
            expected_step = log["steps"] if previous_log is None else previous_log["verified_optimizer_step"] + log["steps"]
            if log["verified_optimizer_step"] != expected_step:
                raise ValueError("Optimizer step did not continue from the previous checkpoint")
            expected_resume = None if previous_log is None else str(previous)
            if log["args"].get("resume") != expected_resume or log["teachers"] not in (plan["teachers"], cfg.get("teachers")):
                raise ValueError("Checkpoint ancestry or frozen teachers changed")
            hashes = checkpoint / "VERIFIED_SHA256.json"
            if not hashes.exists():
                files_to_hash = [f for f in sorted(checkpoint.rglob("*")) if f.is_file() and f != hashes and f.name != "VERIFIED"]
                with ThreadPoolExecutor(max_workers=8) as hpool:
                    digests = list(hpool.map(digest, files_to_hash))
                atomic_json(hashes, {str(f.relative_to(checkpoint)): d for f, d in zip(files_to_hash, digests)})
            else:
                already_verified = (checkpoint / "VERIFIED").is_file()
                for relative, expected in json.loads(hashes.read_text()).items():
                    if relative == "VERIFIED":
                        continue
                    fp = checkpoint / relative
                    if not fp.is_file() or fp.stat().st_size == 0:
                        raise ValueError(f"Previously verified checkpoint file missing: {relative}")
                    if (not already_verified or fp.stat().st_size < (100 << 20)) and digest(fp) != expected:
                        raise ValueError("Previously verified checkpoint bytes changed")
            (checkpoint / "VERIFIED").write_text("Model, optimizer, DCP shards and persisted bytes verified\n")
            previous, previous_log = checkpoint, log
            state["completed_rounds"].append(number)
            status("checkpoint_verified", round=number, checkpoint=str(checkpoint), optimizer_step=log["verified_optimizer_step"])
            if evaluation_every and (number % evaluation_every == 0 or number == plan["last_round"]):
                eval_config = base / "evaluation_config.json"
                immutable_json(eval_config, {"student_model": str(checkpoint), "teachers": plan["teachers"]})
                sampling(number, eval_config, f"mopd-eval-r{number:03d}", True)
        status("budget_complete_review_metrics", checkpoint=str(previous),
               note="Eight-round schedule complete; compare held-out success before deciding convergence or more training")
        if deployment.get("sampling_pool"):
            from agenticroborl.trainer.mopd.pool import mark_run_complete
            mark_run_complete(deployment["sampling_pool"], root)
    except BaseException as exc:
        status("failed", error=repr(exc))
        raise
    finally:
        manager.close(grace=30)


if __name__ == "__main__":
    main()
