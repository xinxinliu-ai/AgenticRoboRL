#!/usr/bin/env python3
"""Closed-loop rollout planner & launcher for the two frozen 9B single-domain specialist teachers
(LIBERO-PRO 9B RL specialist + RoboCasa 9B RL specialist) on the shared 78-task training pool.

Key design guarantees:
1. Reuses the exact deterministic `grouped_cells` schedule from `agenticroborl/trainer/mopd/sampling.py`
   (`sampling_seed=2000`, 32 groups x 6 attempts = 192 episodes/domain/round = 384 episodes/round)
   so teacher rollouts cover the exact same `(task, seed, attempt)` cells as online MOPD.
2. Enforces strict seed-disjointness (`11..44` only; explicitly blocks held-out evaluation seeds
   `1..10` on LIBERO-PRO and `1..5` on RoboCasa), strict 78-task pool membership, and byte-level
   student-vs-teacher tokenizer/template/processor parity (`assert_processor_parity`).
3. Separates node-local fast scratch (`--local-scratch-dir`, e.g. `/tmp/offpolicy_teacher_rollout`)
   from durable shared storage (`--persist-root`), uses distinct domain Python environments matching
   online `deployment.json` (`--libero-robot-python` vs `--robocasa-robot-python`, `--episodes-per-gpu 2`),
   and names persist slots `pool_slot_r<start>_<end>_s<shard>` so running a 1-round pilot (`--rounds 2`)
   followed by `--rounds 3-9` (or `--rounds 2-9` with automatic completed-cell deduction) never
   collides on `rollout_status.json` and automatically deduplicates across `pool_slot_*`.
4. Supports multi-node sharding (`--total-shards` / `--shard-ids`) AND optional `mopd/pool.py`
   pull-queue job emission (`--pool-dir` + `--deployment`). Defaults to dry-run unless `--execute`
   is explicitly passed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

from checkpoint_export_utils import assert_processor_parity

def _default_existing_path(candidates: tuple[str, ...]) -> Path:
    for cand in candidates:
        p = Path(cand)
        if p.exists():
            return p
    return Path(candidates[0])


import os as _os
REPO_ROOT = Path(_os.environ.get("REPO_ROOT", str(Path(__file__).resolve().parents[3]))).resolve()
DEFAULT_ROBOCASA_ROBOT_CODE = Path(_os.environ.get("ROBOCASA_CODE_ROOT", str(Path(__file__).resolve().parents[3]))).resolve()
DEFAULT_PLAN_PATH = Path(__file__).resolve().parent / "plan_offpolicy_specialist_sft.json"


def _ensure_rpent_imports(repo_root: Path) -> None:
    rl_dir = str((repo_root).resolve())
    if rl_dir not in sys.path:
        sys.path.insert(0, rl_dir)


def parse_rounds(spec: str) -> list[int]:
    """Parse round specification such as '2', '2-9', or '2,3,4,5'."""
    rounds: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if hi < lo:
                raise ValueError(f"Invalid round range {part!r}: end < start")
            rounds.update(range(lo, hi + 1))
        else:
            rounds.add(int(part))
    ordered = sorted(rounds)
    if not ordered or ordered[0] < 2:
        raise ValueError(f"Training rounds must be integers >= 2, got {spec!r}")
    return ordered


def parse_int_list(spec: str) -> list[int]:
    vals: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if hi < lo:
                raise ValueError(f"Invalid integer range {part!r}")
            vals.extend(range(lo, hi + 1))
        else:
            vals.append(int(part))
    if not vals or len(set(vals)) != len(vals) or any(v < 0 for v in vals):
        raise ValueError(f"Expected distinct non-negative integers, got {spec!r}")
    return vals


def load_and_validate_plan(plan_path: str | Path) -> dict[str, Any]:
    p = Path(plan_path)
    plan = json.loads(p.read_text(encoding="utf-8"))
    teachers = plan.get("teachers") or {}
    if set(teachers) != {"libero_pro", "robocasa"}:
        raise ValueError(f"Plan must configure exactly libero_pro and robocasa teachers, got {sorted(teachers)}")
    init_ckpt = plan.get("initial_checkpoint")
    if not isinstance(init_ckpt, str) or not Path(init_ckpt).is_absolute():
        raise ValueError("initial_checkpoint must be an explicit absolute path")
    for dom, ckpt in teachers.items():
        if not isinstance(ckpt, str) or not Path(ckpt).is_absolute():
            raise ValueError(f"Teacher checkpoint for {dom} must be an explicit absolute path")
        if ckpt == init_ckpt:
            raise ValueError(f"Teacher checkpoint for {dom} must not equal initial student checkpoint")
    if teachers["libero_pro"] == teachers["robocasa"]:
        raise ValueError("libero_pro and robocasa specialist teachers must be distinct checkpoints")

    lo, hi = plan.get("allowed_training_seed_range", [11, 44])
    if (lo, hi) != (11, 44):
        raise ValueError(f"allowed_training_seed_range must be [11, 44], got {[lo, hi]}")

    tasks = plan.get("training_tasks") or {}
    if len(tasks.get("libero_pro", [])) != 48 or len(tasks.get("robocasa", [])) != 30:
        raise ValueError(
            f"Expected 48 libero_pro and 30 robocasa active training tasks, got "
            f"{len(tasks.get('libero_pro', []))} and {len(tasks.get('robocasa', []))}"
        )
    return plan


def verify_cells_against_plan(
    cells: list[dict[str, Any]],
    domain: str,
    plan: dict[str, Any],
    *,
    repo_root: Path = REPO_ROOT,
) -> list[dict[str, Any]]:
    """Enforce seed disjointness (11..44 only; never held-out eval seeds) and 78-task pool membership."""
    _ensure_rpent_imports(repo_root)
    from agenticroborl.trainer.mopd.robot_rollout import validate_cells
    from agenticroborl.trainer.mopd.sampling import task_identity

    validate_cells(cells, domain, evaluation=False)
    lo, hi = plan.get("allowed_training_seed_range", [11, 44])
    eval_seeds = set((plan.get("heldout_evaluation_seeds") or {}).get(domain, range(1, 11)))
    allowed_tasks = {task_identity(t, domain) for t in plan["training_tasks"][domain]}

    for cell in cells:
        seed = cell.get("seed")
        if type(seed) is not int or seed in eval_seeds or not (lo <= seed <= hi):
            raise ValueError(
                f"Seed leakage / out-of-range seed {seed!r} in {domain}: allowed [{lo}, {hi}], "
                f"forbidden eval seeds {sorted(eval_seeds)}"
            )
        t_id = task_identity(cell, domain)
        if t_id not in allowed_tasks:
            raise ValueError(f"Cell task {t_id!r} is outside {domain}'s approved training task pool")
    return cells


def build_multiround_cells(
    plan: dict[str, Any],
    rounds: list[int],
    domain: str,
    *,
    repo_root: Path = REPO_ROOT,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build ordered teacher rollout cells across `rounds` with zero `(task, seed, attempt)` overlap."""
    _ensure_rpent_imports(repo_root)
    from agenticroborl.trainer.mopd.sampling import cell_identity, episode_name, group_identity, grouped_cells

    all_cells: list[dict[str, Any]] = []
    round_provenance: list[dict[str, Any]] = []
    seen_groups: set[tuple[Any, ...]] = set()
    for r in rounds:
        r_cells = grouped_cells(plan, r, domain)
        r_groups = {group_identity(c, domain) for c in r_cells}
        overlap = seen_groups & r_groups
        if overlap:
            raise ValueError(f"Unexpected cross-round (task, seed) reuse in {domain} round {r}: {overlap}")
        seen_groups |= r_groups
        for c in r_cells:
            all_cells.append(c)
            round_provenance.append({
                "round": r,
                "episode_name": episode_name(c, domain),
                "cell_identity": list(cell_identity(c, domain)),
            })

    verify_cells_against_plan(all_cells, domain, plan, repo_root=repo_root)
    return all_cells, round_provenance


def prepare_rollout_artifacts(
    *,
    plan_path: Path,
    out_dir: Path,
    persist_root: Path | None,
    local_scratch_dir: Path,
    rounds: list[int],
    domains: list[str],
    gpus: list[int],
    total_shards: int,
    shard_ids: list[int],
    episodes_per_gpu: int,
    repo_root: Path,
    planner_python: str,
    libero_robot_python: str,
    robocasa_robot_python: str,
    libero_robot_code: Path,
    robocasa_robot_code: Path,
    harness_root: Path,
    robocasa_root: Path,
    check_processors_now: bool = False,
    pool_dir: Path | None = None,
    deployment_path: Path | None = None,
) -> dict[str, Any]:
    _ensure_rpent_imports(repo_root)
    from agenticroborl.trainer.mopd.pool import completed_cells
    from agenticroborl.trainer.mopd.sampling import cell_identity

    plan = load_and_validate_plan(plan_path)
    parity_report = None
    if check_processors_now:
        parity_report = assert_processor_parity(plan["initial_checkpoint"], plan["teachers"])

    policy_version = plan.get("policy_version", "offpolicy_teacher_v1")
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    durable_root = (persist_root or (out_dir / "rollouts")).resolve()
    local_scratch = local_scratch_dir.resolve()

    plan_bytes = Path(plan_path).read_bytes()
    plan_sha256 = hashlib.sha256(plan_bytes).hexdigest()
    rollout_script = (repo_root / "agenticroborl/trainer/mopd/robot_rollout.py").resolve()
    if not rollout_script.is_file():
        raise FileNotFoundError(f"Missing rollout runner: {rollout_script}")

    round_tag = f"r{rounds[0]}_{rounds[-1]}"
    manifest: dict[str, Any] = {
        "schema": 2,
        "plan_path": str(Path(plan_path).resolve()),
        "plan_sha256": plan_sha256,
        "policy_version": policy_version,
        "initial_student_checkpoint": plan["initial_checkpoint"],
        "teachers": plan["teachers"],
        "processor_parity_verified": bool(parity_report is not None),
        "processor_parity": parity_report,
        "rounds": rounds,
        "round_tag": round_tag,
        "persist_root": str(durable_root),
        "local_scratch_dir": str(local_scratch),
        "total_shards": total_shards,
        "selected_shard_ids": shard_ids,
        "episodes_per_gpu": episodes_per_gpu,
        "domains": {},
        "commands": [],
        "pool_jobs_emitted": [],
    }

    deployment = json.loads(deployment_path.read_text(encoding="utf-8")) if deployment_path else None

    for domain in domains:
        teacher_ckpt = plan["teachers"][domain]
        if (Path(teacher_ckpt) / "SYNTHETIC_SMOKE_ONLY.json").exists():
            raise ValueError(f"Refuse synthetic teacher weights for {domain}: {teacher_ckpt}")

        # `mopd/robot_rollout.py` serves `cfg["student_model"]` via vLLM and hardcodes the
        # memoryless harness flags (`--finish-rule direct` + `resources/libero` absence check on
        # LIBERO-PRO; empty `_empty_memory` dir + `RPENT_ROBOCASA_ZERO_SHOT=1` on RoboCasa;
        # `--no-send-back-thinking`, `--reasoning-effort low`, and `RL_SAMPLING` temp=1.0).
        teacher_cfg = {
            "student_model": teacher_ckpt,
            "teachers": plan["teachers"],
        }
        cfg_path = out_dir / "configs" / f"config_teacher_{domain}.json"
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(json.dumps(teacher_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        all_cells, provenance = build_multiround_cells(plan, rounds, domain, repo_root=repo_root)
        prov_path = out_dir / "cells" / f"provenance_{domain}_{round_tag}.json"
        prov_path.parent.mkdir(parents=True, exist_ok=True)
        prov_path.write_text(json.dumps(provenance, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

        domain_persist_dir = durable_root / domain
        already_done: set[tuple[Any, ...]] = set()
        if domain_persist_dir.is_dir():
            already_done = completed_cells(domain_persist_dir, domain, policy_version)
        pending_cells = [c for c in all_cells if cell_identity(c, domain) not in already_done]

        robot_python = libero_robot_python if domain == "libero_pro" else robocasa_robot_python
        robot_code = libero_robot_code if domain == "libero_pro" else robocasa_robot_code

        shard_entries = []
        for local_idx, shard_id in enumerate(shard_ids):
            shard_cells = pending_cells[shard_id::total_shards]
            if not shard_cells:
                continue
            gpu_id = gpus[local_idx % len(gpus)]
            cells_path = out_dir / "cells" / f"cells_{domain}_{round_tag}_shard{shard_id:02d}of{total_shards:02d}.json"
            cells_path.write_text(json.dumps(shard_cells, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

            # Naming persist slot `pool_slot_r<start>_<end>_s<shard>` keeps directory depth identical
            # to online MOPD (`*/*/transcript_*.json`), enables `mopd/robot_rollout.py`'s native
            # cross-`pool_slot_*` completion skip, and prevents `rollout_status.json` collisions
            # when expanding from pilot `--rounds 2` to `--rounds 3-9` or `--rounds 2-9`!
            slot_name = f"pool_slot_{round_tag}_s{shard_id:02d}"
            local_slot = local_scratch / domain / slot_name
            persist_slot = domain_persist_dir / slot_name

            cmd = [
                planner_python,
                str(rollout_script),
                "--config", str(cfg_path),
                "--domain", domain,
                "--gpu", str(gpu_id),
                "--output", str(local_slot),
                "--persist-output", str(persist_slot),
                "--policy-version", policy_version,
                "--planner-python", planner_python,
                "--robot-python", robot_python,
                "--robot-code", str(robot_code),
                "--harness-root", str(harness_root),
                "--robocasa-root", str(robocasa_root),
                "--cells", str(cells_path),
                "--episodes-per-gpu", str(episodes_per_gpu),
                "--max-turns", "100",
                "--episode-timeout", "7200",
                "--resume-output",
                "--execute",
            ]
            entry = {
                "shard_id": shard_id,
                "gpu": gpu_id,
                "num_cells": len(shard_cells),
                "cells_file": str(cells_path),
                "local_output": str(local_slot),
                "persist_output": str(persist_slot),
                "command": cmd,
            }
            shard_entries.append(entry)
            manifest["commands"].append({"domain": domain, **entry})

            if pool_dir is not None and deployment is not None:
                per_node = int(deployment.get("gpus_per_node", 4))
                nodes = deployment["sampling_nodes"]
                raw_commit = deployment.get("sampling_commit", deployment.get("commit"))
                if raw_commit in (None, "HEAD", "<40-char-git-commit-sha>"):
                    sampling_commit = subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True
                    ).strip()
                else:
                    sampling_commit = raw_commit
                if shard_id >= per_node * len(nodes):
                    raise ValueError(
                        f"shard_id {shard_id} exceeds deployment capacity ({len(nodes)} nodes x {per_node} GPUs)"
                    )
                job_id = f"offpolicy_teacher_{domain}_{round_tag}_slot_{shard_id:02d}"
                pool_cmd = list(cmd)
                pool_cmd[pool_cmd.index("--gpu") + 1] = str(shard_id % per_node)
                pool_job = {
                    "id": job_id,
                    "slot": shard_id,
                    "pod": nodes[shard_id // per_node],
                    "commit": sampling_commit,
                    "command": pool_cmd,
                    "output": str(persist_slot),
                    "timeout": 3600 + len(shard_cells) * 7260,
                }
                req_dir = pool_dir.resolve() / "requests"
                req_dir.mkdir(parents=True, exist_ok=True)
                req_file = req_dir / f"{job_id}.json"
                if not req_file.exists():
                    req_file.write_text(json.dumps(pool_job, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
                manifest["pool_jobs_emitted"].append(str(req_file))

        manifest["domains"][domain] = {
            "teacher_checkpoint": teacher_ckpt,
            "robot_python": robot_python,
            "robot_code": str(robot_code),
            "config_file": str(cfg_path),
            "total_planned_cells": len(all_cells),
            "already_completed_cells": len(already_done),
            "pending_cells": len(pending_cells),
            "unique_groups": len(all_cells) // plan["attempts_per_group"],
            "provenance_file": str(prov_path),
            "shards": shard_entries,
        }

    manifest_path = out_dir / f"rollout_manifest_{round_tag}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    # Also write canonical pointer file for convenience
    (out_dir / "rollout_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, default=DEFAULT_PLAN_PATH, help="Experiment plan JSON")
    p.add_argument("--out-dir", type=Path, required=True, help="Directory for configs, cell shards, and manifests")
    p.add_argument("--persist-root", type=Path, default=None,
                   help="Durable shared storage root for completed episodes (defaults to <out-dir>/rollouts)")
    p.add_argument("--local-scratch-dir", type=Path, default=Path("/tmp/offpolicy_teacher_rollout"),
                   help="Node-local fast scratch directory for in-flight proxy logs & images")
    p.add_argument("--rounds", default="2-9", help="Round range matching online MOPD: '2' (384 eps) or '2-9' (3072 eps)")
    p.add_argument("--domains", default="libero_pro,robocasa", help="Comma-separated domains to prepare/run")
    p.add_argument("--gpus", default="0,1,2,3", help="Comma-separated local GPU IDs on this worker")
    p.add_argument("--total-shards", type=int, default=0,
                   help="Total shards across all nodes (0 = len(--gpus) single-node default)")
    p.add_argument("--shard-ids", default="",
                   help="Shard indices assigned to this node, e.g. '0-3' out of --total-shards 16 (default: all)")
    p.add_argument("--episodes-per-gpu", type=int, default=2,
                   help="Concurrent episodes per GPU sharing vLLM + VLA (default 2, matching online deployment.json)")
    p.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    p.add_argument("--planner-python", default=str(Path.home() / ".local/share/harness_vla/envs/planner-vllm-0.28.0/bin/python"))
    p.add_argument("--libero-robot-python", default=str(Path.home() / ".local/share/harness_vla/envs/rpent-py311/bin/python"))
    p.add_argument("--robocasa-robot-python", default=str(Path.home() / "robocasa_work/envs/rc_v2/bin/python"))
    p.add_argument("--libero-robot-code", type=Path, default=None,
                   help="Defaults to --repo-root (verified memoryless checkout without resources/libero)")
    p.add_argument("--robocasa-robot-code", type=Path, default=None,
                   help="Patched RPent v2 checkout for RoboCasa (defaults to $ROBOCASA_CODE_ROOT or deployment.json)")
    p.add_argument("--harness-root", type=Path, default=Path.home() / ".local/share/harness_vla")
    p.add_argument("--robocasa-root", type=Path, default=Path.home() / "robocasa_work")
    p.add_argument("--pool-dir", type=Path, default=None,
                   help="Optional mopd/pool.py shared pool directory to emit pull-worker request JSONs")
    p.add_argument("--deployment", type=Path, default=None,
                   help="Optional deployment.json used when emitting --pool-dir requests")
    p.add_argument("--check-processors", action="store_true",
                   help="Verify byte-identical tokenizer/template/processor files between student and both teachers")
    p.add_argument("--execute", action="store_true",
                   help="Launch local mopd/robot_rollout.py shard workers (omitting runs safe dry-run only)")
    args = p.parse_args()

    rounds = parse_rounds(args.rounds)
    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    if not domains or any(d not in ("libero_pro", "robocasa") for d in domains) or len(set(domains)) != len(domains):
        p.error("--domains must be a non-empty subset of libero_pro,robocasa without duplicates")
    gpus = parse_int_list(args.gpus)
    total_shards = args.total_shards if args.total_shards > 0 else len(gpus)
    shard_ids = parse_int_list(args.shard_ids) if args.shard_ids.strip() else list(range(total_shards))
    if any(s >= total_shards for s in shard_ids):
        p.error(f"--shard-ids {shard_ids} must be < --total-shards {total_shards}")
    if args.episodes_per_gpu < 1:
        p.error("--episodes-per-gpu must be >= 1")
    if bool(args.pool_dir) != bool(args.deployment):
        p.error("--pool-dir and --deployment must be provided together")

    _dep = json.loads(args.deployment.read_text(encoding="utf-8")) if args.deployment else {}
    _env_rpent = Path(_os.environ["RPENT_DIR"]) if _os.environ.get("RPENT_DIR") else None
    _dep_libero = Path(_dep["libero_code"]) if _dep.get("libero_code") else None
    _env_rc = Path(_os.environ["ROBOCASA_CODE_ROOT"]) if _os.environ.get("ROBOCASA_CODE_ROOT") else None
    _dep_rc = Path(_dep["robocasa_code"]) if _dep.get("robocasa_code") else None
    libero_code = (args.libero_robot_code or _dep_libero or _env_rpent or args.repo_root).resolve()
    robocasa_code = (args.robocasa_robot_code or _dep_rc or _env_rc or DEFAULT_ROBOCASA_ROBOT_CODE).resolve()
    if (args.execute or args.pool_dir) and "libero_pro" in domains and not (libero_code / "rpent").is_dir():
        p.error(f"--libero-robot-code {libero_code} has no rpent/; set RPENT_DIR or --libero-robot-code to a patched RPent checkout")
    if (args.execute or args.pool_dir) and "robocasa" in domains and not (robocasa_code / "robots/robocasa/vla_server.py").is_file():
        p.error(f"--robocasa-robot-code {robocasa_code} lacks robots/robocasa/vla_server.py; pass a patched RPent v2 checkout")

    manifest = prepare_rollout_artifacts(
        plan_path=args.plan,
        out_dir=args.out_dir,
        persist_root=args.persist_root,
        local_scratch_dir=args.local_scratch_dir,
        rounds=rounds,
        domains=domains,
        gpus=gpus,
        total_shards=total_shards,
        shard_ids=shard_ids,
        episodes_per_gpu=args.episodes_per_gpu,
        repo_root=args.repo_root,
        planner_python=args.planner_python,
        libero_robot_python=args.libero_robot_python,
        robocasa_robot_python=args.robocasa_robot_python,
        libero_robot_code=libero_code,
        robocasa_robot_code=robocasa_code,
        harness_root=args.harness_root,
        robocasa_root=args.robocasa_root,
        check_processors_now=bool(args.check_processors or args.execute),
        pool_dir=args.pool_dir,
        deployment_path=args.deployment,
    )

    summary = {
        "mode": "execute" if args.execute else "dry_run",
        "manifest": str((args.out_dir.resolve() / "rollout_manifest.json")),
        "rounds": rounds,
        "processor_parity_verified": manifest["processor_parity_verified"],
        "planned_cells_by_domain": {d: manifest["domains"][d]["total_planned_cells"] for d in domains},
        "pending_cells_by_domain": {d: manifest["domains"][d]["pending_cells"] for d in domains},
        "num_commands": len(manifest["commands"]),
        "pool_jobs_emitted": len(manifest["pool_jobs_emitted"]),
    }
    print(json.dumps(summary, ensure_ascii=False), flush=True)

    if not args.execute:
        return

    if len(domains) > 1:
        p.error("When --execute is set on a worker node, run one --domains value per GPU group so ports do not collide")
    if len(shard_ids) > len(gpus):
        p.error(f"Cannot run {len(shard_ids)} shards simultaneously on {len(gpus)} local GPUs")

    procs: list[tuple[dict[str, Any], subprocess.Popen[Any]]] = []
    try:
        for entry in manifest["commands"]:
            procs.append((entry, subprocess.Popen(list(entry["command"]))))
        failed = []
        for entry, proc in procs:
            rc = proc.wait()
            if rc != 0:
                failed.append({"domain": entry["domain"], "shard_id": entry["shard_id"], "returncode": rc})
        if failed:
            raise RuntimeError(f"Rollout shard(s) failed: {failed}")
    finally:
        for _, proc in procs:
            if proc.poll() is None:
                proc.terminate()


if __name__ == "__main__":
    main()
