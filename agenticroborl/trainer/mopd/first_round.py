"""Wait for the model pilot, validate real calls, then run ONE small full round.

Explicitly scoped to the allocated single-node MOPD experiment. No blind retry,
machine replacement, promotion of validation weights, or automatic second round.
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parents[3])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
import argparse
import json
import math
import os
import re
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from agenticroborl.trainer.mopd.data import atomic_json, build_samples, digest, load_config
from agenticroborl.trainer.mopd.robot_rollout import Processes


def verify_checkpoint(path, *, synthetic=False):
    import torch
    from safetensors import safe_open
    from torch.distributed.checkpoint import FileSystemReader
    path = Path(path)
    if (not (path / "COMPLETE").is_file()
            or (path / "SYNTHETIC_SMOKE_ONLY.json").exists() != synthetic):
        raise ValueError("Checkpoint completeness or synthetic provenance mismatch")
    log = json.loads((path / "round_log.json").read_text())
    if bool(log.get("synthetic_smoke_only")) != synthetic or log.get("trainer") != "verl_mopd" or log["steps"] < 1:
        raise ValueError("Wrong checkpoint provenance")
    for row in log["history"]:
        if not all(math.isfinite(row[k]) for k in ("loss", "grad_norm")):
            raise ValueError("Non-finite optimizer update")
    with safe_open(str(path / "model.safetensors"), framework="pt") as model:
        if not model.keys():
            raise ValueError("Empty model")
        for name in model.keys():
            tensor = model.get_slice(name)
            shape = tensor.get_shape()
            sample = tensor[tuple(slice(0, min(2, n)) for n in shape)] if shape else model.get_tensor(name)
            if not torch.isfinite(sample).all():
                raise ValueError(f"Non-finite saved model sample: {name}")
    metadata = FileSystemReader(path / "dcp").read_metadata()
    for entry in metadata.storage_data.values():
        shard = (path / "dcp" / entry.relative_path).resolve()
        if not shard.is_relative_to((path / "dcp").resolve()) or shard.stat().st_size < entry.offset + entry.length:
            raise ValueError("Missing or truncated DCP shard")
    # Read actual model and optimizer payloads, not only their metadata/file sizes.
    # A small selection keeps verification independent of available GPU memory.
    from torch.distributed.checkpoint import load
    payload = {}
    for prefix, suffix in (("model.", None), ("optim.state.", ".exp_avg"),
                           ("optim.state.", ".exp_avg_sq"), ("optim.state.", ".step")):
        candidates = [(key, item) for key, item in metadata.state_dict_metadata.items()
                      if key.startswith(prefix) and hasattr(item, "size")
                      and (suffix is None or key.endswith(suffix))]
        if not candidates:
            raise ValueError(f"Missing optimizer/model payload: {prefix} {suffix}")
        key, item = min(candidates, key=lambda pair: math.prod(pair[1].size))
        payload[key] = torch.empty(item.size, dtype=item.properties.dtype)
    load(payload, checkpoint_id=str(path / "dcp"), no_dist=True)
    for key, tensor in payload.items():
        if not torch.isfinite(tensor).all() or (key.endswith(".step") and tensor.item() < 1):
            raise ValueError(f"Invalid checkpoint payload: {key}")
        if key.endswith(".step"):
            log["verified_optimizer_step"] = tensor.item()
    return log


def persist(source, destination):
    """Publish only after all copied bytes match; never overwrite an older run."""
    source, destination = Path(source), Path(destination)
    partial = destination.with_name(destination.name + ".partial")
    if destination.exists() or partial.exists():
        raise FileExistsError(destination)
    partial.mkdir(parents=True)
    hashes = {}
    for item in sorted(source.rglob("*")):
        if not item.is_file() or item.name == "COMPLETE":
            continue
        relative = item.relative_to(source)
        target = partial / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        expected = digest(item)
        shutil.copyfile(item, target)
        if digest(target) != expected:
            raise ValueError(f"Copy checksum mismatch: {relative}")
        hashes[str(relative)] = expected
    atomic_json(partial / "PERSISTENCE_SHA256.json", hashes)
    # All payloads, including model and optimizer shards, are verified first.
    (partial / "COMPLETE").write_text((source / "COMPLETE").read_text())
    partial.rename(destination)


def persist_sources(cfg, root):
    sources = [("student_init", Path(cfg["student_model"]))] + (
        [("libero_teacher", Path(cfg["teachers"]["libero_pro"]))] if "libero_pro" in cfg.get("teachers", {}) else []
    ) + [("robocasa_teacher", Path(cfg["teachers"]["robocasa"]))]
    # The download supervisor publishes this provenance only after checking
    # model bytes, checkpoint step and readability, then publishes the config.
    for name, source in sources:
        if ((source / "SYNTHETIC_SMOKE_ONLY.json").exists()
                or not (source / "COMPLETE").is_file()
                or not (source / "MOPD_SOURCE.json").is_file()):
            raise ValueError(f"Source is not a verified original checkpoint: {name}")
    for name, source in sources:
        persist(source, Path(root) / "source_models" / name)


def verify_existing_sources(cfg, manifest):
    """Reuse verified originals already on durable storage, without modifying them."""
    evidence = json.loads(Path(manifest).read_text())
    if evidence.get("stage") != "verified_original_sources":
        raise ValueError("Source verification is incomplete")
    sources = {"student_init": cfg["student_model"], "libero_teacher": cfg["teachers"]["libero_pro"],
               "robocasa_teacher": cfg["teachers"]["robocasa"]}
    for name, path in sources.items():
        source = Path(path).resolve()
        record = evidence["models"][name]
        if (not source.is_relative_to(Path(evidence["durable_root"]).resolve())
                or str(source) != record["path"]
                or (source / "SYNTHETIC_SMOKE_ONLY.json").exists()
                or record.get("tensor_count") != 760 or not record.get("finite_samples")
                or not re.fullmatch(r"[0-9a-f]{64}", record.get("sha256", ""))):
            raise ValueError(f"Wrong durable source provenance: {name}")
        stat = (source / "model.safetensors").stat()
        if stat.st_size != record["bytes"] or stat.st_mtime_ns != record["mtime_ns"]:
            raise ValueError(f"Durable source changed since verification: {name}")
    return evidence


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot-status", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--deployment", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--persist-root", type=Path, required=True)
    p.add_argument("--train-python", required=True)
    p.add_argument("--inference-python", help="Separate vLLM environment; defaults to train-python")
    p.add_argument("--durable-source-manifest", type=Path,
                   help="Verified existing persistent originals; avoids copying models already on shared storage")
    p.add_argument("--libero-python", required=True)
    p.add_argument("--libero-code", type=Path, default=None,
                   help="Patched RPent checkout for LIBERO-PRO (defaults to $RPENT_DIR)")
    p.add_argument("--robocasa-python", required=True)
    p.add_argument("--robocasa-code", type=Path, required=True)
    p.add_argument("--verl-src", type=Path, required=True)
    p.add_argument("--gpus", required=True)
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    a.inference_python = a.inference_python or a.train_python
    gpus = a.gpus.split(",")
    if len(gpus) != 4 or len(set(gpus)) != 4 or any(not x.isdigit() for x in gpus):
        p.error("This first-round launcher requires four explicitly allocated GPU indices")
    phases = [("real_short_validation", [11], 2, 900), ("first_real_round", [11, 12], 100, 7200)]
    print(json.dumps({"phases": phases, "gpus": gpus, "status": "execute" if a.execute else "plan_only"}), flush=True)
    if not a.execute:
        return
    code = Path(__file__).resolve().parents[3]
    a.output.mkdir(parents=True, exist_ok=False)
    manager = Processes(a.output)
    state = {"phases": phases, "gpus": gpus, "completed": [], "pid": os.getpid()}
    def status(stage, **values):
        state.update(stage=stage, updated_unix=time.time(), **values)
        atomic_json(a.output / "status.json", state)
    def interrupted(signum, frame):
        raise InterruptedError(f"Signal {signum}")
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupted)
    def timeout(signum, frame):
        raise TimeoutError("Bounded persistence timeout")
    signal.signal(signal.SIGALRM, timeout)
    try:
        status("waiting_for_synthetic_validation")
        deadline = time.monotonic() + 4 * 3600
        sources_persisted = False
        while True:
            pilot = json.loads(a.pilot_status.read_text())
            if a.config.is_file() and not sources_persisted:
                cfg = load_config(a.config)
                status("persisting_source_models")
                signal.alarm(3600)
                try:
                    if a.durable_source_manifest:
                        evidence = verify_existing_sources(cfg, a.durable_source_manifest)
                        atomic_json(a.persist_root / "original_sources.json", evidence)
                    else:
                        persist_sources(cfg, a.persist_root)
                finally:
                    signal.alarm(0)
                sources_persisted = True
                status("waiting_for_synthetic_validation", sources_persisted=True)
            if pilot["stage"] == "synthetic_pilot_complete":
                if not sources_persisted:
                    raise ValueError("Model pilot completed without a published source configuration")
                break
            if pilot["stage"] == "failed":
                raise RuntimeError(f"Model pilot failed: {pilot.get('error')}")
            if time.monotonic() > deadline:
                raise TimeoutError("No completed model pilot within four hours")
            time.sleep(30)
        cfg = load_config(a.config)
        if (Path(cfg["student_model"]) / "SYNTHETIC_SMOKE_ONLY.json").exists():
            raise ValueError("Never promote synthetic pilot weights")
        deployment = json.loads(a.deployment.read_text())
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=code, text=True).strip()
        expected_commit = head if deployment.get("commit") in (None, "HEAD", "<40-char-git-commit-sha>") else deployment["commit"]
        if head != expected_commit:
            raise ValueError("Deployment changed without verification")
        sys.path.insert(0, str(code))
        from agenticroborl.trainer.mopd.multi_round import torch_library_dir
        env = os.environ.copy()
        env.update(deployment.get("environment", {}))
        env.update(PYTHONPATH=str(a.verl_src) + os.pathsep + str(code),
                   LD_LIBRARY_PATH=str(torch_library_dir(a.train_python)) + ":/usr/local/cuda/lib64",
                   HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
        sys.path.insert(0, str(code / "runner"))
        from cells import classify_failure
        for phase, seeds, turns, episode_timeout in phases:
            root = a.output / phase
            root.mkdir()
            policy = "student_init-" + phase
            status("sampling", phase=phase)
            children, roots = [], {}
            _lib_cfg = a.libero_code or deployment.get("libero_code") or os.environ.get("RPENT_DIR")
            if not _lib_cfg or not (Path(_lib_cfg) / "rpent").is_dir():
                raise ValueError("Set --libero-code, deployment['libero_code'], or RPENT_DIR to a patched RPent checkout")
            libero_code = Path(_lib_cfg)
            for domain, gpu, python, robot_code in [("libero_pro", gpus[0], a.libero_python, libero_code),
                                                    ("robocasa", gpus[1], a.robocasa_python, a.robocasa_code)]:
                roots[domain] = root / domain
                command = [a.train_python, str(code / "agenticroborl/trainer/mopd/robot_rollout.py"), "--config", str(a.config),
                    "--domain", domain, "--gpu", gpu, "--output", str(roots[domain]), "--policy-version", policy,
                    "--planner-python", a.inference_python, "--robot-python", python, "--robot-code", str(robot_code),
                    "--max-turns", str(turns), "--episode-timeout", str(episode_timeout), "--execute"]
                for seed in seeds:
                    command += ["--seed", str(seed)]
                children.append(manager.start(phase + "_" + domain, command, env, code))
            deadline = time.monotonic() + 3 * 900 + len(seeds) * (episode_timeout + 60) + 300
            while any(child.poll() is None for child in children):
                if any(child.poll() not in (None, 0) for child in children):
                    raise RuntimeError(f"{phase}: robot rollout failed; inspect domain logs")
                if time.monotonic() > deadline:
                    raise TimeoutError(f"{phase}: robot rollout deadline")
                time.sleep(2)
            if any(child.returncode for child in children):
                raise RuntimeError(f"{phase}: robot rollout failed")
            rows, excluded = build_samples(roots, policy, classify_failure)
            if excluded or {r["data_source"] for r in rows} != {"libero_pro", "robocasa"}:
                raise ValueError("Require healthy recorded calls from both real robot domains")
            steps = 1 if turns == 2 else math.ceil(len(rows) / 4)
            status("scoring_and_training", phase=phase, real_calls=len(rows), planned_steps=steps)
            command = [a.train_python, str(code / "agenticroborl/trainer/mopd/round.py"), "--config", str(a.config),
                "--libero-root", str(roots["libero_pro"]), "--robocasa-root", str(roots["robocasa"]),
                "--policy-version", policy, "--output", str(root / "round"), "--verl-src", str(a.verl_src),
                "--teacher-python", a.inference_python, "--train-python", a.train_python, "--gpus", a.gpus,
                "--tensor-parallel", "1", "--max-model-len", "262144", "--batch", "4", "--steps", str(steps), "--execute"]
            child = manager.start(phase + "_train", command, env, code)
            if child.wait(timeout=3 * 3600):
                raise RuntimeError(f"{phase}: scoring or training failed")
            log = verify_checkpoint(root / "round/checkpoint")
            state["completed"].append({"phase": phase, "checkpoint": str(root / "round/checkpoint"),
                                       "steps": log["steps"], "real_calls": len(rows)})
            # Both phases intentionally start from the initial student checkpoint. The short
            # validation update is never promoted into the first full round.
            if phase == "first_real_round":
                status("persisting_first_real_round", phase=phase)
                signal.alarm(3 * 3600)
                try:
                    persist(root / "round/checkpoint", a.persist_root / "checkpoint")
                    verify_checkpoint(a.persist_root / "checkpoint")
                    for domain in roots:
                        # Include COMPLETE only after the local sampler is done.
                        (roots[domain] / "COMPLETE").write_text("recorded real robot calls\n")
                        persist(roots[domain], a.persist_root / domain)
                    evidence = root / "evidence"
                    evidence.mkdir()
                    for item in (root / "round").iterdir():
                        if item.name == "checkpoint":
                            continue
                        if item.is_dir():
                            shutil.copytree(item, evidence / item.name)
                        else:
                            shutil.copyfile(item, evidence / item.name)
                    shutil.copyfile(a.config, evidence / "config.json")
                    shutil.copyfile(a.deployment, evidence / "deployment.json")
                    (evidence / "COMPLETE").write_text("teacher scores and execution provenance\n")
                    persist(evidence, a.persist_root / "evidence")
                finally:
                    signal.alarm(0)
                status("verified", persistent_checkpoint=str(a.persist_root / "checkpoint"))
    except BaseException as exc:
        status("failed", error=repr(exc))
        raise
    finally:
        manager.close(grace=30)
    status("complete")


if __name__ == "__main__":
    main()
