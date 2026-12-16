#!/usr/bin/env python3
"""Offline teacher-trajectory dataset builder with configurable episode filtering, post-success
turn pruning, chronological turn subsampling (L=16), teacher provenance & completeness checks,
optional CPU Gate-A precheck, and cross-domain / within-episode loss normalization.

Supported protocols via explicit CLI flags:
- `--filter-mode all_valid`         : Flow-VLA-MOPD `Teacher-rollout SFT` / Xiaomi `MOPD` `Off-Policy Finetune`
                                      (retains all valid non-infrastructure-failed episodes)
- `--filter-mode rft_success_only`  : Open-MOPD `RFT` — Rejection-Sampling Fine-Tuning
                                      (retains only teacher-solved episodes `task_success == True`)
- `--loss-norm episode_domain_balanced` (default): three-level domain-episode-token normalization
      1 / (|D| * |E_d| * T_e) per token -> exact 50%:50% LIBERO-PRO:RoboCasa weight & equal weight
      per retained episode regardless of episode length T_e or asymmetric teacher solve rates.
- `--loss-norm episode_equal`       : 1 / (|E| * T_e) per token across all retained episodes.
- `--loss-norm token_mean`          : standard SFT token-mean 1 / sum_i n_i.
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
from typing import Any

from collect_teacher_rollouts import (
    DEFAULT_PLAN_PATH,
    REPO_ROOT,
    load_and_validate_plan,
    verify_cells_against_plan,
)

FILTER_MODES = ("all_valid", "rft_success_only")
LOSS_NORMS = ("episode_domain_balanced", "episode_equal", "token_mean")
TOL = 1e-9


def _ensure_rpent_paths(repo_root: Path) -> None:
    for sub in ("", "runner"):
        p = str((repo_root / sub).resolve())
        if p not in sys.path:
            sys.path.insert(0, p)


def verify_episode_cells_against_plan(
    rows: list[dict[str, Any]],
    plan: dict[str, Any],
    *,
    require_cell_complete: bool = True,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Verify every episode's CELL_COMPLETE.json against training seed bounds (11..44) and 78-task pool,
    AND verify every parent slot's `rollout_status.json` (when present) matches the frozen domain teacher!
    """
    seen_episodes: dict[tuple[str, str], Path] = {}
    parent_dirs_by_domain: dict[str, set[Path]] = collections.defaultdict(set)
    for r in rows:
        dom = r["data_source"]
        ep_dir = Path(r["episode_dir"])
        seen_episodes[(dom, r["episode"])] = ep_dir
        parent_dirs_by_domain[dom].add(ep_dir.parent)

    verified_status_files: dict[str, int] = collections.defaultdict(int)
    for dom, pdirs in sorted(parent_dirs_by_domain.items()):
        expected_teacher = plan["teachers"][dom]
        for pdir in sorted(pdirs):
            st_path = pdir / "rollout_status.json"
            if not st_path.is_file():
                continue
            st_data = json.loads(st_path.read_text(encoding="utf-8"))
            if st_data.get("evaluation") is True:
                raise ValueError(f"Refuse evaluation rollout directory in training dataset: {st_path}")
            if st_data.get("domain") != dom:
                raise ValueError(f"Domain mismatch in {st_path}: expected {dom!r}, got {st_data.get('domain')!r}")
            if st_data.get("model") != expected_teacher:
                raise ValueError(
                    f"Teacher provenance mismatch in {st_path}: rollout used model={st_data.get('model')!r}, "
                    f"expected frozen {dom} specialist={expected_teacher!r}"
                )
            verified_status_files[dom] += 1

    cells_by_domain: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for (domain, ep_rel), ep_dir in sorted(seen_episodes.items()):
        cc_path = ep_dir / "CELL_COMPLETE.json"
        if not cc_path.is_file():
            if require_cell_complete:
                raise ValueError(f"Missing CELL_COMPLETE.json for seed/task guard on episode {domain}:{ep_rel}")
            continue
        marker = json.loads(cc_path.read_text(encoding="utf-8"))
        cell = marker.get("cell")
        if not isinstance(cell, dict):
            raise ValueError(f"Invalid cell metadata in {cc_path}")
        cells_by_domain[domain].append(cell)

    for domain, cells in cells_by_domain.items():
        verify_cells_against_plan(cells, domain, plan, repo_root=repo_root)
    return {
        "cells_verified_by_domain": {dom: len(cs) for dom, cs in cells_by_domain.items()},
        "rollout_status_verified_by_domain": dict(verified_status_files),
    }


def filter_episodes_by_mode(rows: list[dict[str, Any]], filter_mode: str) -> list[dict[str, Any]]:
    if filter_mode not in FILTER_MODES:
        raise ValueError(f"Unknown filter_mode {filter_mode!r}; expected one of {FILTER_MODES}")
    if filter_mode == "all_valid":
        kept = list(rows)
    else:
        kept = [r for r in rows if r.get("task_success") is True]
    if not kept:
        raise ValueError(f"Zero training rows remain after applying filter_mode={filter_mode!r}")
    return kept


def precheck_and_filter_gate_a(
    rows: list[dict[str, Any]],
    student_model_path: Path,
    *,
    max_fail_ratio: float = 0.005,
    repo_root: Path = REPO_ROOT,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run CPU Gate-A prompt token alignment check under student `AutoProcessor` BEFORE assigning weights.
    If <= `max_fail_ratio` turns fail Gate A, drops them and recomputes `episode_output_tokens` on the
    surviving turns of each affected episode; if > `max_fail_ratio`, aborts immediately.
    """
    _ensure_rpent_paths(repo_root)
    from agenticroborl.trainer.mopd.data import read_record
    from PIL import Image
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(str(student_model_path))
    img_pad = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")

    passed: list[dict[str, Any]] = []
    failed_keys: list[str] = []
    for r in rows:
        rec = read_record(r)
        ep_root = r["episode_dir"]
        msgs = copy.deepcopy(rec["messages"])
        images = []
        for m in msgs:
            if m.get("role") == "assistant" and m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    fn = tc.get("function") or {}
                    a = fn.get("arguments")
                    if isinstance(a, str):
                        try:
                            fn["arguments"] = json.loads(a)
                        except Exception:
                            fn["arguments"] = {}
                if m.get("content") is None:
                    m["content"] = ""
            c = m.get("content")
            if isinstance(c, list):
                for it in c:
                    if it.get("type") == "image_ref":
                        with Image.open(os.path.join(ep_root, it["path"])) as im:
                            images.append(im.convert("RGB"))
                        it.clear()
                        it["type"] = "image"
        tools = (rec.get("request") or {}).get("tools")
        prefix = processor.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=False)
        raw_p = processor.tokenizer.encode(prefix, add_special_tokens=False)
        if [t for t in raw_p if t != img_pad] != [t for t in rec["prompt_token_ids"] if t != img_pad]:
            for m in msgs:
                c = m.get("content")
                if isinstance(c, list):
                    imgs = ["<|vision_start|><|image_pad|><|vision_end|>" for it in c if it.get("type") in ("image", "image_ref")]
                    txts = [str(it.get("text", "")) for it in c if it.get("type") not in ("image", "image_ref")]
                    tp = "\n".join(txts)
                    m["content"] = "\n".join(imgs + ([tp] if tp else [])) if imgs else tp
            prefix = processor.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=False)
        enc = processor(text=[prefix], images=images if images else None, return_tensors="pt")
        if enc["input_ids"][0].tolist() == rec["prompt_token_ids"]:
            passed.append(r)
        else:
            failed_keys.append(f"{r['data_source']}:{r['episode']}:{r['turn_file']}")

    total = len(rows)
    fail_ratio = (len(failed_keys) / total) if total > 0 else 0.0
    if fail_ratio > max_fail_ratio or not passed:
        raise ValueError(
            f"Gate A precheck failed on {len(failed_keys)}/{total} rows ({fail_ratio:.2%} > {max_fail_ratio:.2%}); "
            f"first failures: {failed_keys[:5]}"
        )

    # Recompute episode_output_tokens cleanly if any turn was dropped
    if failed_keys:
        ep_sums: dict[tuple[str, str], int] = collections.defaultdict(int)
        for r in passed:
            ep_sums[(r["data_source"], r["episode"])] += int(r["output_tokens"])
        recomputed = []
        for r in passed:
            rc = dict(r)
            rc["episode_output_tokens"] = ep_sums[(r["data_source"], r["episode"])]
            recomputed.append(rc)
        passed = recomputed

    return passed, {
        "gate_a_prechecked": True,
        "student_processor_path": str(student_model_path),
        "checked_rows": total,
        "failed_rows": len(failed_keys),
        "fail_ratio": fail_ratio,
        "failed_sample_keys": failed_keys[:20],
    }


def assign_offpolicy_weights(
    rows: list[dict[str, Any]],
    loss_norm: str,
    *,
    allow_single_domain: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Assign exact `token_weight_global` and `row_weight_global` and verify mathematical invariants."""
    if loss_norm not in LOSS_NORMS:
        raise ValueError(f"Unknown loss_norm {loss_norm!r}; expected one of {LOSS_NORMS}")
    if not rows:
        raise ValueError("Cannot assign weights to an empty row list")

    by_ep: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    eps_by_dom: dict[str, set[str]] = collections.defaultdict(set)
    for r in rows:
        dom = r["data_source"]
        ep = r["episode"]
        by_ep[(dom, ep)].append(r)
        eps_by_dom[dom].add(ep)

    active_domains = sorted(eps_by_dom)
    if loss_norm == "episode_domain_balanced" and len(active_domains) < 2 and not allow_single_domain:
        raise ValueError(
            f"episode_domain_balanced expects both domains (libero_pro and robocasa), got {active_domains}; "
            f"pass --allow-single-domain only for single-domain smoke/debug runs"
        )

    ep_tokens: dict[tuple[str, str], int] = {}
    for ep_key, ep_rows in by_ep.items():
        tot = sum(int(r["output_tokens"]) for r in ep_rows)
        if tot <= 0:
            raise ValueError(f"Episode {ep_key} has non-positive output token total: {tot}")
        ep_tokens[ep_key] = tot

    total_tokens_all = sum(ep_tokens.values())
    total_episodes_all = len(by_ep)
    n_domains = len(active_domains)

    weighted_rows: list[dict[str, Any]] = []
    for r in rows:
        dom = r["data_source"]
        ep = r["episode"]
        n_tok = int(r["output_tokens"])
        t_ep = ep_tokens[(dom, ep)]
        if int(r.get("episode_output_tokens", t_ep)) != t_ep:
            raise ValueError(
                f"Inconsistent episode_output_tokens on {dom}:{ep}: row={r.get('episode_output_tokens')} vs sum={t_ep}"
            )
        if loss_norm == "episode_domain_balanced":
            n_ep_dom = len(eps_by_dom[dom])
            alpha = 1.0 / (n_domains * n_ep_dom * t_ep)
        elif loss_norm == "episode_equal":
            alpha = 1.0 / (total_episodes_all * t_ep)
        else:  # token_mean
            alpha = 1.0 / total_tokens_all

        w_row = n_tok * alpha
        r_out = dict(r)
        r_out["episode_output_tokens"] = t_ep
        r_out["loss_norm"] = loss_norm
        r_out["token_weight_global"] = alpha
        r_out["row_weight_global"] = w_row
        weighted_rows.append(r_out)

    # Strict invariant checks
    total_w = sum(r["row_weight_global"] for r in weighted_rows)
    if not math.isfinite(total_w) or abs(total_w - 1.0) > TOL:
        raise AssertionError(f"Dataset row_weight_global sum={total_w} != 1.0")

    domain_weight_sums = {
        dom: sum(r["row_weight_global"] for r in weighted_rows if r["data_source"] == dom)
        for dom in active_domains
    }
    if loss_norm == "episode_domain_balanced":
        target_dom_w = 1.0 / n_domains
        for dom, dw in domain_weight_sums.items():
            if abs(dw - target_dom_w) > TOL:
                raise AssertionError(f"Domain {dom} total weight {dw} != {target_dom_w}")
        for (dom, ep), ep_rs in by_ep.items():
            ep_w = sum(
                int(x["output_tokens"]) * (1.0 / (n_domains * len(eps_by_dom[dom]) * ep_tokens[(dom, ep)]))
                for x in ep_rs
            )
            target_ep_w = 1.0 / (n_domains * len(eps_by_dom[dom]))
            if abs(ep_w - target_ep_w) > TOL:
                raise AssertionError(f"Episode {dom}:{ep} weight {ep_w} != {target_ep_w}")
    elif loss_norm == "episode_equal":
        target_ep_w = 1.0 / total_episodes_all
        for (dom, ep), ep_rs in by_ep.items():
            ep_w = sum(int(x["output_tokens"]) * (1.0 / (total_episodes_all * ep_tokens[(dom, ep)])) for x in ep_rs)
            if abs(ep_w - target_ep_w) > TOL:
                raise AssertionError(f"Episode {dom}:{ep} weight {ep_w} != {target_ep_w}")

    stats_by_domain = {}
    for dom in active_domains:
        dom_rows = [r for r in weighted_rows if r["data_source"] == dom]
        dom_eps = {r["episode"]: bool(r["task_success"]) for r in dom_rows}
        stats_by_domain[dom] = {
            "episodes": len(dom_eps),
            "solved_episodes": sum(1 for v in dom_eps.values() if v),
            "solve_rate_retained": (sum(1 for v in dom_eps.values() if v) / len(dom_eps)) if dom_eps else 0.0,
            "rows": len(dom_rows),
            "output_tokens": sum(int(r["output_tokens"]) for r in dom_rows),
            "total_gradient_weight_share": domain_weight_sums[dom],
            "per_episode_weight_share": (domain_weight_sums[dom] / len(dom_eps)) if dom_eps else 0.0,
        }

    meta = {
        "schema": 2,
        "loss_norm": loss_norm,
        "total_rows": len(weighted_rows),
        "total_episodes": total_episodes_all,
        "total_output_tokens": total_tokens_all,
        "active_domains": active_domains,
        "total_weight_sum": total_w,
        "domains": stats_by_domain,
    }
    return weighted_rows, meta


def build_dataset(
    *,
    domain_roots: dict[str, Path],
    out_dir: Path,
    plan_path: Path | None,
    policy_version: str,
    filter_mode: str,
    drop_post_success: bool,
    turns_per_episode: int,
    loss_norm: str,
    shuffle_seed: int,
    expected_episodes_per_domain: int = 0,
    allow_partial_rollouts: bool = False,
    verify_gate_a_model: Path | None = None,
    allow_single_domain: bool = False,
    require_cell_complete: bool = True,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    _ensure_rpent_paths(repo_root)
    from cells import classify_failure
    from agenticroborl.trainer.mopd.data import atomic_json, build_samples, digest, select_training_rows

    out_dir = out_dir.resolve()
    if (out_dir / "samples.jsonl").exists() or (out_dir / "norm_meta.json").exists():
        raise FileExistsError(f"Refuse to overwrite existing dataset in {out_dir}")

    raw_rows, excluded = build_samples(domain_roots, policy_version, classify_failure)

    raw_eps_by_dom: dict[str, dict[str, bool]] = collections.defaultdict(dict)
    for r in raw_rows:
        raw_eps_by_dom[r["data_source"]][r["episode"]] = bool(r["task_success"])
    raw_domain_summary = {
        dom: {
            "valid_episodes": len(eps),
            "solved_episodes": sum(1 for v in eps.values() if v),
            "raw_solve_rate": (sum(1 for v in eps.values() if v) / len(eps)) if eps else 0.0,
            "raw_turns": sum(1 for r in raw_rows if r["data_source"] == dom),
        }
        for dom, eps in sorted(raw_eps_by_dom.items())
    }

    if expected_episodes_per_domain > 0 and not allow_partial_rollouts:
        for dom in sorted(domain_roots):
            got_eps = raw_domain_summary.get(dom, {}).get("valid_episodes", 0)
            if got_eps != expected_episodes_per_domain:
                raise ValueError(
                    f"Incomplete teacher rollouts for {dom}: valid_episodes={got_eps} != "
                    f"expected_episodes_per_domain={expected_episodes_per_domain} "
                    f"(excluded={len(excluded)}; pass --allow-partial-rollouts only for debug)"
                )

    verified_plan_info = None
    if plan_path is not None:
        plan = load_and_validate_plan(plan_path)
        verified_plan_info = verify_episode_cells_against_plan(
            raw_rows,
            plan,
            require_cell_complete=require_cell_complete,
            repo_root=repo_root,
        )

    ep_filtered_rows = filter_episodes_by_mode(raw_rows, filter_mode)
    subsampled_rows = select_training_rows(
        ep_filtered_rows,
        turns_per_episode=turns_per_episode,
        drop_post_success=drop_post_success,
        seed=shuffle_seed,
    )

    gate_a_report: dict[str, Any] = {"gate_a_prechecked": False}
    if verify_gate_a_model is not None:
        subsampled_rows, gate_a_report = precheck_and_filter_gate_a(
            subsampled_rows,
            verify_gate_a_model,
            repo_root=repo_root,
        )

    weighted_rows, weight_meta = assign_offpolicy_weights(
        subsampled_rows,
        loss_norm,
        allow_single_domain=allow_single_domain,
    )

    shuffled_rows = list(weighted_rows)
    random.Random(shuffle_seed).shuffle(shuffled_rows)

    # Atomic directory staging: write everything into sibling staging dir before moving into out_dir
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = out_dir.with_name(f".staging_{out_dir.name}_{os.getpid()}")
    shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)
    try:
        stage_samples = stage_dir / "samples.jsonl"
        stage_meta = stage_dir / "norm_meta.json"
        stage_sha = stage_dir / "SHA256SUMS.txt"

        stage_samples.write_text(
            "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in shuffled_rows),
            encoding="utf-8",
        )
        samples_sha = digest(stage_samples)

        final_samples_path = out_dir / "samples.jsonl"
        full_meta = {
            **weight_meta,
            "policy_version": policy_version,
            "filter_mode": filter_mode,
            "drop_post_success": drop_post_success,
            "turns_per_episode": turns_per_episode,
            "shuffle_seed": shuffle_seed,
            "expected_episodes_per_domain": expected_episodes_per_domain,
            "allow_partial_rollouts": allow_partial_rollouts,
            "require_cell_complete": require_cell_complete,
            "raw_calls_before_filtering": len(raw_rows),
            "calls_after_episode_filter": len(ep_filtered_rows),
            "raw_domain_summary": raw_domain_summary,
            "excluded_episodes": excluded,
            "verified_plan_cells": (
                verified_plan_info["cells_verified_by_domain"] if verified_plan_info is not None else None
            ),
            "verified_rollout_status_files": (
                verified_plan_info["rollout_status_verified_by_domain"] if verified_plan_info is not None else None
            ),
            "gate_a_precheck": gate_a_report,
            "samples_file": str(final_samples_path),
            "samples_sha256": samples_sha,
            "synthetic_smoke_only": bool(shuffled_rows[0].get("synthetic_smoke_only")),
        }
        atomic_json(stage_meta, full_meta)
        meta_sha = digest(stage_meta)
        stage_sha.write_text(
            f"{samples_sha}  samples.jsonl\n{meta_sha}  norm_meta.json\n",
            encoding="utf-8",
        )

        if out_dir.exists():
            # out_dir existed as an empty directory; move staged files atomically inside it
            for fname in ("samples.jsonl", "norm_meta.json", "SHA256SUMS.txt"):
                os.replace(stage_dir / fname, out_dir / fname)
            stage_dir.rmdir()
        else:
            os.replace(stage_dir, out_dir)
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    return full_meta


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domain-root", action="append", required=True, help="libero_pro=/path or robocasa=/path")
    p.add_argument("--out-dir", type=Path, required=True, help="New output directory for samples.jsonl + norm_meta.json")
    p.add_argument("--plan", type=Path, default=DEFAULT_PLAN_PATH, help="Plan JSON for seed/task-pool/teacher provenance check")
    p.add_argument("--no-plan-check", action="store_true", help="Skip plan task/seed verification (debug/smoke only)")
    p.add_argument("--policy-version", default="offpolicy_teacher_v1")
    p.add_argument("--filter-mode", choices=FILTER_MODES, default="rft_success_only",
                   help="rft_success_only = RFT dropping failed episodes (paper Table 1 default); all_valid = keep all valid episodes")
    p.add_argument("--drop-post-success", dest="drop_post_success", action="store_true", default=True,
                   help="Drop redundant turns after first confirmed success + finish call (default: True)")
    p.add_argument("--keep-post-success", dest="drop_post_success", action="store_false",
                   help="Keep post-success turns")
    p.add_argument("--turns-per-episode", type=int, default=16,
                   help="Chronologically subsample at most L turns per episode (0 disables; default 16)")
    p.add_argument("--loss-norm", choices=LOSS_NORMS, default="episode_domain_balanced",
                   help="episode_domain_balanced (Eq. 7 default), episode_equal, or token_mean (Eq. 3)")
    p.add_argument("--shuffle-seed", type=int, default=3407)
    p.add_argument("--expected-episodes-per-domain", type=int, default=0,
                   help="Enforce exact valid episode count per domain (e.g. 1536 for 8 rounds, 192 for 1-round pilot)")
    p.add_argument("--allow-partial-rollouts", action="store_true",
                   help="Allow building dataset when valid episodes != --expected-episodes-per-domain (debug only)")
    p.add_argument("--verify-gate-a-model", type=Path, default=None,
                   help="Optional student checkpoint path to run full CPU Gate-A prompt token precheck before weighting")
    p.add_argument("--allow-single-domain", action="store_true", help="Allow single-domain dataset in debug/smoke runs")
    p.add_argument("--allow-missing-cell-complete", action="store_true")
    p.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = p.parse_args()

    if args.turns_per_episode < 0 or args.expected_episodes_per_domain < 0:
        p.error("--turns-per-episode and --expected-episodes-per-domain must be >= 0")

    pairs = []
    for item in args.domain_root:
        if "=" not in item:
            p.error(f"--domain-root expects domain=/path, got {item!r}")
        dom, root_s = item.split("=", 1)
        pairs.append((dom.strip(), Path(root_s.strip())))
    if len(dict(pairs)) != len(pairs):
        p.error("Each domain may be specified at most once")

    meta = build_dataset(
        domain_roots=dict(pairs),
        out_dir=args.out_dir,
        plan_path=None if args.no_plan_check else args.plan,
        policy_version=args.policy_version,
        filter_mode=args.filter_mode,
        drop_post_success=args.drop_post_success,
        turns_per_episode=args.turns_per_episode,
        loss_norm=args.loss_norm,
        shuffle_seed=args.shuffle_seed,
        expected_episodes_per_domain=args.expected_episodes_per_domain,
        allow_partial_rollouts=args.allow_partial_rollouts,
        verify_gate_a_model=args.verify_gate_a_model,
        allow_single_domain=args.allow_single_domain,
        require_cell_complete=not args.allow_missing_cell_complete,
        repo_root=args.repo_root,
    )
    print(json.dumps({
        "samples_file": meta["samples_file"],
        "filter_mode": meta["filter_mode"],
        "loss_norm": meta["loss_norm"],
        "total_episodes": meta["total_episodes"],
        "total_rows": meta["total_rows"],
        "gate_a_prechecked": meta["gate_a_precheck"]["gate_a_prechecked"],
        "domains": meta["domains"],
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
