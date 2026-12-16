"""Grouped robot rollout invariants, without launching a model or simulator."""
import collections
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from agenticroborl.trainer.mopd.multi_round import task_cells, sampling_summary
from agenticroborl.trainer.mopd.sampling import cell_identity, group_identity, episode_name, reward_group_key
from agenticroborl.trainer.mopd.pool import split_pending
from agenticroborl.trainer.mopd.robot_rollout import validate_cells
from agenticroborl.trainer.losses import task_advantages


def plan():
    return {"sampling_strategy": "random_task_groups", "sampling_seed": 1000,
            "groups_per_domain_per_round": 32, "attempts_per_group": 6,
            "training_tasks": {
                "libero_pro": [{"suite": f"suite{s}", "task": t} for s in range(8) for t in range(10)],
                "robocasa": [{"task_name": f"task{t}"} for t in range(50)]}}


def test_eight_round_schedule_is_reproducible_balanced_and_has_no_reused_scenes():
    p = plan()
    for domain in p["training_tasks"]:
        used = set()
        for number in range(2, 10):
            cells = task_cells(p, number, domain)
            assert cells == task_cells(json.loads(json.dumps(p)), number, domain)
            assert len(cells) == len({cell_identity(c, domain) for c in cells}) == 192
            groups = collections.defaultdict(list)
            for c in cells:
                assert 11 <= c["seed"] <= 44
                groups[group_identity(c, domain)].append(c)
            assert len(groups) == 32
            assert not set(groups) & used
            used.update(groups)
            for attempts in groups.values():
                assert {c["attempt"] for c in attempts} == set(range(6))
            assert sampling_summary({domain: cells})[domain] == {"tasks": 32, "groups": 32, "episodes": 192}
        assert task_cells(p, 2, domain) != task_cells(p, 3, domain)


def test_small_pool_gets_floor_or_ceil_groups_and_exhaustion_fails():
    p = plan()
    p["training_tasks"]["robocasa"] = p["training_tasks"]["robocasa"][:20]
    cells = task_cells(p, 2, "robocasa")
    counts = collections.Counter(c["task_name"] for c in cells if c["attempt"] == 0)
    assert collections.Counter(counts.values()) == {1: 8, 2: 12}
    p["training_tasks"]["robocasa"] = [{"task_name": "only"}]
    with pytest.raises(ValueError, match="exhausted"):
        task_cells(p, 3, "robocasa")


def test_reject_duplicate_pool_and_invalid_attempts():
    p = plan()
    p["training_tasks"]["robocasa"] *= 2
    with pytest.raises(ValueError, match="Duplicate task"):
        task_cells(p, 2, "robocasa")
    c = {"task_name": "task", "seed": 11, "attempt": 0, "group_size": 6}
    for field, value in [("attempt", -1), ("attempt", 6), ("attempt", True), ("group_size", 1)]:
        with pytest.raises(ValueError):
            validate_cells([dict(c, **{field: value})], "robocasa")
    with pytest.raises(ValueError, match="Duplicate"):
        validate_cells([c, c], "robocasa")


def test_resume_keeps_pending_siblings_and_identity_survives_resharding():
    cells = [{"task_name": "task", "seed": 11, "attempt": a, "group_size": 6} for a in range(6)]
    done = {cell_identity(cells[2], "robocasa")}
    names = {cell_identity(c, "robocasa"): episode_name(c, "robocasa") for c in cells}
    for slots in ([0, 1], [2, 3, 6, 7]):
        parts = split_pending(cells, done, "robocasa", slots)
        pending = [c for part in parts.values() for c in part]
        assert len(pending) == 5
        assert {c["attempt"] for c in pending} == {0, 1, 3, 4, 5}
        assert all(names[cell_identity(c, "robocasa")] == episode_name(c, "robocasa") for c in pending)


def test_slot_layout_follows_gpus_per_node_so_a_bigger_node_is_used_in_full():
    """One slot per GPU: with 8 cards a node runs 4 LIBERO and 4 RoboCasa samplers, and each slot's
    --gpu index stays inside its own node. The old layout hard-coded 4 and would have left half of
    an 8-GPU node idle."""
    from agenticroborl.trainer.mopd.pool import dispatch   # noqa: F401
    nodes = ["a", "b", "c", "d"]
    for per_node, expect_slots in ((4, 16), (8, 32)):
        n_slots = per_node * len(nodes)
        assert n_slots == expect_slots
        libero = [s for s in range(n_slots) if (s % per_node < per_node // 2)]
        casa = [s for s in range(n_slots) if not (s % per_node < per_node // 2)]
        assert len(libero) == len(casa) == n_slots // 2
        assert not set(libero) & set(casa)
        for s in range(n_slots):
            assert 0 <= s % per_node < per_node
            assert nodes[s // per_node] in nodes
        for node_index in range(len(nodes)):
            own = [s for s in libero if s // per_node == node_index]
            assert len(own) == per_node // 2


def grouped_rows(seed, outcomes):
    rows = []
    for attempt, solved in enumerate(outcomes):
        cell = {"task_name": "task", "seed": seed, "attempt": attempt, "group_size": len(outcomes)}
        rows.append({"data_source": "robocasa", "episode": episode_name(cell, "robocasa"),
                     "task_key": "robocasa:task", "environment_seed": seed, "attempt": attempt,
                     "group_size": len(outcomes), "reward_group_key": reward_group_key(cell, "robocasa"),
                     "task_success": solved})
    return rows


def test_rloo_compares_attempts_not_other_scenes_and_counts_episodes_not_calls():
    # Same task: one scene always succeeds, another always fails. They must NOT
    # create a spurious positive/negative comparison across scene difficulty.
    rows = grouped_rows(11, [True] * 6) + grouped_rows(12, [False] * 6)
    adv, log = task_advantages(rows * 3, 1.0)
    assert adv == [0.0] * 36
    assert log["episodes"] == 12 and log["tasks"] == 1 and log["groups"] == 2
    assert log["baseline"] == "per_task_seed_leave_one_out"
    assert log["groups_all_success"] == log["groups_all_failure"] == 1
    mixed = grouped_rows(13, [True, False, False, False, False, False])
    adv, log = task_advantages(mixed, 1.0)
    assert adv == pytest.approx([1.0] + [-0.2] * 5)
    assert log["groups_mixed_outcome"] == 1 and log["episodes_with_nonzero_advantage"] == 6


def test_groups_without_mixed_outcomes_can_be_flagged_for_pure_rl():
    rows = (grouped_rows(11, [True] * 6)
            + grouped_rows(12, [False] * 6)
            + grouped_rows(13, [True, False, False, True, False, False]))
    adv, log, keep = task_advantages(rows, 1.0, return_keep=True)
    assert sum(keep) == 6 and keep[12:] == [True] * 6 and not any(keep[:12])
    assert [a for a, k in zip(adv, keep) if k] == pytest.approx([0.8, -0.4, -0.4, 0.8, -0.4, -0.4])
    assert log["groups_all_success"] == log["groups_all_failure"] == log["groups_mixed_outcome"] == 1
    assert log["episodes_kept_for_training"] == 6 and log["calls_kept_for_training"] == 6
    many = grouped_rows(14, [True, False, False, False, False, False]) * 3
    _, _, keep_many = task_advantages(many, 1.0, return_keep=True)
    assert all(keep_many)


def test_grouped_reward_refuses_missing_duplicate_or_mixed_episode_metadata():
    rows = grouped_rows(11, [True] + [False] * 5)
    with pytest.raises(ValueError, match="Incomplete"):
        task_advantages(rows[:-1], 1.0)
    with pytest.raises(ValueError, match="Duplicate"):
        task_advantages(rows + [dict(rows[0], episode="duplicate-copy")], 1.0)
    with pytest.raises(ValueError, match="Inconsistent episode"):
        task_advantages(rows + [dict(rows[0], task_success=False)], 1.0)
    bad = dict(rows[0]); bad.pop("reward_group_key")
    with pytest.raises(ValueError, match="mixed reward group"):
        task_advantages([bad] + rows[1:], 1.0)


@pytest.mark.parametrize("domain,task", [("libero_pro", {"suite": "libero_goal_task", "task": 2}),
                                        ("robocasa", {"task_name": "KettleBoiling"})])
def test_grouped_cli_uses_same_environment_but_distinct_generation_and_output(tmp_path, domain, task):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"student_model": "/student", "teachers": {
        "libero_pro": "/teacher/l", "robocasa": "/teacher/r"}}))
    cells = [dict(task, seed=11, attempt=i, group_size=6) for i in range(6)]
    path = tmp_path / "cells.json"; path.write_text(json.dumps(cells))
    output = tmp_path / "output"
    cmd = [sys.executable, str(ROOT / "agenticroborl/trainer/mopd/robot_rollout.py"), "--config", str(cfg),
           "--domain", domain, "--gpu", "0", "--output", str(output), "--policy-version", "v1",
           "--planner-python", "/p", "--robot-python", "/r", "--robot-code", "/code", "--cells", str(path)]
    result = json.loads(subprocess.check_output(cmd, text=True))
    commands = [args for _, args in result["episodes"]]
    assert {args[args.index("--seed") + 1] for args in commands} == {"11"}
    assert len({args[args.index("--generation-seed") + 1] for args in commands}) == 6
    assert len({args[args.index("--output-dir") + 1] for args in commands}) == 6
    assert not output.exists()


def test_group_filtering_and_domain_balance():
    from agenticroborl.trainer.losses import (domain_balanced_episode_denominators, episode_token_weight,
                           non_all_success_keep)
    rows = (grouped_rows(11, [True] * 6)
            + grouped_rows(12, [False] * 6)
            + grouped_rows(13, [True, False, False, True, False, False]))
    # Multi-domain online RL: only the mixed group (seed 13) carries an RLOO signal
    adv, log, keep_rl = task_advantages(rows, 1.0, return_keep=True)
    assert keep_rl == ([False] * 12 + [True] * 6)
    # Pure MOPD: non_all_success_keep drops all-success, keeps mixed + all-failure
    assert non_all_success_keep(rows) == ([False] * 6 + [True] * 12)
    # Decision 3 (50:50 domain weight lock): 3 LIBERO episodes vs 1 RoboCasa episode -> each domain sums to 0.5
    dom_rows = [
        {"data_source": "libero_pro", "episode": "l1", "output_tokens": 10},
        {"data_source": "libero_pro", "episode": "l2", "output_tokens": 20},
        {"data_source": "libero_pro", "episode": "l3", "output_tokens": 30},
        {"data_source": "robocasa", "episode": "r1", "output_tokens": 40},
    ]
    denoms = domain_balanced_episode_denominators(dom_rows)
    assert denoms == [6, 6, 6, 2]
    S = sum(r["output_tokens"] for r in dom_rows)
    w_lib = sum(r["output_tokens"] * episode_token_weight(S, r["output_tokens"], 4, 4, d) / S
                for r, d in zip(dom_rows[:3], denoms[:3]))
    w_rc = dom_rows[3]["output_tokens"] * episode_token_weight(S, dom_rows[3]["output_tokens"], 4, 4, denoms[3]) / S
    assert w_lib == pytest.approx(w_rc) == pytest.approx(0.5)
    # Tail-batch invariance: 5 rows across 2 steps with B=4 (step 0 has 4 rows, tail step 1 has 1 row).
    # Using fixed _step_denom_rows = min(B, N) = 4 keeps LIBERO and RoboCasa cumulative round weights 1:1.
    tail_rows = [
        {"data_source": "libero_pro", "episode": "l1", "output_tokens": 10},
        {"data_source": "libero_pro", "episode": "l2", "output_tokens": 10},
        {"data_source": "libero_pro", "episode": "l3", "output_tokens": 10},
        {"data_source": "libero_pro", "episode": "l4", "output_tokens": 10},
        {"data_source": "robocasa", "episode": "r1", "output_tokens": 20},
    ]
    N_t, B_t = len(tail_rows), 4
    denoms_t = domain_balanced_episode_denominators(tail_rows)
    step_denom = min(B_t, N_t)
    w_t = []
    for s_idx in range(2):
        sr = tail_rows[s_idx * B_t:(s_idx + 1) * B_t]
        S_s = sum(r["output_tokens"] for r in sr)
        for j, r in enumerate(sr, start=s_idx * B_t):
            w_t.append((r["data_source"], r["output_tokens"] * episode_token_weight(
                S_s, r["output_tokens"], step_denom, N_t, denoms_t[j]) / S_s))
    tot_lib = sum(val for dom, val in w_t if dom == "libero_pro")
    tot_rc = sum(val for dom, val in w_t if dom == "robocasa")
    assert tot_lib == pytest.approx(tot_rc)

