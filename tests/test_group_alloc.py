"""--group-alloc suite in agenticroborl/trainer/rl/local.py must draw the same groups as the paper's controller."""
from __future__ import annotations

import random
import sys

from conftest import ROOT

sys.path.insert(0, str(ROOT))
import agenticroborl.trainer.rl.harness_config as HC  # noqa: E402
import agenticroborl.trainer.rl.local as LC  # noqa: E402


def paper_choose_groups(pool_keys, k, n_groups, used, group_alloc="suite"):
    """the paper's controller (rl_ctl.py choose_groups, suite branch), with the exam-report parsing taken out"""
    pool = sorted(pool_keys)
    rng = random.Random(1000 + k)
    used = {tuple(x) for x in used}
    free = lambda t: [sd for sd in range(11, 45) if (t[0], t[1], sd) not in used]  # noqa: E731
    groups = []
    by_suite = {}
    for t in pool:
        by_suite.setdefault(t[0], []).append(t)
    for v in by_suite.values():
        rng.shuffle(v)
    order, i = [], 0
    while len(order) < n_groups:
        for s_ in sorted(by_suite):
            lst = by_suite[s_]
            order.append(lst[i % len(lst)])
            if len(order) == n_groups:
                break
        i += 1
    for (s_, t) in order:
        seeds = free((s_, t))
        if not seeds:
            alt = next((u for u in by_suite[s_] if free(u)), None)
            if alt is None:
                continue
            t = alt[1]; seeds = free(alt)
        sd = rng.choice(seeds)
        used.add((s_, t, sd)); groups.append([s_, t, sd])
    return groups


def test_suite_allocation_matches_the_paper_controller_over_six_rounds():
    tasks = {(t["suite"], t["task"]): t for t in HC.load_tasks(ROOT / "harnesses/rpent_libero/tasks.jsonl")}
    rnd = random.Random(7)
    pool_keys = sorted(rnd.sample(sorted(tasks), 37))
    # one suite with a single task, so its init ids run out and the fallback path is taken
    pool_keys = [k for k in pool_keys if k[0] != "libero_10_swap"] + [("libero_10_swap", 3)]
    pool = [tasks[key] for key in pool_keys]
    rnd.shuffle(pool)                                    # tasks.jsonl order must not matter
    used_paper, used_rel = [], set()
    for k in range(6):
        want = paper_choose_groups(pool_keys, k, 64, used_paper)
        got = LC.choose_groups(pool, k, 64, used_rel, seed=0, alloc="suite")
        assert got == [[tasks[(s, t)]["task_id"], sd] for s, t, sd in want]
        used_paper += want; used_rel |= {tuple(x) for x in got}
    per_suite = {}
    for tid, _ in LC.choose_groups(pool, 0, 64, set(), seed=0, alloc="suite"):
        s = tid.split("/")[0]; per_suite[s] = per_suite.get(s, 0) + 1
    assert sorted(per_suite.values()) == [8] * 8


def test_rpent_harness_uses_suite_allocation():
    assert HC.load(ROOT / "harnesses/rpent_libero/harness.yaml")["group_alloc"] == "suite"
    assert HC.load(ROOT / "harnesses/minimal/harness.yaml")["group_alloc"] == "task"
