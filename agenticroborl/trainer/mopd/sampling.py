"""Pure, reproducible task/scene/attempt identities; no simulator or platform calls."""
from __future__ import annotations

import hashlib
import json
import random


def task_identity(cell, domain):
    if domain == "libero_pro":
        return (domain, cell["suite"], cell["task"])
    if domain == "robocasa":
        return (domain, cell["task_name"])
    raise ValueError(f"Unknown domain: {domain}")


def group_identity(cell, domain):
    return (*task_identity(cell, domain), cell["seed"])


def cell_identity(cell, domain):
    # An attempt is a policy sample, not an infrastructure retry or an environment seed.
    return (*group_identity(cell, domain), cell.get("attempt", 0))


def reward_group_key(cell, domain):
    return json.dumps(group_identity(cell, domain), separators=(",", ":"), ensure_ascii=True)


def episode_name(cell, domain):
    # Independent of shard/index: redistributing pending work cannot rename an episode.
    token = hashlib.sha256(reward_group_key(cell, domain).encode()).hexdigest()[:20]
    return f"group_{token}_seed_{cell['seed']:03d}_attempt_{cell['attempt']:02d}"


def grouped_cells(plan, round_number, domain):
    """Replay only the deterministic schedule to avoid previously used task/scene pairs.

    Task order is independently reshuffled each round, with NO historical task-frequency
    preference. Within a round each eligible task gets one group before any gets a second.
    Only environment-seed exhaustion can remove a task from a later pass.
    """
    count, size = plan["groups_per_domain_per_round"], plan["attempts_per_group"]
    if type(count) is not int or count <= 0 or type(size) is not int or size < 2:
        raise ValueError("Require positive group count and at least two attempts per group")
    if type(round_number) is not int or round_number < 2:
        raise ValueError("Training rounds start at 2")
    seed_base = plan.get("sampling_seed", 1000)
    if type(seed_base) is not int:
        raise ValueError("sampling_seed must be an integer")
    tasks = plan["training_tasks"][domain]
    if not tasks or any(set(t) != ({"suite", "task"} if domain == "libero_pro" else {"task_name"}) for t in tasks):
        raise ValueError("Training pool must contain task definitions only")
    ids = [task_identity(t, domain) for t in tasks]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate task in training pool")
    used = {identity: set() for identity in ids}
    for number in range(2, round_number + 1):
        rng = random.Random(seed_base + number)
        order = sorted(tasks, key=lambda t: task_identity(t, domain))
        rng.shuffle(order)
        selected = []
        while len(selected) < count:
            added = False
            for task in order:
                identity = task_identity(task, domain)
                free = [seed for seed in range(11, 45) if seed not in used[identity]]
                if not free:
                    continue
                seed = rng.choice(free)
                used[identity].add(seed)
                selected.append(dict(task, seed=seed))
                added = True
                if len(selected) == count:
                    break
            if not added:
                raise ValueError(f"Training seed pool exhausted in {domain} round {number}")
        cells = [dict(task, attempt=attempt, group_size=size)
                 for task in selected for attempt in range(size)]
        rng.shuffle(cells)
    return cells
