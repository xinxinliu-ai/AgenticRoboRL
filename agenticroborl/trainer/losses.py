"""Thin wiring to verl's k1/PG objective; no local distillation formula."""
import math
from functools import partial
from dataclasses import replace


def _loss_with_padding(native_loss, model_output, data, dp_group=None):
    # FSDP still needs a backward pass on ranks whose tail micro-batch is padding.
    # Native min/max metrics are undefined for an entirely masked micro-batch.
    mask = data["response_mask"]
    values = mask.values() if mask.is_nested else mask
    if not values.bool().any().item():
        from verl.utils.metric import AggregationType, Metric
        probs = model_output["log_probs"]
        probs = probs.values() if probs.is_nested else probs
        loss = probs.sum() * 0.0
        return loss, {"distillation/loss": Metric(AggregationType.SUM, loss.detach())}
    return native_loss(model_output=model_output, data=data, dp_group=dp_group)


def _install_k1_hook():
    import verl.trainer.distillation.losses as _vdl
    from verl.utils.metric import AggregationType, Metric
    from verl.workers.utils.padding import no_padding_2_padding
    orig = _vdl.DISTILLATION_LOSS_REGISTRY.get("k1")
    if orig is None or getattr(orig, "_mopd_wrapped", False):
        return

    def _wrapped_k1(config, distillation_config, model_output, data):
        losses, metrics = orig(config=config, distillation_config=distillation_config,
                               model_output=model_output, data=data)
        lc = distillation_config.distillation_loss
        t_ids = None
        if "teacher_ids" in data and data["teacher_ids"] is not None:
            t_ids = no_padding_2_padding(data["teacher_ids"], data).squeeze(-1)
            if (t_ids < 0).any():
                losses = losses.masked_fill(t_ids < 0, 0.0)
        adv_min = getattr(lc, "_adv_min_clamp", None)
        adv_max = getattr(lc, "_adv_max_clamp", None)
        if adv_min is not None or adv_max is not None:
            # losses = log p_student - log p_teacher = -r_opd, so clamping r_opd in [adv_min, adv_max]
            # clamps losses in [-adv_max, -adv_min].
            lo = -float(adv_max) if adv_max is not None else None
            hi = -float(adv_min) if adv_min is not None else None
            losses = losses.clamp(min=lo, max=hi)
        rmask = data["response_mask"]
        rmask_b = rmask.bool().to_padded_tensor(False) if rmask.is_nested else rmask.bool()
        valid_opd = (rmask_b & (t_ids >= 0)) if t_ids is not None else rmask_b
        if valid_opd.any():
            metrics["distillation/abs_loss"] = Metric(AggregationType.MEAN, losses[valid_opd].abs().mean())
        return losses, metrics

    _wrapped_k1._mopd_wrapped = True
    _vdl.DISTILLATION_LOSS_REGISTRY["k1"] = _wrapped_k1


def create_loss(actor_config, use_task_rewards=False, distillation_loss_coef=1.0,
                *, adv_min_clamp=-3.0, adv_max_clamp=5.0):
    if not (isinstance(distillation_loss_coef, (int, float))
            and math.isfinite(distillation_loss_coef) and distillation_loss_coef >= 0.0):
        raise ValueError("distillation_loss_coef must be a finite non-negative number")
    if distillation_loss_coef == 0.0 and not use_task_rewards:
        raise ValueError("distillation_loss_coef=0.0 requires use_task_rewards=True")
    if adv_min_clamp is not None and (not math.isfinite(adv_min_clamp) or adv_min_clamp >= 0):
        raise ValueError("adv_min_clamp must be a finite negative number")
    if adv_max_clamp is not None and (not math.isfinite(adv_max_clamp) or adv_max_clamp <= 0):
        raise ValueError("adv_max_clamp must be a finite positive number")
    if distillation_loss_coef == 0.0:
        from verl.workers.utils.losses import ppo_loss
        actor_config = replace(actor_config, loss_agg_mode="token-mean")
        return partial(_loss_with_padding, partial(ppo_loss, config=actor_config))
    from verl.trainer.distillation.losses import distillation_ppo_loss
    from verl.workers.config import DistillationConfig, DistillationLossConfig

    _install_k1_hook()
    max_abs_clamp = max(abs(float(adv_min_clamp or -10.0)), abs(float(adv_max_clamp or 10.0)), 10.0)
    _low = getattr(actor_config, "clip_ratio_low", None)
    clip_low = float(_low if _low is not None else getattr(actor_config, "clip_ratio", 0.2))
    _high = getattr(actor_config, "clip_ratio_high", None)
    clip_high = float(_high if _high is not None else getattr(actor_config, "clip_ratio", 0.2))
    loss_cfg = DistillationLossConfig(
        loss_mode="k1", use_policy_gradient=True, use_task_rewards=use_task_rewards,
        distillation_loss_coef=float(distillation_loss_coef), loss_max_clamp=max_abs_clamp, log_prob_min_clamp=-10.0,
        clip_ratio=clip_low, clip_ratio_low=clip_low, clip_ratio_high=clip_high)
    object.__setattr__(loss_cfg, "_adv_min_clamp", adv_min_clamp)
    object.__setattr__(loss_cfg, "_adv_max_clamp", adv_max_clamp)
    object.__setattr__(loss_cfg, "clip_ratio_c", float(getattr(actor_config, "clip_ratio_c", 3.0)))
    config = DistillationConfig(distillation_loss=loss_cfg)
    actor_config = replace(actor_config, loss_agg_mode="token-mean")
    native = partial(distillation_ppo_loss, config=actor_config, distillation_config=config)
    return partial(_loss_with_padding, native)


def domain_balanced_episode_denominators(rows):
    """Lock total episode weight 50% : 50% across domains regardless of per-domain group pruning."""
    eps_by_dom = {}
    for r in rows:
        eps_by_dom.setdefault(r["data_source"], set()).add(r["episode"])
    n_doms = max(len(eps_by_dom), 1)
    return [n_doms * len(eps_by_dom[r["data_source"]]) for r in rows]


def episode_token_weight(step_num_tokens, episode_tokens, step_real_rows, total_rows, total_episodes):
    """Per-token weight for --loss_norm episode_token (episode-level token normalisation).

    verl's token-mean divides every step by that step's own valid-token count (a random quantity set by
    which calls were shuffled together), so a plain T_mean/T_episode weight would make an episode's
    contribution depend on its batch mates. This weight multiplies by step_num_tokens to cancel that
    division exactly, leaving the deterministic per-step objective

        sum_rows (1/T_episode) * sum_token loss  /  (step_real_rows * total_episodes / total_rows)

    i.e. every episode's tokens enter with weight 1/T_episode, scaled by the same per-step episode
    estimate the original pipeline uses (train_verl.py --loss_norm episode_token, non-MOPD branch).
    """
    return step_num_tokens * total_rows / (episode_tokens * step_real_rows * total_episodes)


def task_advantages(rows, coef, *, return_keep=False):
    """RLOO over repeated attempts of the same task AND environment seed.

    Explicit grouped rows must contain every planned attempt exactly once per episode.
    Legacy exports without group metadata retain their original per-task baseline; never
    mix the two schemas in a training batch. Every call of an episode shares its reward.
    The teacher loss and fixed coefficients are unchanged.
    """
    if not rows:
        raise ValueError("Empty rewards")
    # inf would turn a zero advantage into NaN right below; refuse it here as well as at the CLIs.
    if not (isinstance(coef, (int, float)) and math.isfinite(coef) and coef > 0):
        raise ValueError("Success reward coefficient must be a finite positive number")
    fields = ("reward_group_key", "environment_seed", "attempt", "group_size")
    grouped = any(any(f in row for f in fields) for row in rows)
    if grouped and any(any(f not in row or row[f] is None for f in fields) for row in rows):
        raise ValueError("Incomplete or mixed reward group metadata")
    key = lambda row: (row["data_source"], row["episode"])   # noqa: E731
    reward, group_of, solved, metadata, tasks = {}, {}, {}, {}, {}
    identities = {}
    for row in rows:
        episode = key(row)
        outcome = 1.0 if row["task_success"] else 0.0
        group = (row["data_source"], row["reward_group_key"] if grouped else row["task_key"])
        meta = (row["task_key"], row.get("environment_seed"), row.get("attempt"), row.get("group_size"))
        if grouped:
            attempt, size, seed = row["attempt"], row["group_size"], row["environment_seed"]
            if (type(size) is not int or size < 2 or type(attempt) is not int or not 0 <= attempt < size
                    or type(seed) is not int or not 11 <= seed <= 44):
                raise ValueError("Invalid reward group metadata")
            identity = (group, attempt)
            if identity in identities and identities[identity] != episode:
                raise ValueError("Duplicate episode for a group attempt")
            identities[identity] = episode
        if episode in reward and (reward[episode] != outcome or group_of[episode] != group
                                  or metadata[episode] != meta):
            raise ValueError("Inconsistent episode reward/group across calls")
        reward[episode], group_of[episode], metadata[episode] = outcome, group, meta
        solved[episode], tasks[episode] = bool(row["task_success"]), (row["data_source"], row["task_key"])
    by_group = {}
    for episode, group in group_of.items():
        by_group.setdefault(group, []).append(episode)
    if grouped:
        for episodes in by_group.values():
            specs = {(metadata[e][0], metadata[e][1], metadata[e][3]) for e in episodes}
            size = metadata[episodes[0]][3]
            if len(specs) != 1 or {metadata[e][2] for e in episodes} != set(range(size)):
                raise ValueError("Incomplete or inconsistent reward group; recover missing attempts before training")
    advantage, lonely = {}, 0
    for episode, group in group_of.items():
        peers = [reward[other] for other in by_group[group] if other != episode]
        if peers:
            advantage[episode] = reward[episode] - sum(peers) / len(peers)
        else:
            advantage[episode] = 0.0
            lonely += 1
    # Only groups whose rewards differ carry an RLOO signal; uniform groups are dropped.
    keep_group = {g: len({solved[e] for e in eps}) > 1 for g, eps in by_group.items()}
    keep = [keep_group[group_of[key(row)]] for row in rows]
    all_success = sum(all(solved[e] for e in eps) for eps in by_group.values())
    all_failure = sum(not any(solved[e] for e in eps) for eps in by_group.values())
    log = {"coef": coef, "baseline": "per_task_seed_leave_one_out" if grouped else "per_task_leave_one_out",
           "episodes": len(advantage), "tasks": len(set(tasks.values())), "groups": len(by_group),
           "groups_all_success": all_success, "groups_all_failure": all_failure,
           "groups_mixed_outcome": len(by_group) - all_success - all_failure,
           "episodes_without_baseline": lonely,
           "episodes_with_nonzero_advantage": sum(v != 0 for v in advantage.values()),
           "episodes_solved": sum(solved.values()),
           "reward_min": min(reward.values()), "reward_max": max(reward.values()),
           "advantage_min": min(advantage.values()), "advantage_max": max(advantage.values()),
           "advantage_abs_mean": sum(abs(v) for v in advantage.values()) / len(advantage),
           "episodes_kept_for_training": len({key(r) for r, k in zip(rows, keep) if k}),
           "calls_kept_for_training": sum(keep)}
    adv_out = [coef * advantage[key(row)] for row in rows]
    return (adv_out, log, keep) if return_keep else (adv_out, log)


def non_all_success_keep(rows):
    """For grouped distillation rollouts: drop all-success groups, keep mixed + all-failure groups."""
    if not rows:
        return []
    fields = ("reward_group_key", "environment_seed", "attempt", "group_size")
    grouped = any(any(f in row for f in fields) for row in rows)
    if not grouped:
        return [True] * len(rows)
    if any(any(f not in row or row[f] is None for f in fields) for row in rows):
        raise ValueError("Incomplete or mixed reward group metadata")
    solved, group_of, size_of, identities = {}, {}, {}, {}
    for r in rows:
        if type(r.get("task_success")) is not bool:
            raise ValueError("non_all_success_keep needs an explicit boolean task_success on every call")
        attempt, size, seed = r["attempt"], r["group_size"], r["environment_seed"]
        if (type(size) is not int or size < 2 or type(attempt) is not int or not 0 <= attempt < size
                or type(seed) is not int or not 11 <= seed <= 44):
            raise ValueError("Invalid reward group metadata")
        ep = (r["data_source"], r["episode"])
        g = (r["data_source"], r["reward_group_key"])
        if identities.setdefault((g, attempt), ep) != ep:
            raise ValueError("Duplicate episode for a group attempt")
        if ep in solved and (solved[ep] != r["task_success"] or group_of[ep] != g or size_of[ep] != size):
            raise ValueError("Inconsistent episode outcome/group across calls")
        solved[ep], group_of[ep], size_of[ep] = r["task_success"], g, size
    by_group = {}
    for ep, g in group_of.items():
        by_group.setdefault(g, []).append(ep)
    for eps in by_group.values():
        if len({size_of[e] for e in eps}) != 1:
            raise ValueError("Inconsistent group_size within a group")
    # As in the paper runs: a group whose present episodes all succeeded is dropped even if attempts are missing.
    keep_g = {g: not all(solved[e] for e in eps) for g, eps in by_group.items()}
    return [keep_g[group_of[(r["data_source"], r["episode"])]] for r in rows]


def group_outcome_stats(rows):
    """Per-domain scene-group outcome counts, independent of the task reward.

    The k1 control line never calls task_advantages, but the two lines are read side by side on
    reward-signal density (how many groups came out all-success / all-failure / mixed), so the same
    counts are computed from the group metadata alone, split by data_source plus an "all" total.
    Legacy exports without group metadata return None. Unlike task_advantages this never refuses an
    incomplete group: the pure distillation line trains on every non-all-success group, so a group
    with missing attempts is categorised by the episodes present and counted under groups_incomplete.
    """
    if not rows:
        raise ValueError("Empty rows")
    fields = ("reward_group_key", "environment_seed", "attempt", "group_size")
    if not any(any(f in row for f in fields) for row in rows):
        return None
    if any(any(f not in row or row[f] is None for f in fields) for row in rows):
        raise ValueError("Incomplete or mixed reward group metadata")
    solved, group_of, size_of, identities = {}, {}, {}, {}
    for row in rows:
        if type(row.get("task_success")) is not bool:
            raise ValueError("group_outcome_stats needs an explicit boolean task_success on every call")
        attempt, size = row["attempt"], row["group_size"]
        if type(size) is not int or size < 2 or type(attempt) is not int or not 0 <= attempt < size:
            raise ValueError("Invalid reward group metadata")
        episode = (row["data_source"], row["episode"])
        group = (row["data_source"], row["reward_group_key"])
        identity = (group, attempt)
        if identities.setdefault(identity, episode) != episode:
            raise ValueError("Duplicate episode for a group attempt")
        if episode in solved and (solved[episode] != row["task_success"] or group_of[episode] != group
                                  or size_of[episode] != size):
            raise ValueError("Inconsistent episode outcome/group across calls")
        solved[episode], group_of[episode], size_of[episode] = row["task_success"], group, size
    by_group = {}
    for episode, group in group_of.items():
        by_group.setdefault(group, []).append(episode)
    for episodes in by_group.values():
        if len({size_of[e] for e in episodes}) != 1:
            raise ValueError("Inconsistent group_size within a group")
    stats = {}
    for domain in ["all", *sorted({group[0] for group in by_group})]:
        groups = {g: eps for g, eps in by_group.items() if domain == "all" or g[0] == domain}
        all_success = sum(all(solved[e] for e in eps) for eps in groups.values())
        all_failure = sum(not any(solved[e] for e in eps) for eps in groups.values())
        stats[domain] = {
            "groups": len(groups),
            "groups_incomplete": sum(len(eps) < size_of[eps[0]] for eps in groups.values()),
            "groups_all_success": all_success,
            "groups_all_failure": all_failure,
            "groups_mixed_outcome": len(groups) - all_success - all_failure,
            "episodes": sum(len(eps) for eps in groups.values()),
            "episodes_solved": sum(solved[e] for eps in groups.values() for e in eps)}
    return stats


def add_teacher_tensors(data, samples, prompt_width, response_width, active):
    """Align response scores to next-token prediction positions before verl removes padding."""
    import torch
    n = len(samples)
    ids = torch.zeros(n, prompt_width + response_width, 1, dtype=torch.long)
    probs = torch.zeros(n, prompt_width + response_width, 1, dtype=torch.float32)
    for j, (sample, enabled) in enumerate(zip(samples, active, strict=True)):
        size = sample["o_ids"].numel()
        # The first response token is predicted at the LAST prompt position.
        ids[j, prompt_width - 1:prompt_width + size - 1, 0] = sample["o_ids"]
        probs[j, prompt_width - 1:prompt_width + size - 1, 0] = torch.tensor(sample["teacher_lp"][:size])
        if not enabled:
            data["response_mask"][j].zero_()
    data["teacher_ids"], data["teacher_logprobs"] = ids, probs
