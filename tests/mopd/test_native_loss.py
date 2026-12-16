"""Run the real local verl loss and padding functions, with tiny CPU tensors."""
import math
import sys
from pathlib import Path

import pytest
torch = pytest.importorskip("torch")
tensordict = pytest.importorskip("tensordict")
TensorDict = tensordict.TensorDict
pytest.importorskip("verl")
pytest.importorskip("verl.trainer.distillation.losses")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "rl"))
from agenticroborl.trainer.losses import (add_teacher_tensors, create_loss,
                       domain_balanced_episode_denominators, episode_token_weight,
                       group_outcome_stats, non_all_success_keep, task_advantages)
from verl.trainer.distillation.losses import distillation_ppo_loss
from verl.utils import tensordict_utils as tu
from verl.workers.config import ActorConfig, DistillationConfig, DistillationLossConfig
from verl.workers.utils.padding import left_right_2_no_padding, no_padding_2_padding


def actor():
    return ActorConfig(strategy="fsdp2", rollout_n=1, ppo_micro_batch_size_per_gpu=1,
                       ppo_mini_batch_size=2, loss_agg_mode="token-mean")


def batch(active=(True, True), task_advantage=0.0, weights=None):
    # Unequal prompts AND responses expose either direction of an off-by-one error.
    d = {"input_ids": torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 5, 0]]),
         "attention_mask": torch.tensor([[0, 1, 1, 1, 1], [1, 1, 1, 1, 0]]),
         "position_ids": torch.tensor([[0, 0, 1, 2, 3], [0, 1, 2, 3, 0]]),
         "prompts": torch.tensor([[0, 1, 2], [1, 2, 3]]),
         "responses": torch.tensor([[3, 4], [5, 0]]),
         "response_mask": torch.tensor([[1, 1], [1, 0]]),
         "old_log_probs": torch.tensor([[-2.0, -2.0], [-2.0, 0.0]]),
         "advantages": torch.full((2, 2), task_advantage)}
    if weights is not None:
        d["rollout_is_weights"] = torch.tensor([[weights[0]] * 2, [weights[1]] * 2])
    samples = [{"o_ids": torch.tensor([3, 4]), "teacher_lp": [-1.0, -3.0]},
               {"o_ids": torch.tensor([5]), "teacher_lp": [-1.5]}]
    add_teacher_tensors(d, samples, 3, 2, active)
    td = left_right_2_no_padding(TensorDict(d, batch_size=[2]))
    tu.assign_non_tensor(td, dp_size=1, batch_num_tokens=max(int(d["response_mask"].sum()), 1),
                         global_batch_size=2)
    # Both packed sequences have length four; the first answer starts at positions 1 and 6.
    lp = torch.full((8,), -2.0, requires_grad=True)
    return td, lp


def test_teacher_alignment_survives_native_padding():
    td, _ = batch()
    got = no_padding_2_padding(td["teacher_logprobs"], td).squeeze(-1)
    torch.testing.assert_close(got, torch.tensor([[-1., -3.], [-1.5, 0.]]))
    assert int(td["loss_mask"].sum()) == 3


def test_wrapper_matches_native_loss_and_gradient():
    td, lp = batch()
    actual, _ = create_loss(actor())(model_output={"log_probs": lp}, data=td)
    expected, _ = distillation_ppo_loss(config=actor(),
        distillation_config=DistillationConfig(distillation_loss=DistillationLossConfig(
            loss_mode="k1", use_policy_gradient=True, use_task_rewards=False)),
        model_output={"log_probs": lp}, data=td)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, lp)[0], torch.autograd.grad(expected, lp)[0])


def test_gradient_direction_and_task_reward_independence():
    td, lp = batch(task_advantage=0.0)
    loss, _ = create_loss(actor())(model_output={"log_probs": lp}, data=td)
    grad = torch.autograd.grad(loss, lp)[0]
    assert grad[1] < 0  # teacher prefers response token 3: gradient descent raises its log probability
    assert grad[2] > 0  # teacher dislikes response token 4: probability decreases
    assert grad[6] < 0
    td2, lp2 = batch(task_advantage=10000.0)
    loss2, _ = create_loss(actor())(model_output={"log_probs": lp2}, data=td2)
    torch.testing.assert_close(loss, loss2)
    torch.testing.assert_close(grad, torch.autograd.grad(loss2, lp2)[0])


def test_tail_padding_has_no_gradient_and_no_denominator_weight():
    td, lp = batch(active=(True, False))
    loss, _ = create_loss(actor())(model_output={"log_probs": lp}, data=td)
    gradient = torch.autograd.grad(loss, lp)[0]
    assert int(td["loss_mask"].sum()) == 2
    assert not gradient[4:].any()
    torch.testing.assert_close(gradient[1:3], torch.tensor([-0.5, 0.5]))


def test_all_padding_microbatch_has_zero_finite_backward():
    td, lp = batch(active=(False, False))
    loss, metrics = create_loss(actor())(model_output={"log_probs": lp}, data=td)
    assert torch.isfinite(loss) and loss.item() == 0
    loss.backward()
    assert not lp.grad.any()
    assert metrics["distillation/loss"].aggregate() == 0


def test_split_microbatches_preserve_global_token_mean():
    td, lp = batch()
    fn = create_loss(actor())
    full, _ = fn(model_output={"log_probs": lp}, data=td)
    chunks = tu.chunk_tensordict(td, 2)
    first, _ = fn(model_output={"log_probs": lp[:4]}, data=chunks[0])
    second, _ = fn(model_output={"log_probs": lp[4:]}, data=chunks[1])
    torch.testing.assert_close(full, first + second)
    torch.testing.assert_close(torch.autograd.grad(full, lp)[0], torch.autograd.grad(first + second, lp)[0])


def test_episode_weights_enter_through_rollout_is_weights():
    # --loss_norm episode_token sends T_mean/T_episode as a per-token weight; the loss is linear in it.
    td0, lp0 = batch()
    base, _ = create_loss(actor())(model_output={"log_probs": lp0}, data=td0)
    td1, lp1 = batch(weights=(1.0, 1.0))
    ones, _ = create_loss(actor())(model_output={"log_probs": lp1}, data=td1)
    torch.testing.assert_close(base, ones)
    parts = []
    for w in ((2.0, 0.0), (0.0, 0.5)):
        td, lp = batch(weights=w)
        loss, _ = create_loss(actor())(model_output={"log_probs": lp}, data=td)
        parts.append((loss, lp))
    td2, lp2 = batch(weights=(2.0, 0.5))
    mixed, _ = create_loss(actor())(model_output={"log_probs": lp2}, data=td2)
    torch.testing.assert_close(mixed, parts[0][0] + parts[1][0])
    grad = torch.autograd.grad(parts[0][0], parts[0][1])[0]
    assert not grad[4:].any()   # weight 0 removes the second episode's gradient entirely
    assert grad[1:3].any()


def test_episode_token_weights_realize_the_episode_equal_objective():
    # Two episodes of one call each: 2 output tokens (per-token k1 = -1, +1) and 1 token (k1 = -0.5).
    # One optimizer step holding both rows: loss must equal the direct episode-equal objective
    # (1/E_step) * (episode-token-mean_1 + episode-token-mean_2) with E_step = 2.
    w1 = episode_token_weight(3, 2, 2, 2, 2)
    w2 = episode_token_weight(3, 1, 2, 2, 2)
    td, lp = batch(weights=(w1, w2))
    loss, _ = create_loss(actor())(model_output={"log_probs": lp}, data=td)
    torch.testing.assert_close(loss, torch.tensor(0.5 * (0.0 + -0.5)))
    # Each episode alone in its own step: its normalized value is unchanged by losing its batch mate
    # (the reviewer's counterexample: a plain T_mean/T_episode weight gave 0.75 / 1.5 here).
    td1, lp1 = batch(weights=(episode_token_weight(2, 2, 1, 2, 2), 0.0), active=(True, False))
    step1, _ = create_loss(actor())(model_output={"log_probs": lp1}, data=td1)
    torch.testing.assert_close(step1, torch.tensor(0.0))
    td2, lp2 = batch(weights=(0.0, episode_token_weight(1, 1, 1, 2, 2)), active=(False, True))
    step2, _ = create_loss(actor())(model_output={"log_probs": lp2}, data=td2)
    torch.testing.assert_close(step2, torch.tensor(-0.5))


def test_task_advantage_enters_only_through_the_task_channel():
    # Off (zero advantages) must reproduce the previous objective exactly.
    td0, lp0 = batch(task_advantage=-0.1)
    plain, _ = create_loss(actor())(model_output={"log_probs": lp0}, data=td0)
    td1, lp1 = batch(task_advantage=0.0)
    zero, _ = create_loss(actor(), use_task_rewards=True)(model_output={"log_probs": lp1}, data=td1)
    torch.testing.assert_close(plain, zero)
    # old == current log probs (ratio 1): advantages of -0.1 add +0.1 per valid token, +0.1 after token-mean.
    td2, lp2 = batch(task_advantage=-0.1)
    negative, _ = create_loss(actor(), use_task_rewards=True)(model_output={"log_probs": lp2}, data=td2)
    torch.testing.assert_close(negative - zero, torch.tensor(0.1))
    # A negative advantage pushes every trained token's log probability down.
    delta = torch.autograd.grad(negative, lp2)[0] - torch.autograd.grad(zero, lp1)[0]
    assert (delta[torch.tensor([1, 2, 6])] > 0).all()


def test_task_channel_adds_to_the_teacher_term_at_ratio_one():
    """old == current log probs here, so the ratio is 1 and clipping is inactive: the total is then
    linear in the task advantage (a +1 reward subtracts exactly what a -1 reward adds). That symmetry
    holds ONLY at ratio 1 and cannot separate two clipped terms from one summed per-token score;
    the clipped, asymmetric case is the next test."""
    fn = create_loss(actor(), use_task_rewards=True)
    td0, lp0 = batch(task_advantage=0.0)
    none, _ = fn(model_output={"log_probs": lp0}, data=td0)
    tdp, lpp = batch(task_advantage=1.0)
    won, _ = fn(model_output={"log_probs": lpp}, data=tdp)
    tdn, lpn = batch(task_advantage=-1.0)
    lost, _ = fn(model_output={"log_probs": lpn}, data=tdn)
    torch.testing.assert_close(won - none, none - lost)
    # Solving the task raises the log probability of the tokens that produced it; failing lowers them.
    tokens = torch.tensor([1, 2, 6])
    flat = torch.autograd.grad(none, lp0)[0]
    up = torch.autograd.grad(won, lpp)[0] - flat
    down = torch.autograd.grad(lost, lpn)[0] - flat
    assert (up[tokens] < 0).all() and (down[tokens] > 0).all()


def test_task_channel_clips_each_term_separately_once_the_ratio_moves():
    """Every valid token's ratio is exp(log 1.5) = 1.5, so the 0.2 clip binds. The task term must then
    equal the hand-computed clipped PPO value: -min(1.5*1, 1.2*1) = -1.2 for a +1 reward and
    -min(1.5*-1, 1.2*-1) = +1.5 for a -1 reward -- NOT symmetric. Summing the task advantage into the
    per-token k1 score and clipping once would give different numbers, which the ratio-1 test above
    cannot detect."""
    def loss_at(advantage, task_rewards):
        td, _ = batch(task_advantage=advantage)
        lp = torch.full((8,), -2.0 + math.log(1.5), requires_grad=True)
        value, _ = create_loss(actor(), use_task_rewards=task_rewards)(model_output={"log_probs": lp}, data=td)
        return value
    off = loss_at(0.0, False)
    torch.testing.assert_close(loss_at(0.0, True), off)   # zero advantage: the open channel adds nothing
    torch.testing.assert_close(loss_at(1.0, True) - off, torch.tensor(-1.2))
    torch.testing.assert_close(loss_at(-1.0, True) - off, torch.tensor(1.5))


def test_zero_task_advantage_leaves_the_teacher_term_alone():
    """An episode whose task has no other episode in the round gets advantage 0, and must then train
    exactly as it would with the task channel shut -- the teacher still corrects it."""
    td0, lp0 = batch(task_advantage=0.0)
    off, _ = create_loss(actor())(model_output={"log_probs": lp0}, data=td0)
    td1, lp1 = batch(task_advantage=0.0)
    on, _ = create_loss(actor(), use_task_rewards=True)(model_output={"log_probs": lp1}, data=td1)
    torch.testing.assert_close(off, on)
    torch.testing.assert_close(torch.autograd.grad(off, lp0)[0], torch.autograd.grad(on, lp1)[0])


def test_data_parallel_average_preserves_loss_and_gradient():
    td, lp = batch()
    fn = create_loss(actor())
    full, _ = fn(model_output={"log_probs": lp}, data=td)
    tu.assign_non_tensor(td, dp_size=2)
    chunks = tu.chunk_tensordict(td, 2)
    first, _ = fn(model_output={"log_probs": lp[:4]}, data=chunks[0])
    second, _ = fn(model_output={"log_probs": lp[4:]}, data=chunks[1])
    averaged = (first + second) / 2
    torch.testing.assert_close(full, averaged)
    torch.testing.assert_close(torch.autograd.grad(full, lp)[0], torch.autograd.grad(averaged, lp)[0])


def rows_for(spec):
    """spec: {task: [solved, ...]} -> one row per episode, in a stable order."""
    rows = []
    for task, outcomes in spec.items():
        for index, solved in enumerate(outcomes):
            rows.append({"data_source": "libero_pro" if task.startswith("libero") else "robocasa",
                         "episode": f"{task}/seed_{index}", "task_key": task, "task_success": solved})
    return rows


def test_success_reward_baseline_is_per_task_leave_one_out():
    # One task, 4 seeds, 1 solved: the winner is measured against the other three (all 0), the losers
    # against the mean of their own three peers (1/3 solved).
    rows = rows_for({"libero_pro:goal:0": [True, False, False, False]})
    adv, log = task_advantages(rows, 1.0)
    assert adv[0] == pytest.approx(1.0)
    assert adv[1] == adv[2] == adv[3] == pytest.approx(-1 / 3)
    assert log["episodes"] == 4 and log["tasks"] == 1 and log["episodes_solved"] == 1
    assert log["episodes_without_baseline"] == 0
    # A whole task solved, or none of it, carries no task signal at all.
    for outcomes in ([True] * 3, [False] * 3):
        same, _ = task_advantages(rows_for({"robocasa:pnp": outcomes}), 1.0)
        assert same == [0.0, 0.0, 0.0]


def test_success_reward_does_not_mix_tasks_or_benchmarks():
    # An easy LIBERO task (all solved) must not raise the bar for a hard RoboCasa one (none solved):
    # with a pooled success rate every RoboCasa episode would get a negative advantage here.
    rows = rows_for({"libero_pro:goal:0": [True, True], "robocasa:pnp": [False, False]})
    adv, log = task_advantages(rows, 1.0)
    assert adv == [0.0, 0.0, 0.0, 0.0] and log["tasks"] == 2


def test_success_reward_coefficient_scales_every_row_of_an_episode():
    rows = rows_for({"libero_pro:goal:0": [True, False]})
    one, _ = task_advantages(rows, 1.0)
    half, log = task_advantages(rows, 0.5)
    assert half == [pytest.approx(v / 2) for v in one] and log["coef"] == 0.5


def test_single_episode_task_gets_no_baseline_and_is_counted():
    rows = rows_for({"libero_pro:goal:0": [True], "robocasa:pnp": [False, True]})
    adv, log = task_advantages(rows, 1.0)
    assert adv[0] == 0.0 and log["episodes_without_baseline"] == 1


def test_non_finite_or_non_positive_coefficient_is_refused():
    # float("inf") passes a bare "> 0" check and turns a zero advantage into NaN.
    rows = rows_for({"libero_pro:goal:0": [True, False]})
    assert task_advantages(rows, 1.0)[0] == [1.0, -1.0]
    for coef in (float("inf"), float("nan"), float("1e309"), 0.0, -1.0):
        with pytest.raises(ValueError, match="finite positive"):
            task_advantages(rows, coef)


def grouped_stat_rows(spec):
    """spec: {(domain, group_key, env_seed, size): [solved per present attempt]} -> 2 calls per episode."""
    rows = []
    for (domain, group, seed, size), outcomes in spec.items():
        for attempt, solved in enumerate(outcomes):
            for _call in range(2):
                rows.append({"data_source": domain, "episode": f"{group}/a{attempt}",
                             "task_key": group.rsplit(":", 1)[0], "task_success": solved,
                             "reward_group_key": group, "environment_seed": seed,
                             "attempt": attempt, "group_size": size})
    return rows


def test_group_outcome_stats_counts_per_domain_without_any_reward():
    stats = group_outcome_stats(grouped_stat_rows({
        ("libero_pro", "lib:goal:0:s11", 11, 2): [True, True],
        ("libero_pro", "lib:goal:1:s12", 12, 2): [True, False],
        ("robocasa", "rc:pnp:s13", 13, 2): [False, False],
        ("robocasa", "rc:stack:s14", 14, 3): [True, True],   # 2 of 3 attempts present
    }))
    assert stats["libero_pro"] == {"groups": 2, "groups_incomplete": 0, "groups_all_success": 1,
                                   "groups_all_failure": 0, "groups_mixed_outcome": 1,
                                   "episodes": 4, "episodes_solved": 3}
    assert stats["robocasa"] == {"groups": 2, "groups_incomplete": 1, "groups_all_success": 1,
                                 "groups_all_failure": 1, "groups_mixed_outcome": 0,
                                 "episodes": 4, "episodes_solved": 2}
    assert stats["all"]["groups"] == 4 and stats["all"]["groups_incomplete"] == 1
    assert stats["all"]["episodes"] == 8 and stats["all"]["episodes_solved"] == 5


def test_group_outcome_stats_is_none_for_legacy_rows_and_rejects_mixed_schema():
    legacy = rows_for({"libero_pro:goal:0": [True, False]})
    assert group_outcome_stats(legacy) is None
    rows = grouped_stat_rows({("libero_pro", "g:s11", 11, 2): [True, False]})
    with pytest.raises(ValueError, match="mixed reward group metadata"):
        group_outcome_stats(rows + legacy)


def test_group_outcome_stats_rejects_inconsistent_episodes():
    rows = grouped_stat_rows({("libero_pro", "g:s11", 11, 2): [True, False]})
    broken = [dict(r) for r in rows]
    broken[1]["task_success"] = False
    with pytest.raises(ValueError, match="Inconsistent episode outcome"):
        group_outcome_stats(broken)
    duplicate = [dict(r) for r in rows]
    duplicate[2]["episode"] = "someone_else"
    with pytest.raises(ValueError, match="Duplicate episode"):
        group_outcome_stats(duplicate)


def test_micro_batch_grouping_does_not_change_the_step():
    """--micro_batch must not change the objective (agenticroborl/trainer/train_verl.py).

    verl computes the token-mean denominator from the WHOLE global batch and all-reduces it over the
    dp group BEFORE prepare_micro_batches splits anything
    (verl/workers/engine/fsdp/transformer_impl.py:733-742), and this trainer disables no-sync
    accumulation so every micro-batch reduce-scatters its sharded gradient. Each micro-batch
    therefore contributes its own masked sum over the SAME denominator, and the step's loss and
    gradient are the same however the rows are grouped. Splitting the tensordict copies the
    non-tensor batch_num_tokens, which is exactly what the engine does.
    """
    td, lp = batch()
    fn = create_loss(actor())
    full, _ = fn(model_output={"log_probs": lp}, data=td)
    chunks = tu.chunk_tensordict(td, 2)
    first, _ = fn(model_output={"log_probs": lp[:4]}, data=chunks[0])
    second, _ = fn(model_output={"log_probs": lp[4:]}, data=chunks[1])
    torch.testing.assert_close(full, first + second)
    torch.testing.assert_close(torch.autograd.grad(full, lp, retain_graph=True)[0],
                               torch.autograd.grad(first + second, lp, retain_graph=True)[0])
    # Pin that the test can tell: with a per-micro-batch denominator the gradient really does change
    # (0.471 -> 0.707 on this batch), so the invariance above is a property of the code, not of the data.
    right_grad = torch.autograd.grad(first, lp, retain_graph=True)[0]
    tu.assign_non_tensor(chunks[0], batch_num_tokens=int(chunks[0]["loss_mask"].sum()))
    wrong, _ = fn(model_output={"log_probs": lp[:4]}, data=chunks[0])
    wrong_grad = torch.autograd.grad(wrong, lp, retain_graph=True)[0]
    assert not torch.allclose(right_grad, wrong_grad)


def test_distillation_coef_zero_uses_task_ppo_loss_without_teacher_tensors():
    """Mix-RL: distillation_loss_coef=0.0 optimizes only the PPO task loss and does not read teacher_ids/logprobs."""
    td, _ = batch(task_advantage=1.0)
    del td["teacher_ids"]
    del td["teacher_logprobs"]
    lp = torch.full((8,), -2.0 + math.log(1.5), requires_grad=True)
    loss_fn = create_loss(actor(), use_task_rewards=True, distillation_loss_coef=0.0)
    value, metrics = loss_fn(model_output={"log_probs": lp}, data=td)
    torch.testing.assert_close(value, torch.tensor(-1.2))
    grad = torch.autograd.grad(value, lp)[0]
    assert torch.isfinite(grad).all()
    assert "actor/pg_loss" in metrics and "distillation/loss" not in metrics
    with pytest.raises(ValueError, match="requires use_task_rewards=True"):
        create_loss(actor(), use_task_rewards=False, distillation_loss_coef=0.0)


def test_task_advantages_return_keep_marks_only_non_uniform_groups():
    rows = rows_for({"libero_pro:goal:0": [True, True],
                     "libero_pro:goal:1": [False, False],
                     "robocasa:pnp": [True, False]})
    adv, log, keep = task_advantages(rows, 1.0, return_keep=True)
    assert keep == [False, False, False, False, True, True]
    assert log["episodes_kept_for_training"] == 2 and log["calls_kept_for_training"] == 2
    assert adv == [0.0, 0.0, 0.0, 0.0, 1.0, -1.0]


def test_non_all_success_keep_drops_only_all_success_groups():
    rows = grouped_stat_rows({
        ("libero_pro", "lib:goal:0:s11", 11, 2): [True, True],     # all-success -> dropped
        ("libero_pro", "lib:goal:1:s12", 12, 2): [True, False],    # mixed -> kept
        ("robocasa", "rc:pnp:s13", 13, 2): [False, False],         # all-failure -> kept for teacher k1
    })
    assert non_all_success_keep(rows) == [False] * 4 + [True] * 8
    # As in the paper runs, an all-success group with a missing attempt is dropped too.
    partial = grouped_stat_rows({("libero_pro", "lib:goal:0:s11", 11, 3): [True, True]})  # 2 of 3 attempts
    assert non_all_success_keep(partial) == [False] * 4
    # The task-reward path (multi-domain online RL) keeps only the mixed group.
    _, _, keep_rl = task_advantages(rows, 1.0, return_keep=True)
    assert keep_rl == [False] * 4 + [True] * 4 + [False] * 4


def test_domain_balanced_episode_denominators_lock_fifty_fifty_weight():
    rows = ([{"data_source": "libero_pro", "episode": f"lib_{i}"} for i in range(162)]
            + [{"data_source": "robocasa", "episode": f"rc_{i}"} for i in range(90)])
    denoms = domain_balanced_episode_denominators(rows)
    assert denoms[:162] == [324] * 162
    assert denoms[162:] == [180] * 90
    lib_total = sum(1.0 / d for d in denoms[:162])
    rc_total = sum(1.0 / d for d in denoms[162:])
    assert lib_total == pytest.approx(0.5) and rc_total == pytest.approx(0.5)


def test_asymmetric_clamping_bounds_teacher_advantage_to_minus_three_plus_five():
    d = {"input_ids": torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 5, 0]]),
         "attention_mask": torch.tensor([[0, 1, 1, 1, 1], [1, 1, 1, 1, 0]]),
         "position_ids": torch.tensor([[0, 0, 1, 2, 3], [0, 1, 2, 3, 0]]),
         "prompts": torch.tensor([[0, 1, 2], [1, 2, 3]]),
         "responses": torch.tensor([[3, 4], [5, 0]]),
         "response_mask": torch.tensor([[1, 1], [1, 0]]),
         "old_log_probs": torch.tensor([[-6.0, -1.0], [-2.0, 0.0]]),
         "advantages": torch.zeros((2, 2))}
    # Token 0: student=-6.0, teacher=-0.1 -> raw r_opd = +5.9 -> clamped to +5.0
    # Token 1: student=-1.0, teacher=-9.5 -> raw r_opd = -8.5 -> clamped to -3.0
    # Token 2 (sample 1): student=-2.0, teacher=-2.0 -> r_opd = 0.0
    samples = [{"o_ids": torch.tensor([3, 4]), "teacher_lp": [-0.1, -9.5]},
               {"o_ids": torch.tensor([5]), "teacher_lp": [-2.0]}]
    add_teacher_tensors(d, samples, 3, 2, (True, True))
    td = left_right_2_no_padding(TensorDict(d, batch_size=[2]))
    tu.assign_non_tensor(td, dp_size=1, batch_num_tokens=3, global_batch_size=2)
    lp = torch.tensor([-6.0, -6.0, -1.0, -1.0, -2.0, -2.0, -2.0, -2.0], requires_grad=True)
    loss, _ = create_loss(actor(), adv_min_clamp=-3.0, adv_max_clamp=5.0)(model_output={"log_probs": lp}, data=td)
    grad = torch.autograd.grad(loss, lp)[0]
    # Gradient at ratio 1 is -(r_opd_clamped) / 3: token 1 -> -5/3, token 2 -> +3/3 = +1.0
    torch.testing.assert_close(grad[1], torch.tensor(-5.0 / 3.0))
    torch.testing.assert_close(grad[2], torch.tensor(3.0 / 3.0))
