"""Single-domain train_verl.py helpers must match the paper's single-domain trainers."""
from __future__ import annotations

import pytest

from agenticroborl.trainer import loss_norm as ln


def _plan(n_rows, global_batch, world):
    gas = global_batch // world
    n_steps = -(-n_rows // global_batch)
    return [[[min(s * global_batch + r + k * world, n_rows) for k in range(gas)] for r in range(world)]
            for s in range(n_steps)]


def test_tail_step_uses_its_own_real_row_count():
    # N=5, B=4: step 1 has one real row; E_step = 1 * M / N, not min(B, N) * M / N.
    assert ln.episode_token_coef(10, 1, 4, 5, 3) == pytest.approx(1.0 / (10 * (1 * 3 / 5)))
    assert ln.episode_token_coef(10, 0, 4, 5, 3) == pytest.approx(1.0 / (10 * (4 * 3 / 5)))


def test_episode_tokens_count_padding_rows_on_every_padding_rank():
    n, b, world = 5, 4, 2
    plan = _plan(n, b, world)
    episode = {0: "a", 1: "a", 2: "b", 3: "b", 4: "c"}
    tot = {}
    for rank in range(world):
        _, pad_row, mine = ln.rank_rows(plan, rank, n, b)
        for k, v in ln.local_episode_tokens(mine, episode.get, lambda i: 10).items():
            tot[k] = tot.get(k, 0) + v
    # row 4 is real on rank 0 and the padding row of rank 1's tail step
    assert tot == {"a": 20, "b": 20, "c": 20}


def test_rank_rows_splits_real_and_padding_rows():
    plan = _plan(5, 4, 2)
    assert ln.rank_rows(plan, 0, 5, 4) == ([0, 2, 4], {1: 4}, [0, 2, 4])
    assert ln.rank_rows(plan, 1, 5, 4) == ([1, 3], {1: 4}, [1, 3, 4])


def test_gate_a_rerender_only_for_mopd_by_default():
    assert ln.gate_a_rerender("auto", mopd=False) is False
    assert ln.gate_a_rerender("auto", mopd=True) is True
    assert ln.gate_a_rerender("on", mopd=False) is True
    assert ln.gate_a_rerender("off", mopd=True) is False


def test_row_token_check_has_no_gate_a_argument():
    row = {"episode": "a", "turn": 0, "n_out": 3}
    ln.check_row_tokens(row, 3)
    with pytest.raises(RuntimeError):
        ln.check_row_tokens(row, 4)
