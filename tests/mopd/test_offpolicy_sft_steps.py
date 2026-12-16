"""Step count of the off-policy specialist SFT baseline (the paper reports 182 steps)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "baselines" / "mopd" / "offpolicy_specialist_sft"))
from train_offpolicy_sft_fsdp import scheduled_steps  # noqa: E402


def test_paper_run_trains_the_partial_last_step():
    # 23,172 rows = 181 * 128 + 4, global batch 128, 32 ranks, no --drop_partial_last.
    assert scheduled_steps(23172, 128, 32, False) == 182


def test_flag_drops_only_a_last_step_smaller_than_world():
    assert scheduled_steps(23172, 128, 32, True) == 181
    assert scheduled_steps(128 * 5 + 64, 128, 32, True) == 6
    assert scheduled_steps(128 * 5 + 64, 128, 32, False) == 6
    assert scheduled_steps(128 * 5, 128, 32, True) == 5
    assert scheduled_steps(4, 128, 32, True) == 1
