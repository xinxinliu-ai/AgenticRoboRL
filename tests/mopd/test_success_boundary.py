"""Which turn of a solved episode first reached success (agenticroborl/trainer/mopd/success_boundary.py)."""
from __future__ import annotations

import json

from agenticroborl.trainer.mopd.success_boundary import ROBOCASA_TERMINATED, success_boundary


def transcript(n, success_turn=None, flag="terminated"):
    """assistant turn t followed by its tool result; the success turn's result carries the flag"""
    messages = [{"role": "user", "content": "task"}]
    for t in range(n):
        messages.append({"role": "assistant", "content": f"t{t}"})
        result = {"step": t, flag: True} if t == success_turn else {"step": t}
        messages.append({"role": "tool", "content": json.dumps(result)})
    return messages


def records(messages):
    """the recorded requests: request t's history is the transcript before the t-th assistant message"""
    return [{"messages": messages[:i]} for i, m in enumerate(messages) if m["role"] == "assistant"]


def test_transcript_and_records_must_agree():
    m = transcript(6, success_turn=3)
    assert success_boundary(m, records(m)) == (3, None)
    assert success_boundary(m, records(m)[:-1])[0] is None
    other = transcript(6, success_turn=2)
    assert success_boundary(m, records(other))[1].startswith("boundary_mismatch")


def test_success_on_the_last_turn_needs_no_later_request():
    m = transcript(4, success_turn=3)
    assert success_boundary(m, records(m)) == (3, None)


def test_no_success_in_the_transcript_is_unknown():
    m = transcript(6)
    assert success_boundary(m, records(m)) == (None, "no_success_in_transcript")


def test_robocasa_flag_is_only_found_with_its_own_pattern():
    m = transcript(3, success_turn=1, flag="robocasa_terminated")
    assert success_boundary(m, records(m))[0] is None
    assert success_boundary(m, records(m), ROBOCASA_TERMINATED) == (1, None)
