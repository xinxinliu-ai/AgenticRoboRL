"""Which turn of a solved episode first reached success.

mopd/data.py calls success_boundary() for every solved episode: the turns after it are redundant (--drop-post-success
leaves them out of training, except the first finish call). The turn is read twice, from the transcript and from the
recorded requests, and is trusted only when both agree; otherwise it is unknown and nothing is dropped.
"""
from __future__ import annotations

import re
from typing import Any

TERMINATED = re.compile(r'"terminated"\s*:\s*true')
# RoboCasa tool feedback spells the flag "robocasa_terminated" (robots/robocasa/tools.py), which the
# plain pattern's leading quote never matches.
ROBOCASA_TERMINATED = re.compile(r'"robocasa_terminated"\s*:\s*true')


def _text(c: Any) -> str:
    return c if isinstance(c, str) else " ".join((x.get("text") or "") if isinstance(x, dict) else str(x) for x in (c or []))


def transcript_success_turn(messages: list[dict], n_records: int,
                            pattern: re.Pattern = TERMINATED) -> tuple[int | None, str | None]:
    """index of the assistant turn whose tool results first carry the termination marker (the method of
    agenticroborl/trainer/rl/build_round.py _post_success_turns); (None, reason) when it cannot be told. `pattern` is the
    domain's marker: LIBERO tools write "terminated": true, RoboCasa tools "robocasa_terminated": true."""
    ai = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    if len(ai) != n_records:
        return None, f"transcript_turns_{len(ai)}_records_{n_records}"
    for k, i in enumerate(ai):
        j = i + 1
        while j < len(messages) and messages[j].get("role") == "tool":
            if pattern.search(_text(messages[j].get("content"))):
                return k, None
            j += 1
    return None, "no_success_in_transcript"


def records_success_turn(records: list[dict], pattern: re.Pattern = TERMINATED) -> int | None:
    """the same boundary from the rl_turns records alone: request t's history first holds a tool result with
    the termination marker -> the success came from turn t-1. None when no later request saw it."""
    for t, rec in enumerate(records):
        for m in rec.get("messages") or []:
            if m.get("role") == "tool" and pattern.search(_text(m.get("content"))):
                return t - 1
    return None


def success_boundary(messages: list[dict], records: list[dict],
                     pattern: re.Pattern = TERMINATED) -> tuple[int | None, str | None]:
    """cross-checked success turn of a solved episode: (k, None) or (None, reason)"""
    k_tr, why = transcript_success_turn(messages, len(records), pattern)
    if k_tr is None:
        return None, why
    k_rl = records_success_turn(records, pattern)
    if k_rl is None:
        # no later request: only consistent when the success came from the last turn
        return (k_tr, None) if k_tr == len(records) - 1 else (None, f"records_no_success_transcript_{k_tr}")
    if k_rl != k_tr:
        return None, f"boundary_mismatch_transcript_{k_tr}_records_{k_rl}"
    return k_tr, None
