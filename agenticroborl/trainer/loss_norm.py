"""Trainer-side checks of the 'episode_token' and preset domain-balanced loss normalisations.

Within an episode every sampled turn j carries w_j = n_j / N_ep (n_j its output tokens = the tokens its loss is taken
over, N_ep the output tokens of the episode's sampled turns), so sum_j w_j * mean_tokens(loss_j) = sum_tokens(loss)/N_ep:
the episode's loss is its token mean over the sampled turns, and every episode's weights sum to 1.

Rows are shuffled over the whole round, so one episode's turns land in several optimizer steps; dividing a step by the
sum of its own weights would no longer give every episode the same weight. The step denominator is therefore fixed in
advance from the round:  D_step = n_real(step) * M / N  (M episodes with at least one row, N real rows; padding rows
excluded) -- rpent/reward/turn_advantage.round_mean_denominators with mean weight M / N. A row contributes
w_j * mean_tokens(loss_j) / D_step; nothing else multiplies it (no extra 1/k).

Every inconsistency raises: no silent fallback to another normalisation.
"""
from __future__ import annotations

import collections
import json
import math
import os
from typing import Any

TOL = 1e-9


def load_meta(samples_path: str) -> dict | None:
    p = os.path.join(os.path.dirname(os.path.abspath(samples_path)), "norm_meta.json")
    return json.load(open(p)) if os.path.exists(p) else None


def check_episode_token(rows: list[dict[str, Any]], meta: dict | None) -> tuple[int, int]:
    """(M, N) after checking rows against norm_meta.json; raises ValueError on any mismatch"""
    if meta is None or meta.get("normalization") != "episode_token":
        raise ValueError("--loss_norm episode_token needs norm_meta.json with normalization 'episode_token' beside the samples")
    N = len(rows)
    if meta.get("N") != N:
        raise ValueError(f"norm_meta N={meta.get('N')} but samples.jsonl has {N} rows")
    eps = meta.get("episodes") or {}
    by_ep: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        for k in ("n_out", "ep_tokens", "weight", "episode"):
            if k not in r:
                raise ValueError(f"row {r.get('episode')}:{r.get('turn')} has no '{k}'")
        by_ep[r["episode"]].append(r)
    if set(by_ep) != set(eps) or meta.get("M") != len(by_ep):
        raise ValueError(f"norm_meta lists {len(eps)} episodes (M={meta.get('M')}), samples hold {len(by_ep)}")
    for ep, rs in by_ep.items():
        tot = sum(int(r["n_out"]) for r in rs)
        if tot <= 0 or tot != eps[ep] or any(int(r["ep_tokens"]) != tot for r in rs):
            raise ValueError(f"episode {ep}: output tokens of its rows {tot} != norm_meta {eps[ep]} / row ep_tokens")
        for r in rs:
            w = float(r["weight"])
            if not math.isfinite(w) or abs(w - int(r["n_out"]) / tot) > TOL:
                raise ValueError(f"episode {ep} turn {r.get('turn')}: weight {w} != n_out/ep_tokens {int(r['n_out'])}/{tot}")
        if abs(sum(float(r["weight"]) for r in rs) - 1.0) > 1e-6:
            raise ValueError(f"episode {ep}: weights sum to {sum(float(r['weight']) for r in rs)}, not 1")
    return len(by_ep), N


def check_mean_weight(mean_w: float, M: int, N: int) -> None:
    if abs(mean_w - M / N) > 1e-9:
        raise ValueError(f"mean sample weight {mean_w} != M/N = {M}/{N}")


def check_row_tokens(row: dict, n_loss_tokens: int) -> None:
    """dataset side: the tokens the loss is taken over must be the ones the weight was built from (rows that pass gate A)"""
    if int(row["n_out"]) != n_loss_tokens:
        raise RuntimeError(f"episode_token: {row.get('episode')}:{row.get('turn')} has {n_loss_tokens} loss tokens, "
                           f"its weight was built from n_out={row['n_out']}")


# ---- single-domain trainer (train_verl.py without --mopd_config): the paper's RoboCasa trainer, verbatim ----

def rank_rows(plan: list, rank: int, n_rows: int, global_batch: int) -> tuple[list[int], dict[int, int], list[int]]:
    """(real rows, {step: padding row}, real + padding rows) of one rank. A rank with padding entries in a step trains
    that step's first row with weight 0, so every rank runs the same collectives."""
    real = sorted({i for s in range(len(plan)) for i in plan[s][rank] if i < n_rows})
    pad_row = {s: s * global_batch for s in range(len(plan)) if any(i >= n_rows for i in plan[s][rank])}
    return real, pad_row, sorted(set(real) | set(pad_row.values()))


def local_episode_tokens(mine: list[int], episode_of, n_tokens) -> dict[str, int]:
    """This rank's share of the episode token totals N_ep, summed over ALL its rows including padding rows, as the
    paper's trainer did: an episode whose row pads another rank's tail step is counted once more per padding rank.
    The trainer all-gathers and adds these dicts."""
    loc: dict[str, int] = {}
    for i in mine:
        loc[episode_of(i)] = loc.get(episode_of(i), 0) + n_tokens(i)
    return loc


def episode_token_coef(ep_tokens: int, step: int, global_batch: int, n_rows: int, m_ep: int) -> float:
    """c_s = 1 / (N_ep * E_step), E_step = n_real(step) * M / N with the step's own real row count (smaller on the
    tail step), as the paper's trainer did."""
    n_step = len(range(step * global_batch, min((step + 1) * global_batch, n_rows)))
    return 1.0 / (ep_tokens * (n_step * m_ep / n_rows))


def gate_a_rerender(mode: str, mopd: bool) -> bool:
    """--gate_a_rerender: when the first render misses vLLM's prompt ids, try images-before-text once more. auto = on
    for MOPD (the MOPD trainer did this) and off for single-domain RL (the paper's single-domain trainers did not: a
    mismatch gets weight 0 directly)."""
    if mode == "auto":
        return mopd
    return mode == "on"
