#!/usr/bin/env python3
# Copyright 2026 The AgenticRoboRL Authors.
# Licensed under the Apache License, Version 2.0.
"""Bookkeeping for SFT data collection: task x scene x attempt.

Unlike cells.py (one verdict per (suite, task, seed)), a collection cell is one
ATTEMPT: outputs live under <run>/<suite>/task_XX/seed_XXX/attempt_KK/. A scene
may be tried several times (different --generation-seed), and several successes
per scene may be accepted.

  status   per-task / per-scene counts from every transcript found
  round    print the next round's queue: "<suite> <task> <seed> <attempt>" lines
  verdict  one transcript's verdict (exit 1 = no verdict, i.e. infrastructure)
  mirror   ship finished attempts to the shared-storage mirror, one tar per attempt
  manifest write manifest.jsonl (one line per attempt) and the accepted list

Seed guard: only TRAIN_SEEDS are ever queued or accepted; anything else is an
error, never a silent skip.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cells import _mirror_cell, classify_failure  # noqa: E402

# --- the collection: set in settings.env, read from the environment ------------
SUITE = os.environ.get("SD_SUITE", "libero_object_task")
TASKS = tuple(range(10))
TRAIN_SEEDS = tuple(range(int(os.environ.get("SD_SEED_LO", 11)), int(os.environ.get("SD_SEED_HI", 44)) + 1))
FORBIDDEN_SEEDS = tuple(range(0, 11)) + tuple(range(45, 50))  # exam 1-10, memory 0, reserved 45-49
TARGET_PER_TASK = int(os.environ.get("SD_TARGET_PER_TASK", 20))
MAX_ACCEPT_PER_SCENE = int(os.environ.get("SD_MAX_ACCEPT_PER_SCENE", 2))
MAX_ATTEMPTS_PER_SCENE = int(os.environ.get("SD_MAX_ATTEMPTS_PER_SCENE", 5))
GENERATION_SEED_BASE = int(os.environ.get("SD_GENERATION_SEED_BASE", 3407))

Scene = tuple[str, int, int]  # (suite, task, seed)

_ATTEMPT = re.compile(
    r"/(?P<suite>libero_[a-z0-9_]+)/task_(?P<task>\d+)/seed_(?P<seed>\d+)/attempt_(?P<attempt>\d+)"
    r"/transcript_[^/]+\.json$"
)


def check_seed(seed: int) -> int:
    if seed in FORBIDDEN_SEEDS or seed >= 50 or seed not in TRAIN_SEEDS:
        raise SystemExit(f"seed {seed} is not a training seed (allowed {TRAIN_SEEDS[0]}-{TRAIN_SEEDS[-1]}; "
                         "1-10 exam, 0 memory source, 45-49 reserved, >=50 wraps)")
    return seed


def generation_seed(attempt: int) -> int:
    """A different sampling seed per attempt, so repeats of one scene differ."""
    return GENERATION_SEED_BASE + attempt


def find_transcripts(roots: Iterable[Path], run_glob: str) -> list[Path]:
    found: list[Path] = []
    for root in roots:
        for run_dir in sorted(Path(root).glob(run_glob)):
            found.extend(p for p in sorted(run_dir.rglob("transcript_*.json")) if _ATTEMPT.search(p.as_posix()))
    return found


def read_verdict(path: Path) -> dict[str, Any]:
    m = _ATTEMPT.search(path.as_posix())
    assert m, path
    row: dict[str, Any] = {"suite": m["suite"], "task": int(m["task"]), "seed": int(m["seed"]),
                           "attempt": int(m["attempt"]), "transcript": str(path)}
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rec, dict):
            raise ValueError("transcript root must be a JSON object")
    except (OSError, ValueError) as exc:
        return {**row, "failure_kind": "infrastructure", "solved": None, "error": f"unreadable: {exc}"}
    error = rec.get("agent_error")
    kind = "infrastructure" if "solved" not in rec else classify_failure(error)
    stats = rec.get("stats") or {}
    return {**row, "failure_kind": kind, "solved": None if kind == "infrastructure" else bool(rec.get("solved")),
            "elapsed_s": rec.get("elapsed_s"), "error": str(error) if error else None,
            "turns_used": stats.get("turns_used"), "tool_calls": stats.get("tool_calls"),
            "input_tokens": stats.get("total_input_tokens"), "output_tokens": stats.get("total_output_tokens")}


def accepted(row: dict[str, Any]) -> bool:
    """Eligible for the SFT set: solved, no error, training seed."""
    return bool(row["solved"]) and row["failure_kind"] is None and row["seed"] in TRAIN_SEEDS


def tally(rows: list[dict[str, Any]]) -> dict[str, Any]:
    per_scene: dict[Scene, dict[str, Any]] = {}
    for r in rows:
        if r["suite"] != SUITE:
            continue
        s = per_scene.setdefault((r["suite"], r["task"], r["seed"]), {"attempts": set(), "accepted": 0, "verdicts": 0})
        s["attempts"].add(r["attempt"])
        if r["failure_kind"] != "infrastructure":
            s["verdicts"] += 1
        if accepted(r):
            s["accepted"] += 1
    per_task = {}
    for task in TASKS:
        scenes = {k: v for k, v in per_scene.items() if k[1] == task}
        per_task[task] = {
            "accepted": sum(min(v["accepted"], MAX_ACCEPT_PER_SCENE) for v in scenes.values()),
            "accepted_raw": sum(v["accepted"] for v in scenes.values()),
            "attempts": sum(len(v["attempts"]) for v in scenes.values()),
            "verdicts": sum(v["verdicts"] for v in scenes.values()),
            "scenes_with_success": sum(1 for v in scenes.values() if v["accepted"]),
            "scenes_tried": len(scenes),
        }
    return {"per_task": per_task, "per_scene": per_scene}


def next_round(rows: list[dict[str, Any]], cap: int | None = None, seed: int = 0) -> list[tuple[str, int, int, int]]:
    """The next round's attempts for every task still short of its target.

    Order per task: scenes never tried, then scenes tried without a success (under the
    attempt cap), then scenes with room for a second accepted success. A scene at the
    accept cap is never queued again. Round 1 therefore tries every training scene once.
    """
    t = tally(rows)
    queue: list[tuple[str, int, int, int]] = []
    for task in TASKS:
        need = TARGET_PER_TASK - t["per_task"][task]["accepted"]
        if need <= 0:
            continue
        sc = t["per_scene"]

        def info(s: int) -> dict[str, Any]:
            return sc.get((SUITE, task, s), {"attempts": set(), "accepted": 0})

        untried = [s for s in TRAIN_SEEDS if not info(s)["attempts"]]
        no_success = [s for s in TRAIN_SEEDS if info(s)["attempts"] and info(s)["accepted"] == 0
                      and len(info(s)["attempts"]) < MAX_ATTEMPTS_PER_SCENE]
        room = [s for s in TRAIN_SEEDS if 0 < info(s)["accepted"] < MAX_ACCEPT_PER_SCENE
                and len(info(s)["attempts"]) < MAX_ATTEMPTS_PER_SCENE]
        # Untried scenes are all queued (coverage first); the rest only up to what is missing.
        picks = untried + (no_success + room)[: max(0, need - len(untried))]
        for s in picks:
            queue.append((SUITE, task, s, max(info(s)["attempts"], default=-1) + 1))
    random.Random(seed).shuffle(queue)  # even out task durations across GPUs
    return queue[:cap] if cap else queue


def manifest(rows: list[dict[str, Any]], settings_hash: str, extra: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for r in sorted(rows, key=lambda x: (x["task"], x["seed"], x["attempt"])):
        d = dict(r); d.update(extra); d["settings_sha256"] = settings_hash
        d["generation_seed"] = generation_seed(r["attempt"])
        d["accepted"] = accepted(r)
        d["cell_dir"] = str(Path(r["transcript"]).parent)
        out.append(d)
    return out


def select(rows: list[dict[str, Any]], per_task: int, seed: int = 0) -> list[dict[str, Any]]:
    """The SFT set: per task, `per_task` accepted attempts, one per scene first, drawn at random.

    Distinct scenes are exhausted before any scene contributes a second trajectory, and never
    more than MAX_ACCEPT_PER_SCENE. The draw is seeded so the selection is reproducible.
    """
    rng = random.Random(seed)
    chosen: list[dict[str, Any]] = []
    for task in TASKS:
        by_scene: dict[int, list[dict[str, Any]]] = {}
        for r in rows:
            if r["suite"] == SUITE and r["task"] == task and accepted(r):
                by_scene.setdefault(r["seed"], []).append(r)
        for v in by_scene.values():
            v.sort(key=lambda r: r["attempt"])
        scenes = sorted(by_scene); rng.shuffle(scenes)
        picked: list[dict[str, Any]] = []
        for depth in range(MAX_ACCEPT_PER_SCENE):
            for s in scenes:
                if len(picked) < per_task and depth < len(by_scene[s]):
                    picked.append(by_scene[s][depth])
        chosen.extend(picked)
    return chosen


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verdict").add_argument("transcript", type=Path)
    g = sub.add_parser("genseed"); g.add_argument("attempt", type=int)
    c = sub.add_parser("checkseed"); c.add_argument("seed", type=int)
    for name in ("status", "round", "mirror", "manifest", "select"):
        s = sub.add_parser(name)
        s.add_argument("--run-glob", required=True)
        if name == "mirror":
            s.add_argument("--local-root", type=Path, required=True); s.add_argument("--mirror-root", type=Path, required=True)
            s.add_argument("--state-dir", type=Path, required=True); s.add_argument("--settle-s", type=float, default=120.0)
            continue
        s.add_argument("--root", type=Path, action="append", required=True)
        if name == "round":
            s.add_argument("--cap", type=int); s.add_argument("--shuffle-seed", type=int, default=0)
        if name == "select":
            s.add_argument("--per-task", type=int, default=TARGET_PER_TASK); s.add_argument("--select-seed", type=int, default=0)
            s.add_argument("--out", type=Path, required=True)
        if name == "manifest":
            s.add_argument("--settings", type=Path, required=True); s.add_argument("--out", type=Path, required=True)
            s.add_argument("--extra", type=json.loads, default={})
    a = p.parse_args()

    if a.cmd == "verdict":
        if not a.transcript.is_file():
            print("no transcript"); return 1
        r = read_verdict(a.transcript.resolve())
        print(f"solved={r['solved']} kind={r['failure_kind']} turns={r.get('turns_used')} elapsed_s={r.get('elapsed_s')} error={r.get('error')}")
        return 1 if r["failure_kind"] == "infrastructure" else 0
    if a.cmd == "genseed":
        print(generation_seed(a.attempt)); return 0
    if a.cmd == "checkseed":
        print(check_seed(a.seed)); return 0
    if a.cmd == "mirror":
        n = 0
        import time
        for t in find_transcripts([a.local_root], a.run_glob):
            st = t.stat()
            if time.time() - st.st_mtime < a.settle_s:
                continue
            rel = t.parent.relative_to(a.local_root)
            marker = a.state_dir / (rel.as_posix().replace("/", "__") + ".done"); stamp = f"{st.st_mtime_ns} {st.st_size}"
            if marker.is_file() and marker.read_text() == stamp:
                continue
            _mirror_cell(t.parent, t, a.mirror_root / rel); marker.parent.mkdir(parents=True, exist_ok=True); marker.write_text(stamp); n += 1
        print(n); return 0

    rows = [read_verdict(t) for t in find_transcripts(a.root, a.run_glob)]
    if a.cmd == "status":
        t = tally(rows)
        print("| task | accepted (capped) | raw successes | attempts | verdicts | scenes tried | scenes with success |")
        print("|---|---|---|---|---|---|---|")
        for task, v in t["per_task"].items():
            print(f"| {task} | {v['accepted']} / {TARGET_PER_TASK} | {v['accepted_raw']} | {v['attempts']} | {v['verdicts']} | {v['scenes_tried']} / {len(TRAIN_SEEDS)} | {v['scenes_with_success']} |")
        tot = sum(v["accepted"] for v in t["per_task"].values())
        print(f"\nTOTAL accepted (capped): {tot} / {TARGET_PER_TASK * len(TASKS)}; infra (no verdict): {sum(r['failure_kind'] == 'infrastructure' for r in rows)}")
        return 0
    if a.cmd == "round":
        for suite, task, seed, attempt in next_round(rows, a.cap, a.shuffle_seed):
            check_seed(seed); print(suite, task, seed, attempt)
        return 0
    if a.cmd == "select":
        chosen = select(rows, a.per_task, a.select_seed)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text("".join(json.dumps(r) + "\n" for r in chosen))
        per = {task: sum(1 for r in chosen if r["task"] == task) for task in TASKS}
        scenes = {task: len({r["seed"] for r in chosen if r["task"] == task}) for task in TASKS}
        print("per task:", per); print("distinct scenes:", scenes); print(f"selected {len(chosen)} -> {a.out}")
        bad = [r for r in chosen if not (TRAIN_SEEDS[0] <= r["seed"] <= TRAIN_SEEDS[-1])]
        if bad:
            raise SystemExit(f"{len(bad)} selected rows outside the training seeds")
        return 0
    h = hashlib.sha256(a.settings.read_bytes()).hexdigest()
    lines = manifest(rows, h, a.extra)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("".join(json.dumps(l) + "\n" for l in lines))
    acc = [l for l in lines if l["accepted"]]
    print(f"manifest: {len(lines)} attempts, {len(acc)} accepted -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
