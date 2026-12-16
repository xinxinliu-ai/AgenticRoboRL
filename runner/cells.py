#!/usr/bin/env python3
# Copyright 2026 The AgenticRoboRL Authors.
# Licensed under the Apache License, Version 2.0.
"""Cell bookkeeping for the LIBERO-PRO Qwen baseline (node_launcher.sh / gpu_driver.sh).

Lives outside the pinned official RPent checkout: nothing here touches the
planner, the prompt, or the tools.

The matrix is HarnessVLA's `pro-paper-core` protocol (Appendix C.2 / Table 10):
eight suites x tasks 0-9 x evaluation seeds 1-10 = 800 episodes.

  suites     print the eight suites
  cells      print one node's still-unmeasured cells, "<suite> <task> <seed>" per line
  mirror     copy finished cells to the shared-storage mirror, one tar per cell
  aggregate  per-suite success table over every driver's transcripts

A cell is measured once some driver's transcript for it carries a verdict; a
transcript that only records an infrastructure fault leaves the cell pending.
"""

from __future__ import annotations

import argparse
import os
import json
import re
import shutil
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Iterable

# HarnessVLA Appendix C.2 / Table 10: eight Task-T / Position-S cells.
SUITES: tuple[str, ...] = tuple(
    f"libero_{group}_{kind}"
    for group in ("spatial", "object", "goal", "10")
    for kind in ("task", "swap")
)

# A fault outside the planner: the episode never got a fair chance and is re-run.
_INFRASTRUCTURE = (
    "connection refused", "connection error", "connection reset", "apiconnectionerror",
    "server disconnected", "remote end closed", "read timeout", "readtimeout",
    "temporarily unavailable", "service unavailable", "bad gateway",
    "internal server error", "cuda", "out of memory", "no such device", "env server",
    "environment server", "failed to start", "address already in use", "broken pipe",
    "killed", "mujoco", "egl",
)
_INFRASTRUCTURE_STATUS = re.compile(r"(?<!\d)(?:502|503|504)(?!\d)")
_CONTEXT_OVERFLOW = (
    "maximum context length", "context length is", "context window",
    "context_length_exceeded", "prompt is too long", "too many tokens",
    # The server's per-prompt image cap is the same kind of limit as the token one: the episode ran
    # until the prompt no longer fit, which is a recorded unsolved episode, not a broken machine.
    "image(s) may be provided", "may be provided in one prompt",
)


def classify_failure(error: str | None) -> str | None:
    """None (finished), context_overflow, infrastructure, or agent."""
    if not error:
        return None
    text = str(error).lower()
    if any(pattern in text for pattern in _CONTEXT_OVERFLOW):
        return "context_overflow"
    if any(pattern in text for pattern in _INFRASTRUCTURE) or _INFRASTRUCTURE_STATUS.search(text):
        return "infrastructure"
    return "agent"
TASKS = tuple(range(10))
SEEDS = tuple(range(1, 11))
Cell = tuple[str, int, int]

_TRANSCRIPT = re.compile(
    r"/(?P<suite>libero_[a-z0-9_]+)/task_(?P<task>\d+)/seed_(?P<seed>\d+)(?:/attempt_\d+)?"
    r"/transcript_[^/]+\.json$"
)


def all_cells() -> list[Cell]:
    """Every cell, seed-major so that an interrupted run is an even sample."""
    return [(suite, task, seed) for seed in SEEDS for task in TASKS for suite in SUITES]


def node_cells(node_index: int, node_count: int) -> list[Cell]:
    """Deal the matrix round-robin: every node gets every suite, task and seed.

    Each row of len(SUITES) cells starts one node further on, so that a node count dividing
    len(SUITES) (8 nodes, 8 suites) does not give every node a single suite.
    """
    if not 0 <= node_index < node_count:
        raise ValueError(f"node index {node_index} outside 0..{node_count - 1}")
    return [cell for index, cell in enumerate(all_cells())
            if (index + index // len(SUITES)) % node_count == node_index]


def find_transcripts(roots: Iterable[Path], run_glob: str) -> list[Path]:
    found: list[Path] = []
    for root in roots:
        for run_dir in sorted(root.glob(run_glob)):
            found.extend(
                path
                for path in sorted(run_dir.rglob("transcript_*.json"))
                if _TRANSCRIPT.search(path.as_posix())
            )
    return found


def read_verdict(path: Path) -> dict[str, Any]:
    """One transcript's verdict; a record without ``solved`` is not a measurement."""
    match = _TRANSCRIPT.search(path.as_posix())
    assert match, path
    row: dict[str, Any] = {
        "suite": match["suite"],
        "task": int(match["task"]),
        "seed": int(match["seed"]),
        "transcript": str(path),
    }
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(record, dict):
            raise ValueError("transcript root must be a JSON object")
    except (OSError, ValueError) as exc:
        return {**row, "failure_kind": "infrastructure", "solved": None, "error": f"unreadable: {exc}"}
    error = record.get("agent_error")
    kind = "infrastructure" if "solved" not in record else classify_failure(error)
    return {
        **row,
        "failure_kind": kind,
        "solved": None if kind == "infrastructure" else bool(record.get("solved")),
        "elapsed_s": record.get("elapsed_s"),
        "error": str(error) if error else None,
    }


def measured(rows: Iterable[dict[str, Any]]) -> tuple[dict[Cell, dict[str, Any]], list[Cell]]:
    """One verdict per cell (first path wins) and the cells that have several."""
    verdicts: dict[Cell, dict[str, Any]] = {}
    duplicates: list[Cell] = []
    for row in sorted(rows, key=lambda item: item["transcript"]):
        if row["failure_kind"] == "infrastructure":
            continue
        cell = (row["suite"], row["task"], row["seed"])
        if cell in verdicts:
            duplicates.append(cell)
        else:
            verdicts[cell] = row
    return verdicts, duplicates


def _mirror_cell(seed_dir: Path, transcript: Path, target_dir: Path) -> None:
    # The shared-storage mount creates ~2 small files/s and refuses seeks, while a
    # 100-turn cell is ~800 files: ship one streamed tar plus the transcript.
    target_dir.mkdir(parents=True, exist_ok=True)

    def publish(temporary: Path, final: Path) -> None:
        final.unlink(missing_ok=True)  # a shared-mount rename does not replace a file
        temporary.rename(final)

    temporary = target_dir / f"cell.{os.getpid()}.tar.tmp"
    temporary.unlink(missing_ok=True)
    with tarfile.open(temporary, "w|") as archive:
        archive.add(seed_dir, arcname=seed_dir.name)
    publish(temporary, target_dir / "cell.tar")
    # The transcript goes last: its presence marks the mirrored cell as whole.
    temporary = target_dir / f"{transcript.name}.{os.getpid()}.tmp"
    temporary.unlink(missing_ok=True)
    shutil.copyfile(transcript, temporary)
    publish(temporary, target_dir / transcript.name)


def mirror(local_root: Path, mirror_root: Path, run_glob: str, state_dir: Path, settle_s: float) -> int:
    copied = 0
    for transcript in find_transcripts([local_root], run_glob):
        stat = transcript.stat()
        if time.time() - stat.st_mtime < settle_s:
            continue  # the episode may still be writing its video and logs
        relative = transcript.parent.relative_to(local_root)
        stamp = f"{stat.st_mtime_ns} {stat.st_size}"
        marker = state_dir / (relative.as_posix().replace("/", "__") + ".done")
        if marker.is_file() and marker.read_text() == stamp:
            continue
        _mirror_cell(transcript.parent, transcript, mirror_root / relative)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(stamp)
        copied += 1
    return copied


def aggregate(roots: list[Path], run_glob: str) -> dict[str, Any]:
    rows = [read_verdict(path) for path in find_transcripts(roots, run_glob)]
    verdicts, duplicates = measured(rows)
    infrastructure = {
        (row["suite"], row["task"], row["seed"])
        for row in rows
        if row["failure_kind"] == "infrastructure"
    } - set(verdicts)

    def summarise(cells: list[Cell]) -> dict[str, Any]:
        seen = [verdicts[cell] for cell in cells if cell in verdicts]
        solved = sum(bool(row["solved"]) for row in seen)
        elapsed = [row["elapsed_s"] for row in seen if row.get("elapsed_s") is not None]
        complete = len(seen) == len(cells)
        summary: dict[str, Any] = {
            "planned_cells": len(cells),
            "valid_rollouts": len(seen),
            "solved": solved,
            "agent_failures": sum(row["failure_kind"] == "agent" for row in seen),
            "context_overflows": sum(row["failure_kind"] == "context_overflow" for row in seen),
            "infrastructure_only": sum(cell in infrastructure for cell in cells),
            "missing_rollouts": len(cells) - len(seen),
            "complete": complete,
            "mean_elapsed_s": sum(elapsed) / len(elapsed) if elapsed else None,
        }
        # No headline rate from an unfinished matrix.
        rate = solved / len(seen) if seen else None
        summary["success_rate" if complete else "provisional_success_rate"] = rate
        return summary

    cells = all_cells()
    return {
        "protocol": "pro-paper-core",
        "suites": {
            suite: summarise([cell for cell in cells if cell[0] == suite]) for suite in SUITES
        },
        "perturbations": {
            kind: summarise([cell for cell in cells if cell[0].endswith("_" + kind)])
            for kind in ("task", "swap")
        },
        "total": summarise(cells),
        "duplicate_verdicts": [list(cell) for cell in duplicates],
    }


def _table(report: dict[str, Any]) -> str:
    lines = ["| cells | solved / valid | rate | agent errors | overflow | missing |", "|---|---|---|---|---|---|"]
    groups = {**report["suites"], **{f"all *_{k}": v for k, v in report["perturbations"].items()}, "TOTAL": report["total"]}
    for name, item in groups.items():
        rate = item.get("success_rate", item.get("provisional_success_rate"))
        shown = "-" if rate is None else f"{100 * rate:.1f}%" + ("" if item["complete"] else " (provisional)")
        lines.append(
            f"| {name} | {item['solved']} / {item['valid_rollouts']} | {shown} | {item['agent_failures']} "
            f"| {item['context_overflows']} | {item['missing_rollouts']} |"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("suites")
    commands.add_parser("verdict").add_argument("transcript", type=Path)
    for name in ("cells", "mirror", "aggregate"):
        command = commands.add_parser(name)
        command.add_argument("--run-glob", required=True, help="driver run ids, e.g. 'eval-*-<batch>'")
        if name == "mirror":
            command.add_argument("--local-root", type=Path, required=True)
            command.add_argument("--mirror-root", type=Path, required=True)
            command.add_argument("--state-dir", type=Path, required=True)
            command.add_argument("--settle-s", type=float, default=120.0)
            continue
        command.add_argument("--root", type=Path, action="append", required=True, help="outputs/model_screen dir; repeatable")
        if name == "cells":
            command.add_argument("--node-index", type=int, required=True)
            command.add_argument("--node-count", type=int, required=True)
        else:
            command.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.command == "verdict":
        if not args.transcript.is_file():
            print("no transcript")
            return 1
        row = read_verdict(args.transcript.resolve())
        print(f"solved={row['solved']} kind={row['failure_kind']} elapsed_s={row.get('elapsed_s')} error={row.get('error')}")
        return 1 if row["failure_kind"] == "infrastructure" else 0
    if args.command == "suites":
        print("\n".join(SUITES))
        return 0
    if args.command == "mirror":
        print(mirror(args.local_root, args.mirror_root, args.run_glob, args.state_dir, args.settle_s))
        return 0
    if args.command == "cells":
        rows = [read_verdict(path) for path in find_transcripts(args.root, args.run_glob)]
        done, _ = measured(rows)
        for suite, task, seed in node_cells(args.node_index, args.node_count):
            if (suite, task, seed) not in done:
                print(suite, task, seed)
        return 0
    report = aggregate(args.root, args.run_glob)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(_table(report))
    return 0 if report["total"]["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
