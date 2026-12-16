#!/usr/bin/env python3
# Copyright 2026 The AgenticRoboRL Authors.
# Licensed under the Apache License, Version 2.0.
"""Cell bookkeeping for the LIBERO-Plus benchmark (node_launcher.sh / gpu_driver.sh).

Lives outside the pinned official RPent checkout: nothing here touches the
planner, the prompt, or the tools.

The matrix is the full official LIBERO-Plus benchmark (arXiv 2510.13626): the four suites hold
2,402 / 2,518 / 2,591 / 2,519 perturbed tasks = 10,030, each run ONCE on its initial state 0
(seed 0), as the official protocol does (num_trials_per_task=1). No memory is used, so seed 0
is not held out here.

  suites     print the four suites
  cells      print one node's still-unmeasured cells, "<suite> <task> <seed>" per line
  mirror     copy finished cells to the shared-storage mirror, one tar per cell
  ledger     write the verdicts of the local transcripts to one JSONL file (on shared storage)
  aggregate  success table per suite, perturbation category and difficulty level

A cell is measured once some driver's transcript for it carries a verdict; a
transcript that only records an infrastructure fault leaves the cell pending.
"""

from __future__ import annotations

import argparse
import os
import json
import random
import re
import shutil
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Iterable

# LIBERO-Plus keeps the four standard suite names; each now holds the perturbed tasks (rlinf-liberoplus
# 0.1.5 == the official task_classification.json, verified task by task).
SUITES: tuple[str, ...] = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
TASK_COUNTS: dict[str, int] = {"libero_spatial": 2402, "libero_object": 2518, "libero_goal": 2591, "libero_10": 2519}
CLASSIFICATION = Path(__file__).with_name("libero_plus_task_classification.json")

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
SEEDS = (0,)
Cell = tuple[str, int, int]

_TRANSCRIPT = re.compile(
    r"/(?P<suite>libero_[a-z0-9_]+)/task_(?P<task>\d+)/seed_(?P<seed>\d+)(?:/attempt_\d+)?"
    r"/transcript_[^/]+\.json$"
)


def all_cells() -> list[Cell]:
    """Every cell in one fixed shuffled order: task ids are grouped by perturbation category, so an
    interrupted run is an even sample of suites, categories and levels only when the order is mixed."""
    cells = [(suite, task, seed) for seed in SEEDS for suite in SUITES for task in range(TASK_COUNTS[suite])]
    random.Random(20261003).shuffle(cells)
    return cells


def node_cells(node_index: int, node_count: int) -> list[Cell]:
    """Deal the shuffled matrix round-robin."""
    if not 0 <= node_index < node_count:
        raise ValueError(f"node index {node_index} outside 0..{node_count - 1}")
    return [cell for index, cell in enumerate(all_cells()) if index % node_count == node_index]


def read_ledgers(ledger_dir: Path | None) -> list[dict[str, Any]]:
    """Verdict rows of every ledger file under ``ledger_dir`` (written by ``ledger``)."""
    rows: list[dict[str, Any]] = []
    if ledger_dir is None or not ledger_dir.is_dir():
        return rows
    for path in sorted(ledger_dir.glob("*.jsonl")):
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        for line in text.splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue   # a half-written last line
            if isinstance(row, dict) and {"suite", "task", "seed", "failure_kind", "transcript"} <= set(row):
                rows.append(row)
    return rows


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


_BULKY = (".npy", ".npz")   # depth / point arrays: 364 of 443 MB per cell per episode; not mirrored


def _mirror_cell(seed_dir: Path, transcript: Path, target_dir: Path) -> None:
    # A shared-storage FUSE mount creates ~2 small files/s and refuses seeks, while a
    # 100-turn cell is ~800 files: ship one streamed tar plus the transcript.
    target_dir.mkdir(parents=True, exist_ok=True)

    def publish(temporary: Path, final: Path) -> None:
        final.unlink(missing_ok=True)  # a FUSE-mounted rename does not replace a file
        temporary.rename(final)

    temporary = target_dir / f"cell.{os.getpid()}.tar.tmp"
    temporary.unlink(missing_ok=True)
    with tarfile.open(temporary, "w|") as archive:
        archive.add(seed_dir, arcname=seed_dir.name,
                    filter=lambda info: None if info.name.endswith(_BULKY) else info)
    publish(temporary, target_dir / "cell.tar")
    # The transcript goes last: its presence marks the mirrored cell as whole.
    temporary = target_dir / f"{transcript.name}.{os.getpid()}.tmp"
    temporary.unlink(missing_ok=True)
    shutil.copyfile(transcript, temporary)
    publish(temporary, target_dir / transcript.name)


def _prune_cell(seed_dir: Path, transcript: Path) -> None:
    """After the mirror: keep only the transcript locally (a node holds ~1,250 cells of ~0.45 GB)."""
    for path in seed_dir.iterdir():
        if path == transcript:
            continue
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)


def mirror(local_root: Path, mirror_root: Path, run_glob: str, state_dir: Path, settle_s: float, prune: bool = False) -> int:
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
        if prune and read_verdict(transcript)["failure_kind"] != "infrastructure":
            _prune_cell(transcript.parent, transcript)
            stat = transcript.stat()
            marker.write_text(f"{stat.st_mtime_ns} {stat.st_size}")
        copied += 1
    return copied


def write_ledger(roots: list[Path], run_glob: str, output: Path) -> int:
    """All local verdict rows -> one JSONL file (whole file rewritten: a FUSE mount cannot overwrite in place)."""
    rows = [read_verdict(path) for path in find_transcripts(roots, run_glob)]
    rows = [row for row in rows if row["failure_kind"] != "infrastructure"]
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.unlink(missing_ok=True)
    temporary.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    output.unlink(missing_ok=True)
    temporary.rename(output)
    return len(rows)


def load_classification() -> dict[Cell, tuple[str, Any]]:
    """(suite, task id 0-based, seed) -> (perturbation category, difficulty level 1-5 or None)."""
    table = json.loads(CLASSIFICATION.read_text(encoding="utf-8"))
    out: dict[Cell, tuple[str, Any]] = {}
    for suite in SUITES:
        assert len(table[suite]) == TASK_COUNTS[suite], suite
        for item in table[suite]:
            out[(suite, int(item["id"]) - 1, SEEDS[0])] = (item["category"], item.get("difficulty_level"))
    return out


CATEGORIES = ("Camera Viewpoints", "Robot Initial States", "Language Instructions", "Light Conditions",
              "Background Textures", "Sensor Noise", "Objects Layout")


def aggregate(roots: list[Path], run_glob: str, ledger_dir: Path | None = None) -> dict[str, Any]:
    rows = [read_verdict(path) for path in find_transcripts(roots, run_glob)] + read_ledgers(ledger_dir)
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
    kinds = load_classification()
    return {
        "protocol": "libero-plus-10030-one-trial-initial-state-0",
        "suites": {
            suite: summarise([cell for cell in cells if cell[0] == suite]) for suite in SUITES
        },
        "categories": {
            name: summarise([cell for cell in cells if kinds[cell][0] == name]) for name in CATEGORIES
        },
        "levels": {
            f"level {level}": summarise([cell for cell in cells if kinds[cell][1] == level])
            for level in (1, 2, 3, 4, 5, None)
        },
        "suite_by_category": {
            f"{suite} / {name}": summarise([cell for cell in cells if cell[0] == suite and kinds[cell][0] == name])
            for suite in SUITES for name in CATEGORIES
        },
        "total": summarise(cells),
        "duplicate_verdicts": [list(cell) for cell in set(duplicates)],
    }


def _table(report: dict[str, Any]) -> str:
    lines = ["| cells | solved / valid | rate | agent errors | overflow | missing |", "|---|---|---|---|---|---|"]
    groups = {**report["suites"], **report["categories"], **report["levels"], "TOTAL": report["total"]}
    for name, item in groups.items():
        if name == "Sensor Noise":
            # Run as is: the benchmark blurs only the 256 px agentview_image (the VLA's input);
            # the harness renders the planner's / SAM3's high-resolution images itself, and those stay clean.
            name = "Sensor Noise (noise on the VLA input only)"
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
    for name in ("cells", "mirror", "aggregate", "ledger"):
        command = commands.add_parser(name)
        command.add_argument("--run-glob", required=True, help="driver run ids, e.g. 'plus-<model>-*-<code sha>-<batch>'")
        if name == "mirror":
            command.add_argument("--local-root", type=Path, required=True)
            command.add_argument("--mirror-root", type=Path, required=True)
            command.add_argument("--state-dir", type=Path, required=True)
            command.add_argument("--settle-s", type=float, default=120.0)
            command.add_argument("--prune", action="store_true", help="after the mirror keep only the transcript locally")
            continue
        command.add_argument("--root", type=Path, action="append", default=[], help="outputs dir; repeatable")
        if name == "ledger":
            command.add_argument("--output", type=Path, required=True)
            continue
        command.add_argument("--ledger-dir", type=Path, help="directory of verdict ledgers (*.jsonl) on shared storage")
        if name == "cells":
            command.add_argument("--node-index", type=int, required=True)
            command.add_argument("--node-count", type=int, required=True)
            command.add_argument("--only", type=Path, help='file of "<suite> <task> <seed>" lines: these cells instead of the node\'s share')
            command.add_argument("--exclude", type=Path, help='file of "<suite> <task> <seed>" lines handed to other nodes (take-over); skipped when present')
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
        print(mirror(args.local_root, args.mirror_root, args.run_glob, args.state_dir, args.settle_s, args.prune))
        return 0
    if args.command == "ledger":
        print(write_ledger(args.root, args.run_glob, args.output))
        return 0
    if args.command == "cells":
        rows = [read_verdict(path) for path in find_transcripts(args.root, args.run_glob)] + read_ledgers(args.ledger_dir)
        done, _ = measured(rows)
        if args.only:
            wanted = [(s, int(t), int(e)) for s, t, e in (line.split() for line in args.only.read_text().splitlines() if line.strip())]
        else:
            wanted = node_cells(args.node_index, args.node_count)
        handed_off: set = set()
        if args.exclude and args.exclude.is_file():
            handed_off = {(s, int(t), int(e)) for s, t, e in (line.split() for line in args.exclude.read_text().splitlines() if line.strip())}
        for suite, task, seed in wanted:
            if (suite, task, seed) not in done and (suite, task, seed) not in handed_off:
                print(suite, task, seed)
        return 0
    report = aggregate(args.root, args.run_glob, args.ledger_dir)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(_table(report))
    return 0 if report["total"]["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
