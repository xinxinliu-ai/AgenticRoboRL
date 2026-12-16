#!/usr/bin/env python3
# Copyright 2026 The AgenticRoboRL Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Validate LIBERO task initial states before allocating model GPU memory."""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Callable


def _parse_int_set(value: str) -> list[int]:
    values: set[int] = set()
    for part in value.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            start_text, end_text = token.split("-", 1)
            start, end = int(start_text), int(end_text)
            if end < start:
                raise argparse.ArgumentTypeError(f"descending range is invalid: {token}")
            values.update(range(start, end + 1))
        else:
            values.add(int(token))
    if not values or min(values) < 0:
        raise argparse.ArgumentTypeError("task ids must be non-negative")
    return sorted(values)


def check_suite(
    suite_name: str,
    task_ids: list[int],
    get_suite: Callable[[str], Any],
) -> dict[str, Any]:
    suite = get_suite(suite_name)()
    task_count = int(suite.get_num_tasks())
    invalid_ids = [task_id for task_id in task_ids if task_id >= task_count]
    if invalid_ids:
        raise RuntimeError(
            f"{suite_name} has {task_count} tasks; requested invalid ids {invalid_ids}"
        )

    trial_counts = {
        str(task_id): len(suite.get_task_init_states(task_id)) for task_id in task_ids
    }
    empty_ids = [int(task_id) for task_id, count in trial_counts.items() if count == 0]
    if empty_ids:
        raise RuntimeError(
            f"{suite_name} has no initialization states for task ids {empty_ids}; "
            "synchronize the official LIBERO-Pro assets before evaluation"
        )
    return {
        "suite": suite_name,
        "task_count": task_count,
        "selected_trial_counts": trial_counts,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--libero-type", choices=["standard", "pro", "plus"], required=True)
    parser.add_argument("--suite", action="append", required=True)
    parser.add_argument("--tasks", type=_parse_int_set, default=_parse_int_set("0-9"))
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    os.environ["LIBERO_TYPE"] = args.libero_type
    from rlinf.envs.libero.utils import benchmark

    reports = [
        check_suite(suite, args.tasks, benchmark.get_benchmark)
        for suite in dict.fromkeys(args.suite)
    ]
    print(json.dumps({"libero_type": args.libero_type, "suites": reports}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
