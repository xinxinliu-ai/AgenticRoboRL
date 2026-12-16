#!/usr/bin/env python3
"""Pool and deterministically shuffle per-domain frozen SFT indices for dual-domain Mixed SFT.

Pools multiple per-domain JSONL turn indices (for example, LIBERO-PRO ``train_index.jsonl``
with 40,047 turns and RoboCasa ``train_index.jsonl`` with 15,734 turns), optionally verifies
each source file against its sibling ``SHA256SUMS.txt``, asserts key uniqueness across all
sources, shuffles once with ``random.Random(seed)``, and writes the pooled index together
with its SHA-256 checksum.

Examples:
    # Epoch 1 (default seed 3407 -> mix_index.jsonl)
    python -m agenticroborl.trainer.sft.mopd.build_mix_index \\
        --inputs /path/to/libero/train_index.jsonl /path/to/robocasa/train_index.jsonl \\
        --output-dir /path/to/mixed_freeze --seed 3407 --verify-sha256

    # Epoch 2 (seed 3408 -> mix_index_ep2.jsonl)
    python -m agenticroborl.trainer.sft.mopd.build_mix_index \\
        --inputs /path/to/libero/train_index.jsonl /path/to/robocasa/train_index.jsonl \\
        --output-dir /path/to/mixed_freeze --seed 3408 \\
        --output-name mix_index_ep2.jsonl --sha256-name SHA256SUMS_ep2.txt
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
from pathlib import Path


def _verify_file_sha256(index_path: Path) -> str:
    sums_path = index_path.parent / "SHA256SUMS.txt"
    if not sums_path.is_file():
        raise FileNotFoundError(f"--verify-sha256 requested but {sums_path} does not exist")
    sums: dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) >= 2:
            sums[parts[1]] = parts[0]
    digest = hashlib.sha256(index_path.read_bytes()).hexdigest()
    expected = sums.get(index_path.name) or sums.get(f"./{index_path.name}")
    if expected != digest:
        raise ValueError(
            f"SHA-256 mismatch for {index_path}: computed {digest}, expected {expected}"
        )
    return digest


def build_mix_index(
    inputs: list[str | os.PathLike[str]],
    output_dir: str | os.PathLike[str],
    *,
    output_name: str = "mix_index.jsonl",
    sha256_name: str = "SHA256SUMS.txt",
    seed: int = 3407,
    verify_sha256: bool = False,
    expected_total: int | None = None,
    batch_size: int = 64,
) -> dict[str, object]:
    """Pool per-domain JSONL indices, verify uniqueness, shuffle, and write output + SHA-256."""
    if not inputs:
        raise ValueError("at least one input index file is required")

    rows: list[str] = []
    source_counts: dict[str, int] = {}
    for raw_path in inputs:
        path = Path(raw_path)
        if verify_sha256:
            _verify_file_sha256(path)
        part = [line.rstrip("\n") for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        for line in part:
            obj = json.loads(line)
            for required in ("key", "episode", "pos", "turn"):
                if required not in obj:
                    raise ValueError(f"row in {path} is missing required field {required!r}")
        source_counts[str(path)] = len(part)
        rows.extend(part)

    if expected_total is not None and len(rows) != expected_total:
        raise ValueError(f"expected {expected_total} total rows, got {len(rows)}")

    keys = [json.loads(line)["key"] for line in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate sample keys detected across input indices")

    random.Random(seed).shuffle(rows)

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    out_file = out_root / output_name
    out_file.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")

    digest = hashlib.sha256(out_file.read_bytes()).hexdigest()
    sha_file = out_root / sha256_name
    sha_file.write_text(f"{digest}  {output_name}\n", encoding="utf-8")

    window = rows[: batch_size * 100]
    prefix_counts = collections.Counter(
        str(json.loads(line)["key"]).split("_", 1)[0].split(":", 1)[0] for line in window
    )
    prefix_shares = {
        prefix: round(count / len(window), 4) for prefix, count in sorted(prefix_counts.items())
    } if window else {}

    return {
        "output_file": str(out_file),
        "sha256_file": str(sha_file),
        "sha256": digest,
        "total_rows": len(rows),
        "seed": seed,
        "source_counts": source_counts,
        "first_100_batches_prefix_shares": prefix_shares,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pool and deterministically shuffle per-domain SFT turn indices."
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="Input per-domain JSONL index files (e.g., LIBERO-PRO + RoboCasa).",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where the pooled index and SHA256SUMS file will be written.",
    )
    parser.add_argument(
        "--output-name",
        default="mix_index.jsonl",
        help="Output JSONL filename (default: mix_index.jsonl; e.g. mix_index_ep2.jsonl for epoch 2).",
    )
    parser.add_argument(
        "--sha256-name",
        default="SHA256SUMS.txt",
        help="Output SHA-256 checksum filename (default: SHA256SUMS.txt).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=3407,
        help="Deterministic shuffle seed (default: 3407 for epoch 1; use 3408 for epoch 2).",
    )
    parser.add_argument(
        "--verify-sha256",
        action="store_true",
        help="Verify each input file against a sibling SHA256SUMS.txt before pooling.",
    )
    parser.add_argument(
        "--expected-total",
        type=int,
        default=None,
        help="Optional assertion on total pooled row count (e.g., 55781).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Global batch size used to report domain shares in the first 100 batches.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    summary = build_mix_index(
        inputs=args.inputs,
        output_dir=args.output_dir,
        output_name=args.output_name,
        sha256_name=args.sha256_name,
        seed=args.seed,
        verify_sha256=args.verify_sha256,
        expected_total=args.expected_total,
        batch_size=args.batch_size,
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
