#!/usr/bin/env python3
"""Measure your model server's generation throughput and print the --planner-timeout-s value to use.

The per-episode wall-clock limit shipped in runner/settings.env was calibrated on our reference
hardware. On slower GPUs, long episodes hit that limit and are counted as failures, which deflates
the success rate without any change in model quality (see docs/evaluation.md). This script sends a
fixed request matching the evaluation's load to your (OpenAI-compatible, e.g. vLLM) model server,
measures the generation throughput per request, and scales the default limit accordingly.

Usage:
    python scripts/speed_check.py --base-url http://localhost:8000/v1 --model <served-model-name>

Methodology (identical to how the reference value was measured): each of the 4 concurrent requests
(configurable via --concurrency) carries a ~110k-token prompt and asks for 1,500 output tokens;
throughput per request = completion tokens / total request seconds (prefill included). The prompts
differ from the first token on, so prefix caching cannot make them share work.
"""

import argparse
import json
import math
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REFERENCE_TOKS_PER_S = 160  # our reference hardware, measured with this same script and load
PROMPT_CHARS = 440_000      # ~110k tokens at ~4 characters/token
OUTPUT_TOKENS = 1_500
CONCURRENCY = 4             # matches default --max-num-seqs 4 during evaluation


def default_timeout(settings_env: Path) -> int:
    """Read the default --planner-timeout-s out of runner/settings.env."""
    match = re.search(r"--planner-timeout-s\s+(\d+)", settings_env.read_text())
    if not match:
        sys.exit(f"could not find --planner-timeout-s in {settings_env}")
    return int(match.group(1))


def build_prompt(worker: int, chars: int) -> str:
    """Deterministic long filler text; the worker index makes each prompt unique from line one."""
    lines = [f"Transcript copy {worker}. Count every line below and report only the total count."]
    i = 0
    while sum(len(l) + 1 for l in lines) < chars:
        lines.append(
            f"line {worker}-{i:06d}: sensor frame accepted; queue depth {i % 97}; "
            f"retries {i % 7}; checksum ok."
        )
        i += 1
    return "\n".join(lines)


def one_request(base_url: str, model: str, worker: int, timeout_s: float) -> tuple[int, float]:
    """Send one fixed request; return (completion_tokens, elapsed_seconds)."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": build_prompt(worker, PROMPT_CHARS)}],
        "max_tokens": OUTPUT_TOKENS,
        "temperature": 1.0,
        # vLLM honors this and keeps generating to max_tokens; servers that reject it get a retry.
        "ignore_eos": True,
    }
    for attempt in ("with-ignore-eos", "plain"):
        data = json.dumps(body).encode()
        req = urllib.request.Request(
            base_url.rstrip("/") + "/chat/completions",
            data=data,
            headers={"Content-Type": "application/json", "Authorization": "Bearer none"},
        )
        start = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                payload = json.load(resp)
            break
        except urllib.error.HTTPError as err:
            if attempt == "with-ignore-eos" and err.code == 400:
                body.pop("ignore_eos", None)  # the server rejected the extra field
                continue
            sys.exit(f"request failed ({err.code}): {err.read().decode(errors='replace')[:500]}")
    elapsed = time.monotonic() - start
    completion = payload["usage"]["completion_tokens"]
    return completion, elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://localhost:8000/v1",
                        help="OpenAI-compatible endpoint of your model server")
    parser.add_argument("--model", required=True, help="served model name")
    parser.add_argument("--settings", default=str(Path(__file__).parent.parent / "runner" / "settings.env"),
                        help="settings file to read the default --planner-timeout-s from")
    parser.add_argument("--request-timeout-s", type=float, default=3600,
                        help="give up on a single request after this long")
    parser.add_argument("--concurrency", type=int, default=CONCURRENCY,
                        help=f"concurrent requests to send (default: {CONCURRENCY}, matching --max-num-seqs 4)")
    args = parser.parse_args()

    default = default_timeout(Path(args.settings))
    concurrency = max(1, args.concurrency)

    print(f"Sending {concurrency} concurrent requests "
          f"(~110k-token prompt, {OUTPUT_TOKENS} output tokens each) ...", flush=True)
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(
            lambda w: one_request(args.base_url, args.model, w, args.request_timeout_s),
            range(concurrency),
        ))

    per_request = [tokens / max(seconds, 1e-6) for tokens, seconds in results]
    yours = max(sum(per_request) / max(len(per_request), 1), 1e-6)
    short = [tokens for tokens, _ in results if tokens < OUTPUT_TOKENS]
    if short:
        print(f"note: {len(short)} request(s) stopped early ({short} tokens); "
              f"throughput is still computed from the actual counts.")

    print(f"Your throughput : {yours:.0f} tok/s per request   "
          f"(reference hardware: {REFERENCE_TOKS_PER_S} tok/s)")
    print(f"Default --planner-timeout-s ({Path(args.settings).name}): {default}")
    if yours >= REFERENCE_TOKS_PER_S:
        print(f"Recommended     : --planner-timeout-s {default}   "
              f"(your hardware is at least as fast as the reference; keep the default)")
    else:
        scaled = default * REFERENCE_TOKS_PER_S / yours
        recommended = math.ceil(scaled / 100) * 100
        print(f"Recommended     : --planner-timeout-s {recommended}   "
              f"(= default × {REFERENCE_TOKS_PER_S}/{yours:.0f}, rounded up)")


if __name__ == "__main__":
    main()
