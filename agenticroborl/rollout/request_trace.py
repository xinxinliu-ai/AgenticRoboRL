"""Per-execution request tracking for episode output-length accounting: which model requests an episode attempt issued, and how
many tokens each one really generated -- also when a request finishes after the episode was terminated and packed.

Only active when the planner URL carries an execution id (runner/gpu_driver.sh with RL_TRACK_REQUESTS=1):
    http://127.0.0.1:<proxy>/ep/<cell key>/x/<exec id>/v1
Without it the proxy behaves exactly as before (no files below are written).

Layout, beside the cells of one GPU run (outside every cell dir, so the planner's file tools never see it):
    <out root>/_rl_requests/current/<cell flat>      exec id of the cell's current execution (runner/gpu_driver.sh)
    <out root>/_rl_requests/<exec>/exec.json         {"exec", "cell_key", "t_start", ...}     (runner/gpu_driver.sh)
    <out root>/_rl_requests/<exec>/exec_end.json     {"exec", "t_end", "rc"}                   (runner/gpu_driver.sh)
    <out root>/_rl_requests/<exec>/<rid>.start.json  written by the proxy when the request arrives
    <out root>/_rl_requests/<exec>/<rid>.end.json    written by the proxy when it is answered / fails / is cancelled
    <out root>/_rl_requests/<exec>/<rid>.late.json.gz  record of a request answered after the cell was sealed
    <out root>/_rl_requests/<exec>/sealed.json       written by the packing step just before the cell is packed
    <out root>/_rl_requests/<exec>/sealed_turns.json the rl_turns files inside the packed tar
The training candidates stay what the tar holds; everything else is bookkeeping and is never trained on.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

TRACK_DIR = "_rl_requests"
EXEC_RE = re.compile(r"^[A-Za-z0-9_.-]{6,80}$")
RID_RE = re.compile(r"^[0-9a-f]{32}$")

# end.json "generation": how much the request generated is known ("recorded" with n_output, or "none" = nothing was
# generated, e.g. a refused connection) or not ("unknown": timed out / cancelled / 5xx / transport error mid-request)
GEN_KNOWN = ("recorded", "none")


def split_key(key: str) -> tuple[str, str | None]:
    """'<cell key>/x/<exec>' -> (cell key, exec); a plain cell key -> (key, None). Refuses a malformed exec id."""
    parts = key.split("/")
    if len(parts) >= 3 and parts[-2] == "x":
        ex = parts[-1]
        if not EXEC_RE.match(ex):
            raise ValueError(f"bad execution id {ex!r}")
        return "/".join(parts[:-2]), ex
    return key, None


def cell_flat(cell_key: str) -> str:
    return cell_key.replace("/", "__")


def track_root(out_root: Path) -> Path:
    return Path(out_root) / TRACK_DIR


def exec_dir(out_root: Path, ex: str) -> Path:
    return track_root(out_root) / ex


def current_exec(out_root: Path, cell_key: str) -> str | None:
    p = track_root(out_root) / "current" / cell_flat(cell_key)
    try:
        return p.read_text().strip() or None
    except OSError:
        return None


def write_json_atomic(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, separators=(",", ":"), sort_keys=True))
    os.replace(tmp, path)


def read_json(path: Path) -> Any | None:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
