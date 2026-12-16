"""Validated per-call data for MOPD. No reward-based filtering or GPU imports."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parents[3])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
import argparse
import gzip
import hashlib
import json
import math
import os
import random
from pathlib import Path
import sys

from agenticroborl.trainer.mopd.success_boundary import ROBOCASA_TERMINATED, TERMINATED, success_boundary

DOMAINS = {"libero_pro", "robocasa"}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def episode_agent_error(ep, tr=None):
    ep = Path(ep)
    if tr is None:
        transcripts = sorted(ep.glob("transcript_*.json"))
        tr = json.loads(transcripts[0].read_text()) if transcripts else {}
    err = (tr or {}).get("agent_error")
    if err:
        return str(err)
    run_log = ep / "run.log"
    if run_log.is_file():
        try:
            for line in reversed(run_log.read_text(errors="replace").splitlines()):
                for marker in ("agent run failed:", "EXCEPTION in agent loop:"):
                    if marker in line:
                        return line.split(marker, 1)[1].strip()
        except OSError:
            pass
    return None


def load_config(path):
    cfg = json.loads(Path(path).read_text())
    if set(cfg["teachers"]) != DOMAINS:
        raise ValueError("Exactly libero_pro and robocasa teachers must be configured")
    for key in ["student_model", *cfg["teachers"]]:
        value = cfg["student_model"] if key == "student_model" else cfg["teachers"][key]
        if not isinstance(value, str) or not Path(value).is_absolute():
            raise ValueError(f"{key}: require an explicit absolute checkpoint path")
    return cfg


_VERIFIED_IMAGES = set()
_VERIFIED_TEACHER_MANIFESTS = {}


def read_record(row):
    if row["data_source"] not in DOMAINS:
        raise ValueError("Unknown teacher routing key")
    ep = Path(row["episode_dir"]).resolve()
    path = ep / "rl_turns" / row["turn_file"]
    if path.resolve().parent != ep / "rl_turns":
        raise ValueError("Turn path escapes episode")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["record_sha256"]:
        raise ValueError(f"Recorded request changed: {path}")
    rec = json.loads(gzip.decompress(raw))
    if rec.get("policy_version") != row["policy_version"]:
        raise ValueError("Wrong student policy version")
    for field in ["prompt_token_ids", "output_token_ids"]:
        ids = rec.get(field)
        if not isinstance(ids, list) or not ids or any(type(x) is not int or x < 0 for x in ids):
            raise ValueError(f"Invalid {field}")
    probs = rec.get("output_logprobs")
    if not isinstance(probs, list) or len(probs) != len(rec["output_token_ids"]):
        raise ValueError("Missing student log probabilities")
    if any(not isinstance(x, (int, float)) or not math.isfinite(x) or x > 1e-5 for x in probs):
        raise ValueError("Invalid student log probabilities")
    # The recorded sampling distribution must match the temperature-1 training distribution.
    from agenticroborl.rollout.sampling import RL_SAMPLING
    if any(rec.get("sent_sampling", {}).get(k) != v for k, v in RL_SAMPLING.items()):
        raise ValueError("Student rollout does not use the agreed RL_SAMPLING")
    for msg in rec["messages"]:
        content = msg.get("content")
        for item in content if isinstance(content, list) else []:
            if item.get("type") != "image_ref":
                continue
            image = (ep / item["path"]).resolve()
            if not image.is_relative_to(ep):
                raise ValueError("Image path escapes episode")
            st = image.stat()
            img_key = (str(image), st.st_mtime_ns, st.st_size, item["sha1"])
            if img_key not in _VERIFIED_IMAGES:
                if hashlib.sha1(image.read_bytes()).hexdigest() != item["sha1"]:
                    raise ValueError(f"Image checksum mismatch: {image}")
                _VERIFIED_IMAGES.add(img_key)
    return rec


def sample_id(row):
    # Includes domain to prevent identically named tasks from colliding across benchmarks.
    identity = [row[k] for k in ("data_source", "episode", "turn_file", "policy_version", "record_sha256")]
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest()


def episode_task_key(domain, cell):
    """Stable per-task identity, for the per-task (leave-one-out) baseline of the success reward.

    Read from the episode's own CELL_COMPLETE.json, which agenticroborl/trainer/mopd/robot_rollout.py writes with the
    cell it ran. None whenever that file is absent or does not name a task: the rollout verifies a
    finished episode before writing it, and older rounds have no such file. The trainer refuses
    --success_reward on rows without a task key rather than inventing a group for them.
    """
    if not isinstance(cell, dict):
        return None
    if domain == "robocasa":
        name = cell.get("task_name")
        return f"robocasa:{name}" if isinstance(name, str) and name else None
    suite, task = cell.get("suite"), cell.get("task")
    if not isinstance(suite, str) or not suite or type(task) is not int:
        return None
    return f"libero_pro:{suite}:{task}"


def episode_group_metadata(domain, cell):
    """Keep legacy exports readable; explicit attempt metadata opts into scene-level RLOO."""
    if not isinstance(cell, dict) or not ({"attempt", "group_size"} & cell.keys()):
        return {}
    from agenticroborl.trainer.mopd.robot_rollout import validate_cells
    from agenticroborl.trainer.mopd.sampling import reward_group_key
    validate_cells([cell], domain)
    return {"reward_group_key": reward_group_key(cell, domain), "attempt": cell["attempt"],
            "environment_seed": cell["seed"], "group_size": cell["group_size"]}


def validate_eval_episode(ep_dir, domain, returncode, classify_failure):
    """Validate a direct-vLLM evaluation episode without requiring rl_turns/."""
    if domain not in DOMAINS:
        raise ValueError(f"Unknown domain: {domain}")
    ep = Path(ep_dir)
    transcripts = sorted(ep.glob("transcript_*.json"))
    if len(transcripts) != 1:
        raise RuntimeError(f"Evaluation episode exited without a unique final transcript: {ep}")
    tr = json.loads(transcripts[0].read_text())
    agent_error = episode_agent_error(ep, tr)
    failure_kind = classify_failure(agent_error)
    if returncode != 0:
        if not agent_error or failure_kind not in ("agent", "context_overflow"):
            raise RuntimeError(
                f"Evaluation episode infrastructure/process failure: exit {returncode}, {agent_error}"
            )
    if failure_kind == "infrastructure":
        raise RuntimeError(f"Evaluation episode infrastructure failure: {ep}: {agent_error}")
    if domain == "robocasa":
        result_path = ep / "result_robocasa.json"
        if not result_path.exists():
            result_path = ep / "result.json"
        if not result_path.exists():
            raise ValueError(f"Missing RoboCasa simulator result: {ep}")
        result = json.loads(result_path.read_text())
        if result.get("valid") is False and not (
            result.get("termination_reason") == "infrastructure_error"
            and failure_kind in ("agent", "context_overflow")
        ):
            raise ValueError(f"Invalid RoboCasa evaluation result: {ep}")
        success = result.get("success")
    else:
        success = tr.get("solved")
    if type(success) is not bool:
        raise ValueError(f"Missing explicit evaluation task outcome: {ep}")
    return {"data_source": domain, "episode_dir": str(ep), "task_success": success}


def summarize_eval_episodes(roots, classify_failure):
    """Summarize held-out evaluation episodes from transcripts/results without requiring rl_turns/."""
    summary = {domain: {"episodes": 0, "successes": 0} for domain in ("libero_pro", "robocasa")}
    excluded, seen = [], set()
    for domain, root in roots.items():
        if domain not in DOMAINS:
            raise ValueError(f"Unknown domain: {domain}")
        root = Path(root).resolve(strict=True)
        transcripts = sorted({*root.glob("transcript_*.json"), *root.glob("*/transcript_*.json"),
                              *root.glob("*/*/transcript_*.json"), *root.glob("*/*/*/transcript_*.json")})
        transcripts.sort(key=lambda tr_p: (not (tr_p.parent / "CELL_COMPLETE.json").is_file(), str(tr_p)))
        seen_pool_cells = set()
        for transcript in transcripts:
            if any(".stale_" in part or part.endswith(".partial") for part in transcript.relative_to(root).parts):
                continue
            ep = transcript.parent
            key = (domain, str(ep))
            if key in seen:
                raise ValueError(f"Multiple transcripts for one episode: {ep}")
            seen.add(key)
            if ep != root and ep.parent.name.startswith("pool_slot_"):
                marker_p = ep / "CELL_COMPLETE.json"
                if not marker_p.is_file():
                    continue
                try:
                    marker = json.loads(marker_p.read_text())
                    cell_key_val = json.dumps(marker["cell"], sort_keys=True) if "cell" in marker else ep.name
                except (OSError, json.JSONDecodeError):
                    cell_key_val = ep.name
                cell_dir_key = (domain, cell_key_val)
                if cell_dir_key in seen_pool_cells:
                    continue
                seen_pool_cells.add(cell_dir_key)
            try:
                verdict = validate_eval_episode(ep, domain, 0, classify_failure)
            except (RuntimeError, ValueError) as exc:
                excluded.append({"episode": str(ep), "reason": str(exc)})
                continue
            summary[domain]["episodes"] += 1
            if verdict["task_success"]:
                summary[domain]["successes"] += 1
    return summary, excluded


def build_samples(roots, policy_version, classify_failure):
    from concurrent.futures import ThreadPoolExecutor
    rows, excluded, seen = [], [], set()
    tasks_to_process = []
    for domain, root in roots.items():
        if domain not in DOMAINS:
            raise ValueError(f"Unknown domain: {domain}")
        root = Path(root).resolve(strict=True)
        transcripts = sorted({*root.glob("transcript_*.json"), *root.glob("*/transcript_*.json"),
                              *root.glob("*/*/transcript_*.json"), *root.glob("*/*/*/transcript_*.json")})
        # Prefer completed episodes first when deduplicating across pool_slot_* directories.
        transcripts.sort(key=lambda tr_p: (not (tr_p.parent / "CELL_COMPLETE.json").is_file(), str(tr_p)))
        seen_pool_cells = set()
        for transcript in transcripts:
            if any(".stale_" in part or part.endswith(".partial") for part in transcript.relative_to(root).parts):
                continue
            ep = transcript.parent
            key = (domain, str(ep))
            if key in seen:
                raise ValueError(f"Multiple transcripts for one episode: {ep}")
            seen.add(key)
            if ep != root and ep.parent.name.startswith("pool_slot_"):
                marker_p = ep / "CELL_COMPLETE.json"
                if not marker_p.is_file():
                    continue
                try:
                    marker = json.loads(marker_p.read_text())
                    cell_key_val = json.dumps(marker["cell"], sort_keys=True) if "cell" in marker else ep.name
                except (OSError, json.JSONDecodeError):
                    cell_key_val = ep.name
                cell_dir_key = (domain, cell_key_val)
                if cell_dir_key in seen_pool_cells:
                    continue
                seen_pool_cells.add(cell_dir_key)
            tasks_to_process.append((domain, root, ep, transcript))

    def process_one(item):
        domain, root, ep, transcript = item
        rel_ep = ep.relative_to(root).as_posix()
        cache_file = ep / f".cached_rows_v3_{policy_version}.json"
        if (ep / "COMPLETE").is_file() and (ep / "CELL_COMPLETE.json").is_file() and cache_file.is_file():
            try:
                cached = json.loads(cache_file.read_text())
                if isinstance(cached, list) and cached and all("post_success" in r for r in cached):
                    for r in cached:
                        r["episode"] = rel_ep
                        r["episode_dir"] = str(ep)
                        r["sample_id"] = sample_id(r)
                    return ("rows", cached)
            except Exception:
                pass
        tr = json.loads(transcript.read_text())
        agent_error = episode_agent_error(ep, tr)
        failure_kind = classify_failure(agent_error)
        if failure_kind == "infrastructure":
            return ("excluded", {"episode": str(ep), "reason": "infrastructure"})
        if domain == "robocasa":
            # RoboCasa's simulator verdict lives beside the transcript. Existing
            # RL exports may keep the unconverted result as result_robocasa.json.
            result_path = ep / "result_robocasa.json"
            if not result_path.exists():
                result_path = ep / "result.json"
            if not result_path.exists():
                raise ValueError(f"Missing RoboCasa simulator result: {ep}")
            result = json.loads(result_path.read_text())
            if result.get("valid") is False and not (
                result.get("termination_reason") == "infrastructure_error"
                and failure_kind in ("agent", "context_overflow")
            ):
                return ("excluded", {"episode": str(ep), "reason": "invalid_environment_result"})
            success = result.get("success")
        else:
            success = tr.get("solved")
        if type(success) is not bool:
            raise ValueError(f"Missing explicit task outcome: {ep}")
        turns = sorted((ep / "rl_turns").glob("turn_*.json.gz"))
        requests = (tr.get("stats") or {}).get("requests")
        if requests is None and agent_error and failure_kind in ("agent", "context_overflow"):
            # RPent omits usage on an agent exception, including output-token
            # exhaustion. The proxy records each response before forwarding it.
            # Accept these failed trajectories only with a contiguous journal.
            for index, turn in enumerate(turns):
                record = json.loads(gzip.decompress(turn.read_bytes()))
                if turn.name != f"turn_{index:03d}.json.gz" or record.get("turn_index") != index:
                    raise ValueError(f"Incomplete proxy journal after agent failure: {ep}")
            requests = len(turns)
        if type(requests) is not int or requests <= 0 or requests != len(turns):
            raise ValueError(f"Incomplete request recording: {ep}: {requests=} records={len(turns)}")
        records = [json.loads(gzip.decompress(turn.read_bytes())) for turn in turns]
        episode_output_tokens = sum(len(rec.get("output_token_ids") or []) for rec in records)
        # The turn that first reached success, cross-checked between transcript and records. When it cannot be
        # confirmed it stays None (success_turn_unknown says why) and no turn counts as post-success.
        boundary, success_turn_unknown = None, None
        if success:
            marker = ROBOCASA_TERMINATED if domain == "robocasa" else TERMINATED
            boundary, success_turn_unknown = success_boundary(tr.get("messages") or [], records, marker)
        cell_complete = ep / "CELL_COMPLETE.json"
        cell = json.loads(cell_complete.read_text()).get("cell") if cell_complete.exists() else None
        task_key = episode_task_key(domain, cell)
        group_metadata = episode_group_metadata(domain, cell)
        ep_rows = []
        seen_finish = False
        for ti, (turn, rec_raw) in enumerate(zip(turns, records)):
            tcs = (rec_raw.get("message") or {}).get("tool_calls") or []
            is_finish = any((tc.get("function") or {}).get("name") == "finish"
                            for tc in tcs if isinstance(tc, dict))
            if success and boundary is not None and ti > boundary:
                if is_finish and not seen_finish:
                    seen_finish = True
                    post_success = False
                else:
                    post_success = True
            else:
                if is_finish:  # any finish up to the success turn (as in the paper runs) uses up the kept finish
                    seen_finish = True
                post_success = False
            row = {"data_source": domain, "episode": rel_ep,
                   "episode_dir": str(ep), "turn_file": turn.name, "policy_version": policy_version,
                   "record_sha256": digest(turn), "task_success": success,
                   "episode_output_tokens": episode_output_tokens,
                   "success_turn": boundary, "success_turn_unknown": success_turn_unknown, "task_key": task_key,
                   "post_success": post_success,
                   "advantage": 0.0, "weight": 1.0, **group_metadata}
            rec = read_record(row)
            row["output_tokens"] = len(rec["output_token_ids"])
            row["synthetic_smoke_only"] = rec.get("synthetic_smoke_only") is True
            row["sample_id"] = sample_id(row)
            ep_rows.append(row)
        if (ep / "COMPLETE").is_file() and cell_complete.is_file():
            try:
                atomic_json(cache_file, ep_rows)
            except OSError:
                pass
        return ("rows", ep_rows)

    with ThreadPoolExecutor(max_workers=min(16, max(1, len(tasks_to_process)))) as pool:
        for kind, payload in pool.map(process_one, tasks_to_process):
            if kind == "excluded":
                excluded.append(payload)
            else:
                rows.extend(payload)
    if not rows:
        raise ValueError("No valid student calls; cannot build an empty training round")
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate training calls")
    if len({r["synthetic_smoke_only"] for r in rows}) != 1:
        raise ValueError("Synthetic smoke calls must not be mixed with real robot data")
    return rows, excluded


def select_training_rows(rows, *, turns_per_episode=0, drop_post_success=False, seed=3407):
    """Filter post-success redundant turns and/or subsample up to K turns per episode for training.

    Recomputes episode_output_tokens on the selected rows of each episode so train_verl.py's
    per-episode token sum check and episode_token_weight(1/T_episode) remain exact.
    """
    if type(turns_per_episode) is not int or turns_per_episode < 0:
        raise ValueError("turns_per_episode must be a non-negative integer")
    if not drop_post_success and turns_per_episode == 0:
        return list(rows)
    by_ep = {}
    ep_order = []
    for r in rows:
        k = (r["data_source"], r["episode"])
        if k not in by_ep:
            by_ep[k] = []
            ep_order.append(k)
        by_ep[k].append(r)
    selected = []
    for k in ep_order:
        domain, ep_rel = k
        ep_rows = sorted(by_ep[k], key=lambda r: r["turn_file"])
        if drop_post_success:
            kept = [r for r in ep_rows if not r.get("post_success", False)]
            if kept:
                ep_rows = kept
        if turns_per_episode > 0 and len(ep_rows) > turns_per_episode:
            ep_key = Path(ep_rel).name
            h = hashlib.sha256(f"{seed}|{domain}|{ep_key}".encode()).hexdigest()
            rng = random.Random(int(h[:16], 16))
            chosen_idx = sorted(rng.sample(range(len(ep_rows)), turns_per_episode))
            ep_rows = [ep_rows[i] for i in chosen_idx]
        ep_tok = sum(r["output_tokens"] for r in ep_rows)
        for r in ep_rows:
            r_copy = dict(r)
            r_copy["episode_output_tokens"] = ep_tok
            selected.append(r_copy)
    return selected


def read_scores(row, cfg, score_dir, *, _rec=None, _check_len_only=False):
    if row["sample_id"] != sample_id(row):
        raise ValueError("Incorrect sample identity")
    manifest_path = Path(score_dir) / f"{row['data_source']}.teacher.json"
    st = manifest_path.stat()
    m_key = (str(manifest_path), st.st_mtime_ns, st.st_size, cfg["teachers"][row["data_source"]])
    sha = _VERIFIED_TEACHER_MANIFESTS.get(m_key)
    if sha is None:
        manifest = json.loads(manifest_path.read_text())
        sha = manifest.get("teacher_model_sha256", "")
        if (manifest.get("teacher_model") != cfg["teachers"][row["data_source"]]
                or not isinstance(sha, str) or len(sha) != 64
                or any(c not in "0123456789abcdef" for c in sha)):
            raise ValueError("Invalid teacher fingerprint manifest")
        _VERIFIED_TEACHER_MANIFESTS[m_key] = sha
    score = json.loads((Path(score_dir) / f"{row['sample_id']}.json").read_text())
    if _check_len_only and _rec is None and type(row.get("output_tokens")) is int and row["output_tokens"] > 0:
        expected = {"schema": 1, "sample_id": sample_id(row), "data_source": row["data_source"],
                    "record_sha256": row["record_sha256"], "policy_version": row["policy_version"],
                    "teacher_model": cfg["teachers"][row["data_source"]],
                    "teacher_model_sha256": sha}
        if any(score.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Stale or misrouted teacher scores: {row['sample_id']}")
        out_ids = score.get("output_token_ids")
        lp = score.get("response_logprobs")
        if (not isinstance(out_ids, list) or len(out_ids) != row["output_tokens"]
                or not isinstance(lp, list) or len(lp) != row["output_tokens"]):
            raise ValueError("Teacher response length mismatch")
        if any(not isinstance(v, (int, float)) or not math.isfinite(v) or v > 1e-5 for v in lp):
            raise ValueError("Invalid teacher log probabilities")
        return lp
    rec = _rec if _rec is not None else read_record(row)
    expected = {"schema": 1, "sample_id": sample_id(row), "data_source": row["data_source"],
                "record_sha256": row["record_sha256"], "policy_version": row["policy_version"],
                "teacher_model": cfg["teachers"][row["data_source"]],
                "teacher_model_sha256": sha,
                "output_token_ids": rec["output_token_ids"]}
    if any(score.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Stale or misrouted teacher scores: {row['sample_id']}")
    lp = score.get("response_logprobs")
    if not isinstance(lp, list) or len(lp) != len(rec["output_token_ids"]):
        raise ValueError("Teacher response length mismatch")
    if any(not isinstance(v, (int, float)) or not math.isfinite(v) or v > 1e-5 for v in lp):
        raise ValueError("Invalid teacher log probabilities")
    return lp


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domain-root", action="append", required=True, help="libero_pro=/path or robocasa=/path")
    p.add_argument("--policy-version", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--shuffle-seed", type=int, default=3407)
    p.add_argument("--turns-per-episode", type=int, default=0,
                   help="if > 0, deterministically subsample at most K turns per episode for training")
    p.add_argument("--drop-post-success", action="store_true",
                   help="drop redundant turns after confirmed success boundary + first finish call")
    a = p.parse_args()
    if a.turns_per_episode < 0:
        p.error("--turns-per-episode must be >= 0")
    pairs = [v.split("=", 1) for v in a.domain_root]
    if len(dict(pairs)) != len(pairs):
        p.error("Each domain may occur only once")
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "runner"))
    from cells import classify_failure
    raw_rows, excluded = build_samples(dict(pairs), a.policy_version, classify_failure)
    rows = select_training_rows(raw_rows, turns_per_episode=a.turns_per_episode,
                                drop_post_success=a.drop_post_success, seed=a.shuffle_seed)
    random.Random(a.shuffle_seed).shuffle(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.out.exists():
        raise FileExistsError(a.out)
    tmp = a.out.with_suffix(a.out.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    tmp.replace(a.out)
    atomic_json(a.out.with_suffix(".stats.json"), {"calls": len(rows), "raw_calls": len(raw_rows),
                "turns_per_episode": a.turns_per_episode, "drop_post_success": a.drop_post_success,
                "excluded": excluded, "policy_version": a.policy_version, "shuffle_seed": a.shuffle_seed,
                "samples_sha256": digest(a.out)})
    print(json.dumps({"samples": str(a.out), "calls": len(rows), "raw_calls": len(raw_rows),
                      "excluded_episodes": len(excluded)}))


if __name__ == "__main__":
    main()
