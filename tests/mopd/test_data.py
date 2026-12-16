"""CPU checks for routing, provenance and complete student-call recording."""
import gzip
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "runner"))
from cells import classify_failure
from agenticroborl.trainer.mopd.data import atomic_json, build_samples, read_record, read_scores
from agenticroborl.trainer.mopd.score import response_scores
from agenticroborl.rollout.sampling import RL_SAMPLING


def episode(root, name="task0", solved=False, error=None, policy="v000"):
    ep = root / name
    (ep / "rl_turns").mkdir(parents=True)
    (ep / "image.bin").write_bytes(b"recorded image")
    rec = {"policy_version": policy, "prompt_token_ids": [1, 2, 3],
           "output_token_ids": [4, 5], "output_logprobs": [-2.0, -3.0],
           "sent_sampling": dict(RL_SAMPLING), "request": {},
           "messages": [{"role": "user", "content": [{"type": "image_ref", "path": "image.bin",
                         "sha1": hashlib.sha1(b"recorded image").hexdigest()}]}]}
    (ep / "rl_turns" / "turn_000.json.gz").write_bytes(gzip.compress(json.dumps(rec).encode()))
    atomic_json(ep / "transcript_run.json", {"solved": solved, "agent_error": error, "stats": {"requests": 1}})
    atomic_json(ep / "result.json", {"success": solved, "valid": True})
    return ep


def test_failed_single_episode_is_training_data(tmp_path):
    episode(tmp_path)
    rows, excluded = build_samples({"libero_pro": tmp_path}, "v000", classify_failure)
    assert len(rows) == 1 and not excluded
    assert rows[0]["task_success"] is False and rows[0]["weight"] == 1


def test_routing_and_infrastructure_exclusion(tmp_path):
    episode(tmp_path / "libero", solved=True)
    episode(tmp_path / "casa")
    episode(tmp_path / "casa", "broken", error="environment server unavailable")
    rows, excluded = build_samples({"libero_pro": tmp_path / "libero", "robocasa": tmp_path / "casa"},
                                   "v000", classify_failure)
    assert len(rows) == 2 and len(excluded) == 1
    assert len({r["sample_id"] for r in rows}) == 2
    assert {r["data_source"] for r in rows} == {"libero_pro", "robocasa"}


def test_robocasa_uses_simulator_verdict_and_excludes_invalid_env(tmp_path):
    ep = episode(tmp_path, solved=True)
    atomic_json(ep / "result.json", {"success": False, "valid": True})
    bad = episode(tmp_path, "invalid")
    atomic_json(bad / "result.json", {"success": False, "valid": False})
    rows, excluded = build_samples({"robocasa": tmp_path}, "v000", classify_failure)
    assert len(rows) == 1 and rows[0]["task_success"] is False
    assert excluded[0]["reason"] == "invalid_environment_result"


@pytest.mark.parametrize("damage", ["policy", "missing_call", "duplicate_transcript", "image", "sampling"])
def test_bad_recording_stops_build(tmp_path, damage):
    ep = episode(tmp_path)
    if damage == "missing_call":
        atomic_json(ep / "transcript_run.json", {"solved": False, "stats": {"requests": 2}})
    elif damage == "duplicate_transcript":
        (ep / "transcript_other.json").write_bytes((ep / "transcript_run.json").read_bytes())
    elif damage == "image":
        (ep / "image.bin").write_bytes(b"changed")
    elif damage == "sampling":
        path = ep / "rl_turns" / "turn_000.json.gz"
        rec = json.loads(gzip.decompress(path.read_bytes()))
        rec["sent_sampling"]["temperature"] = 0.7
        path.write_bytes(gzip.compress(json.dumps(rec).encode()))
    with pytest.raises(ValueError):
        build_samples({"libero_pro": tmp_path}, "wrong" if damage == "policy" else "v000", classify_failure)


def test_failed_episode_carries_token_total_and_no_success_turn(tmp_path):
    episode(tmp_path)
    rows, _ = build_samples({"libero_pro": tmp_path}, "v000", classify_failure)
    row = rows[0]   # single turn with 2 output tokens
    assert row["episode_output_tokens"] == 2
    assert row["success_turn"] is None and row["success_turn_unknown"] is None


def test_solved_episode_needs_a_confirmed_success_turn(tmp_path):
    confirmed = episode(tmp_path, "confirmed", solved=True)
    tr = json.loads((confirmed / "transcript_run.json").read_text())
    tr["messages"] = [{"role": "assistant", "content": "finish"},
                      {"role": "tool", "content": '{"terminated": true}'}]
    atomic_json(confirmed / "transcript_run.json", tr)
    episode(tmp_path, "unconfirmed", solved=True)   # transcript without messages
    rows, _ = build_samples({"libero_pro": tmp_path}, "v000", classify_failure)
    by_name = {r["episode"]: r for r in rows}
    assert by_name["confirmed"]["success_turn"] == 0 and by_name["confirmed"]["success_turn_unknown"] is None
    assert by_name["unconfirmed"]["success_turn"] is None and by_name["unconfirmed"]["success_turn_unknown"]
    assert all(r["episode_output_tokens"] == 2 for r in rows)


def test_robocasa_success_boundary_uses_its_own_terminated_field(tmp_path):
    # RoboCasa tool feedback writes "robocasa_terminated", not "terminated" (robots/robocasa/tools.py).
    ep = episode(tmp_path, "rc", solved=True)
    tr = json.loads((ep / "transcript_run.json").read_text())
    tr["messages"] = [{"role": "assistant", "content": "finish"},
                      {"role": "tool", "content": '{"success": true, "robocasa_terminated": true}'}]
    atomic_json(ep / "transcript_run.json", tr)
    rows, _ = build_samples({"robocasa": tmp_path}, "v000", classify_failure)
    assert rows[0]["success_turn"] == 0 and rows[0]["success_turn_unknown"] is None


def test_runner_archived_attempts_are_not_trained(tmp_path):
    episode(tmp_path, "attempt_00")
    # The existing robot runner renames superseded attempts with this suffix.
    episode(tmp_path, "attempt_00.stale_20261029T000000Z")
    episode(tmp_path, ".stale_old")
    rows, _ = build_samples({"libero_pro": tmp_path}, "v000", classify_failure)
    assert len(rows) == 1 and rows[0]["episode"] == "attempt_00"


def test_synthetic_smoke_cannot_mix_with_real_training_data(tmp_path):
    episode(tmp_path, "real")
    ep = episode(tmp_path, "synthetic")
    path = ep / "rl_turns/turn_000.json.gz"
    rec = json.loads(gzip.decompress(path.read_bytes()))
    rec["synthetic_smoke_only"] = True
    path.write_bytes(gzip.compress(json.dumps(rec).encode()))
    with pytest.raises(ValueError, match="must not be mixed"):
        build_samples({"libero_pro": tmp_path}, "v000", classify_failure)


def scores(tmp_path):
    episode(tmp_path / "data")
    rows, _ = build_samples({"libero_pro": tmp_path / "data"}, "v000", classify_failure)
    row = rows[0]
    directory = tmp_path / "scores"
    cfg = {"teachers": {"libero_pro": "/frozen/libero-v006", "robocasa": "/frozen/casa-98"}}
    teacher = {"teacher_model": cfg["teachers"]["libero_pro"], "teacher_model_sha256": "a" * 64}
    atomic_json(directory / "libero_pro.teacher.json", teacher)
    score = {"schema": 1, **{k: row[k] for k in ["sample_id", "data_source", "record_sha256", "policy_version"]},
             **teacher, "output_token_ids": [4, 5], "response_logprobs": [-1.0, -2.0]}
    path = directory / f"{row['sample_id']}.json"
    atomic_json(path, score)
    return row, cfg, directory, path, score


def test_scores_retain_only_teacher_signal(tmp_path):
    row, cfg, directory, _, _ = scores(tmp_path)
    assert read_scores(row, cfg, directory) == [-1, -2]
    row.update(task_success=True, advantage=10000.0, weight=0.0)
    assert read_scores(row, cfg, directory) == [-1, -2]


@pytest.mark.parametrize("field,value", [
    ("teacher_model", "/wrong"), ("data_source", "robocasa"), ("policy_version", "v001"),
    ("teacher_model_sha256", "b" * 64), ("record_sha256", "b" * 64),
    ("output_token_ids", [5, 4]), ("response_logprobs", [-1]),
    ("response_logprobs", [-1, float("nan")]), ("response_logprobs", [-1, 0.2]),
])
def test_stale_or_invalid_scores_rejected(tmp_path, field, value):
    row, cfg, directory, path, score = scores(tmp_path)
    score[field] = value
    path.write_text(json.dumps(score))
    with pytest.raises(ValueError):
        read_scores(row, cfg, directory)


def test_record_change_after_build_is_rejected(tmp_path):
    row, _, _, _, _ = scores(tmp_path)
    path = Path(row["episode_dir"]) / "rl_turns" / row["turn_file"]
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="Recorded request changed"):
        read_record(row)


def test_vllm_scores_use_first_response_token_not_last_prompt():
    output = SimpleNamespace(prompt_token_ids=[1, 2, 3, 4], prompt_logprobs=[None,
        {2: SimpleNamespace(logprob=-99)}, {3: SimpleNamespace(logprob=-0.1)},
        {4: SimpleNamespace(logprob=-0.2)}])
    assert response_scores(output, [1, 2], [3, 4]) == [-0.1, -0.2]
    output.prompt_token_ids[0] = 9
    with pytest.raises(ValueError, match="changed"):
        response_scores(output, [1, 2], [3, 4])


def test_agent_token_exhaustion_reuses_contiguous_proxy_journal(tmp_path):
    ep = episode(tmp_path, error='UnexpectedModelBehavior: Model token limit exceeded')
    tr = json.loads((ep / 'transcript_run.json').read_text())
    tr['stats'] = {'turns_used': 1}
    atomic_json(ep / 'transcript_run.json', tr)
    path = ep / 'rl_turns/turn_000.json.gz'
    record = json.loads(gzip.decompress(path.read_bytes()))
    record['turn_index'] = 0
    path.write_bytes(gzip.compress(json.dumps(record).encode()))
    rows, excluded = build_samples({'libero_pro': tmp_path}, 'v000', classify_failure)
    assert len(rows) == 1 and not excluded and rows[0]['task_success'] is False
    record['turn_index'] = 2
    path.write_bytes(gzip.compress(json.dumps(record).encode()))
    with pytest.raises(ValueError, match='proxy journal'):
        build_samples({'libero_pro': tmp_path}, 'v000', classify_failure)


def test_task_key_comes_from_the_episode_cell_and_is_none_without_it(tmp_path):
    # The rollout verifies a finished episode BEFORE writing CELL_COMPLETE.json, and older rounds have
    # no such file, so the key must simply be absent there rather than raising or being guessed.
    plain = episode(tmp_path / "libero", "cell_0000_seed_011")
    rows, _ = build_samples({"libero_pro": tmp_path / "libero"}, "v000", classify_failure)
    assert rows[0]["task_key"] is None
    atomic_json(plain / "CELL_COMPLETE.json",
                {"recorded_calls": 1, "cell": {"suite": "libero_goal", "task": 3, "seed": 11}})
    rows, _ = build_samples({"libero_pro": tmp_path / "libero"}, "v000", classify_failure)
    assert rows[0]["task_key"] == "libero_pro:libero_goal:3"
    casa = episode(tmp_path / "casa", "cell_0000_seed_011")
    atomic_json(casa / "CELL_COMPLETE.json", {"cell": {"task_name": "TurnOnStove", "seed": 11}})
    rows, _ = build_samples({"robocasa": tmp_path / "casa"}, "v000", classify_failure)
    assert rows[0]["task_key"] == "robocasa:TurnOnStove"


def test_two_seeds_of_one_task_share_a_task_key(tmp_path):
    # This is what makes the per-task leave-one-out baseline group them (agenticroborl/trainer/losses.py task_advantages).
    for index, seed in enumerate((11, 12)):
        ep = episode(tmp_path, f"cell_{index:04d}_seed_{seed:03d}", solved=bool(index))
        atomic_json(ep / "CELL_COMPLETE.json", {"cell": {"suite": "libero_goal", "task": 3, "seed": seed}})
    rows, _ = build_samples({"libero_pro": tmp_path}, "v000", classify_failure)
    assert len({r["task_key"] for r in rows}) == 1 and len({r["episode"] for r in rows}) == 2


def test_malformed_cell_leaves_no_task_key(tmp_path):
    ep = episode(tmp_path, "cell_0000_seed_011")
    atomic_json(ep / "CELL_COMPLETE.json", {"cell": {"suite": "libero_goal", "task": "3"}})
    rows, _ = build_samples({"libero_pro": tmp_path}, "v000", classify_failure)
    assert rows[0]["task_key"] is None


def test_grouped_episode_metadata_survives_export_and_completed_cell_recovery(tmp_path):
    from agenticroborl.trainer.mopd.pool import completed_cells
    from agenticroborl.trainer.mopd.sampling import cell_identity
    from agenticroborl.trainer.losses import task_advantages
    cells = []
    for seed in (11, 12):
        for attempt in range(6):
            cell = {"suite": "libero_goal_task", "task": 3, "seed": seed,
                    "attempt": attempt, "group_size": 6}
            cells.append(cell)
            ep = episode(tmp_path, f"scene{seed}_attempt{attempt}", solved=(seed == 11))
            atomic_json(ep / "CELL_COMPLETE.json", {"cell": cell, "policy_version": "v000", "recorded_calls": 1})
    rows, excluded = build_samples({"libero_pro": tmp_path}, "v000", classify_failure)
    assert not excluded and len(rows) == 12
    assert len({r["task_key"] for r in rows}) == 1
    assert len({r["reward_group_key"] for r in rows}) == 2
    assert completed_cells(tmp_path, "libero_pro", "v000") == {cell_identity(c, "libero_pro") for c in cells}
    assert task_advantages(rows, 1.0)[0] == [0.0] * 12


def test_finish_before_success_uses_up_the_kept_finish(tmp_path):
    """Paper runs: once a finish call appeared at or before the success turn, later finish calls are post-success."""
    ep = tmp_path / "ep_early_finish"
    (ep / "rl_turns").mkdir(parents=True)
    (ep / "image.bin").write_bytes(b"recorded image")
    img_sha = hashlib.sha1(b"recorded image").hexdigest()
    tr_msgs = []
    for ti in range(5):
        msg_obj = {"role": "assistant", "content": "act"}
        if ti in (0, 3):
            msg_obj["tool_calls"] = [{"type": "function", "function": {"name": "finish", "arguments": "{}"}}]
        hist = list(tr_msgs) or [{"role": "user", "content": [{"type": "image_ref", "path": "image.bin", "sha1": img_sha}]}]
        rec = {"policy_version": "v000", "turn_index": ti, "prompt_token_ids": [1, 2, 3],
               "output_token_ids": [4, 5], "output_logprobs": [-2.0, -3.0],
               "sent_sampling": dict(RL_SAMPLING), "request": {}, "message": msg_obj,
               "messages": hist}
        (ep / "rl_turns" / f"turn_{ti:03d}.json.gz").write_bytes(gzip.compress(json.dumps(rec).encode()))
        tr_msgs.append(msg_obj)
        tr_msgs.append({"role": "tool", "content": '{"terminated": true}' if ti >= 2 else '{"terminated": false}'})
    atomic_json(ep / "transcript_run.json", {"solved": True, "messages": tr_msgs, "stats": {"requests": 5}})
    atomic_json(ep / "result.json", {"success": True, "valid": True})
    rows, excluded = build_samples({"libero_pro": tmp_path}, "v000", classify_failure)
    assert not excluded and len(rows) == 5
    # finish at turn 0 (before the success turn 2) is the kept finish; the finish at turn 3 is post-success
    assert [r["post_success"] for r in rows] == [False, False, False, True, True]


def test_select_training_rows_drops_post_success_and_subsamples_deterministically(tmp_path):
    from agenticroborl.trainer.mopd.data import select_training_rows
    ep = tmp_path / "ep_multi"
    (ep / "rl_turns").mkdir(parents=True)
    (ep / "image.bin").write_bytes(b"recorded image")
    img_sha = hashlib.sha1(b"recorded image").hexdigest()
    tr_msgs = []
    for ti in range(5):
        is_finish = (ti == 2)
        msg_obj = {"role": "assistant", "content": "act"}
        if is_finish:
            msg_obj["tool_calls"] = [{"type": "function", "function": {"name": "finish", "arguments": "{}"}}]
        hist = list(tr_msgs)
        if not hist:
            hist = [{"role": "user", "content": [{"type": "image_ref", "path": "image.bin", "sha1": img_sha}]}]
        rec = {"policy_version": "v000", "turn_index": ti, "prompt_token_ids": [1, 2, 3],
               "output_token_ids": [4, 5], "output_logprobs": [-2.0, -3.0],
               "sent_sampling": dict(RL_SAMPLING), "request": {}, "message": msg_obj,
               "messages": hist}
        (ep / "rl_turns" / f"turn_{ti:03d}.json.gz").write_bytes(gzip.compress(json.dumps(rec).encode()))
        tr_msgs.append(msg_obj)
        tool_txt = '{"terminated": true}' if ti >= 1 else '{"terminated": false}'
        tr_msgs.append({"role": "tool", "content": tool_txt})
    atomic_json(ep / "transcript_run.json", {"solved": True, "messages": tr_msgs, "stats": {"requests": 5}})
    atomic_json(ep / "result.json", {"success": True, "valid": True})
    rows, excluded = build_samples({"libero_pro": tmp_path}, "v000", classify_failure)
    assert not excluded and len(rows) == 5
    # Turns 0 (pre-success), 1 (boundary), and 2 (first finish after boundary) have post_success=False;
    # turns 3 and 4 are redundant post-success chatter.
    assert [r["post_success"] for r in rows] == [False, False, False, True, True]
    dropped = select_training_rows(rows, turns_per_episode=0, drop_post_success=True)
    assert len(dropped) == 3 and [r["turn_file"] for r in dropped] == [f"turn_{i:03d}.json.gz" for i in range(3)]
    assert all(r["episode_output_tokens"] == 6 for r in dropped)
    sub = select_training_rows(rows, turns_per_episode=2, drop_post_success=True, seed=3407)
    assert len(sub) == 2 and all(r["episode_output_tokens"] == 4 for r in sub)
    # Idempotence: running select_training_rows again on already-selected rows leaves them unchanged.
    assert select_training_rows(sub, turns_per_episode=2, drop_post_success=True, seed=3407) == sub


def test_read_scores_check_len_only_skips_turn_decompression(tmp_path):
    row, cfg, directory, path, score = scores(tmp_path)
    # Delete the underlying turn_000.json.gz to prove _check_len_only=True does not read it.
    (Path(row["episode_dir"]) / "rl_turns" / row["turn_file"]).unlink()
    assert read_scores(row, cfg, directory, _check_len_only=True) == [-1.0, -2.0]
    score["response_logprobs"] = [-1.0]
    path.write_text(json.dumps(score))
    with pytest.raises(ValueError, match="length mismatch"):
        read_scores(row, cfg, directory, _check_len_only=True)


def test_duplicate_pool_slot_episodes_are_deduplicated(tmp_path):
    from agenticroborl.trainer.mopd.pool import completed_cells
    from agenticroborl.trainer.mopd.sampling import cell_identity
    cell = {"suite": "libero_goal_task", "task": 1, "seed": 11, "attempt": 0, "group_size": 2}
    for slot in ("pool_slot_01", "pool_slot_05"):
        ep = episode(tmp_path / slot, "group_dup_seed_011_attempt_00", solved=True)
        atomic_json(ep / "CELL_COMPLETE.json", {"cell": cell, "policy_version": "v000", "recorded_calls": 1})
    rows, excluded = build_samples({"libero_pro": tmp_path}, "v000", classify_failure)
    assert not excluded and len(rows) == 1
    assert completed_cells(tmp_path, "libero_pro", "v000") == {cell_identity(cell, "libero_pro")}


def test_proxy_recorder_replays_across_slots_and_rewrites_local_image_refs(tmp_path):
    import asyncio, base64
    from agenticroborl.rollout.proxy import Recorder
    b64_1 = base64.b64encode(b"camera_frame_v1").decode()
    b64_2 = base64.b64encode(b"camera_frame_v2").decode()
    msgs_1 = [{"role": "user", "content": [{"type": "text", "text": "obs"},
              {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_1}"}}]}]
    msgs_2 = [{"role": "user", "content": [{"type": "text", "text": "obs"},
              {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_2}"}}]}]
    rec1 = Recorder(tmp_path / "local1", "v000", tmp_path / "mirror/robocasa/pool_slot_02")
    record = {"key": "group_1", "policy_version": "v000", "prompt_token_ids": [1, 2, 3],
              "output_token_ids": [4, 5], "output_logprobs": [-0.5, -0.6],
              "sent_sampling": dict(RL_SAMPLING), "request": {},
              "message": {"role": "assistant", "content": "ok"}}
    asyncio.run(rec1.write("group_1", dict(record), msgs_1))
    assert (tmp_path / "mirror/robocasa/.partial_turns/group_1/rl_turns/turn_000.json.gz").is_file()
    # Replay on a different slot (pool_slot_06) with slightly different rendered image bytes (b64_2).
    rec2 = Recorder(tmp_path / "local2", "v000", tmp_path / "mirror/robocasa/pool_slot_06")
    replayed = asyncio.run(rec2.try_replay("group_1", msgs_2))
    assert replayed is not None and replayed["output_token_ids"] == [4, 5]
    turn_f = tmp_path / "local2/group_1/rl_turns/turn_000.json.gz"
    row = {"data_source": "robocasa", "episode": "group_1", "episode_dir": str(tmp_path / "local2/group_1"),
           "turn_file": "turn_000.json.gz", "policy_version": "v000",
           "record_sha256": hashlib.sha256(turn_f.read_bytes()).hexdigest()}
    verified = read_record(row)
    assert verified["output_token_ids"] == [4, 5]


def test_chunked_prompt_logprobs_matches_full_log_softmax_exactly():
    from collections import namedtuple
    torch = pytest.importorskip("torch")
    from agenticroborl.trainer.mopd.score import install_chunked_prompt_logprobs

    FakeLogprobsTensors = namedtuple("FakeLogprobsTensors", ["logprob_token_ids", "logprobs", "selected_token_ranks"])

    class DummySampler:
        @staticmethod
        def compute_logprobs(logits: torch.Tensor) -> torch.Tensor:
            return logits.log_softmax(dim=-1, dtype=torch.float32)

        @staticmethod
        def gather_logprobs(logprobs: torch.Tensor, num_logprobs: int, token_ids: torch.Tensor):
            topk_lp, topk_idx = torch.topk(logprobs, num_logprobs, dim=-1)
            tok_ids = token_ids.unsqueeze(-1)
            tok_lp = logprobs.gather(-1, tok_ids)
            ranks = (logprobs > tok_lp).sum(dim=-1)
            return FakeLogprobsTensors(
                torch.cat((tok_ids, topk_idx), dim=1).to(torch.int32),
                torch.cat((tok_lp, topk_lp), dim=1),
                ranks,
            )

    torch.manual_seed(42)
    logits = torch.randn(5000, 128, dtype=torch.bfloat16)
    token_ids = torch.randint(0, 128, (5000,), dtype=torch.int64)

    ref_lp = DummySampler.compute_logprobs(logits)
    ref_out = DummySampler.gather_logprobs(ref_lp, 0, token_ids)

    install_chunked_prompt_logprobs(DummySampler, chunk_tokens=2048)
    deferred = DummySampler.compute_logprobs(logits)
    assert deferred.dtype == torch.bfloat16  # no full float32 allocation when N > chunk_tokens
    chunked_out = DummySampler.gather_logprobs(deferred, 0, token_ids)

    assert torch.equal(ref_out.logprob_token_ids, chunked_out.logprob_token_ids)
    assert torch.equal(ref_out. logprobs, chunked_out.logprobs)
    assert torch.equal(ref_out.selected_token_ranks, chunked_out.selected_token_ranks)


