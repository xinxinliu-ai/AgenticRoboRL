#!/usr/bin/env python3
"""Pure local CPU unit & smoke test suite for `baselines/mopd/offpolicy_specialist_sft/`.

Zero GPU, zero network, zero SSH/cluster calls. Verifies:
1. 100% alignment between `plan_offpolicy_specialist_sft.json` and online MOPD `plan.json`
   (shared pi_{theta_0}, frozen 9B specialists, 78-task pool, seed=2000, 32x6 cells/round).
2. Deterministic 1-round (384 eps) and 8-round `2..9` (3,072 eps) cell generation parity with
   `agenticroborl/trainer/mopd/sampling.py`, zero `(task, seed)` reuse, and strict seed/task guards
   blocking held-out evaluation seeds `1..10` / `1..5` and out-of-pool tasks.
3. Dry-run rollout manifest & per-domain teacher config generation (routing `student_model`
   to the frozen 9B domain teacher without modifying core `rl/` scripts).
4. Offline dataset builder on synthetic `libero_pro` + `robocasa` episodes:
   - infrastructure failure exclusion (`ConnectionRefusedError`),
   - image SHA1 & gzip record SHA256 checksum verification,
   - `drop_post_success` boundary trimming (preserving up to first `finish`, pruning redundant tail),
   - `turns_per_episode=16` chronological subsampling on 25-turn failed trajectories,
   - `all_valid` (`Teacher-rollout SFT`) vs. `rft_success_only` (`RFT`) episode filtering.
5. Rejection of held-out evaluation seed leakage inside `build_offpolicy_dataset.py`.
6. Exact mathematical invariants of `episode_domain_balanced` (50%:50% domain weight,
   equal per-episode weight within domain regardless of 5x length skew, and fixed batch-mate-invariant
   step microbatch scales even on partial tail steps) vs. `episode_equal` and `token_mean`.
7. Parameter freeze rule (ViT frozen, `.visual.merger` + LLM + `lm_head` trainable) and >=170 GB
   GPU VRAM offload rule (`0` on >= 170 GB GPUs; `32768` on 80 GB).
8. Safetensors binary integrity verifier and HF tokenizer/processor config completion guard.
9. Clean `--help` CLI execution on all three scripts.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import pickle
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from build_offpolicy_dataset import assign_offpolicy_weights, build_dataset
from checkpoint_export_utils import (
    ALWAYS_SYNC_HF_FILES,
    assert_processor_parity,
    complete_and_verify_hf_files,
    compute_step_microbatch_scales,
    select_activation_offload_min_tokens,
    verify_dcp_directory,
    verify_safetensors_file,
    verify_trainable_parameter_freeze,
)
from collect_teacher_rollouts import (
    DEFAULT_PLAN_PATH,
    REPO_ROOT,
    build_multiround_cells,
    load_and_validate_plan,
    parse_rounds,
    prepare_rollout_artifacts,
    verify_cells_against_plan,
)

ONLINE_MOPD_PLAN_PATH = Path(__file__).resolve().parents[3] / "experiments/mopd/robo_mopd_plan.json"


class _MockStorageInfo:
    def __init__(self, relative_path: str, offset: int, length: int) -> None:
        self.relative_path = relative_path
        self.offset = offset
        self.length = length


class _MockStorageMetadata:
    def __init__(self, storage_data: dict[str, _MockStorageInfo]) -> None:
        self.storage_data = storage_data


def _make_tiny_png_bytes() -> bytes:
    """Create a valid 2x2 RGB PNG using Python stdlib only."""
    width, height = 2, 2
    raw_scanlines = b"\x00" + b"\xff\x00\x00\x00\xff\x00" + b"\x00" + b"\x00\x00\xff\xff\xff\xff"

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw_scanlines)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def _write_mock_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    """Write a spec-compliant safetensors binary file using Python stdlib only."""
    header: dict[str, object] = {"__metadata__": {"format": "pt"}}
    payload_parts: list[bytes] = []
    offset = 0
    for name, (dtype, shape, raw_bytes) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(raw_bytes)],
        }
        payload_parts.append(raw_bytes)
        offset += len(raw_bytes)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for part in payload_parts:
            f.write(part)


def _create_synthetic_episode(
    root: Path,
    *,
    domain: str,
    ep_name: str,
    cell: dict[str, object],
    policy_version: str,
    solved: bool,
    n_turns: int,
    tokens_per_turn: int,
    success_turn: int | None = None,
    finish_turn: int | None = None,
    infra_error: str | None = None,
) -> Path:
    ep_dir = root / ep_name
    (ep_dir / "rl_turns").mkdir(parents=True, exist_ok=True)
    (ep_dir / "rl_images").mkdir(parents=True, exist_ok=True)

    png_bytes = _make_tiny_png_bytes()
    img_sha1 = hashlib.sha1(png_bytes).hexdigest()
    img_rel = f"rl_images/{img_sha1}.png"
    (ep_dir / img_rel).write_bytes(png_bytes)

    rl_sampling = {
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 0,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "repetition_penalty": 1.0,
    }
    term_key = "robocasa_terminated" if domain == "robocasa" else "terminated"

    transcript_msgs: list[dict[str, object]] = [
        {"role": "user", "content": [{"type": "image_ref", "path": img_rel, "sha1": img_sha1}, {"type": "text", "text": "go"}]}
    ]
    for ti in range(n_turns):
        history_copy = json.loads(json.dumps(transcript_msgs))
        is_finish = finish_turn is not None and ti == finish_turn
        tool_name = "finish" if is_finish else "move_arm"
        asst_msg = {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": f"call_{ti}", "type": "function", "function": {"name": tool_name, "arguments": "{}"}}],
        }
        out_ids = [100 + ((ti + k) % 50) for k in range(tokens_per_turn)]
        rec = {
            "turn_index": ti,
            "policy_version": policy_version,
            "synthetic_smoke_only": True,
            "sent_sampling": rl_sampling,
            "messages": history_copy,
            "request": {"tools": [{"type": "function", "function": {"name": "move_arm"}}]},
            "message": asst_msg,
            "prompt_token_ids": [10, 11, 12 + ti],
            "output_token_ids": out_ids,
            "output_logprobs": [-0.25] * tokens_per_turn,
        }
        turn_path = ep_dir / "rl_turns" / f"turn_{ti:03d}.json.gz"
        turn_path.write_bytes(gzip.compress(json.dumps(rec).encode("utf-8")))

        transcript_msgs.append(asst_msg)
        is_term_now = solved and success_turn is not None and ti >= success_turn
        tool_payload = json.dumps({term_key: bool(is_term_now), "step": ti})
        transcript_msgs.append({"role": "tool", "content": tool_payload})

    tr: dict[str, object] = {
        "stats": {"requests": n_turns},
        "messages": transcript_msgs,
    }
    if infra_error:
        tr["agent_error"] = infra_error
    if domain == "libero_pro":
        tr["solved"] = bool(solved)
    else:
        (ep_dir / "result_robocasa.json").write_text(
            json.dumps({"valid": True, "success": bool(solved)}) + "\n",
            encoding="utf-8",
        )
    (ep_dir / "transcript_000.json").write_text(json.dumps(tr) + "\n", encoding="utf-8")
    (ep_dir / "CELL_COMPLETE.json").write_text(
        json.dumps({"recorded_calls": n_turns, "policy_version": policy_version, "cell": cell}) + "\n",
        encoding="utf-8",
    )
    (ep_dir / "COMPLETE").write_text("Validated synthetic episode\n", encoding="utf-8")
    return ep_dir


class OffPolicyTeacherSftSmokeTests(unittest.TestCase):
    def test_01_plan_matches_online_mopd_plan(self) -> None:
        online = json.loads(ONLINE_MOPD_PLAN_PATH.read_text(encoding="utf-8"))
        ours = load_and_validate_plan(DEFAULT_PLAN_PATH)

        self.assertEqual(ours["initial_checkpoint"], online["initial_checkpoint"])
        self.assertEqual(ours["teachers"], online["teachers"])
        self.assertEqual(ours["training_tasks"], online["training_tasks"])
        self.assertEqual(ours["sampling_seed"], online["sampling_seed"])
        self.assertEqual(ours["groups_per_domain_per_round"], online["groups_per_domain_per_round"])
        self.assertEqual(ours["attempts_per_group"], online["attempts_per_group"])
        self.assertEqual(ours["dataset"]["turns_per_episode"], online["turns_per_episode"])
        self.assertEqual(ours["dataset"]["drop_post_success"], online["drop_post_success"])
        self.assertEqual(ours["training"]["batch"], online["batch"])
        self.assertEqual(ours["training"]["lr"], online["lr"])

    def test_02_multiround_schedule_parity_and_seed_disjointness(self) -> None:
        plan = load_and_validate_plan(DEFAULT_PLAN_PATH)
        rounds_8 = parse_rounds("2-9")
        self.assertEqual(rounds_8, [2, 3, 4, 5, 6, 7, 8, 9])

        sys.path.insert(0, str(REPO_ROOT))
        from agenticroborl.trainer.mopd.sampling import grouped_cells

        for dom in ("libero_pro", "robocasa"):
            cells, prov = build_multiround_cells(plan, rounds_8, dom)
            self.assertEqual(len(cells), 8 * 32 * 6)  # 1,536 per domain -> 3,072 across both domains
            self.assertEqual(len(prov), 1536)
            expected = [c for r in rounds_8 for c in grouped_cells(plan, r, dom)]
            self.assertEqual(cells, expected)
            for c in cells:
                self.assertGreaterEqual(c["seed"], 11)
                self.assertLessEqual(c["seed"], 44)

        # Verify eval seed injection is caught immediately
        bad_libero = [dict(plan["training_tasks"]["libero_pro"][0], seed=5, attempt=0, group_size=6)]
        with self.assertRaises(ValueError):
            verify_cells_against_plan(bad_libero, "libero_pro", plan)

        # Verify out-of-pool task injection is caught immediately
        bad_rc = [{"task_name": "NonExistentKitchenTask", "seed": 15, "attempt": 0, "group_size": 6}]
        with self.assertRaises(ValueError):
            verify_cells_against_plan(bad_rc, "robocasa", plan)

    def test_03_dry_run_manifest_and_teacher_configs(self) -> None:
        plan = load_and_validate_plan(DEFAULT_PLAN_PATH)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "prep"
            scratch_dir = Path(tmp) / "scratch"
            persist_dir = Path(tmp) / "persist"
            manifest = prepare_rollout_artifacts(
                plan_path=DEFAULT_PLAN_PATH,
                out_dir=out_dir,
                persist_root=persist_dir,
                local_scratch_dir=scratch_dir,
                rounds=[2],
                domains=["libero_pro", "robocasa"],
                gpus=[0, 1, 2, 3],
                total_shards=4,
                shard_ids=[0, 1, 2, 3],
                episodes_per_gpu=2,
                repo_root=REPO_ROOT,
                planner_python="/env/planner/python",
                libero_robot_python="/env/libero/python",
                robocasa_robot_python="/env/robocasa/python",
                libero_robot_code=REPO_ROOT,
                robocasa_robot_code=Path("/path/to/robocasa_code"),
                harness_root=Path("/path/to/harness_vla"),
                robocasa_root=Path("/path/to/robocasa_work"),
            )
            self.assertEqual(manifest["domains"]["libero_pro"]["total_planned_cells"], 192)
            self.assertEqual(manifest["domains"]["robocasa"]["total_planned_cells"], 192)
            self.assertEqual(manifest["domains"]["libero_pro"]["robot_python"], "/env/libero/python")
            self.assertEqual(manifest["domains"]["robocasa"]["robot_python"], "/env/robocasa/python")
            for dom in ("libero_pro", "robocasa"):
                cfg = json.loads(Path(manifest["domains"][dom]["config_file"]).read_text(encoding="utf-8"))
                self.assertEqual(cfg["student_model"], plan["teachers"][dom])
                self.assertNotEqual(cfg["student_model"], plan["initial_checkpoint"])
                for sh in manifest["domains"][dom]["shards"]:
                    self.assertNotEqual(sh["local_output"], sh["persist_output"])
                    self.assertTrue(Path(sh["persist_output"]).name.startswith("pool_slot_r2_2_s"))
                    self.assertIn("--execute", sh["command"])
                    self.assertIn("--resume-output", sh["command"])

    def test_04_dataset_builder_filtering_pruning_and_subsampling(self) -> None:
        plan = load_and_validate_plan(DEFAULT_PLAN_PATH)
        pv = "offpolicy_teacher_v1"
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            lib_root = base / "libero_pro"
            rc_root = base / "robocasa"

            # LIBERO-PRO:
            # ep1: solved at turn 1, finish at turn 2, redundant post-success turn 3 -> keeps 3 turns (0,1,2)
            _create_synthetic_episode(
                lib_root,
                domain="libero_pro",
                ep_name="ep_lib_solved_1",
                cell={"suite": "libero_10_swap", "task": 0, "seed": 11, "attempt": 0, "group_size": 6},
                policy_version=pv,
                solved=True,
                n_turns=4,
                tokens_per_turn=10,
                success_turn=1,
                finish_turn=2,
            )
            # ep2: solved at turn 0 (last turn) -> keeps 1 turn
            _create_synthetic_episode(
                lib_root,
                domain="libero_pro",
                ep_name="ep_lib_solved_2",
                cell={"suite": "libero_10_swap", "task": 0, "seed": 11, "attempt": 1, "group_size": 6},
                policy_version=pv,
                solved=True,
                n_turns=1,
                tokens_per_turn=15,
                success_turn=0,
                finish_turn=0,
            )
            # ep3: failed 25-turn episode -> subsampled to L=16 turns in all_valid, dropped in rft_success_only
            _create_synthetic_episode(
                lib_root,
                domain="libero_pro",
                ep_name="ep_lib_failed_long",
                cell={"suite": "libero_10_swap", "task": 0, "seed": 11, "attempt": 2, "group_size": 6},
                policy_version=pv,
                solved=False,
                n_turns=25,
                tokens_per_turn=20,
            )
            # ep4: infrastructure failure -> excluded in BOTH modes
            _create_synthetic_episode(
                lib_root,
                domain="libero_pro",
                ep_name="ep_lib_infra_fail",
                cell={"suite": "libero_10_swap", "task": 0, "seed": 11, "attempt": 3, "group_size": 6},
                policy_version=pv,
                solved=False,
                n_turns=2,
                tokens_per_turn=10,
                infra_error="ConnectionRefusedError: [Errno 111] Connection refused",
            )

            # RoboCasa:
            # ep1: solved at turn 0, finish at turn 1, redundant turn 2 -> keeps 2 turns (0,1)
            _create_synthetic_episode(
                rc_root,
                domain="robocasa",
                ep_name="ep_rc_solved_1",
                cell={"task_name": "ArrangeBreadBasket", "seed": 12, "attempt": 0, "group_size": 6},
                policy_version=pv,
                solved=True,
                n_turns=3,
                tokens_per_turn=12,
                success_turn=0,
                finish_turn=1,
            )
            # ep2: failed 20-turn episode -> subsampled to L=16 turns in all_valid, dropped in rft_success_only
            _create_synthetic_episode(
                rc_root,
                domain="robocasa",
                ep_name="ep_rc_failed_long",
                cell={"task_name": "ArrangeBreadBasket", "seed": 12, "attempt": 1, "group_size": 6},
                policy_version=pv,
                solved=False,
                n_turns=20,
                tokens_per_turn=30,
            )

            # Mode A: Teacher-rollout SFT (all_valid)
            out_all = base / "ds_all_valid"
            meta_all = build_dataset(
                domain_roots={"libero_pro": lib_root, "robocasa": rc_root},
                out_dir=out_all,
                plan_path=DEFAULT_PLAN_PATH,
                policy_version=pv,
                filter_mode="all_valid",
                drop_post_success=True,
                turns_per_episode=16,
                loss_norm="episode_domain_balanced",
                shuffle_seed=3407,
            )
            self.assertEqual(len(meta_all["excluded_episodes"]), 1)
            self.assertEqual(meta_all["domains"]["libero_pro"]["episodes"], 3)
            self.assertEqual(meta_all["domains"]["libero_pro"]["rows"], 3 + 1 + 16)
            self.assertEqual(meta_all["domains"]["robocasa"]["episodes"], 2)
            self.assertEqual(meta_all["domains"]["robocasa"]["rows"], 2 + 16)
            self.assertAlmostEqual(meta_all["domains"]["libero_pro"]["total_gradient_weight_share"], 0.5, places=9)
            self.assertAlmostEqual(meta_all["domains"]["robocasa"]["total_gradient_weight_share"], 0.5, places=9)

            # Mode B: RFT (rft_success_only) — asymmetric retained episodes (2 LIBERO vs 1 RoboCasa), still 50%:50%!
            out_rft = base / "ds_rft"
            meta_rft = build_dataset(
                domain_roots={"libero_pro": lib_root, "robocasa": rc_root},
                out_dir=out_rft,
                plan_path=DEFAULT_PLAN_PATH,
                policy_version=pv,
                filter_mode="rft_success_only",
                drop_post_success=True,
                turns_per_episode=16,
                loss_norm="episode_domain_balanced",
                shuffle_seed=3407,
            )
            self.assertEqual(meta_rft["domains"]["libero_pro"]["episodes"], 2)
            self.assertEqual(meta_rft["domains"]["libero_pro"]["rows"], 3 + 1)
            self.assertEqual(meta_rft["domains"]["robocasa"]["episodes"], 1)
            self.assertEqual(meta_rft["domains"]["robocasa"]["rows"], 2)
            self.assertAlmostEqual(meta_rft["domains"]["libero_pro"]["total_gradient_weight_share"], 0.5, places=9)
            self.assertAlmostEqual(meta_rft["domains"]["robocasa"]["total_gradient_weight_share"], 0.5, places=9)
            self.assertEqual(plan["policy_version"], pv)

    def test_05_dataset_builder_rejects_eval_seed_leakage(self) -> None:
        pv = "offpolicy_teacher_v1"
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            lib_root = base / "libero_pro"
            rc_root = base / "robocasa"
            # Held-out RoboCasa eval seed 3 must be rejected!
            _create_synthetic_episode(
                lib_root,
                domain="libero_pro",
                ep_name="ep_ok",
                cell={"suite": "libero_10_swap", "task": 0, "seed": 15, "attempt": 0, "group_size": 6},
                policy_version=pv,
                solved=True,
                n_turns=1,
                tokens_per_turn=8,
                success_turn=0,
                finish_turn=0,
            )
            _create_synthetic_episode(
                rc_root,
                domain="robocasa",
                ep_name="ep_leaked_eval_seed",
                cell={"task_name": "ArrangeBreadBasket", "seed": 3, "attempt": 0, "group_size": 6},
                policy_version=pv,
                solved=True,
                n_turns=1,
                tokens_per_turn=8,
                success_turn=0,
                finish_turn=0,
            )
            with self.assertRaises(ValueError):
                build_dataset(
                    domain_roots={"libero_pro": lib_root, "robocasa": rc_root},
                    out_dir=base / "out_bad",
                    plan_path=DEFAULT_PLAN_PATH,
                    policy_version=pv,
                    filter_mode="all_valid",
                    drop_post_success=True,
                    turns_per_episode=16,
                    loss_norm="episode_domain_balanced",
                    shuffle_seed=3407,
                )

    def test_06_three_level_loss_norm_and_step_scales(self) -> None:
        # 3 LIBERO episodes (short) vs 1 RoboCasa episode (5x longer):
        synthetic_rows = [
            {"data_source": "libero_pro", "episode": "l1", "output_tokens": 10, "episode_output_tokens": 20, "task_success": True},
            {"data_source": "libero_pro", "episode": "l1", "output_tokens": 10, "episode_output_tokens": 20, "task_success": True},
            {"data_source": "libero_pro", "episode": "l2", "output_tokens": 20, "episode_output_tokens": 20, "task_success": True},
            {"data_source": "libero_pro", "episode": "l3", "output_tokens": 20, "episode_output_tokens": 20, "task_success": False},
            {"data_source": "robocasa", "episode": "r1", "output_tokens": 50, "episode_output_tokens": 100, "task_success": False},
            {"data_source": "robocasa", "episode": "r1", "output_tokens": 50, "episode_output_tokens": 100, "task_success": False},
        ]
        w_rows, meta = assign_offpolicy_weights(synthetic_rows, "episode_domain_balanced")
        self.assertAlmostEqual(meta["domains"]["libero_pro"]["total_gradient_weight_share"], 0.5, places=9)
        self.assertAlmostEqual(meta["domains"]["robocasa"]["total_gradient_weight_share"], 0.5, places=9)

        # Simulate 2 steps with global_batch=4 over N=6 rows (Step 1: indices 0..3; Step 2 partial: indices 4,5,-1,-1)
        s1 = compute_step_microbatch_scales(w_rows, [0, 1, 2, 3], global_batch=4, loss_norm="episode_domain_balanced")
        s2 = compute_step_microbatch_scales(w_rows, [4, 5, -1, -1], global_batch=4, loss_norm="episode_domain_balanced")
        self.assertEqual(s2["scales"][2], 0.0)
        self.assertEqual(s2["scales"][3], 0.0)

        # Every row's step gradient multiplier across the epoch is (N / B) * alpha_i;
        # so summing scale_i * n_i across Step 1 + Step 2 equals N / B = 6 / 4 = 1.5 exactly!
        total_epoch_effective = s1["effective_token_weight_sum"] + s2["effective_token_weight_sum"]
        self.assertAlmostEqual(total_epoch_effective, 6.0 / 4.0, places=9)
        # And LIBERO rows (step 1) vs RoboCasa rows (step 2) still have exact 1:1 total epoch gradient weight (0.75 vs 0.75)!
        self.assertAlmostEqual(s1["effective_token_weight_sum"], 0.75, places=9)
        self.assertAlmostEqual(s2["effective_token_weight_sum"], 0.75, places=9)

        # Compare against token_mean
        tm_rows, _ = assign_offpolicy_weights(synthetic_rows, "token_mean")
        tm_s1 = compute_step_microbatch_scales(tm_rows, [0, 1, 2, 3], global_batch=4, loss_norm="token_mean")
        self.assertAlmostEqual(tm_s1["scales"][0], 1.0 / 60.0, places=9)

    def test_07_vit_freeze_and_gpu_vram_offload_rules(self) -> None:
        mock_qwen35_params = [
            "model.visual.patch_embed.proj.weight",
            "model.visual.blocks.0.attn.qkv.weight",
            "model.visual.merger.mlp.0.weight",
            "model.visual.merger.mlp.2.weight",
            "model.language_model.embed_tokens.weight",
            "model.language_model.layers.0.self_attn.q_proj.weight",
            "lm_head.weight",
        ]
        trainable, frozen = verify_trainable_parameter_freeze(mock_qwen35_params)
        self.assertEqual(
            frozen,
            ["model.visual.patch_embed.proj.weight", "model.visual.blocks.0.attn.qkv.weight"],
        )
        self.assertIn("model.visual.merger.mlp.0.weight", trainable)
        self.assertIn("lm_head.weight", trainable)

        # >= 170 GB VRAM keeps activation offload disabled even if env override is set
        self.assertEqual(select_activation_offload_min_tokens(189.5, "16384"), 0)
        self.assertEqual(select_activation_offload_min_tokens(268.0, "16384"), 0)
        self.assertEqual(select_activation_offload_min_tokens(80.0, None), 32768)
        self.assertEqual(select_activation_offload_min_tokens(141.0, "24576"), 24576)

    def test_08_checkpoint_export_safetensors_and_tokenizer_completion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            ref_dir = base / "ref_ckpt"
            exp_dir = base / "exported_ckpt"
            ref_dir.mkdir()
            exp_dir.mkdir()

            # Populate reference HF checkpoint files
            for fn, obj in (
                ("config.json", {"model_type": "qwen3_5", "hidden_size": 4096}),
                ("generation_config.json", {"temperature": 1.0}),
                ("tokenizer.json", {"version": "1.0"}),
                ("tokenizer_config.json", {"tokenizer_class": "Qwen2Tokenizer"}),
                ("preprocessor_config.json", {"image_processor_type": "Qwen2VLImageProcessor"}),
                ("processor_config.json", {"processor_class": "Qwen3VLProcessor"}),
                ("video_preprocessor_config.json", {"video_processor_type": "Qwen2VLVideoProcessor"}),
            ):
                (ref_dir / fn).write_text(json.dumps(obj) + "\n", encoding="utf-8")
            (ref_dir / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
            (ref_dir / "vocab.json").write_text(json.dumps({"a": 0}) + "\n", encoding="utf-8")
            (ref_dir / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")

            # Write valid mock safetensors (2 bf16 tensors: 2x2 = 8 bytes, 4 = 8 bytes)
            st_path = exp_dir / "model.safetensors"
            _write_mock_safetensors(
                st_path,
                {
                    "lm_head.weight": ("BF16", [2, 2], b"\x00\x3c" * 4),
                    "model.visual.merger.mlp.0.weight": ("BF16", [4], b"\x00\x3c" * 4),
                },
            )
            st_info = verify_safetensors_file(st_path)
            self.assertEqual(st_info["num_tensors"], 2)
            self.assertEqual(st_info["total_numel"], 8)

            hf_info = complete_and_verify_hf_files(exp_dir, ref_dir)
            self.assertGreaterEqual(hf_info["num_verified_files"], 8)
            for req in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json", "chat_template.jinja"):
                self.assertTrue((exp_dir / req).is_file())

            # Truncating model.safetensors by 2 bytes must fail verification
            raw = st_path.read_bytes()
            st_path.write_bytes(raw[:-2])
            with self.assertRaises(ValueError):
                verify_safetensors_file(st_path)

    def test_09_cli_argument_parsing_all_scripts(self) -> None:
        for script in ("collect_teacher_rollouts.py", "build_offpolicy_dataset.py", "train_offpolicy_sft_fsdp.py"):
            proc = subprocess.run(
                [sys.executable, str(THIS_DIR / script), "--help"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"{script} --help failed:\n{proc.stderr}")
            self.assertIn("usage:", proc.stdout.lower())

    def test_10_processor_parity_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            stu = base / "student"
            t_lib = base / "teacher_libero"
            t_rc = base / "teacher_robocasa"
            for d in (stu, t_lib, t_rc):
                d.mkdir()
                (d / "tokenizer.json").write_text('{"version":"1.0"}\n', encoding="utf-8")
                (d / "tokenizer_config.json").write_text('{"cls":"Qwen2Tokenizer"}\n', encoding="utf-8")
                (d / "chat_template.jinja").write_text("{{ messages }}\n", encoding="utf-8")
                (d / "processor_config.json").write_text('{"cls":"Qwen3VLProcessor"}\n', encoding="utf-8")
                (d / "preprocessor_config.json").write_text('{"min_pixels":3136,"max_pixels":1003520}\n', encoding="utf-8")

            report = assert_processor_parity(stu, {"libero_pro": t_lib, "robocasa": t_rc})
            self.assertEqual(len(report["student"]), 5)

            # Mutating 1 byte in chat_template.jinja on one teacher must fail immediately
            (t_lib / "chat_template.jinja").write_text("{{ messages }} \n", encoding="utf-8")
            with self.assertRaises(ValueError):
                assert_processor_parity(stu, {"libero_pro": t_lib, "robocasa": t_rc})

    def test_11_multinode_and_elastic_dcp_verification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            # 1) Node-local check on Node 1 (ranks 4..7 present, ranks 0..3 live on Node 0 and absent here)
            node1_dcp = base / "node1_local_dcp"
            node1_dcp.mkdir()
            for r in (4, 5, 6, 7):
                (node1_dcp / f"__{r}_0.distcp").write_bytes(b"x" * 64)
            self.assertEqual(verify_dcp_directory(node1_dcp, local_ranks=[4, 5, 6, 7]), 4)
            (node1_dcp / "__5_0.distcp").unlink()
            with self.assertRaises(ValueError):
                verify_dcp_directory(node1_dcp, local_ranks=[4, 5, 6, 7])

            # 2) Shared storage full `.metadata` verification (works across 8 <-> 16 GPU elastic resharding!)
            shared_dcp = base / "shared_dcp"
            shared_dcp.mkdir()
            storage_map: dict[str, _MockStorageInfo] = {}
            for r in range(8):
                rel = f"__{r}_0.distcp"
                (shared_dcp / rel).write_bytes(b"y" * 128)
                storage_map[f"param_{r}"] = _MockStorageInfo(rel, 0, 128)
            with (shared_dcp / ".metadata").open("wb") as f:
                pickle.dump(_MockStorageMetadata(storage_map), f)

            self.assertEqual(verify_dcp_directory(shared_dcp, retries=1), 8)

            # Truncating shard 7 from 128 -> 100 bytes must raise ValueError
            (shared_dcp / "__7_0.distcp").write_bytes(b"y" * 100)
            with self.assertRaises(ValueError):
                verify_dcp_directory(shared_dcp, retries=1)

    def test_12_teacher_provenance_and_episode_completeness_guards(self) -> None:
        plan = load_and_validate_plan(DEFAULT_PLAN_PATH)
        pv = "offpolicy_teacher_v1"
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            lib_slot = base / "libero_pro" / "pool_slot_r2_2_s00"
            rc_slot = base / "robocasa" / "pool_slot_r2_2_s00"
            _create_synthetic_episode(
                lib_slot,
                domain="libero_pro",
                ep_name="cell_0000",
                cell={"suite": "libero_10_swap", "task": 0, "seed": 11, "attempt": 0, "group_size": 6},
                policy_version=pv,
                solved=True,
                n_turns=2,
                tokens_per_turn=8,
                success_turn=0,
                finish_turn=1,
            )
            _create_synthetic_episode(
                rc_slot,
                domain="robocasa",
                ep_name="cell_0000",
                cell={"task_name": "ArrangeBreadBasket", "seed": 12, "attempt": 0, "group_size": 6},
                policy_version=pv,
                solved=True,
                n_turns=2,
                tokens_per_turn=8,
                success_turn=0,
                finish_turn=1,
            )
            # Wrong model (student checkpoint instead of frozen specialist) in rollout_status.json MUST be rejected!
            (lib_slot / "rollout_status.json").write_text(
                json.dumps({"domain": "libero_pro", "model": plan["initial_checkpoint"], "evaluation": False}) + "\n",
                encoding="utf-8",
            )
            (rc_slot / "rollout_status.json").write_text(
                json.dumps({"domain": "robocasa", "model": plan["teachers"]["robocasa"], "evaluation": False}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                build_dataset(
                    domain_roots={"libero_pro": base / "libero_pro", "robocasa": base / "robocasa"},
                    out_dir=base / "ds_wrong_model",
                    plan_path=DEFAULT_PLAN_PATH,
                    policy_version=pv,
                    filter_mode="all_valid",
                    drop_post_success=True,
                    turns_per_episode=16,
                    loss_norm="episode_domain_balanced",
                    shuffle_seed=3407,
                )

            # Fix LIBERO rollout_status.json to match frozen LIBERO teacher
            (lib_slot / "rollout_status.json").write_text(
                json.dumps({"domain": "libero_pro", "model": plan["teachers"]["libero_pro"], "evaluation": False}) + "\n",
                encoding="utf-8",
            )
            # Incomplete episode count (1 != expected 10) must fail unless allow_partial_rollouts=True
            with self.assertRaises(ValueError):
                build_dataset(
                    domain_roots={"libero_pro": base / "libero_pro", "robocasa": base / "robocasa"},
                    out_dir=base / "ds_incomplete",
                    plan_path=DEFAULT_PLAN_PATH,
                    policy_version=pv,
                    filter_mode="all_valid",
                    drop_post_success=True,
                    turns_per_episode=16,
                    loss_norm="episode_domain_balanced",
                    shuffle_seed=3407,
                    expected_episodes_per_domain=10,
                    allow_partial_rollouts=False,
                )

            meta_ok = build_dataset(
                domain_roots={"libero_pro": base / "libero_pro", "robocasa": base / "robocasa"},
                out_dir=base / "ds_partial_allowed",
                plan_path=DEFAULT_PLAN_PATH,
                policy_version=pv,
                filter_mode="all_valid",
                drop_post_success=True,
                turns_per_episode=16,
                loss_norm="episode_domain_balanced",
                shuffle_seed=3407,
                expected_episodes_per_domain=10,
                allow_partial_rollouts=True,
            )
            self.assertEqual(meta_ok["verified_rollout_status_files"], {"libero_pro": 1, "robocasa": 1})

            # Also verify ALWAYS_SYNC_HF_FILES overwrites stale processor-re-serialized files from ref_dir
            ref_dir = base / "ref_hf"
            exp_dir = base / "exp_hf"
            ref_dir.mkdir()
            exp_dir.mkdir()
            for fn in set(ALWAYS_SYNC_HF_FILES) | {"preprocessor_config.json"}:
                content = "{{ canonical }}\n" if fn.endswith(".jinja") else json.dumps({"canonical_from_ref": fn}) + "\n"
                (ref_dir / fn).write_text(content, encoding="utf-8")
            (exp_dir / "tokenizer_config.json").write_text('{"drifted": true}\n', encoding="utf-8")
            (exp_dir / "generation_config.json").write_text('{"drifted": true}\n', encoding="utf-8")
            complete_and_verify_hf_files(exp_dir, ref_dir)
            for fn in ALWAYS_SYNC_HF_FILES:
                self.assertEqual((exp_dir / fn).read_bytes(), (ref_dir / fn).read_bytes())

    def test_13_pilot_to_full_rounds_deduction_and_pool_jobs(self) -> None:
        plan = load_and_validate_plan(DEFAULT_PLAN_PATH)
        pv = plan["policy_version"]
        cells_r2, _ = build_multiround_cells(plan, [2], "libero_pro")
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            persist_dir = base / "persist"
            pilot_slot = persist_dir / "libero_pro" / "pool_slot_r2_2_s00"
            # Pre-populate 1 completed round-2 episode inside pilot slot `pool_slot_r2_2_s00`
            _create_synthetic_episode(
                pilot_slot,
                domain="libero_pro",
                ep_name="cell_0000",
                cell=cells_r2[0],
                policy_version=pv,
                solved=True,
                n_turns=2,
                tokens_per_turn=8,
                success_turn=0,
                finish_turn=1,
            )
            dep_path = base / "deployment.json"
            dep_path.write_text(
                json.dumps(
                    {
                        "commit": "deadbeef",
                        "sampling_commit": "deadbeef",
                        "gpus_per_node": 4,
                        "sampling_nodes": ["node0", "node1"],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            pool_dir = base / "pool"
            manifest = prepare_rollout_artifacts(
                plan_path=DEFAULT_PLAN_PATH,
                out_dir=base / "prep_full",
                persist_root=persist_dir,
                local_scratch_dir=base / "scratch",
                rounds=parse_rounds("2-9"),
                domains=["libero_pro", "robocasa"],
                gpus=[0, 1, 2, 3],
                total_shards=8,
                shard_ids=list(range(8)),
                episodes_per_gpu=2,
                repo_root=REPO_ROOT,
                planner_python="/env/planner/python",
                libero_robot_python="/env/libero/python",
                robocasa_robot_python="/env/robocasa/python",
                libero_robot_code=REPO_ROOT,
                robocasa_robot_code=Path("/path/to/robocasa_code"),
                harness_root=Path("/path/to/harness_vla"),
                robocasa_root=Path("/path/to/robocasa_work"),
                pool_dir=pool_dir,
                deployment_path=dep_path,
            )
            self.assertEqual(manifest["domains"]["libero_pro"]["total_planned_cells"], 1536)
            self.assertEqual(manifest["domains"]["libero_pro"]["already_completed_cells"], 1)
            self.assertEqual(manifest["domains"]["libero_pro"]["pending_cells"], 1535)
            self.assertEqual(manifest["domains"]["robocasa"]["pending_cells"], 1536)
            self.assertEqual(len(manifest["pool_jobs_emitted"]), 16)
            # Full run writes to `pool_slot_r2_9_s*` so it never collides with pilot `pool_slot_r2_2_s00`!
            for sh in manifest["domains"]["libero_pro"]["shards"]:
                self.assertTrue(Path(sh["persist_output"]).name.startswith("pool_slot_r2_9_s"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
