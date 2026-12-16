"""Score recorded student calls with one frozen vLLM teacher; explicit GPU allocation required.

Run once per domain. Outputs are per-call immutable sidecars; they contain no task reward.
The prompt-logprob alignment follows verl/workers/rollout/vllm_rollout/utils.py.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parents[3])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import sys

from agenticroborl.trainer.mopd.data import DOMAINS, atomic_json, digest, load_config, read_record, read_scores, sample_id


def response_scores(output, prompt_ids, response_ids):
    sequence = prompt_ids + response_ids
    if output.prompt_token_ids != sequence:
        actual = output.prompt_token_ids
        first = next((i for i, (a, b) in enumerate(zip(actual, sequence)) if a != b),
                     min(len(actual), len(sequence)))
        raise ValueError(f"Teacher processor changed the recorded token sequence: "
                         f"expected={len(sequence)} actual={len(actual)} first_mismatch={first}")
    probs = output.prompt_logprobs
    if probs is None or len(probs) != len(sequence):
        raise ValueError("Teacher did not return one prompt score per token")
    result = []
    for pos in range(len(prompt_ids), len(sequence)):
        entries = probs[pos]
        if entries is None or sequence[pos] not in entries:
            raise ValueError(f"Missing chosen-token score at position {pos}")
        value = float(entries[sequence[pos]].logprob)
        if not math.isfinite(value) or value > 1e-5:
            raise ValueError("Invalid teacher probability")
        result.append(value)
    return result


def check_processors(student, teacher):
    files = ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "processor_config.json"]
    if (Path(student) / "preprocessor_config.json").exists() or (Path(teacher) / "preprocessor_config.json").exists():
        files.append("preprocessor_config.json")
    for filename in files:
        if digest(Path(student) / filename) != digest(Path(teacher) / filename):
            raise ValueError(f"Teacher/student mismatch: {filename}")


def install_chunked_prompt_logprobs(sampler_cls=None, chunk_tokens: int = 2048):
    """Chunk float32 log_softmax + gather_logprobs to avoid 30-55 GiB peak VRAM spikes on 248k-vocab models."""
    import torch
    if sampler_cls is None:
        from vllm.v1.sample.sampler import Sampler as sampler_cls
    if getattr(sampler_cls, "_mopd_chunked_installed", False):
        return sampler_cls
    orig_gather = sampler_cls.gather_logprobs

    def _compute_logprobs(logits: torch.Tensor) -> torch.Tensor:
        if logits.ndim == 2 and logits.shape[0] > chunk_tokens:
            return logits
        return logits.log_softmax(dim=-1, dtype=torch.float32)

    def _gather_logprobs(logprobs: torch.Tensor, num_logprobs: int, token_ids: torch.Tensor):
        if logprobs.ndim != 2 or logprobs.shape[0] <= chunk_tokens:
            lp = logprobs if logprobs.dtype == torch.float32 else logprobs.log_softmax(dim=-1, dtype=torch.float32)
            return orig_gather(lp, num_logprobs, token_ids)
        idx_list, lp_list, rnk_list = [], [], []
        cls_out = None
        for start in range(0, logprobs.shape[0], chunk_tokens):
            end = min(start + chunk_tokens, logprobs.shape[0])
            sub = logprobs[start:end]
            sub_lp = sub if sub.dtype == torch.float32 else sub.log_softmax(dim=-1, dtype=torch.float32)
            sub_res = orig_gather(sub_lp, num_logprobs, token_ids[start:end])
            cls_out = type(sub_res)
            idx_list.append(getattr(sub_res, "logprob_token_ids", sub_res[0]))
            lp_list.append(getattr(sub_res, "logprobs", sub_res[1]))
            rnk_list.append(getattr(sub_res, "selected_token_ranks", sub_res[2]))
            del sub_lp
        return cls_out(torch.cat(idx_list, dim=0), torch.cat(lp_list, dim=0), torch.cat(rnk_list, dim=0))

    sampler_cls.compute_logprobs = staticmethod(_compute_logprobs)
    sampler_cls.gather_logprobs = staticmethod(_gather_logprobs)
    sampler_cls._mopd_chunked_installed = True
    return sampler_cls


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--samples", required=True)
    p.add_argument("--domain", choices=sorted(DOMAINS), required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--tensor-parallel", type=int, required=True)
    p.add_argument("--max-model-len", type=int, required=True)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.4)
    p.add_argument("--shard-id", type=int, default=0, help="0-based shard index for multi-GPU/multi-node scoring")
    p.add_argument("--num-shards", type=int, default=1, help="total shards across all GPUs/nodes")
    p.add_argument("--score-batch-size", type=int, default=0,
                   help="max concurrent requests per vLLM generate call (0 = auto based on GPU VRAM)")
    p.add_argument("--drop-uniform-groups", action="store_true",
                   help="skip calls from all-success or all-failure groups when requested")
    p.add_argument("--drop-all-success-groups", action="store_true",
                   help="skip calls from all-success groups while keeping mixed and all-failure groups")
    p.add_argument("--lock-tag", default="", help="optional distinct lock suffix for async pre-scoring workers")
    a = p.parse_args()
    if a.num_shards < 1 or not 0 <= a.shard_id < a.num_shards:
        p.error("Require 0 <= --shard-id < --num-shards")
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        p.error("Set CUDA_VISIBLE_DEVICES to explicitly allocated GPUs before scoring")
    cfg = load_config(a.config)
    teacher = cfg["teachers"][a.domain]
    check_processors(cfg["student_model"], teacher)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    if a.lock_tag:
        lock_name = f".{a.domain}.{a.lock_tag}.lock"
    else:
        lock_name = f".{a.domain}.lock" if a.num_shards == 1 else f".{a.domain}.shard_{a.shard_id}.lock"
    lock = (a.out_dir / lock_name).open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest_path = a.out_dir / f"{a.domain}.teacher.json"
    if manifest_path.exists():
        saved_manifest = json.loads(manifest_path.read_text())
        if saved_manifest.get("teacher_model") != teacher:
            raise ValueError("Teacher weights changed; use a fresh score directory")
        teacher_sha = saved_manifest["teacher_model_sha256"]
    else:
        teacher_sha = digest(Path(teacher) / "model.safetensors")
        manifest = {"teacher_model": teacher, "teacher_model_sha256": teacher_sha}
        atomic_json(manifest_path, manifest)
    all_rows = [json.loads(line) for line in Path(a.samples).read_text().splitlines() if line.strip()]
    if not any(r["data_source"] == a.domain for r in all_rows):
        p.error("No samples for this domain")
    if a.drop_uniform_groups and all_rows:
        from agenticroborl.trainer.losses import task_advantages
        _, _, keep = task_advantages(all_rows, 1.0, return_keep=True)
        all_rows = [r for r, k in zip(all_rows, keep) if k]
    if a.drop_all_success_groups and all_rows:
        from agenticroborl.trainer.losses import non_all_success_keep
        keep_as = non_all_success_keep(all_rows)
        if any(keep_as):
            all_rows = [r for r, k in zip(all_rows, keep_as) if k]
    rows = [r for r in all_rows if r["data_source"] == a.domain]
    if not rows:
        print(json.dumps({"domain": a.domain, "shard_id": a.shard_id, "verified_existing_scores": 0}))
        return
    my_rows = rows[a.shard_id::a.num_shards]
    pending = []
    for row in my_rows:
        rec = read_record(row)
        if sample_id(row) != row["sample_id"]:
            raise ValueError("Incorrect sample identity")
        if len(rec["prompt_token_ids"]) + len(rec["output_token_ids"]) + 1 > a.max_model_len:
            raise ValueError("Teacher context is too short; do not silently truncate")
        if (a.out_dir / f"{row['sample_id']}.json").exists():
            read_scores(row, cfg, a.out_dir, _rec=rec)
        else:
            pending.append((row, rec))
    if not pending:
        print(json.dumps({"domain": a.domain, "shard_id": a.shard_id, "verified_existing_scores": len(my_rows)}))
        return

    # Sort pending by (episode_dir, turn_file) so all turns of an episode are scored consecutively
    # and decoded PIL images can be cached once per episode instead of O(T^2) times.
    pending.sort(key=lambda item: (item[0]["episode_dir"], item[0]["turn_file"]))

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if a.tensor_parallel == 1:
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    import copy
    from PIL import Image
    import torch
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    install_chunked_prompt_logprobs(chunk_tokens=2048)
    processor = AutoProcessor.from_pretrained(cfg["student_model"], local_files_only=True)
    img_pad = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    _gpu_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 80.0
    _score_bs = a.score_batch_size if a.score_batch_size > 0 else (4 if _gpu_gb >= 100.0 else 1)
    _batched_toks = 16384 if _gpu_gb >= 170.0 else (8192 if _gpu_gb >= 100.0 else 4096)
    _gpu_util = a.gpu_memory_utilization
    if abs(_gpu_util - 0.4) < 1e-6:
        _gpu_util = 0.65 if _gpu_gb >= 170.0 else (0.55 if _gpu_gb >= 100.0 else 0.40)
    llm = LLM(model=teacher, tensor_parallel_size=a.tensor_parallel, max_model_len=a.max_model_len,
              max_num_seqs=_score_bs, max_num_batched_tokens=_batched_toks, gpu_memory_utilization=_gpu_util,
              enable_prefix_caching=False, enforce_eager=True)
    params = SamplingParams(temperature=1.0, max_tokens=1, prompt_logprobs=0, detokenize=False)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    _ep_img_cache = {}
    _cur_ep_dir = None

    def _prepare_cached(raw_messages, ep_dir):
        nonlocal _cur_ep_dir
        if ep_dir != _cur_ep_dir:
            _ep_img_cache.clear()
            _cur_ep_dir = ep_dir
        msgs = copy.deepcopy(raw_messages)
        images = []
        for m in msgs:
            if m["role"] == "assistant" and m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    arg = tc["function"].get("arguments")
                    if isinstance(arg, str):
                        try:
                            tc["function"]["arguments"] = json.loads(arg)
                        except Exception:
                            tc["function"]["arguments"] = {}
                if m.get("content") is None:
                    m["content"] = ""
            c = m.get("content")
            if isinstance(c, list):
                for it in c:
                    if it.get("type") == "image_ref":
                        rel_p = it["path"]
                        img = _ep_img_cache.get(rel_p)
                        if img is None:
                            img = Image.open(os.path.join(ep_dir, rel_p)).convert("RGB")
                            _ep_img_cache[rel_p] = img
                        images.append(img)
                        it.clear()
                        it["type"] = "image"
        return msgs, images

    idx = 0
    while idx < len(pending):
        ep_dir = pending[idx][0]["episode_dir"]
        chunk = []
        while idx < len(pending) and pending[idx][0]["episode_dir"] == ep_dir and len(chunk) < _score_bs:
            chunk.append(pending[idx])
            idx += 1
        batch_inputs = []
        batch_meta = []
        for row, rec in chunk:
            messages, images = _prepare_cached(rec["messages"], row["episode_dir"])
            prefix = processor.apply_chat_template(messages, tools=rec["request"].get("tools"),
                                                   add_generation_prompt=True, tokenize=False)
            prompt = rec["prompt_token_ids"]
            response = rec["output_token_ids"]
            raw_prompt = processor.tokenizer.encode(prefix, add_special_tokens=False)
            if [t for t in raw_prompt if t != img_pad] != [t for t in prompt if t != img_pad]:
                for m in messages:
                    c = m.get("content")
                    if isinstance(c, list):
                        imgs = ["<|vision_start|><|image_pad|><|vision_end|>" for it in c if it.get("type") in ("image", "image_ref")]
                        txts = [str(it.get("text", "")) for it in c if it.get("type") not in ("image", "image_ref")]
                        tp = "\n".join(txts)
                        m["content"] = "\n".join(imgs + ([tp] if tp else [])) if imgs else tp
                prefix = processor.apply_chat_template(messages, tools=rec["request"].get("tools"),
                                                       add_generation_prompt=True, tokenize=False)
                raw_prompt = processor.tokenizer.encode(prefix, add_special_tokens=False)
            if [t for t in raw_prompt if t != img_pad] != [t for t in prompt if t != img_pad]:
                raise ValueError("Student prompt replay does not match the recorded non-image tokens")
            # vLLM expands image placeholders itself and response_scores() strictly verifies
            # output.prompt_token_ids == prompt + response across all expanded image + text tokens.
            inputs = {"prompt_token_ids": raw_prompt + response}
            if images:
                inputs["multi_modal_data"] = {"image": images}
            batch_inputs.append(inputs)
            batch_meta.append((row, prompt, response))
        outputs = llm.generate(batch_inputs, params, use_tqdm=False)
        for output, (row, prompt, response) in zip(outputs, batch_meta, strict=True):
            score = {"schema": 1, "sample_id": row["sample_id"], "data_source": a.domain,
                     "policy_version": row["policy_version"], "record_sha256": row["record_sha256"],
                     "teacher_model": teacher, "teacher_model_sha256": teacher_sha,
                     "output_token_ids": response, "response_logprobs": response_scores(output, prompt, response)}
            atomic_json(a.out_dir / f"{row['sample_id']}.json", score)
            print(json.dumps({"scored": row["sample_id"], "domain": a.domain, "tokens": len(response)}), flush=True)
    print(json.dumps({"domain": a.domain, "new_scores": len(pending), "total_scores": len(rows)}))


if __name__ == "__main__":
    main()
