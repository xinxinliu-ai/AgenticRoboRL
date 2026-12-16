"""Recording proxy between the RPent planner and its vLLM server (RL rollouts).

One proxy per GPU. The planner is pointed at
    http://127.0.0.1:<port>/ep/<episode key>/v1
where <episode key> is the cell's path under the run's output root
(<suite>/task_XX/seed_XXX/attempt_KK). For every chat request the proxy

  * overrides the sampling fields with the RL sampling (no top-k / top-p /
    penalties), so the logprobs vLLM returns (raw_logprobs, its default) are
    the behaviour policy's own probabilities;
  * asks vLLM for the prompt / output token ids and the chosen-token logprobs;
  * writes one gzip JSON per request to <out root>/<key>/rl_turns/turn_NNN.json.gz
    (images replaced by sha1 references, bytes stored once in <key>/rl_images/);
  * returns the response WITHOUT the added fields, so the planner sees the
    same shape of answer it gets without the proxy.

Request tracking (agenticroborl/rollout/request_trace.py): when the key ends in /x/<exec id> (runner/gpu_driver.sh with
RL_TRACK_REQUESTS=1), every request also leaves <rid>.start.json / <rid>.end.json under <out root>/_rl_requests/<exec>/,
the record carries "rid" and "exec", and a request answered after its cell was sealed for packing (or after a newer
execution of the same cell started, or after the execution ended) is written to <rid>.late.json.gz there instead of the
cell's rl_turns -- it never becomes a training candidate. Without /x/<exec> nothing changes.

Transient upstream HTTP errors (408 / 429 / 5xx) and connection timeouts
are retried with exponential backoff (1, 2 and 4 s).
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parents[2])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
import argparse
import asyncio
import base64
import gzip
import hashlib
import json
import os
import random
import re
import time
import uuid
from pathlib import Path
from typing import Any

try:
    import httpx
    import uvicorn
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import JSONResponse, Response
except ImportError:
    httpx = uvicorn = FastAPI = Request = JSONResponse = Response = None  # type: ignore[assignment,misc]
    class HTTPException(Exception):  # type: ignore[no-redef]
        def __init__(self, status_code: int, detail: str = "") -> None:
            super().__init__(detail)
            self.status_code, self.detail = status_code, detail

from agenticroborl.rollout.sampling import RL_SAMPLING  # noqa: E402
import agenticroborl.rollout.request_trace as rt  # noqa: E402

SAMPLING_KEYS = tuple(RL_SAMPLING)
ADDED_KEYS = {"logprobs": True, "return_token_ids": True}

_MAX_ATTEMPTS = 4
_RETRY_STATUS = {408, 409, 429}
_DATA_URL = re.compile(r"^data:(?P<mime>[\w/+.-]+);base64,(?P<b64>.*)$", re.S)
_EXT = {"image/png": "png", "image/jpeg": "jpg", "image/jpg": "jpg", "image/webp": "webp"}
_KEY = re.compile(r"^[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)*$")


def _retry_delay(attempt: int) -> float:
    return min(1.0 * 2**attempt, 8.0) * random.uniform(0.75, 1.25)


def _attempt_generation(outcome: str) -> str:
    """Could this upstream attempt have generated tokens we do not see? 'none' only when it certainly did not
    (connection refused, a client-side 4xx refusal); timeouts, transport errors mid-request, 408 and 5xx: 'unknown'."""
    if outcome in ("ok",):
        return "recorded"
    if outcome == "connect":
        return "none"
    if outcome.startswith("http_"):
        code = int(outcome[5:])
        return "unknown" if code >= 500 or code == 408 else "none"
    return "unknown"


class Recorder:
    def __init__(self, out_root: Path, policy_version: str, persist_root: Path | None = None) -> None:
        self.out_root = out_root
        self.policy_version = policy_version
        self.persist_root = persist_root
        if persist_root is not None and persist_root.name.startswith("pool_slot_"):
            self.partial_root = persist_root.parent / ".partial_turns"
        elif persist_root is not None:
            self.partial_root = persist_root / ".partial_turns"
        else:
            self.partial_root = None
        self._locks: dict[str, asyncio.Lock] = {}

    def episode_dir(self, key: str) -> Path:
        if not _KEY.match(key) or ".." in key.split("/"):
            raise HTTPException(status_code=400, detail=f"bad episode key {key!r}")
        return self.out_root / key

    def lock(self, key: str) -> asyncio.Lock:
        return self._locks.setdefault(key, asyncio.Lock())

    @staticmethod
    def next_index(turn_dir: Path) -> int:
        # Restart-safe: the index is the number of records already on disk.
        return sum(1 for p in turn_dir.glob("turn_*.json.gz"))

    @staticmethod
    def strip_images(messages: list[dict[str, Any]], image_dir: Path) -> list[dict[str, Any]]:
        """Replace base64 data URLs by {"type": "image_ref", ...}; store each image once."""
        out = []
        for msg in messages:
            content = msg.get("content")
            if not isinstance(content, list):
                out.append(msg)
                continue
            parts = []
            for part in content:
                url = (part.get("image_url") or {}).get("url") if part.get("type") == "image_url" else None
                m = _DATA_URL.match(url) if isinstance(url, str) else None
                if m is None:
                    parts.append(part)
                    continue
                raw = base64.b64decode(m["b64"])
                sha1 = hashlib.sha1(raw).hexdigest()
                ext = _EXT.get(m["mime"], "bin")
                path = image_dir / f"{sha1}.{ext}"
                if not path.exists():
                    image_dir.mkdir(parents=True, exist_ok=True)
                    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
                    tmp.write_bytes(raw)
                    tmp.rename(path)
                ref = {"type": "image_ref", "sha1": sha1, "mime": m["mime"], "bytes": len(raw),
                       "path": f"rl_images/{path.name}"}
                detail = (part.get("image_url") or {}).get("detail")
                if detail is not None:
                    ref["detail"] = detail
                parts.append(ref)
            out.append({**msg, "content": parts})
        return out

    @staticmethod
    def _messages_match_ignoring_image_bytes(msgs_a: Any, msgs_b: Any) -> bool:
        if not isinstance(msgs_a, list) or not isinstance(msgs_b, list) or len(msgs_a) != len(msgs_b):
            return False
        for ma, mb in zip(msgs_a, msgs_b):
            if not isinstance(ma, dict) or not isinstance(mb, dict):
                return False
            if {k: v for k, v in ma.items() if k != "content"} != {k: v for k, v in mb.items() if k != "content"}:
                return False
            ca, cb = ma.get("content"), mb.get("content")
            if isinstance(ca, list) != isinstance(cb, list):
                return False
            if not isinstance(ca, list):
                if ca != cb:
                    return False
                continue
            if len(ca) != len(cb):
                return False
            for pa, pb in zip(ca, cb):
                if not isinstance(pa, dict) or not isinstance(pb, dict):
                    if pa != pb:
                        return False
                    continue
                if pa.get("type") == "image_ref" and pb.get("type") == "image_ref":
                    if pa.get("mime") != pb.get("mime"):
                        return False
                elif pa != pb:
                    return False
        return True

    async def try_replay(self, key: str, messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        if self.partial_root is None:
            return None
        ep = self.episode_dir(key)
        turn_dir = ep / "rl_turns"
        async with self.lock(key):
            turn_dir.mkdir(parents=True, exist_ok=True)
            idx = self.next_index(turn_dir)
            p_turn = self.partial_root / key / "rl_turns" / f"turn_{idx:03d}.json.gz"
            if not p_turn.is_file() and self.persist_root is not None:
                p_turn = self.persist_root / ".partial_turns" / key / "rl_turns" / f"turn_{idx:03d}.json.gz"
            if not p_turn.is_file():
                return None
            try:
                raw_gz = await asyncio.to_thread(p_turn.read_bytes)
                rec_cached = json.loads(gzip.decompress(raw_gz))
            except Exception:  # noqa: BLE001
                return None
            if rec_cached.get("policy_version") != self.policy_version or rec_cached.get("turn_index") != idx:
                return None
            stripped = await asyncio.to_thread(self.strip_images, messages, ep / "rl_images")
            if not self._messages_match_ignoring_image_bytes(stripped, rec_cached.get("messages")):
                return None
            rec_cached["messages"] = stripped
            data = gzip.compress(json.dumps(rec_cached, separators=(",", ":")).encode(), compresslevel=1)
            path = turn_dir / f"turn_{idx:03d}.json.gz"
            tmp = turn_dir / f".turn_{idx:03d}.tmp{os.getpid()}"
            await asyncio.to_thread(tmp.write_bytes, data)
            tmp.rename(path)
            return rec_cached

    async def write(self, key: str, record: dict[str, Any], messages: list[dict[str, Any]]) -> int:
        ep = self.episode_dir(key)
        turn_dir = ep / "rl_turns"
        async with self.lock(key):
            turn_dir.mkdir(parents=True, exist_ok=True)
            idx = self.next_index(turn_dir)
            record["turn_index"] = idx
            record["messages"] = await asyncio.to_thread(self.strip_images, messages, ep / "rl_images")
            data = gzip.compress(json.dumps(record, separators=(",", ":")).encode(), compresslevel=1)
            path = turn_dir / f"turn_{idx:03d}.json.gz"
            tmp = turn_dir / f".turn_{idx:03d}.tmp{os.getpid()}"
            await asyncio.to_thread(tmp.write_bytes, data)
            tmp.rename(path)
            if self.partial_root is not None:
                try:
                    p_dir = self.partial_root / key / "rl_turns"
                    await asyncio.to_thread(p_dir.mkdir, parents=True, exist_ok=True)
                    p_tmp = p_dir / f".turn_{idx:03d}.tmp{os.getpid()}"
                    await asyncio.to_thread(p_tmp.write_bytes, data)
                    await asyncio.to_thread(p_tmp.rename, p_dir / f"turn_{idx:03d}.json.gz")
                except OSError:
                    pass
        return idx

    async def write_tracked(self, cell_key: str, ex: str, rid: str, record: dict[str, Any],
                            messages: list[dict[str, Any]]) -> tuple[str, str]:
        """Tracked request: the cell's rl_turns (a training candidate, exactly as write()) while the cell is not sealed and
        `ex` is its current execution; otherwise <exec dir>/<rid>.late.json.gz (never trained on). Decided under the
        cell's lock right before the record lands. Returns (where, file name)."""
        ep = self.episode_dir(cell_key)
        ed = rt.exec_dir(self.out_root, ex)
        async with self.lock(cell_key):
            cur = rt.current_exec(self.out_root, cell_key)
            sealed = (ed / "sealed.json").exists()
            ended = (ed / "exec_end.json").exists()   # the planner was terminated: an answer now is late, never a candidate
            if not sealed and not ended and cur in (ex, None):
                turn_dir = ep / "rl_turns"
                turn_dir.mkdir(parents=True, exist_ok=True)
                idx = self.next_index(turn_dir)
                record["turn_index"] = idx
                record["messages"] = await asyncio.to_thread(self.strip_images, messages, ep / "rl_images")
                data = gzip.compress(json.dumps(record, separators=(",", ":")).encode(), compresslevel=1)
                path = turn_dir / f"turn_{idx:03d}.json.gz"
                tmp = turn_dir / f".turn_{idx:03d}.tmp{os.getpid()}"
                await asyncio.to_thread(tmp.write_bytes, data)
                tmp.rename(path)
                return ("rl_turns" if cur == ex else "rl_turns_no_current"), path.name
            ed.mkdir(parents=True, exist_ok=True)
            data = gzip.compress(json.dumps(record, separators=(",", ":")).encode(), compresslevel=1)
            path = ed / f"{rid}.late.json.gz"
            tmp = ed / f".{rid}.late.tmp{os.getpid()}"
            await asyncio.to_thread(tmp.write_bytes, data)
            tmp.rename(path)
            return ("late_sealed" if sealed else "late_ended" if ended else "late_superseded"), path.name


def build_app(upstream: str, recorder: Recorder, timeout_s: float, transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    """transport: tests only (an httpx mock transport instead of the network)."""
    app = FastAPI()
    client = httpx.AsyncClient(base_url=upstream, timeout=httpx.Timeout(timeout_s, connect=30.0), transport=transport)

    async def send(path: str, body: dict[str, Any], attempts: list[str] | None = None) -> httpx.Response:
        # attempts (tracked requests only): one outcome per upstream attempt, see _attempt_generation
        for attempt in range(_MAX_ATTEMPTS):
            try:
                resp = await client.post(path, json=body)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempts is not None:
                    attempts.append("connect" if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)) else f"transport:{type(exc).__name__}")
                if attempt == _MAX_ATTEMPTS - 1:
                    raise HTTPException(status_code=502, detail=f"upstream failed: {exc!r}") from exc
                await asyncio.sleep(_retry_delay(attempt))
                continue
            if attempts is not None:
                attempts.append("ok" if resp.status_code == 200 else f"http_{resp.status_code}")
            if (resp.status_code in _RETRY_STATUS or resp.status_code >= 500) and attempt < _MAX_ATTEMPTS - 1:
                await asyncio.sleep(_retry_delay(attempt))
                continue
            return resp
        raise HTTPException(status_code=502, detail="upstream failed")

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {"ok": True, "policy_version": recorder.policy_version}

    @app.get("/ep/{key:path}/v1/models")
    async def models(key: str) -> Response:
        resp = await client.get("/v1/models")
        return Response(content=resp.content, status_code=resp.status_code, media_type="application/json")

    @app.post("/ep/{key:path}/v1/chat/completions")
    async def chat(key: str, request: Request) -> Response:
        try:
            cell_key, ex = rt.split_key(key)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if ex is not None:
            return await chat_tracked(cell_key, ex, request)
        recorder.episode_dir(key)  # validate before doing any work
        body = await request.json()
        if body.get("stream"):
            raise HTTPException(status_code=400, detail="streaming is not supported by the RL proxy")
        replayed = await recorder.try_replay(key, body.get("messages") or [])
        if replayed is not None:
            p_tok = len(replayed.get("prompt_token_ids") or [])
            c_tok = len(replayed.get("output_token_ids") or [])
            return JSONResponse(content={
                "id": f"chatcmpl-replay-{replayed.get('turn_index', 0)}",
                "object": "chat.completion",
                "created": int(replayed.get("t_end", time.time())),
                "model": body.get("model", ""),
                "choices": [{
                    "index": 0,
                    "message": replayed["message"],
                    "finish_reason": replayed.get("finish_reason", "stop"),
                    "stop_reason": replayed.get("stop_reason"),
                    "logprobs": None,
                }],
                "usage": replayed.get("usage") or {
                    "prompt_tokens": p_tok, "completion_tokens": c_tok, "total_tokens": p_tok + c_tok},
            })
        client_sampling = {k: body.get(k) for k in SAMPLING_KEYS + ("seed", "logprobs", "top_logprobs")}
        client_asked_logprobs = bool(body.get("logprobs"))
        sent = {**body, **RL_SAMPLING, **ADDED_KEYS}
        sent.pop("top_logprobs", None)
        t0 = time.time()
        resp = await send("/v1/chat/completions", sent)
        t1 = time.time()
        try:
            payload = resp.json()
        except ValueError:
            return Response(content=resp.content, status_code=resp.status_code)
        if resp.status_code != 200:
            return JSONResponse(content=payload, status_code=resp.status_code)

        choice = payload["choices"][0]
        content = ((choice.get("logprobs") or {}).get("content")) or []
        output_ids = choice.get("token_ids")
        record = {
            "key": key,
            "policy_version": recorder.policy_version,
            "t_start": t0,
            "t_end": t1,
            "latency_s": round(t1 - t0, 4),
            "client_sampling": client_sampling,
            "sent_sampling": {k: sent.get(k) for k in SAMPLING_KEYS + ("seed",)},
            "request": {k: v for k, v in body.items() if k not in ("messages",)},
            "prompt_token_ids": payload.get("prompt_token_ids"),
            "output_token_ids": output_ids,
            "output_logprobs": [c.get("logprob") for c in content],
            "finish_reason": choice.get("finish_reason"),
            "stop_reason": choice.get("stop_reason"),
            "message": choice.get("message"),
            "usage": payload.get("usage"),
        }
        await recorder.write(key, record, body.get("messages") or [])

        # Give the planner the answer it would have got without the added fields.
        payload.pop("prompt_token_ids", None)
        for c in payload.get("choices", []):
            c.pop("token_ids", None)
            if not client_asked_logprobs:
                c["logprobs"] = None
        return JSONResponse(content=payload)

    async def chat_tracked(cell_key: str, ex: str, request: Request) -> Response:
        """chat() with request tracking (module docstring): start / end files for every request, whatever happens."""
        recorder.episode_dir(cell_key)
        ed = rt.exec_dir(recorder.out_root, ex)
        rid = uuid.uuid4().hex
        t_recv = time.time()
        rt.write_json_atomic(ed / f"{rid}.start.json", {"rid": rid, "exec": ex, "cell_key": cell_key, "t_recv": t_recv})
        attempts: list[str] = []
        end: dict[str, Any] = {"rid": rid, "exec": ex, "t_recv": t_recv, "status": "cancelled", "generation": "unknown"}
        try:
            body = await request.json()
            if body.get("stream"):
                end.update(status="refused", generation="none")
                raise HTTPException(status_code=400, detail="streaming is not supported by the RL proxy")
            client_sampling = {k: body.get(k) for k in SAMPLING_KEYS + ("seed", "logprobs", "top_logprobs")}
            client_asked_logprobs = bool(body.get("logprobs"))
            sent = {**body, **RL_SAMPLING, **ADDED_KEYS}
            sent.pop("top_logprobs", None)
            t0 = time.time()
            try:
                resp = await send("/v1/chat/completions", sent, attempts)
            except HTTPException:
                gens = {_attempt_generation(o) for o in attempts}
                end.update(status="failed", generation="unknown" if "unknown" in gens else "none")
                raise
            t1 = time.time()
            earlier_unknown = any(_attempt_generation(o) == "unknown" for o in attempts[:-1])
            try:
                payload = resp.json()
            except ValueError:
                gens = {_attempt_generation(o) for o in attempts}
                end.update(status=f"bad_json_{resp.status_code}", generation="unknown" if "unknown" in gens or resp.status_code == 200 else "none")
                return Response(content=resp.content, status_code=resp.status_code)
            if resp.status_code != 200:
                gens = {_attempt_generation(o) for o in attempts}
                end.update(status=f"http_{resp.status_code}", generation="unknown" if "unknown" in gens else "none")
                return JSONResponse(content=payload, status_code=resp.status_code)

            choice = payload["choices"][0]
            content = ((choice.get("logprobs") or {}).get("content")) or []
            output_ids = choice.get("token_ids")
            record = {
                "key": cell_key,
                "rid": rid,
                "exec": ex,
                "policy_version": recorder.policy_version,
                "t_start": t0,
                "t_end": t1,
                "latency_s": round(t1 - t0, 4),
                "client_sampling": client_sampling,
                "sent_sampling": {k: sent.get(k) for k in SAMPLING_KEYS + ("seed",)},
                "request": {k: v for k, v in body.items() if k not in ("messages",)},
                "prompt_token_ids": payload.get("prompt_token_ids"),
                "output_token_ids": output_ids,
                "output_logprobs": [c.get("logprob") for c in content],
                "finish_reason": choice.get("finish_reason"),
                "stop_reason": choice.get("stop_reason"),
                "message": choice.get("message"),
                "usage": payload.get("usage"),
            }
            where, fname = await recorder.write_tracked(cell_key, ex, rid, record, body.get("messages") or [])
            known = isinstance(output_ids, list) and not earlier_unknown
            end.update(status="answered", generation="recorded" if known else "unknown",
                       n_output=len(output_ids) if isinstance(output_ids, list) else None,
                       finish_reason=choice.get("finish_reason"), t_start=t0, t_end=t1, where=where, file=fname)

            payload.pop("prompt_token_ids", None)
            for c in payload.get("choices", []):
                c.pop("token_ids", None)
                if not client_asked_logprobs:
                    c["logprobs"] = None
            return JSONResponse(content=payload)
        finally:
            end["attempts"] = attempts
            end["t_done"] = time.time()
            try:
                rt.write_json_atomic(ed / f"{rid}.end.json", end)
            except OSError:
                pass   # a start without an end: the length is unknown, never zero

    @app.on_event("shutdown")
    async def _close() -> None:
        await client.aclose()

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--upstream", required=True, help="e.g. http://127.0.0.1:18100")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--persist-root", default=None)
    ap.add_argument("--policy-version", required=True)
    ap.add_argument("--timeout-s", type=float, default=7200.0)
    a = ap.parse_args()
    rec = Recorder(Path(a.out_root), a.policy_version, Path(a.persist_root) if a.persist_root else None)
    uvicorn.run(build_app(a.upstream, rec, a.timeout_s), host="127.0.0.1", port=a.port,
                log_level="warning", timeout_keep_alive=7200)


if __name__ == "__main__":
    main()
