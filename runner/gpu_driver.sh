#!/usr/bin/env bash
# One GPU of the LIBERO-PRO Qwen baseline: start Qwen (vLLM), the recording proxy, Pi0.5 and SAM3 on
# this GPU, then take cells "<suite> <task> <seed>" off the node's queue one at a
# time and run each through the pinned official RPent CLI.
#
#   gpu_driver.sh <gpu> <run-id> <queue-file|-> [<suite> <task> <seed> <attempt>]
#
# a cell is one ATTEMPT "<suite> <task> <seed> <attempt>"; outputs go to
# <suite>/task_XX/seed_XXX/attempt_KK/, the sampling seed is SD_GENERATION_SEED_BASE+attempt,
# and the seed is checked against the training range before anything runs.
# With "-" as the queue, the single cell given on the command line is run (gate).
# Every experiment setting is in settings.env; nothing is inferred.

set -Eeuo pipefail

GPU=${1:?gpu}; RUN_ID=${2:?run id}; QUEUE=${3:?queue file or -}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck disable=SC1091
source "$HERE/${QB_SETTINGS:-settings.env}"

OUT_ROOT=$RUN_ROOT/outputs/$RUN_ID
LOG_DIR=$RUN_ROOT/logs/$RUN_ID
mkdir -p "$OUT_ROOT" "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/driver.log") 2>&1

# The simulator-truth recorder of rpent_rl_f70d720.patch (rpent/reward) is not used by this runner: keep it off.
export RPENT_SIM_TRUTH_ROOT=

QWEN_PORT=$((18100 + GPU)); VLA_PORT=$((18220 + GPU)); SAM3_PORT=$((18330 + GPU)); PROXY_PORT=$((18150 + GPU))
# vLLM binds Unix sockets under TMPDIR; their paths stop at 107 characters.
JOB_TMP=/tmp/ar-$BATCH-g$GPU
test $((${#JOB_TMP} + 37)) -le 107
mkdir -p "$JOB_TMP" "$LOCAL/cache/triton/ar-$BATCH-g$GPU"

echo "[$(date -Is)] driver start gpu=$GPU run_id=$RUN_ID code=$(git -C "$CODE_DIR" rev-parse HEAD) runner=$(git -C "$HERE" rev-parse HEAD 2>/dev/null || echo unversioned)"
test -d "$CODE_DIR/rpent" || { echo "CODE_DIR ($CODE_DIR) has no rpent/; set RPENT_DIR to a patched RPent checkout" >&2; exit 2; }
test -z "$(git -C "$CODE_DIR" status --porcelain)" || { echo "RPent checkout $CODE_DIR has uncommitted changes; commit the applied patch first" >&2; exit 2; }
_actual_code_sha=$(git -C "$CODE_DIR" log -1 --format=%h --abbrev=7 -- "${CODE_PATHS[@]}")
test -n "$_actual_code_sha"
if test "$CODE_SHA" = "0000000"; then CODE_SHA="$_actual_code_sha"; else test "$_actual_code_sha" = "$CODE_SHA"; fi
if test "${REQUIRE_MEMORY:-0}" = 1; then
    # A memory run reads exactly the pinned official memory: every file is checked.
    test -f "$CODE_DIR/resources/MEMORY_SHA256SUMS.txt" || { echo "no memory installed under $CODE_DIR/resources" >&2; exit 2; }
    test "$(sha256sum "$CODE_DIR/resources/MEMORY_SHA256SUMS.txt" | cut -c1-16)" = "$MEMORY_SHA256SUMS_SHA"
    (cd "$CODE_DIR/resources" && sha256sum --quiet -c MEMORY_SHA256SUMS.txt) || { echo "memory files differ from the pinned revision" >&2; exit 2; }
    test "$(find "$CODE_DIR/resources/libero" -type f ! -name DATASET_REVISION.txt | wc -l)" = "$(wc -l <"$CODE_DIR/resources/MEMORY_SHA256SUMS.txt")" \
        || { echo "extra files under resources/libero" >&2; exit 2; }
else
    # proven must find no memory on disk: the HF memory sync is skipped, and a
    # leftover download would sit where the official prompt used to point.
    test ! -e "$CODE_DIR/resources/libero" || { echo "resources/libero exists in the checkout" >&2; exit 2; }
fi

QWEN_PID=; VLA_PID=; SAM3_PID=; PROXY_PID=
cleanup() {
    status=$?
    echo "[$(date -Is)] cleanup status=$status"
    for pid in "$QWEN_PID" "$VLA_PID" "$SAM3_PID" "$PROXY_PID"; do
        test -n "$pid" && kill -TERM -- "-$pid" 2>/dev/null || true
    done
    sleep 5
    for pid in "$QWEN_PID" "$VLA_PID" "$SAM3_PID" "$PROXY_PID"; do
        test -n "$pid" && kill -KILL -- "-$pid" 2>/dev/null || true
    done
    exit "$status"
}
trap cleanup EXIT INT TERM

cd "$CODE_DIR"
setsid env PI05_CHECKPOINT_PATH="$PI05_CHECKPOINT" "$RPENT_ENV/bin/python" \
    -m rpent.robots.components.pi05_vla_server --transport http --host 127.0.0.1 \
    --port "$VLA_PORT" --cuda-device "$GPU" >"$LOG_DIR/vla_server.log" 2>&1 &
VLA_PID=$!
setsid env SAM3_CHECKPOINT_PATH="$SAM3_CHECKPOINT" "$RPENT_ENV/bin/python" \
    -m rpent.robots.components.sam3_server --transport http --host 127.0.0.1 \
    --port "$SAM3_PORT" --cuda-device "$GPU" >"$LOG_DIR/sam3_server.log" 2>&1 &
SAM3_PID=$!
# The vLLM arguments of the earlier Qwen3.8 runs.
setsid env CUDA_VISIBLE_DEVICES="$GPU" TMPDIR="$JOB_TMP" \
    TRITON_CACHE_DIR="$LOCAL/cache/triton/ar-$BATCH-g$GPU" PATH="$PLANNER_ENV/bin:$PATH" \
    vllm serve "$QWEN_MODEL" --served-model-name "$QWEN_MODEL" --revision "$QWEN_REVISION" \
    --host 127.0.0.1 --port "$QWEN_PORT" --tensor-parallel-size 1 \
    --max-model-len "$QWEN_MAX_LEN" --max-num-seqs "${EPISODES_PER_GPU:-1}" --gpu-memory-utilization "$QWEN_GPU_UTIL" \
    --limit-mm-per-prompt.video 0 --limit-mm-per-prompt.image "$QWEN_MAX_IMAGES" \
    --enable-prefix-caching --enable-auto-tool-choice --generation-config auto \
    --tool-call-parser qwen3_coder --reasoning-parser qwen3 >"$LOG_DIR/qwen_vllm.log" 2>&1 &
QWEN_PID=$!
# the recording proxy the planner talks to (agenticroborl/rollout/proxy.py); it forwards to vLLM.
setsid env PYTHONPATH= "$PLANNER_ENV/bin/python" "$HERE/../agenticroborl/rollout/proxy.py" --port "$PROXY_PORT" \
    --upstream "http://127.0.0.1:$QWEN_PORT" --out-root "$OUT_ROOT" \
    --policy-version "$POLICY_VERSION" >"$LOG_DIR/rl_proxy.log" 2>&1 &
PROXY_PID=$!

rpc_ready() { curl -fsS -X POST "$1/call" -H 'Content-Type: application/json' \
    -d '{"method":"healthz","args":[],"kwargs":{}}' 2>/dev/null | grep -q '"ok": true'; }
qwen_ready() { curl -fsS "http://127.0.0.1:$QWEN_PORT/v1/models" >/dev/null 2>&1; }
proxy_ready() { curl -fsS "http://127.0.0.1:$PROXY_PORT/healthz" 2>/dev/null | grep -q "\"$POLICY_VERSION\""; }
services_alive() {
    kill -0 "$QWEN_PID" 2>/dev/null && kill -0 "$VLA_PID" 2>/dev/null && kill -0 "$SAM3_PID" 2>/dev/null \
        && kill -0 "$PROXY_PID" 2>/dev/null && proxy_ready \
        && qwen_ready && rpc_ready "http://127.0.0.1:$VLA_PORT" && rpc_ready "http://127.0.0.1:$SAM3_PORT"
}
for _ in $(seq 1 180); do
    if services_alive; then break; fi
    for pid in "$QWEN_PID" "$VLA_PID" "$SAM3_PID" "$PROXY_PID"; do
        kill -0 "$pid" 2>/dev/null || { echo "a service died while starting"; tail -n 30 "$LOG_DIR"/*_server.log "$LOG_DIR/qwen_vllm.log" "$LOG_DIR/rl_proxy.log"; exit 1; }
    done
    sleep 10
done
services_alive || { echo "services not ready after 30 min"; exit 1; }
curl -fsS "http://127.0.0.1:$QWEN_PORT/v1/models" >"$OUT_ROOT/vllm_models.json"
echo "[$(date -Is)] Qwen, Pi0.5 and SAM3 ready on gpu $GPU"

run_cell() {
    # $1 suite, $2 task, $3 seed, $4 attempt. Returns 0 when the attempt left a verdict.
    local cell_dir cell_key transcript gen_seed stale
    cell_key=$1/task_$(printf %02d "$2")/seed_$(printf %03d "$3")/attempt_$(printf %02d "$4")
    cell_dir=$OUT_ROOT/$cell_key
    transcript=$cell_dir/transcript_${1#libero_}_t$2_s$3.json
    if test -e "$cell_dir"; then
        # The official CLI appends to its transcript: never reuse a directory.
        stale=$cell_dir.stale_$(date -u +%Y%m%dT%H%M%SZ)
        mv "$cell_dir" "$stale"
    fi
    mkdir -p "$cell_dir"     # claimed now: the pool dispatcher treats an existing cell dir as "already present"
    if test "${EVAL_MODE:-0}" != 1; then
        PYTHONPATH= "$RPENT_ENV/bin/python" "$HERE/collect.py" checkseed "$3" >/dev/null
    fi
    gen_seed=$(PYTHONPATH= "$RPENT_ENV/bin/python" "$HERE/collect.py" genseed "$4")
    printf '%s\n' "${RPENT_ARGS[@]}" "--generation-seed" "$gen_seed" >"$cell_dir/rpent_args.txt"
    # request tracking (RL_TRACK_REQUESTS=1, agenticroborl/rollout/request_trace.py): this execution gets its own id, carried in the planner
    # URL, so the proxy can tell its requests from those of an earlier execution of the same cell; its start and end
    # (the real termination time) are recorded beside the cells. Off: the URL and every file are as before.
    local ep_url="http://127.0.0.1:$PROXY_PORT/ep/$cell_key/v1" exec_id="" track=""
    if test "${EVAL_DIRECT:-0}" = 1; then ep_url="http://127.0.0.1:$QWEN_PORT/v1"; fi
    if test "${RL_TRACK_REQUESTS:-0}" = 1; then
        exec_id=e$(date +%s%N)-$$-$RANDOM-g$GPU; track=$OUT_ROOT/_rl_requests
        mkdir -p "$track/$exec_id" "$track/current"
        printf '{"exec":"%s","cell_key":"%s","t_start":%s,"gpu":"%s","run_id":"%s"}\n' "$exec_id" "$cell_key" "$(date +%s.%N)" "$GPU" "$RUN_ID" >"$track/$exec_id/exec.json"
        printf '%s\n' "$exec_id" >"$track/current/.${cell_key//\//__}.tmp" && mv "$track/current/.${cell_key//\//__}.tmp" "$track/current/${cell_key//\//__}"
        ep_url="http://127.0.0.1:$PROXY_PORT/ep/$cell_key/x/$exec_id/v1"
    fi
    # the episode's own process id goes into its dir: the heartbeat rule kills exactly
    # this pid when the dir has not been written for RL_HUNG_MIN minutes; the driver then sees "no verdict" as usual
    "$RPENT_ENV/bin/python" -m rpent.cli.main --robot libero --libero-type "${LIBERO_TYPE:-pro}" \
        --suite "$1" --task "$2" --seed "$3" --output-dir "$cell_dir" --cuda-device "$GPU" \
        --base-url "$ep_url" \
        --vla-endpoint "http://127.0.0.1:$VLA_PORT" --sam3-endpoint "http://127.0.0.1:$SAM3_PORT" \
        "${RPENT_ARGS[@]}" --generation-seed "$gen_seed" >"$cell_dir/rpent_cli.log" 2>&1 &
    local rpent_pid=$!; echo "$rpent_pid" >"$cell_dir/rpent.pid"
    local rc=0
    wait "$rpent_pid" || { rc=$?; echo "[$(date -Is)] rpent exited $rc for $1 $2 $3 a$4"; }
    if test -n "$exec_id"; then
        printf '{"exec":"%s","t_end":%s,"rc":%s}\n' "$exec_id" "$(date +%s.%N)" "$rc" >"$track/$exec_id/.exec_end.tmp" \
            && mv "$track/$exec_id/.exec_end.tmp" "$track/$exec_id/exec_end.json"
    fi
    PYTHONPATH= "$RPENT_ENV/bin/python" "$HERE/collect.py" verdict "$transcript"
}

next_cell() { flock "$QUEUE.lock" bash -c 'head -n 1 "$0"; sed -i 1d "$0"' "$QUEUE"; }
pool_next_cell() {
    # pool mode: block while the queue is empty and not closed (the controller appends attempts as slots free up)
    local line
    while true; do
        line=$(next_cell)
        if test -n "$line"; then echo "$line"; return 0; fi
        test -e "$QUEUE.close" && return 1
        sleep 20
    done
}

worker() {
    # One episode at a time, until the node's queue is empty. $1 = worker index.
    # pool mode (QB_POOL=1): the round controller keeps appending to the queue, so an empty
    # queue means "wait"; the worker stops once "$QUEUE.close" exists and the queue is empty (pool_next_cell).
    local cells=0 failures=0 status=0 suite task seed attempt
    while read -r suite task seed attempt < <(if test "${QB_POOL:-0}" = 1; then pool_next_cell; else next_cell; fi); do
        attempt=${attempt:-1}
        cells=$((cells + 1))
        echo "[$(date -Is)] w$1 cell $suite task=$task seed=$seed attempt=$attempt"
        if out=$(run_cell "$suite" "$task" "$seed" "$attempt"); then
            echo "[$(date -Is)] w$1 done $suite task=$task seed=$seed attempt=$attempt $out"; failures=0; continue
        fi
        echo "[$(date -Is)] w$1 done $suite task=$task seed=$seed attempt=$attempt $out"
        # No verdict: an infrastructure fault. A driver whose services died must
        # not drain the node's queue -- hand the cell back and stop.
        failures=$((failures + 1))
        echo "$suite $task $seed $attempt" >>"$QUEUE.faults"
        if test "$(grep -cx "$suite $task $seed $attempt" "$QUEUE.faults")" -le 2; then
            echo "$suite $task $seed $attempt" | flock "$QUEUE.lock" tee -a "$QUEUE" >/dev/null
            echo "[$(date -Is)] w$1 no verdict: returned $suite $task $seed a$attempt to the queue"
        else
            status=1
            echo "[$(date -Is)] w$1 no verdict three times: giving up on $suite $task $seed a$attempt"
        fi
        if ! services_alive || test "$failures" -ge 3; then
            status=1
            echo "[$(date -Is)] w$1 services down or $failures faults in a row: stopping"
            break
        fi
    done
    echo "[$(date -Is)] w$1 finished cells=$cells status=$status"
    return "$status"
}

status=0
if test "$QUEUE" = -; then
    run_cell "${4:?suite}" "${5:?task}" "${6:?seed}" "${7:?attempt}" || status=1
else
    WORKERS=()
    for w in $(seq 1 "${EPISODES_PER_GPU:-1}"); do worker "$w" & WORKERS+=("$!"); sleep 5; done
    for pid in "${WORKERS[@]}"; do wait "$pid" || status=1; done
fi
echo "[$(date -Is)] driver done status=$status"
exit "$status"
