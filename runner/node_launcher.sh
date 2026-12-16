#!/usr/bin/env bash
# One node of a rollout round: take this node's slice of the ROUND
# queue (SD_ROUND_QUEUE, built once per round by collect.py round), start one
# gpu_driver.sh per GPU on it, mirror finished attempts to shared storage, report.
#
#   BATCH=<batch> SD_ROUND_QUEUE=<file> node_launcher.sh <node-index> <node-count>
# The round queue is already shuffled; node i takes lines i, i+N, i+2N, ...
# Pool mode: QB_POOL=1 starts with an empty queue that the round controller fills.

set -Eeuo pipefail
NODE_INDEX=${1:?node index, 0-based}; NODE_COUNT=${2:?node count}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck disable=SC1091
source "$HERE/${QB_SETTINGS:-settings.env}"
read -r -a GPUS <<<"${QB_GPUS:-0 1 2 3 4 5 6 7}"

# Take-over mode: QB_TAKEOVER_QUEUE=<file of "<suite> <task> <seed>" lines> makes this node run
# those cells (taken off a slower node's queue) instead of its own share, under the label
# QB_NODE_LABEL (e.g. n2x) so that its run ids and logs stay apart from its first pass.
NODE=${QB_NODE_LABEL:-n$NODE_INDEX}
RUN_GLOB="$TAG-*-$CODE_SHA-$BATCH"   # run ids carry the code commit, not the checkout's HEAD
LOG_DIR=$RUN_ROOT/logs/$TAG-node-$NODE-$CODE_SHA-$BATCH
QUEUE=$LOG_DIR/cells.queue
mkdir -p "$LOG_DIR" "$RUN_ROOT/outputs" "$MIRROR_ROOT/outputs" "$MIRROR_ROOT/logs"
note() { echo "[$(date -Is)] $*" | tee -a "$LOG_DIR/NODE_STATUS.txt"; }
helper() { PYTHONPATH= "$RPENT_ENV/bin/python" "$HERE/${QB_CELLS:-cells.py}" "$@"; }
collect() { PYTHONPATH= "$RPENT_ENV/bin/python" "$HERE/collect.py" "$@"; }
ROUND_QUEUE=${SD_ROUND_QUEUE:?path of the round queue file}
test -s "$ROUND_QUEUE" || { echo "empty round queue $ROUND_QUEUE" >&2; exit 2; }
pending() { awk -v i="$NODE_INDEX" -v n="$NODE_COUNT" 'NR % n == (i + 1) % n' "$ROUND_QUEUE"; }

# The liberopro wheel ships placeholder bddl/init files; refuse an unsynchronised node.
suite_args=(); for suite in $(helper suites); do suite_args+=(--suite "$suite"); done
"$RPENT_ENV/bin/python" "$HERE/check_libero_assets.py" --libero-type "${LIBERO_TYPE:-pro}" "${suite_args[@]}" --tasks "${LIBERO_TASKS:-0-9}" \
    >"$LOG_DIR/libero_assets.log" 2>&1 || { tail -n 1 "$LOG_DIR/libero_assets.log" >&2; exit 2; }

if test "${QB_POOL:-0}" = 1; then
    # pool mode: the round controller appends attempts to this queue while the drivers run;
    # the drivers wait on an empty queue until "$QUEUE.close" exists (gpu_driver.sh). Starts empty.
    : >"$QUEUE.tmp"
elif test -n "${QB_TAKEOVER_QUEUE:-}"; then
    cp "$QB_TAKEOVER_QUEUE" "$QUEUE.tmp"
else
    pending >"$QUEUE.tmp"
fi
# In RL training mode, every queued seed must be a training seed; skip this guard in EVAL_MODE=1.
if test "${EVAL_MODE:-0}" != 1; then
    while read -r _ _ s _; do collect checkseed "$s" >/dev/null; done <"$QUEUE.tmp"
fi
mv "$QUEUE.tmp" "$QUEUE"; : >"$QUEUE.faults"
note "start tag=$TAG code=$CODE_SHA runner=$(git -C "$HERE" rev-parse --short HEAD 2>/dev/null) batch=$BATCH node=$NODE_INDEX/$NODE_COUNT host=$(hostname) gpus=${GPUS[*]} queued=$(wc -l <"$QUEUE")"
test "${QB_POOL:-0}" = 1 && note "pool mode node=$NODE pid=$$ batch=$BATCH queue=$QUEUE"
note "args ${RPENT_ARGS[*]}"

PIDS=(); NAMES=()
for gpu in "${GPUS[@]}"; do
    test -s "$QUEUE" || test "${QB_POOL:-0}" = 1 || break
    run_id="$TAG-${NODE}g$gpu-$CODE_SHA-$BATCH"
    bash "$HERE/gpu_driver.sh" "$gpu" "$run_id" "$QUEUE" >/dev/null 2>&1 &
    PIDS+=("$!"); NAMES+=("$run_id"); note "launched $run_id pid=$!"
done

sync_to_mirror() {
    local rc=0 dir
    # RL_NO_MIRROR=1 skips the per-cell cell.tar mirror (the training packer ships what training needs)
    if test "${RL_NO_MIRROR:-0}" != 1; then
        if test "${EVAL_MODE:-0}" = 1; then
            helper mirror --run-glob "$RUN_GLOB" --local-root "$RUN_ROOT/outputs" --mirror-root "$MIRROR_ROOT/outputs" \
                --state-dir "$LOG_DIR/mirror_state" --settle-s "${1:-120}" >/dev/null || rc=1
        else
            collect mirror --run-glob "$RUN_GLOB" --local-root "$RUN_ROOT/outputs" --mirror-root "$MIRROR_ROOT/outputs" \
                --state-dir "$LOG_DIR/mirror_state" --settle-s "${1:-120}" >/dev/null || rc=1
        fi
    fi
    for dir in "$RUN_ROOT"/logs/$RUN_GLOB "$LOG_DIR"; do
        test -d "$dir" && { rsync -r --ignore-times --exclude="mirror_state/" "$dir" "$MIRROR_ROOT/logs/" || rc=1; }
    done
    return "$rc"
}
( while sleep 600; do sync_to_mirror || echo "[$(date -Is)] periodic mirror sync failed" >&2; done ) &
SYNC_PID=$!

status=0
for i in "${!PIDS[@]}"; do
    rc=0; wait "${PIDS[$i]}" || rc=$?
    if test "$rc" -eq 0; then note "${NAMES[$i]} finished"; else note "${NAMES[$i]} failed: $rc"; status=1; fi
done
kill "$SYNC_PID" 2>/dev/null || true
sync_to_mirror 0 || { note "final mirror sync failed; local copy kept under $RUN_ROOT"; status=1; }
remaining=$(wc -l <"$QUEUE")
test "$remaining" -eq 0 || status=1
note "NODE_FINISHED status=$status queue_left=$remaining faults=$(sort -u "$QUEUE.faults" 2>/dev/null | wc -l)"
sync_to_mirror 0 || true
exit "$status"
