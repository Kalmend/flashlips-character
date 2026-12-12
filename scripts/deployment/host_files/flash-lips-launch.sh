#!/bin/bash
# Starts one training run in the background on one or more GPUs of an EC2 training host.
#
# Usage: flash-lips-launch.sh ROOT RUN GPU -- COMMAND [ARGS...]
#   ROOT  EC2_REMOTE_ROOT
#   RUN   run name; ROOT/runs/RUN/code holds the run's code snapshot
#   GPU   a GPU index or a comma-separated list of indices (e.g. 0,1,2,3);
#         "auto" for the first GPU that no run holds and no process uses, "auto:N" for the
#         first N such GPUs; or "none" for a job without a GPU (CUDA_VISIBLE_DEVICES is empty)
#
# Each GPU is reserved with flock on ROOT/locks/gpu<N>.lock. The run inherits the locks'
# file descriptors, so the locks are held exactly as long as a process of the run lives
# (crashes and kill -9 included) and are free after a reboot. A lock file's content
# names the run that took it last. A run gets all of its GPUs or none.
#
# The run's processes get FLASH_LIPS_RUN=RUN (the idle watchdog's sign of a training run),
# FLASH_LIPS_RUN_DIR=ROOT/runs/RUN (its run.json records the commit of the run's code),
# CUDA_VISIBLE_DEVICES=<the GPUs>, PYTHONPATH=ROOT/runs/RUN/pkg (pkg/flash_lips links to
# ../code, so `flash_lips` imports the run's own code), the host's shared model caches, and
# HOME, XDG_CACHE_HOME, TMPDIR and MPLCONFIGDIR under ROOT/cache, so that nothing they write
# lands outside ROOT. LD_LIBRARY_PATH starts with ROOT/tools/gl/lib, where setup unpacks the
# GL library MediaPipe needs (libGLESv2.so.2) without installing it system-wide.
#
# Writes in ROOT/runs/RUN: gpu (the indices, comma-separated), started_at, pid (the run's
# process group), train.log, and when COMMAND ends: exit_code, finished_at.
# Prints "STARTED gpu=<N[,M...]> pid=<PID>" and exits 0, or prints why and exits 3 when a
# requested GPU (or, with auto, enough GPUs) is taken.
set -euo pipefail

if [ $# -lt 5 ] || [ "$4" != "--" ]; then
    echo "usage: $0 ROOT RUN GPU -- COMMAND [ARGS...]" >&2
    exit 2
fi
ROOT=$1
RUN=$2
GPU=$3
shift 4
RUN_DIR="$ROOT/runs/$RUN"
LOCKS="$ROOT/locks"

if [ ! -d "$RUN_DIR/code" ]; then
    echo "missing $RUN_DIR/code (push the run's code first)" >&2
    exit 2
fi
mkdir -p "$LOCKS" "$RUN_DIR/pkg" "$RUN_DIR/output" "$ROOT/cache"
ln -sfn ../code "$RUN_DIR/pkg/flash_lips"

gpu_has_process() {
    local uuid
    uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$1")
    nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -qx "$uuid"
}

# File descriptors of the GPU locks taken so far (left open: the run inherits them)
held_fds=()

try_lock() {
    local fd
    exec {fd}>>"$LOCKS/gpu$1.lock"
    if flock -n "$fd"; then
        held_fds+=("$fd")
        return 0
    fi
    exec {fd}>&-
    return 1
}

release_last() {
    local fd=${held_fds[-1]}
    unset 'held_fds[-1]'
    exec {fd}>&-
}

release_all() {
    while [ ${#held_fds[@]} -gt 0 ]; do
        release_last
    done
}

last_holder() {
    cat "$LOCKS/gpu$1.lock" 2>/dev/null || true
}

chosen=()
if [ "$GPU" = "none" ]; then
    chosen=(none)
elif [ "$GPU" = "auto" ] || [[ "$GPU" == auto:* ]]; then
    want=1
    if [[ "$GPU" == auto:* ]]; then
        want=${GPU#auto:}
        if ! [[ "$want" =~ ^[1-9][0-9]*$ ]]; then
            echo "Bad GPU count in '$GPU' (expected auto:N with N >= 1)" >&2
            exit 2
        fi
    fi
    gpu_indices=$(nvidia-smi --query-gpu=index --format=csv,noheader)
    for i in $gpu_indices; do
        if [ ${#chosen[@]} -ge "$want" ]; then
            break
        fi
        if try_lock "$i"; then
            if gpu_has_process "$i"; then
                release_last
                continue
            fi
            chosen+=("$i")
        fi
    done
    if [ ${#chosen[@]} -lt "$want" ]; then
        release_all
        echo "NO_FREE_GPU: fewer than $want GPU(s) are free of runs and other processes"
        for i in $gpu_indices; do
            echo "  gpu$i: last taken by run '$(last_holder "$i")'"
        done
        exit 3
    fi
else
    gpu_indices=$(nvidia-smi --query-gpu=index --format=csv,noheader)
    IFS=, read -ra wanted <<< "$GPU"
    for i in "${wanted[@]}"; do
        if ! grep -qx "$i" <<< "$gpu_indices"; then
            release_all
            echo "No GPU $i on this host (GPUs: $(echo $gpu_indices))" >&2
            exit 2
        fi
        if ! try_lock "$i"; then
            release_all
            echo "GPU_BUSY: gpu$i is held by run '$(last_holder "$i")'"
            exit 3
        fi
        if gpu_has_process "$i"; then
            release_all
            echo "GPU_BUSY: gpu$i runs a compute process that no run started"
            exit 3
        fi
        chosen+=("$i")
    done
fi
if [ "${chosen[0]}" != none ]; then
    for i in "${chosen[@]}"; do
        echo "$RUN" > "$LOCKS/gpu$i.lock"
    done
fi
gpu_list=$(IFS=,; echo "${chosen[*]}")

cd "$RUN_DIR"
rm -f pid exit_code finished_at killed
echo "$gpu_list" > gpu
date -u +%Y-%m-%dT%H:%M:%SZ > started_at

export FLASH_LIPS_RUN="$RUN"
export FLASH_LIPS_RUN_DIR="$RUN_DIR"
if [ "$gpu_list" = none ]; then
    export CUDA_VISIBLE_DEVICES=""
else
    export CUDA_VISIBLE_DEVICES="$gpu_list"
fi
export PYTHONPATH="$RUN_DIR/pkg"
export PYTHONUNBUFFERED=1
export HF_HOME="$ROOT/cache/huggingface"
export TORCH_HOME="$ROOT/cache/torch"
export MEDIAPIPE_FACE_LANDMARKER_PATH="$ROOT/data/models/face_landmarker.task"
# The home directory holds InsightFace's models (~/.insightface) and fontconfig's cache
export HOME="$ROOT/cache/home"
export XDG_CACHE_HOME="$ROOT/cache/xdg"
export TMPDIR="$ROOT/cache/tmp"
export MPLCONFIGDIR="$ROOT/cache/matplotlib"
mkdir -p "$HOME" "$XDG_CACHE_HOME" "$TMPDIR" "$MPLCONFIGDIR"
export LD_LIBRARY_PATH="$ROOT/tools/gl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# setsid: the run gets its own process group (pid), so `kill -- -<pid>` reaches the
# trainer and its DataLoader workers. The TERM/INT trap lets the wrapper record the exit
# code after the trainer is stopped.
setsid bash -c '
    echo $$ > pid
    trap "true" TERM INT
    "$@"
    ec=$?
    echo "$ec" > exit_code
    date -u +%Y-%m-%dT%H:%M:%SZ > finished_at
' flash-lips-run "$@" < /dev/null >> train.log 2>&1 &

for _ in $(seq 100); do
    if [ -s pid ]; then
        break
    fi
    sleep 0.1
done
if [ ! -s pid ]; then
    echo "The run did not start: no pid file after 10 s; see $RUN_DIR/train.log" >&2
    exit 1
fi
echo "STARTED gpu=$gpu_list pid=$(cat pid)"
