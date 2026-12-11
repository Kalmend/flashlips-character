#!/bin/bash
# EX-24 and EX-25, Step 2 (with EX-24's Step 1.3, which arm 4 needs): Fixed mask #1, EMA
# epoch 29, cross-driven on edited frames changed outside its hole
# (scripts/evaluation/leak_arms.py). One group of arms per GPU, the groups in parallel.
#
# Usage: step2_job.sh OUT PYTHON DATA GROUP...
#   OUT, PYTHON, DATA  the job's {out}, {python} and {data}
#   GROUP              test-alignment, test-swaps, select-a, select-b or select-swaps; the
#                      i-th group runs on the i-th GPU of CUDA_VISIBLE_DEVICES
# The checkpoints are read from DATA/checkpoints/ex22-stage1-fixed. Each clip's arms write
# OUT/<clip>/<arm>.json, OUT/<clip>/<arm>/{output,edited}.mkv and, with the smoothed arm,
# OUT/<clip>/source_alignment.json and .npz; each group's log is OUT/<group>.log.
#
# One job on Trainer-3's four GPUs (about 40 min):
#   python -m scripts.deployment.ec2 job trainer-3 --name ex24-ex25-step2 --gpu 0,1,2,3 -- \
#     bash '{code}/docs/tickets/experiments/tickets/EX-24-an-alignment-that-ignores-the-mouth/step2_job.sh' \
#     '{out}' '{python}' '{data}' test-alignment test-swaps select-a select-b
set -euo pipefail
OUT=$1; PY=$2; DATA=$3; shift 3
REQUESTED=("$@")
CKPT=$DATA/checkpoints/ex22-stage1-fixed
EDITOR=$CKPT/visual_editor_ema_epoch029.pt
ENCODER=$CKPT/lips_encoder_ema_epoch029.pt
for f in "$EDITOR" "$ENCODER"; do
  test -f "$f" || { echo "Missing $f: copy Fixed mask #1, EMA epoch 29 there first"; exit 2; }
done

# A group's clip and its arms, the most telling first
arms_of() {
  case $1 in
    test-alignment) echo "test as_is aligned other_alignment resampled smoothed" ;;
    test-swaps)     echo "test swap_beside swap_above swap_rest swap_visible swap_edge" ;;
    select-a)       echo "select as_is aligned other_alignment" ;;
    select-b)       echo "select resampled smoothed" ;;
    select-swaps)   echo "select swap_beside swap_above swap_rest swap_visible swap_edge" ;;
    *) return 1 ;;
  esac
}

IFS=, read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-}"
if [ ${#REQUESTED[@]} -eq 0 ] || [ ${#REQUESTED[@]} -gt ${#GPUS[@]} ]; then
  echo "${#REQUESTED[@]} groups for the GPUs '${CUDA_VISIBLE_DEVICES:-}': give one GPU per group (--gpu)"; exit 2
fi
for g in "${REQUESTED[@]}"; do
  arms_of "$g" > /dev/null || { echo "Unknown group $g"; exit 2; }
done
# The CPU's share of each group (MediaPipe, colour conversions, the seam)
THREADS=$(( $(nproc) / ${#REQUESTED[@]} )); [ "$THREADS" -ge 1 ] || THREADS=1

run_group() {  # GROUP GPU
  local clip arms status
  read -r clip arms <<< "$(arms_of "$1")"
  mkdir -p "$OUT/$clip"
  echo "GROUP $1 on GPU $2, obama_bench_$clip: $arms $(date -u +%H:%M:%S)"
  if CUDA_VISIBLE_DEVICES=$2 OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS \
     "$PY" -m flash_lips.scripts.evaluation.leak_arms \
       --clip "$DATA/evaluation/obama_bench_$clip" --audio "$DATA/obama/benchmark/25fps/Obama_$clip.mp4" \
       --editor "$EDITOR" --encoder "$ENCODER" --references "$DATA/characters/obama_bench_train" \
       --face-landmarker "$DATA/models/face_landmarker.task" --amp --batch-size 4 \
       --arms $arms --out-dir "$OUT/$clip" --save-videos > "$OUT/$1.log" 2>&1; then
    status=0
  else
    status=$?
  fi
  grep -E "ARM DONE|Arm .* failed|Failed arms" "$OUT/$1.log" || true
  echo "GROUP DONE $1 exit $status $(date -u +%H:%M:%S)"
  return $status
}

pids=()
for i in "${!REQUESTED[@]}"; do
  run_group "${REQUESTED[$i]}" "${GPUS[$i]}" &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do
  wait "$p" || fail=1
done
echo "ALL DONE $(date -u +%H:%M:%S), failures: $fail"
exit $fail
