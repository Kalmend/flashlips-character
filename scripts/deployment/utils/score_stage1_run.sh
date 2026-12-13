#!/usr/bin/env bash
# Job body: scores every checkpoint that each given Stage 1 run on the host kept, with the
# evaluation's stage1 command on one clip and reference pool: best, best_sync, final (or, when the
# run has none, its last latest_epochNNN), ema_best, ema_best_sync, its last ema_latest_epochNNN
# and each kept ema_epochNNN. Each checkpoint is scored in its own process, in two parallel
# streams on the job's GPU (scoring is mostly CPU-bound): one takes the tags at even positions,
# the other those at odd ones. Videos are saved for every tag but the ema_epochNNN ones.
# Reports go to {out}/<run>/<tag>.json; exits 1 if any is missing.
# Arguments: {out} {python} {data} {root} <clip dir> <audio> <reference character dir> <run> [<run> ...]
# A checkpoint that records no crop is scored on the clip's crop (--allow-unrecorded-crop); one that
# records a crop is still checked against the clip's and the references'.
set -euo pipefail
OUT="$1"; PY="$2"; DATA="$3"; ROOT="$4"; CLIP="$5"; AUDIO="$6"; REFS="$7"; shift 7
[ $# -ge 1 ] || { echo "give at least one run after the reference character dir"; exit 2; }
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
stream() {
  local k="$1" i=0
  for tag in $TAGS; do
    if [ $((i % 2)) -eq "$k" ]; then
      editor="$RUN_OUT/visual_editor_$tag.pt"; encoder="$RUN_OUT/lips_encoder_$tag.pt"
      if [ ! -f "$editor" ] || [ ! -f "$encoder" ]; then
        echo "MISSING $run $tag: $editor or $encoder"; i=$((i + 1)); continue
      fi
      case "$tag" in ema_epoch*) save=() ;; *) save=(--save-dir "$tag") ;; esac
      echo "SCORING $run $tag $(date -u +%H:%M:%S)"
      "$PY" -m flash_lips.scripts.evaluation stage1 \
        --clip "$CLIP" --audio "$AUDIO" \
        --editor "$editor" --encoder "$encoder" --references "$REFS" \
        --face-landmarker "$DATA/models/face_landmarker.task" \
        --amp --batch-size 4 --no-speed --allow-unrecorded-crop --out "$tag.json" "${save[@]}" > "$tag.log" 2>&1 || echo "FAILED $run $tag"
      tail -1 "$tag.log"
    fi
    i=$((i + 1))
  done
}
missing=0
for run in "$@"; do
  RUN_OUT=$(ls -d "$ROOT/runs/$run/output/"*/ | head -1); RUN_OUT=${RUN_OUT%/}
  mkdir -p "$OUT/$run"; cd "$OUT/$run"
  TAGS="best best_sync"
  if [ -f "$RUN_OUT/visual_editor_final.pt" ]; then TAGS="$TAGS final"
  else last=$(ls "$RUN_OUT"/visual_editor_latest_epoch*.pt | sort | tail -1); last=${last##*/visual_editor_}; TAGS="$TAGS ${last%.pt}"; fi
  TAGS="$TAGS ema_best ema_best_sync"
  emalast=$(ls "$RUN_OUT"/visual_editor_ema_latest_epoch*.pt | sort | tail -1); emalast=${emalast##*/visual_editor_}; TAGS="$TAGS ${emalast%.pt}"
  for f in $(ls "$RUN_OUT"/visual_editor_ema_epoch*.pt | sort); do t=${f##*/visual_editor_}; TAGS="$TAGS ${t%.pt}"; done
  echo "RUN $run $(date -u +%H:%M:%S): $TAGS"
  stream 0 & p0=$!
  stream 1 & p1=$!
  wait $p0 || true; wait $p1 || true
  for tag in $TAGS; do [ -f "$tag.json" ] || { echo "NO REPORT $run $tag"; missing=1; }; done
  echo "RUN DONE $run $(date -u +%H:%M:%S)"
done
echo "ALL DONE $(date -u +%H:%M:%S)"
exit $missing
