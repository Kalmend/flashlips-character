#!/usr/bin/env bash
# Job body: scores a LipsChange run on the host with the evaluation's stage1 command on one clip
# and reference pool: every editor it kept (lipschange_*.pt: live best and last, EMA best, the kept
# EMA epochs) with the lips encoder it saved, and the Stage 1 editor it was fine-tuned from (as
# base_<tag>, with that editor's own encoder). Each checkpoint is scored in its own process, in two
# parallel streams on the job's GPU. Videos are saved for base_<tag>, lipschange_best and
# lipschange_ema_best only, to spare the host's disk. Reports go to {out}/<run>/<tag>.json; exits 1
# if any is missing.
# Arguments: {out} {python} {data} {root} <run> <base run's checkpoint dir> <base tag> <clip dir> <audio> <reference character dir>
# A checkpoint that records no crop is scored on the clip's crop (--allow-unrecorded-crop); one that
# records a crop is still checked against the clip's and the references'.
set -euo pipefail
OUT="$1"; PY="$2"; DATA="$3"; ROOT="$4"; run="$5"; BASE_OUT="$6"; BASE_TAG="$7"; CLIP="$8"; AUDIO="$9"; REFS="${10}"
RUN_OUT="$ROOT/runs/$run/output"
mkdir -p "$OUT/$run"; cd "$OUT/$run"
ENC=$(ls "$RUN_OUT"/lips_encoder_*.pt | head -1)
# name:editor:encoder triples; the base editor goes with its own encoder
ITEMS="base_$BASE_TAG:$BASE_OUT/visual_editor_$BASE_TAG.pt:$BASE_OUT/lips_encoder_$BASE_TAG.pt"
for f in $(ls "$RUN_OUT"/lipschange_*.pt | sort); do
  t=${f##*/}; t=${t%.pt}; ITEMS="$ITEMS $t:$f:$ENC"
done
echo "RUN $run $(date -u +%H:%M:%S): $ITEMS"
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
stream() {
  local k="$1" i=0
  for item in $ITEMS; do
    if [ $((i % 2)) -eq "$k" ]; then
      IFS=: read -r tag editor encoder <<< "$item"
      if [ ! -f "$editor" ] || [ ! -f "$encoder" ]; then
        echo "MISSING $run $tag: $editor or $encoder"; i=$((i + 1)); continue
      fi
      case "$tag" in base_*|lipschange_best|lipschange_ema_best) save=(--save-dir "$tag") ;; *) save=() ;; esac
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
stream 0 & p0=$!
stream 1 & p1=$!
wait $p0 || true; wait $p1 || true
missing=0
for item in $ITEMS; do tag=${item%%:*}; [ -f "$tag.json" ] || { echo "NO REPORT $run $tag"; missing=1; }; done
echo "ALL DONE $run $(date -u +%H:%M:%S)"
exit $missing
