#!/usr/bin/env bash
# Job body: scores the given Stage 1 checkpoints on each given clip with the evaluation's stage1
# command and one reference pool, one process per checkpoint and clip, one after the other.
# Arguments: {out} {python} {data} <reference character dir> <clip> ... -- <checkpoint> ...
#   <clip>        name:clip dir:audio file. Reports go to {out}/<name>/<label>.json.
#   <checkpoint>  label:checkpoint dir:tag, for visual_editor_<tag>.pt and lips_encoder_<tag>.pt in
#                 that dir. A label ending in +v also saves the videos (under the label without +v).
# Exits 1 if any report is missing.
# A checkpoint that records no crop is scored on the clip's crop (--allow-unrecorded-crop); one that
# records a crop is still checked against the clip's and the references'.
set -euo pipefail
OUT="$1"; PY="$2"; DATA="$3"; REFS="$4"; shift 4
CLIPS=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do CLIPS+=("$1"); shift; done
[ "${1:-}" = "--" ] || { echo "give the checkpoints after --"; exit 2; }
shift
[ ${#CLIPS[@]} -ge 1 ] && [ $# -ge 1 ] || { echo "give at least one clip and one checkpoint"; exit 2; }
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
for clip in "${CLIPS[@]}"; do
  IFS=: read -r name clip_dir audio <<< "$clip"
  mkdir -p "$OUT/$name"; cd "$OUT/$name"
  for ckpt in "$@"; do
    IFS=: read -r label dir tag <<< "$ckpt"
    save=(); case "$label" in *+v) label=${label%+v}; save=(--save-dir "$label") ;; esac
    echo "SCORING $name $label $(date -u +%H:%M:%S)"
    "$PY" -m flash_lips.scripts.evaluation stage1 --clip "$clip_dir" --audio "$audio" \
      --editor "$dir/visual_editor_$tag.pt" --encoder "$dir/lips_encoder_$tag.pt" --references "$REFS" \
      --face-landmarker "$DATA/models/face_landmarker.task" --amp --batch-size 4 --no-speed --allow-unrecorded-crop --out "$label.json" "${save[@]}" > "$label.log" 2>&1 \
      || echo "FAILED $name $label"
    tail -1 "$label.log"
  done
done
missing=0
for clip in "${CLIPS[@]}"; do
  name=${clip%%:*}
  for ckpt in "$@"; do
    label=${ckpt%%:*}; label=${label%+v}
    [ -f "$OUT/$name/$label.json" ] || { echo "NO REPORT $name $label"; missing=1; }
  done
done
echo "ALL DONE $(date -u +%H:%M:%S)"
exit $missing
