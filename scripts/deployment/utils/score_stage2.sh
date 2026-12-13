#!/usr/bin/env bash
# Job body: audio-driven scoring (the evaluation's audio command) of a Stage 2 run's best model,
# self-driven on one clip, through each given editor, all trained with the lips encoder the Stage 2
# model records; one process per editor, one after the other. Videos are saved for every editor.
# Reports go to {out}/<tag>.json; exits 1 if any is missing.
# Arguments: {out} {python} {data} {root} <stage 2 run> <clip dir> <audio> <reference character dir> <editor> ...
#   <stage 2 run>  a run on the host whose output holds stage2/audio_pipeline_best.pt (train_stage2.sh)
#   <editor>       tag:checkpoint dir:editor file in that dir
# A checkpoint that records no crop is scored on the clip's crop (--allow-unrecorded-crop); one that
# records a crop is still checked against the clip's and the references'.
set -euo pipefail
OUT="$1"; PY="$2"; DATA="$3"; ROOT="$4"; S2RUN="$5"; CLIP="$6"; AUDIO="$7"; REFS="$8"; shift 8
[ $# -ge 1 ] || { echo "give at least one editor after the reference character dir"; exit 2; }
S2="$ROOT/runs/$S2RUN/output/stage2/audio_pipeline_best.pt"
test -f "$S2"
mkdir -p "$OUT"; cd "$OUT"
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
for item in "$@"; do
  IFS=: read -r tag dir file <<< "$item"
  echo "SCORING $tag $(date -u +%H:%M:%S)"
  "$PY" -m flash_lips.scripts.evaluation audio --checkpoint-dir "$dir" --visual-editor "$file" --audio-pipeline "$S2" \
    --clip "$CLIP" --audio "$AUDIO" \
    --references "$REFS" --face-landmarker "$DATA/models/face_landmarker.task" \
    --amp --batch-size 4 --allow-unrecorded-crop --save-dir "$tag" --out "$tag.json" > "$tag.log" 2>&1 || echo "FAILED $tag"
  tail -1 "$tag.log"
done
missing=0
for item in "$@"; do tag=${item%%:*}; [ -f "$tag.json" ] || { echo "NO REPORT $tag"; missing=1; }; done
echo "ALL DONE $(date -u +%H:%M:%S)"
exit $missing
