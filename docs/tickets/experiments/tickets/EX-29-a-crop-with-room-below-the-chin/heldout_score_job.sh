#!/bin/bash
# EX-29 with DA-04: a run's checkpoints scored cross-driven on the three held-out addresses
# prepared on its framing (heldout_job.sh), with the references of its framing's training clip,
# as DA-04's step 7 scores them on the five-point clips. The first tag (DA-03's pick) also keeps
# its renders.
#
# Usage: heldout_score_job.sh OUT PYTHON DATA ROOT FRAMING RUN TAG...
#   OUT, PYTHON, DATA, ROOT   the job's {out}, {python}, {data} and {root}
#   FRAMING                   a or b
#   RUN                       the training run whose checkpoints are scored
#   TAG...                    checkpoint tags, the pick first (ema_epoch029 ...)
# Reads DATA/evaluation/<clip>_stable_<FRAMING>, DATA/obama/test_clips/<clip>.m4a and
# DATA/characters/obama_bench_train_stable_<FRAMING>; writes OUT/<clip>/<tag>.json and .log,
# and OUT/<clip>/<first tag>/ with the renders.
#
# One job on one GPU, on the host that holds the run:
#   python -m scripts.deployment.ec2 job trainer-1 --name ex29-heldout-score-a --gpu auto -- \
#     bash '{code}/docs/tickets/experiments/tickets/EX-29-a-crop-with-room-below-the-chin/heldout_score_job.sh' \
#     '{out}' '{python}' '{data}' '{root}' a ex29-a-lowerhead-sj15-s42 ema_epoch029 ema_epoch039
set -euo pipefail
OUT=$1; PY=$2; DATA=$3; ROOT=$4; F=$5; RUN=$6; shift 6; TAGS=("$@")
case "$F" in a|b) ;; *) echo "framing is a or b, not $F"; exit 2 ;; esac
[ ${#TAGS[@]} -gt 0 ] || { echo "No checkpoint tags given"; exit 2; }
CLIPS=(obama_addr_20100410 obama_addr_20130727 obama_addr_20161124)
EVAL=$DATA/evaluation
POOL=$DATA/characters/obama_bench_train_stable_$F
R=$(ls -d "$ROOT/runs/$RUN/output/"*/ | head -1); R=${R%/}
# rich writes its tables and marks to the log file in UTF-8 (DA-03)
export PYTHONUTF8=1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6

# Every input before anything runs
for f in "$POOL/metadata.json" \
    $(for c in "${CLIPS[@]}"; do echo "$EVAL/${c}_stable_$F/metadata.json $EVAL/${c}_stable_$F/landmarks/blendshapes.npy $DATA/obama/test_clips/$c.m4a"; done) \
    $(for t in "${TAGS[@]}"; do echo "$R/visual_editor_$t.pt $R/lips_encoder_$t.pt"; done); do
  test -f "$f" || { echo "Missing $f"; exit 2; }
done

failed=0
for clip in "${CLIPS[@]}"; do
  name=${clip}_stable_$F
  mkdir -p "$OUT/$clip"; cd "$OUT/$clip"
  for tag in "${TAGS[@]}"; do
    save=()
    [ "$tag" = "${TAGS[0]}" ] && save=(--save-dir "$tag")
    echo "SCORING $name $tag $(date -u +%H:%M:%S)"
    "$PY" -m flash_lips.scripts.evaluation stage1 \
      --clip "$EVAL/$name" --audio "$DATA/obama/test_clips/$clip.m4a" \
      --editor "$R/visual_editor_$tag.pt" --encoder "$R/lips_encoder_$tag.pt" --references "$POOL" \
      --face-landmarker "$DATA/models/face_landmarker.task" \
      --amp --batch-size 4 --no-speed --allow-unrecorded-crop --out "$tag.json" "${save[@]}" > "$tag.log" 2>&1 \
      || { echo "FAILED $name $tag"; tail -3 "$tag.log"; failed=1; }
  done
done
echo "ALL DONE $RUN $(date -u +%H:%M:%S)"
exit $failed
