#!/bin/bash
# DA-03, the 2026-12-14 rule: the between-process differences on one framing's selection clip.
# Each given checkpoint of a Stage 1 run is generated and scored REPEATS times, each time in its
# own process, with the flags of the DA-03 scoring (scripts/deployment/utils/score_stage1_run.sh:
# the framing's crops of obama_bench_select, references from its obama_bench_train, two
# processes at a time on the job's GPU). between_process.py then compares every pair of
# scorings of the same weights; a reading's difference is its largest over the pairs.
#
# Usage: between_process_job.sh OUT PYTHON DATA ROOT FRAMING RUN TAG [TAG ...]
#   OUT, PYTHON, DATA, ROOT   the job's {out}, {python}, {data} and {root}
#   FRAMING   a or b: obama_bench_select_stable_<FRAMING>, references obama_bench_train_stable_<FRAMING>
#   RUN       a Stage 1 run in ROOT/runs trained on that framing
#   TAG       its checkpoint visual_editor_<TAG>.pt / lips_encoder_<TAG>.pt; two or more take the
#             largest difference over more than one model
# Environment: REPEATS, the scorings of each checkpoint (default 3; at least 2); MATRIX, a
# matrix.json on the host whose floors the Markdown table shows beside the differences.
# Writes OUT/p<k>/<TAG>.json and .log for k = 1..REPEATS, OUT/between_process.json (pick.py's
# --between-process) and OUT/between_process.md. Exits 1 if a scoring fails.
#
# One job on one GPU, about 30 min for two checkpoints on framing A's crops (6 scorings of
# about 10 min, two at a time), longer on B's:
#   python -m scripts.deployment.ec2 job trainer-1 --name da03-between-a --gpu auto -- \
#     bash '{code}/docs/tickets/data/tickets/DA-03-a-selection-clip-apart-from-the-reported-one/between_process_job.sh' \
#     '{out}' '{python}' '{data}' '{root}' a ex29-a-lowerhead-sj15-s42 ema_best ema_epoch049
set -euo pipefail
OUT=$1; PY=$2; DATA=$3; ROOT=$4; FRAMING=$5; RUN=$6; shift 6
[ $# -ge 1 ] || { echo "give at least one checkpoint tag after the run"; exit 2; }
case "$FRAMING" in a|b) ;; *) echo "FRAMING is a or b, not $FRAMING"; exit 2 ;; esac
REPEATS=${REPEATS:-3}
[ "$REPEATS" -ge 2 ] || { echo "REPEATS is at least 2: a difference needs two scorings"; exit 2; }
CLIP=$DATA/characters/obama_bench_select_stable_$FRAMING
REFS=$DATA/characters/obama_bench_train_stable_$FRAMING
AUDIO=$DATA/obama/benchmark/25fps/Obama_select.mp4
LANDMARKER=$DATA/models/face_landmarker.task
RUN_OUT=$(ls -d "$ROOT/runs/$RUN/output/"*/ | head -1); RUN_OUT=${RUN_OUT%/}

# Every input before anything is scored
for f in "$CLIP/metadata.json" "$REFS/metadata.json" "$AUDIO" "$LANDMARKER" ${MATRIX:+"$MATRIX"}; do
  test -f "$f" || { echo "Missing $f"; exit 2; }
done
for tag in "$@"; do
  for part in visual_editor lips_encoder; do
    test -f "$RUN_OUT/${part}_$tag.pt" || { echo "Missing $RUN_OUT/${part}_$tag.pt"; exit 2; }
  done
done
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 PYTHONUTF8=1

SCORINGS=()
for k in $(seq 1 "$REPEATS"); do for tag in "$@"; do SCORINGS+=("$k:$tag"); done; done
stream() {  # the scorings at even (0) or odd (1) positions, one process each
  local s=$1 i=0 k tag
  for scoring in "${SCORINGS[@]}"; do
    if [ $((i % 2)) -eq "$s" ]; then
      k=${scoring%%:*}; tag=${scoring#*:}
      mkdir -p "$OUT/p$k"
      echo "SCORING p$k $tag $(date -u +%H:%M:%S)"
      (cd "$OUT/p$k" && "$PY" -m flash_lips.scripts.evaluation stage1 --clip "$CLIP" --audio "$AUDIO" \
        --editor "$RUN_OUT/visual_editor_$tag.pt" --encoder "$RUN_OUT/lips_encoder_$tag.pt" --references "$REFS" \
        --face-landmarker "$LANDMARKER" --amp --batch-size 4 --no-speed --allow-unrecorded-crop \
        --out "$tag.json" > "$tag.log" 2>&1) || echo "FAILED p$k $tag"
      tail -1 "$OUT/p$k/$tag.log"
    fi
    i=$((i + 1))
  done
}
stream 0 & p0=$!
stream 1 & p1=$!
wait $p0 || true; wait $p1 || true

missing=0; groups=()
for tag in "$@"; do
  files=()
  for k in $(seq 1 "$REPEATS"); do
    f=$OUT/p$k/$tag.json
    [ -f "$f" ] || { echo "NO REPORT p$k $tag"; missing=1; }
    files+=("$f")
  done
  groups+=("$tag=$(IFS=,; echo "${files[*]}")")
done
[ "$missing" -eq 0 ] || exit 1
"$PY" -m flash_lips.scripts.evaluation.between_process "${groups[@]}" --out "$OUT/between_process.json" \
  --md "$OUT/between_process.md" ${MATRIX:+--select-matrix "$MATRIX"}
cat "$OUT/between_process.md"
echo "ALL DONE $(date -u +%H:%M:%S)"
