#!/bin/bash
# EX-29 with DA-04: the three held-out addresses prepared again on both framings, so that
# EX-29's runs are scored on footage from other days (DA-04's step 8 views).
#
# Each clip is cut from its video with prepare_character --same-frames-as its five-point
# original in DATA/evaluation: the frames it kept and its audio-video offset. Then
# --validate-only and the same-frames check, as data_job.sh does for the benchmark clips.
#
# Usage: heldout_job.sh OUT PYTHON DATA
#   OUT, PYTHON, DATA   the job's {out}, {python} and {data}
# Reads DATA/obama/test_clips/<clip>.mp4 and DATA/evaluation/<clip>; writes
# DATA/evaluation/<clip>_stable_a and _stable_b (refused if one exists) and, in OUT, each new
# clip's metadata.json, landmarks/ and validation. The placements are this ticket's ("the
# placement fits").
#
# One job on one GPU (Trainer-1, where the videos are):
#   python -m scripts.deployment.ec2 job trainer-1 --name ex29-heldout-data --gpu auto -- \
#     bash '{code}/docs/tickets/experiments/tickets/EX-29-a-crop-with-room-below-the-chin/heldout_job.sh' \
#     '{out}' '{python}' '{data}'
set -euo pipefail
OUT=$1; PY=$2; DATA=$3
EVAL=$DATA/evaluation
VIDEOS=$DATA/obama/test_clips
ALIGNMENT=stable_points
CLIPS=(obama_addr_20100410 obama_addr_20130727 obama_addr_20161124)
# framing: face size, placement scale, offset x, offset y
declare -A PLACEMENT=(
  [a]="256 0.800000 0.021882 -0.063805"
  [b]="320 0.800000 0.022272 -0.063024"
)
# rich writes its tables and marks to the log file in UTF-8 (DA-03)
export PYTHONUTF8=1

# Every input before anything is written
for clip in "${CLIPS[@]}"; do
  for f in "$VIDEOS/$clip.mp4" "$EVAL/$clip/metadata.json" "$EVAL/$clip/landmarks/source_indices.npy"; do
    test -f "$f" || { echo "Missing $f"; exit 2; }
  done
  for framing in a b; do
    test ! -e "$EVAL/${clip}_stable_$framing" || { echo "$EVAL/${clip}_stable_$framing exists: remove it to prepare it again"; exit 2; }
  done
done
mkdir -p "$OUT"

same_as_original() {  # NEW ORIGINAL: the frames, Stage 1 splits and reference pool
  "$PY" - "$1" "$2" <<'EOF'
import sys
from pathlib import Path
from flash_lips.scripts.preprocessing.character_data_pipeline import preparation_differences
differences = preparation_differences(Path(sys.argv[1]), Path(sys.argv[2]))
for difference in differences:
    print(f"DIFFERS from {sys.argv[2]}: {difference}")
if not differences:
    print(f"SAME frames, Stage 1 splits and reference pool as {sys.argv[2]}")
sys.exit(1 if differences else 0)
EOF
}

for framing in a b; do
  read -r FACE_SIZE SCALE OFFSET_X OFFSET_Y <<< "${PLACEMENT[$framing]}"
  for clip in "${CLIPS[@]}"; do
    name=${clip}_stable_$framing
    echo "== $name $(date -u +%H:%M:%S)"
    "$PY" -m flash_lips.scripts.preprocessing.prepare_character --video "$VIDEOS/$clip.mp4" --name "$name" \
      --output-dir "$EVAL" --alignment "$ALIGNMENT" --face-size "$FACE_SIZE" \
      --placement-scale "$SCALE" --placement-offset "$OFFSET_X" "$OFFSET_Y" --same-frames-as "$EVAL/$clip"
    validation=$OUT/${name}_validation.txt
    "$PY" -m flash_lips.scripts.preprocessing.prepare_character --name "$name" --output-dir "$EVAL" \
      --validate-only > "$validation" || { cat "$validation"; exit 1; }
    grep -E "Validation: " "$validation"
    same_as_original "$EVAL/$name" "$EVAL/$clip"
    mkdir -p "$OUT/$name"
    cp "$EVAL/$name/metadata.json" "$OUT/$name/"
    cp -r "$EVAL/$name/landmarks" "$OUT/$name/"
  done
done
echo "ALL DONE $(date -u +%H:%M:%S)"
