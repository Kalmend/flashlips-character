#!/bin/bash
# EX-29 with DA-04: the three held-out addresses prepared again on both framings, so that
# EX-29's runs are scored on footage from other days (DA-04's step 8 views).
#
# Each clip is cut from its video with prepare_character --same-frames-as its five-point
# original in DATA/evaluation: the frames it kept and its audio-video offset. Its blendshapes are
# extracted, as DA-04 extracted the originals', since every score reads them. Frames DA-04 left
# out of an original (moved to DATA/excluded_frames/<clip>/frames: the 2016 clip's 1632-1634)
# are moved out of each new clip the same way, so that both hold the same frames. Each new clip
# is validated (--validate-only) before that, as the original was, since validation counts the
# frame files; then the same-frames check, as data_job.sh does for the benchmark clips.
#
# Usage: heldout_job.sh OUT PYTHON DATA
#   OUT, PYTHON, DATA   the job's {out}, {python} and {data}
# Reads DATA/obama/test_clips/<clip>.mp4 and DATA/evaluation/<clip>; writes
# DATA/evaluation/<clip>_stable_a and _stable_b and, in OUT, each new clip's metadata.json,
# landmarks/ and validation. A new clip this script has already cut is not cut again, only
# checked and copied again, so that a job stopped by a failed check can be started again; its
# blendshapes are extracted only if it has none. The placements are this ticket's ("the
# placement fits"). With every clip already cut, the job needs no GPU (--gpu none).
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
done
mkdir -p "$OUT"

exclude_as_original() {  # NEW ORIGINAL: move out of NEW the frames DA-04 moved out of ORIGINAL
  local from=$DATA/excluded_frames/$2/frames to=$DATA/excluded_frames/$1/frames f moved=0
  [ -d "$from" ] || return 0
  mkdir -p "$to"
  for f in "$from"/*; do
    f=$(basename "$f")
    if [ -e "$EVAL/$1/frames/$f" ]; then
      mv "$EVAL/$1/frames/$f" "$to/$f"
      moved=$((moved + 1))
    fi
  done
  echo "Moved $moved frames of $1 to $to, as DA-04 left them out of $2"
}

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
    if [ -e "$EVAL/$name" ]; then
      echo "$EVAL/$name is already cut: checking it again"
    else
      # prepare_character ends with its own same-frames check, which fails while the frames DA-04
      # left out of the original are still in the new clip: then the checks below decide
      rc=0
      "$PY" -m flash_lips.scripts.preprocessing.prepare_character --video "$VIDEOS/$clip.mp4" --name "$name" \
        --output-dir "$EVAL" --alignment "$ALIGNMENT" --face-size "$FACE_SIZE" \
        --placement-scale "$SCALE" --placement-offset "$OFFSET_X" "$OFFSET_Y" --same-frames-as "$EVAL/$clip" || rc=$?
      if [ "$rc" -ne 0 ] && [ ! -d "$DATA/excluded_frames/$clip/frames" ]; then
        echo "prepare_character failed on $name (exit $rc)"; exit 1
      fi
    fi
    if [ -f "$EVAL/$name/landmarks/blendshapes.npy" ]; then
      echo "$name has its blendshapes"
    else
      "$PY" -m flash_lips.scripts.preprocessing.extract_blendshapes --name "$name" --data-root "$EVAL"
    fi
    validation=$OUT/${name}_validation.txt
    if [ -n "$(ls -A "$DATA/excluded_frames/$name/frames" 2>/dev/null)" ]; then
      echo "$name: its frames were moved out by an earlier run, which validated it first; not validated again"
    else
      "$PY" -m flash_lips.scripts.preprocessing.prepare_character --name "$name" --output-dir "$EVAL" \
        --validate-only > "$validation" || { cat "$validation"; exit 1; }
      grep -E "Validation: " "$validation"
    fi
    exclude_as_original "$name" "$clip"
    same_as_original "$EVAL/$name" "$EVAL/$clip"
    mkdir -p "$OUT/$name"
    cp "$EVAL/$name/metadata.json" "$OUT/$name/"
    rm -rf "$OUT/$name/landmarks"
    cp -r "$EVAL/$name/landmarks" "$OUT/$name/"
  done
done
echo "ALL DONE $(date -u +%H:%M:%S)"
