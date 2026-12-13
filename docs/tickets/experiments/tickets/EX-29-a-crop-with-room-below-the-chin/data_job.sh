#!/bin/bash
# EX-29: one framing's data. obama_bench_test, obama_bench_select and obama_bench_train
# prepared again with the stable_points alignment and a placement (data/crop.py), as
# obama_bench_<clip>_stable_<framing> beside the five-point originals, which are only read.
#
# Each is cut from the same source video with prepare_character --same-frames-as its
# original: the frames it kept, its audio-video offset and its reference pool, so the
# Stage 1 splits come out the same. Then: blendshapes from the new crops; for the training
# character, the fixed region of the Rectangle hole (fixed_rectangle_raised16, its sizes
# scaled with the face) and the full and fixed-mask latents; prepare_character
# --validate-only; and the same-frames check.
#
# Usage: data_job.sh OUT PYTHON DATA FRAMING FACE_SIZE SCALE OFFSET_X OFFSET_Y
#   OUT, PYTHON, DATA   the job's {out}, {python} and {data}
#   FRAMING             a or b: the new characters' suffix, _stable_<framing>
#   FACE_SIZE, SCALE, OFFSET_X, OFFSET_Y   the placement fit's prepare_character flags
#                       (evaluation.alignment placement; this ticket's "the placement fits")
# Reads DATA/obama/benchmark/25fps/Obama_<clip>.mp4 and DATA/characters/obama_bench_<clip>;
# writes DATA/characters/obama_bench_<clip>_stable_<framing> (refused if one exists) and, in
# OUT, each new character's metadata.json, landmarks/ and validation, and the fixed region's
# record.
#
# One job on one GPU:
#   python -m scripts.deployment.ec2 job trainer-2 --name ex29-data-a --gpu auto -- \
#     bash '{code}/docs/tickets/experiments/tickets/EX-29-a-crop-with-room-below-the-chin/data_job.sh' \
#     '{out}' '{python}' '{data}' a 256 0.800000 0.021882 -0.063805
set -euo pipefail
OUT=$1; PY=$2; DATA=$3; FRAMING=$4; FACE_SIZE=$5; SCALE=$6; OFFSET_X=$7; OFFSET_Y=$8
CHARS=$DATA/characters
VIDEOS=$DATA/obama/benchmark/25fps
ALIGNMENT=stable_points
SUFFIX=_stable_$FRAMING
HOLE=fixed_rectangle_raised16
CLIPS=(test select train)   # the shortest first: a failure shows within minutes
# rich writes its tables and marks to the log file in UTF-8 (DA-03)
export PYTHONUTF8=1

# Every input before anything is written
for clip in "${CLIPS[@]}"; do
  original=$CHARS/obama_bench_$clip
  for f in "$VIDEOS/Obama_$clip.mp4" "$original/metadata.json" "$original/landmarks/source_indices.npy" \
           "$original/stage1/splits/train.txt" "$original/stage1/reference_pool/reference_indices.txt"; do
    test -f "$f" || { echo "Missing $f"; exit 2; }
  done
  test ! -e "$original$SUFFIX" || { echo "$original$SUFFIX exists: remove it to prepare it again"; exit 2; }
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

for clip in "${CLIPS[@]}"; do
  original=obama_bench_$clip
  name=$original$SUFFIX
  echo "== $name $(date -u +%H:%M:%S)"
  "$PY" -m flash_lips.scripts.preprocessing.prepare_character --video "$VIDEOS/Obama_$clip.mp4" --name "$name" \
    --output-dir "$CHARS" --alignment "$ALIGNMENT" --face-size "$FACE_SIZE" \
    --placement-scale "$SCALE" --placement-offset "$OFFSET_X" "$OFFSET_Y" --same-frames-as "$CHARS/$original"
  "$PY" -m flash_lips.scripts.preprocessing.extract_blendshapes --name "$name" --data-root "$CHARS"
  if [ "$clip" = train ]; then
    "$PY" -m flash_lips.scripts.preprocessing.precompute_latents --name "$name" --data-root "$CHARS" --editor-mask "$HOLE"
    cp "$CHARS/$name/latents/editor_mask_$HOLE.json" "$OUT/${name}_editor_mask_$HOLE.json"
    cat "$OUT/${name}_editor_mask_$HOLE.json"
  fi
  validation=$OUT/${name}_validation.txt
  "$PY" -m flash_lips.scripts.preprocessing.prepare_character --name "$name" --output-dir "$CHARS" \
    --validate-only > "$validation" || { cat "$validation"; exit 1; }
  grep -E "Validation: " "$validation"
  same_as_original "$CHARS/$name" "$CHARS/$original"
  mkdir -p "$OUT/$name"
  cp "$CHARS/$name/metadata.json" "$OUT/$name/"
  cp -r "$CHARS/$name/landmarks" "$OUT/$name/"
done
echo "ALL DONE $(date -u +%H:%M:%S)"
