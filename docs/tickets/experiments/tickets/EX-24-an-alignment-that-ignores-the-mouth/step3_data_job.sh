#!/bin/bash
# EX-24, Step 3: the data. obama_bench_test, obama_bench_select and obama_bench_train
# prepared again with the stable_points face alignment (data/config.py), as
# obama_bench_<clip>_stable beside the five-point originals, which are only read.
#
# Each is cut from the same source video with prepare_character --same-frames-as its
# original: the frames the original kept (landmarks/source_indices.npy), its recorded
# audio-video offset and its reference pool (stage1/reference_pool/reference_indices.txt).
# The Stage 1 splits follow from the frame counts (segment_split, seeded), so they come out
# the same. prepare_character fails if the frames, splits or pool differ, and this script
# checks them again at the end. Then: blendshapes from the new crops; for the training
# character, the fixed editor region of its new training crops and the full and fixed-mask
# latents; prepare_character --validate-only; and EX-24's coupling reading (Step 1.2) of
# the new and the original crops.
#
# Usage: step3_data_job.sh OUT PYTHON DATA
#   OUT, PYTHON, DATA  the job's {out}, {python} and {data}
# Reads DATA/obama/benchmark/25fps/Obama_<clip>.mp4 and DATA/characters/obama_bench_<clip>;
# writes DATA/characters/obama_bench_<clip>_stable (refused if one exists: remove it to
# prepare it again) and, in OUT, each new character's metadata.json, landmarks/ and
# validation, the coupling reports and the fixed region's record.
#
# One job on one GPU (about 30 min on an L40S; most of it the training clip's faces and latents):
#   python -m scripts.deployment.ec2 job trainer-1 --name ex24-stable-data --gpu auto -- \
#     bash '{code}/docs/tickets/experiments/tickets/EX-24-an-alignment-that-ignores-the-mouth/step3_data_job.sh' \
#     '{out}' '{python}' '{data}'
set -euo pipefail
OUT=$1; PY=$2; DATA=$3
CHARS=$DATA/characters
VIDEOS=$DATA/obama/benchmark/25fps
ALIGNMENT=stable_points
SUFFIX=_stable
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
    --output-dir "$CHARS" --alignment "$ALIGNMENT" --same-frames-as "$CHARS/$original"
  "$PY" -m flash_lips.scripts.preprocessing.extract_blendshapes --name "$name" --data-root "$CHARS"
  if [ "$clip" = train ]; then
    "$PY" -m flash_lips.scripts.preprocessing.precompute_latents --name "$name" --data-root "$CHARS" --editor-mask fixed
    cp "$CHARS/$name/latents/editor_mask_fixed.json" "$OUT/${name}_editor_mask_fixed.json"
    cat "$OUT/${name}_editor_mask_fixed.json"
  fi
  validation=$OUT/${name}_validation.txt
  "$PY" -m flash_lips.scripts.preprocessing.prepare_character --name "$name" --output-dir "$CHARS" \
    --alignment "$ALIGNMENT" --validate-only > "$validation" || { cat "$validation"; exit 1; }
  grep -E "Validation: " "$validation"
  same_as_original "$CHARS/$name" "$CHARS/$original"
  mkdir -p "$OUT/$name"
  cp "$CHARS/$name/metadata.json" "$OUT/$name/"
  cp -r "$CHARS/$name/landmarks" "$OUT/$name/"
done

echo "== the coupling $(date -u +%H:%M:%S)"
for crops in "$SUFFIX" ""; do
  "$PY" -m flash_lips.scripts.evaluation.alignment coupling --train "$CHARS/obama_bench_train$crops" \
    --clips "$CHARS/obama_bench_test$crops" "$CHARS/obama_bench_select$crops" \
    --out "$OUT/coupling${crops:-_five_points}.json" > /dev/null
done
echo "ALL DONE $(date -u +%H:%M:%S)"
