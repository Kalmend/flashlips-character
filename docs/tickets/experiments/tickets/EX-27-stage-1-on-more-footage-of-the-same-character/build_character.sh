#!/bin/bash
# EX-27: the training character obama_addr296_stable_a from its four prepared quarters
# (prep_quarters.sh):
#   1. merge_characters --move: the quarters' frames and arrays as one character, the same as
#      one preparation of the 296 addresses in sorted order;
#   2. borrow_editor_mask: Framing A's hole (fixed_lower_head10_raised16) exactly as
#      obama_bench_train_stable_a has it, and the frames whose mouth leaves it;
#   3. address_splits rejects: every frame outside the screen's clean stretches, and every
#      clean stretch whose faces are not Obama's (the identity pass);
#   4. address_splits split: two addresses of each year held out for validation (seed 42),
#      none for test, the frames of 2 and 3 in no split, each address's reference pool;
#   5. address_splits subset: the 2009-2011 training split (train_2009_2011.txt);
#   6. prepare_character --validate-only.
# The Stage 2 splits are not made: these runs train Stage 1 only.
#
# Usage: build_character.sh OUT PYTHON DATA SCREEN_DIR IDENTITY_DIR
#   OUT, PYTHON, DATA   the job's {out}, {python} and {data}
#   SCREEN_DIR          the screen's records (<address>.json, obama_dataset screen)
#   IDENTITY_DIR        the identity pass's records (<address>.identity.json, obama_dataset identity)
# A step whose output exists is not run again, so the job resumes after a failure.
#
#   python -m scripts.deployment.ec2 job trainer-3 --name ex27-build --gpu none -- \
#     bash '{code}/docs/tickets/experiments/tickets/EX-27-stage-1-on-more-footage-of-the-same-character/build_character.sh' \
#     '{out}' '{python}' '{data}' '{data}/obama/screen' '{data}/obama/identity'
set -euo pipefail
OUT=$1; PY=$2; DATA=$3; SCREEN=$4; IDENTITY=$5
CHARS=$DATA/characters
NAME=obama_addr296_stable_a
SOURCE=obama_bench_train_stable_a
HOLE=fixed_lower_head10_raised16
MANIFEST=$DATA/obama/manifest.json
DIR=$CHARS/$NAME
OUTSIDE=$DIR/latents/editor_mask_${HOLE}_outside.txt
REJECTS=$DIR/screen_rejects.txt
SPLITS=$DIR/stage1/splits
# rich writes its tables and marks to the log file in UTF-8 (DA-03)
export PYTHONUTF8=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8

# Every input before anything is written
for f in "$MANIFEST" "$CHARS/$SOURCE/metadata.json"; do test -f "$f" || { echo "Missing $f"; exit 2; }; done
for d in "$SCREEN" "$IDENTITY"; do test -d "$d" || { echo "Missing $d"; exit 2; }; done
if [ ! -e "$DIR" ]; then
  for k in 1 2 3 4; do
    for f in metadata.json landmarks/blendshapes.npy; do
      test -f "$CHARS/${NAME}_q$k/$f" || { echo "Missing $CHARS/${NAME}_q$k/$f: prepare the quarter first"; exit 2; }
    done
  done
fi
mkdir -p "$OUT"
step() { echo "$1 from $(date -u +%H:%M:%S) UTC"; }

if [ ! -e "$DIR" ]; then
  step merge
  "$PY" -m flash_lips.scripts.preprocessing.merge_characters --name "$NAME" --data-root "$CHARS" --move \
    --inputs "${NAME}_q1" "${NAME}_q2" "${NAME}_q3" "${NAME}_q4" > "$OUT/merge.log" 2>&1
fi
if [ ! -f "$OUTSIDE" ]; then
  step "borrowed hole"
  "$PY" -m flash_lips.scripts.preprocessing.borrow_editor_mask --name "$NAME" --from "$SOURCE" \
    --editor-mask "$HOLE" --data-root "$CHARS" > "$OUT/borrow.log" 2>&1
fi
if [ ! -f "$REJECTS" ]; then
  step rejects
  "$PY" -m flash_lips.scripts.tools.address_splits rejects --name "$NAME" --data-root "$CHARS" \
    --screen-dir "$SCREEN" --identity-dir "$IDENTITY" --out "$REJECTS" > "$OUT/rejects.log" 2>&1
  tail -2 "$OUT/rejects.log"
fi
if [ ! -f "$SPLITS/train.txt" ]; then
  step splits
  "$PY" -m flash_lips.scripts.tools.address_splits split --name "$NAME" --data-root "$CHARS" --manifest "$MANIFEST" \
    --val-per-year 2 --test-per-year 0 --seed 42 --reference-method random \
    --exclude-frames "$OUTSIDE" "$REJECTS" > "$OUT/split.log" 2>&1
  tail -4 "$OUT/split.log"
fi
if [ ! -f "$SPLITS/train_2009_2011.txt" ]; then
  step subset
  "$PY" -m flash_lips.scripts.tools.address_splits subset --name "$NAME" --data-root "$CHARS" --manifest "$MANIFEST" \
    --years 2009 2011 > "$OUT/subset.log" 2>&1
  tail -1 "$OUT/subset.log"
fi
step validate
"$PY" -m flash_lips.scripts.preprocessing.prepare_character --name "$NAME" --output-dir "$CHARS" --validate-only \
  > "$OUT/validate.log" 2>&1
cp "$DIR/metadata.json" "$SPLITS/split_videos.json" "$OUT/"
wc -l "$OUTSIDE" "$REJECTS" "$SPLITS"/*.txt
echo "ALL DONE $(date -u +%H:%M:%S) UTC"
