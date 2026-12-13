#!/usr/bin/env bash
# Job body: makes a character's Stage 2 splits again (they follow Stage 1's) and prints their
# sizes, then trains Stage 2 on the given lips encoder's z_lips into {out}/stage2, with its
# TensorBoard logs in {out}/stage2/logs.
# Arguments: {out} {python} {data} <character> <lips encoder checkpoint> <seed> [trainer args ...]
# It trains 1000 epochs at batch 16 and validates every 10 epochs; trainer args override these.
# With about 50 training chunks of 50 frames (3 steps an epoch at batch 16) that is 3000 steps,
# validated every 30 steps, so that the plateau schedule (patience 5 validations) waits 150 steps.
set -euo pipefail
OUT="$1"; PY="$2"; DATA="$3"; CHAR="$4"; ENC="$5"; SEED="$6"; shift 6
test -f "$ENC"
echo "SPLITS $(date -u +%H:%M:%S)"
"$PY" -m flash_lips.scripts.preprocessing.prepare_character --name "$CHAR" --output-dir "$DATA/characters" --stage2-splits-only
for s in train val test; do echo "$s: $(wc -l < "$DATA/characters/$CHAR/stage2/splits/$s.txt") sequences, $(wc -w < "$DATA/characters/$CHAR/stage2/splits/$s.txt") frames"; done
echo "TRAIN $(date -u +%H:%M:%S)"
"$PY" -m flash_lips.scripts.training.train_stage2 --character "$CHAR" --data-root "$DATA/characters" \
  --lips-encoder "$ENC" --output-dir "$OUT/stage2" --log-dir "$OUT/stage2/logs" --epochs 1000 --val-interval 10 --batch-size 16 --seed "$SEED" "$@"
ls -la "$OUT/stage2"
echo "DONE $(date -u +%H:%M:%S)"
