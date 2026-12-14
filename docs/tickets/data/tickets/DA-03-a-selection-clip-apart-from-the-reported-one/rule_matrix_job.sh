#!/bin/bash
# DA-03, the 2026-12-14 rule: EX-23's matrix (evaluation validity) on one framing's crops of
# the selection or the test clip, from a revision whose validity.py reads the lips' sharpness
# ratio. The rule takes its floors and verdicts from these matrices (pick.py --rule 2026-12-14
# --select-matrix / --test-matrix).
#
# Usage: rule_matrix_job.sh OUT PYTHON DATA FRAMING CLIP [validity flags...]
#   OUT, PYTHON, DATA   the job's {out}, {python} and {data}
#   FRAMING             a or b: the clip obama_bench_<CLIP>_stable_<FRAMING>
#   CLIP                select or test
#   validity flags      passed on, e.g. --max-frames 300 for a smoke run
# Reads DATA/characters/obama_bench_<CLIP>_stable_<FRAMING>, its source video
# DATA/obama/benchmark/25fps/Obama_<CLIP>.mp4 and, as the other speech, Obama_train.mp4 (another
# stretch of the same address, sharing no speech with either clip). Writes
# OUT/matrix_<CLIP>_stable_<FRAMING>/: matrix.json, summary.md, arrays.npz and readings/. A job
# stopped and started again with the same OUT reuses readings/.
#
# One job per clip, each on its own GPU (EX-23's took 6.8 h on the selection clip and 5.0 h on
# the test clip, on the laptop with its CPU shared):
#   python -m scripts.deployment.ec2 job trainer-1 --name da03-matrix-select-a --gpu auto -- \
#     bash '{code}/docs/tickets/data/tickets/DA-03-a-selection-clip-apart-from-the-reported-one/rule_matrix_job.sh' \
#     '{out}' '{python}' '{data}' a select
set -euo pipefail
OUT=$1; PY=$2; DATA=$3; FRAMING=$4; CLIP=$5; shift 5
case "$FRAMING" in a|b) ;; *) echo "FRAMING is a or b, not $FRAMING"; exit 2 ;; esac
case "$CLIP" in select|test) ;; *) echo "CLIP is select or test, not $CLIP"; exit 2 ;; esac
NAME=obama_bench_${CLIP}_stable_$FRAMING
CLIP_DIR=$DATA/characters/$NAME
VIDEO=$DATA/obama/benchmark/25fps/Obama_$CLIP.mp4
OTHER=$DATA/obama/benchmark/25fps/Obama_train.mp4
LANDMARKER=$DATA/models/face_landmarker.task
for f in "$CLIP_DIR/metadata.json" "$VIDEO" "$OTHER" "$LANDMARKER"; do
  test -f "$f" || { echo "Missing $f"; exit 2; }
done
# EX-23's matrices ran with their threads capped at 6; rich writes its tables in UTF-8 (DA-03)
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 PYTHONUTF8=1
mkdir -p "$OUT"
echo "== $NAME $(date -u +%H:%M:%S)"
"$PY" -m flash_lips.scripts.evaluation validity --clip "$CLIP_DIR" --audio "$VIDEO" --other-speech "$OTHER" \
  --face-landmarker "$LANDMARKER" --out-dir "$OUT/matrix_$NAME" "$@"
grep -iE "sharpness|seam" "$OUT/matrix_$NAME/summary.md" || true
echo "ALL DONE $(date -u +%H:%M:%S)"
