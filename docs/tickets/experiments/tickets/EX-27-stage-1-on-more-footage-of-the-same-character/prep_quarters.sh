#!/bin/bash
# EX-27: prepare quarters of the addresses on Framing A, side by side on one GPU. Each quarter
# is an ordinary character, obama_addr296_stable_a_q<K>: prepare_character on its addresses'
# 25 fps copies with Framing A's crop (stable points, 256 px, scale 0.8 and its offset) and
# the addresses' audio-video offsets, without splits or a reference pool (the merged
# character gets its own: tools/address_splits.py), then extract_blendshapes. The quarters
# are merged afterwards (preprocessing/merge_characters.py).
#
# The quarters are consecutive runs of the addresses in sorted order (quarters/q1-q4.txt),
# all given as paths of the same form, DATA/obama/25fps/<address>.mp4: the merge needs both.
#
# Usage: prep_quarters.sh OUT PYTHON DATA K [K ...]
#   OUT, PYTHON, DATA   the job's {out}, {python} and {data}
#   K                   quarter numbers (1-4) to prepare in this job, each in its own process
# Writes DATA/characters/obama_addr296_stable_a_q<K> (refused if one exists) and, in OUT,
# each quarter's log and metadata.json.
#
#   python -m scripts.deployment.ec2 job trainer-3 --name ex27-prep-q12 --gpu auto -- \
#     bash '{code}/docs/tickets/experiments/tickets/EX-27-stage-1-on-more-footage-of-the-same-character/prep_quarters.sh' \
#     '{out}' '{python}' '{data}' 1 2
set -euo pipefail
OUT=$1; PY=$2; DATA=$3; shift 3
HERE=$(cd "$(dirname "$0")" && pwd)
CHARS=$DATA/characters
VIDEOS=$DATA/obama/25fps
OFFSETS=$DATA/obama/addr-offsets
# rich writes its tables and marks to the log file in UTF-8 (DA-03)
export PYTHONUTF8=1
# Several preparations share the host's cores with other jobs
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6

# Every input before anything is written
test -d "$OFFSETS" || { echo "Missing $OFFSETS"; exit 2; }
for k in "$@"; do
  list=$HERE/quarters/q$k.txt
  test -f "$list" || { echo "Missing $list"; exit 2; }
  while read -r id; do
    test -f "$VIDEOS/$id.mp4" || { echo "Missing $VIDEOS/$id.mp4"; exit 2; }
  done < "$list"
  test ! -e "$CHARS/obama_addr296_stable_a_q$k" || { echo "$CHARS/obama_addr296_stable_a_q$k exists"; exit 2; }
done
mkdir -p "$OUT"

prepare() {  # K
  local k=$1 name=obama_addr296_stable_a_q$1 videos=()
  while read -r id; do videos+=("$VIDEOS/$id.mp4"); done < "$HERE/quarters/q$k.txt"
  echo "q$k: ${#videos[@]} addresses, from $(date -u +%H:%M:%S) UTC"
  "$PY" -m flash_lips.scripts.preprocessing.prepare_character --videos "${videos[@]}" --name "$name" \
    --output-dir "$CHARS" --alignment stable_points --face-size 256 --placement-scale 0.800000 \
    --placement-offset 0.021882 -0.063805 --av-offsets-dir "$OFFSETS" --skip-splits --skip-references \
    > "$OUT/q${k}_prepare.log" 2>&1
  echo "q$k: prepared at $(date -u +%H:%M:%S) UTC"
  "$PY" -m flash_lips.scripts.preprocessing.extract_blendshapes --name "$name" --data-root "$CHARS" \
    > "$OUT/q${k}_blendshapes.log" 2>&1
  cp "$CHARS/$name/metadata.json" "$OUT/q${k}_metadata.json"
  echo "q$k: blendshapes at $(date -u +%H:%M:%S) UTC"
}

ks=("$@"); pids=()
for k in "${ks[@]}"; do prepare "$k" & pids+=($!); done
failed=0
for i in "${!pids[@]}"; do
  wait "${pids[$i]}" || { echo "FAILED q${ks[$i]}"; failed=1; }
done
echo "ALL DONE $(date -u +%H:%M:%S) UTC"
exit $failed
