#!/usr/bin/env bash
# Job body: the test-clip follow-ups for one run on a framing's stable-point clips (obama_bench_test_stable_<F>, pool obama_bench_train_stable_<F>), on the job's GPU, in two streams.
# Arguments: {out} {python} {data} {root} <run> "<tags, DA-03's pick first>" <framing: a or b>
#  A: each of TAGS (space-separated; the first is DA-03's pick) scored on obama_bench_test with
#     videos, as EX-22's pick was (ex22-pick-test).
#  B: every kept EMA checkpoint and ema_best_sync through the sync check with both references
#     (EX-19's sweep), then EX-09's gain sweep on the first of TAGS.
# EXTRA, empty here: set it in the body to "ENC:EDITOR:LABEL" for one more pair in the gain sweep and the sync check
# (Fixed mask #1, EMA epoch 29, for a like-for-like comparison).
set -euo pipefail
OUT="$1"; PY="$2"; DATA="$3"; ROOT="$4"; run="$5"; TAGS="$6"; TAG="${TAGS%% *}"; F="$7"; EXTRA=""
case "$F" in a|b) ;; *) echo "framing is a or b, not $F"; exit 2 ;; esac
R=$(ls -d "$ROOT/runs/$run/output/"*/ | head -1); R=${R%/}
xenc=""; xedi=""; xlab=""
if [ -n "$EXTRA" ]; then IFS=: read -r xenc xedi xlab <<< "$EXTRA"; fi
mkdir -p "$OUT/$run"; cd "$OUT/$run"
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
TEST="$DATA/characters/obama_bench_test_stable_$F"; POOL="$DATA/characters/obama_bench_train_stable_$F"
for d in "$TEST" "$POOL"; do test -f "$d/metadata.json" || { echo "Missing $d"; exit 2; }; done
streamA() {
  for t in $TAGS; do
    echo "TEST $run $t $(date -u +%H:%M:%S)"
    "$PY" -m flash_lips.scripts.evaluation stage1 \
      --clip "$TEST" --audio "$DATA/obama/benchmark/25fps/Obama_test.mp4" \
      --editor "$R/visual_editor_$t.pt" --encoder "$R/lips_encoder_$t.pt" --references "$POOL" \
      --face-landmarker "$DATA/models/face_landmarker.task" \
      --amp --batch-size 4 --no-speed --allow-unrecorded-crop --out "test_$t.json" --save-dir "test_$t" > "test_$t.log" 2>&1 \
      || echo "FAILED test $run $t"
  done
  echo "TEST DONE $run $(date -u +%H:%M:%S)"
}
streamB() {
  enc=(); edi=()
  for f in $(ls "$R"/visual_editor_ema_epoch*.pt | sort) "$R/visual_editor_ema_best_sync.pt"; do
    t=${f##*/visual_editor_}; edi+=("$f"); enc+=("$R/lips_encoder_$t")
  done
  echo "SWEEP $run ${#edi[@]} pairs $(date -u +%H:%M:%S)"
  "$PY" -m flash_lips.scripts.evaluation.validation --encoder "${enc[@]}" --editor "${edi[@]}" \
    --clip "$TEST" --references "$POOL" --reference pool blanked --out sync_check.json > sync_check.log 2>&1 \
    || echo "FAILED sweep $run"
  echo "GAIN $run $TAG $(date -u +%H:%M:%S)"
  "$PY" -m flash_lips.scripts.evaluation.validation \
    --encoder "$R/lips_encoder_$TAG.pt" --editor "$R/visual_editor_$TAG.pt" \
    --clip "$TEST" --references "$POOL" --max-frames 1000 \
    --gain-target mouth jaw z_lips --gains 1 1.25 1.5 2 --out "gain_$TAG.json" > "gain_$TAG.log" 2>&1 \
    || echo "FAILED gain $run $TAG"
  if [ -n "$EXTRA" ]; then
    echo "EXTRA $xlab $(date -u +%H:%M:%S)"
    "$PY" -m flash_lips.scripts.evaluation.validation --encoder "$xenc" --editor "$xedi" \
      --clip "$TEST" --references "$POOL" --reference pool blanked --out "sync_check_$xlab.json" > "sync_check_$xlab.log" 2>&1 \
      || echo "FAILED sweep $xlab"
    "$PY" -m flash_lips.scripts.evaluation.validation --encoder "$xenc" --editor "$xedi" \
      --clip "$TEST" --references "$POOL" --max-frames 1000 \
      --gain-target mouth jaw z_lips --gains 1 1.25 1.5 2 --out "gain_$xlab.json" > "gain_$xlab.log" 2>&1 \
      || echo "FAILED gain $xlab"
  fi
  echo "SWEEP+GAIN DONE $run $(date -u +%H:%M:%S)"
}
streamA & pA=$!
streamB & pB=$!
wait $pA || true; wait $pB || true
missing=0
for f in $(for t in $TAGS; do echo "test_$t.json"; done) sync_check.json "gain_$TAG.json"; do [ -f "$f" ] || { echo "NO OUTPUT $run $f"; missing=1; }; done
if [ -n "$EXTRA" ]; then for f in "sync_check_$xlab.json" "gain_$xlab.json"; do [ -f "$f" ] || { echo "NO OUTPUT $f"; missing=1; }; done; fi
echo "ALL DONE $run $(date -u +%H:%M:%S)"
exit $missing
