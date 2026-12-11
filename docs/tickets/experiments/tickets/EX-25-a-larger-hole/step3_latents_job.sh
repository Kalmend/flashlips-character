#!/bin/bash
# EX-25, Step 3: the regions and masked latents of larger fixed editor masks for
# obama_bench_train (precompute_latents --editor-mask <name>), one after another on the
# job's GPU, about 2 min each on an L40S. They sit beside the plain union's ("fixed") and
# the landmark set's, which stay as they are; the full latents are reused (encoded only if
# missing). A mask whose files exist and match their record is skipped.
#
# Usage: step3_latents_job.sh OUT PYTHON DATA MASK...
#   OUT, PYTHON, DATA  the job's {out}, {python} and {data}
#   MASK               fixed editor mask names (models/editor_mask.FIXED_REGIONS), e.g.
#                      fixed_raised16 fixed_rectangle_raised16
# Each mask's region and record are copied to OUT/editor_mask_<name>.{npy,json} and the
# records printed (the region's share of the crop and SHA-256, the training split's
# SHA-256), then the plain union's record for comparison.
#
# One job on the host that trains the arms, before the runs:
#   python -m scripts.deployment.ec2 job trainer-3 --name ex25-step3-latents --gpu auto -- \
#     bash '{code}/docs/tickets/experiments/tickets/EX-25-a-larger-hole/step3_latents_job.sh' \
#     '{out}' '{python}' '{data}' fixed_raised16 fixed_rectangle_raised16
set -euo pipefail
OUT=$1; PY=$2; DATA=$3; shift 3
MASKS=("$@")
CHARACTER=obama_bench_train
LATENTS=$DATA/characters/$CHARACTER/latents
[ ${#MASKS[@]} -gt 0 ] || { echo "Name at least one fixed editor mask"; exit 2; }
# Every name is checked before the first is encoded
"$PY" - "${MASKS[@]}" <<'EOF'
import sys
from flash_lips.scripts.models.editor_mask import FIXED_REGIONS
unknown = [name for name in sys.argv[1:] if name not in FIXED_REGIONS]
if unknown:
    sys.exit(f"Not a fixed editor mask: {unknown}; they are {list(FIXED_REGIONS)}")
EOF
mkdir -p "$OUT"

for mask in "${MASKS[@]}"; do
  echo "MASK $mask $(date -u +%H:%M:%S)"
  "$PY" -m flash_lips.scripts.preprocessing.precompute_latents \
    --name "$CHARACTER" --data-root "$DATA/characters" --editor-mask "$mask"
  cp "$LATENTS/editor_mask_$mask.npy" "$LATENTS/editor_mask_$mask.json" "$OUT/"
  cat "$OUT/editor_mask_$mask.json"; echo
  echo "MASK DONE $mask $(date -u +%H:%M:%S)"
done

echo "The plain union (fixed), for comparison:"
cat "$LATENTS/editor_mask_fixed.json" 2>/dev/null || echo "(no editor_mask_fixed.json on this host)"
echo
ls -l "$LATENTS"
echo "ALL DONE $(date -u +%H:%M:%S)"
