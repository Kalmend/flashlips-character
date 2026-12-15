#!/usr/bin/env bash
# After a Stage 1 run's DA-03 scoring: fetches the scoring job and the run's logs (no
# checkpoints), merges the reports into output/evaluation/da03/scores_<run>.json, writes the
# -no4 copy without ema_epoch004 (the degenerate first EMA, left out of the leaderboard), and
# lists the run's checkpoint files whose bytes are the same (md5sum on the host). Tensor-level
# matches (files that differ only in what they record besides the weights) need weights_md5.py.
#   bash scripts/deployment/utils/add_scored_run.sh <host> <scoring job> <run>
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
[ $# -eq 3 ] || usage
host="$1"; job="$2"; run="$3"
PY="$(venv_python)"; cd "$MAIN_ROOT"
E() { timeout 600 "$PY" -m scripts.deployment.ec2 "$@" 2>&1 | grep -v "INFO\|AWS\|NOTICE\|Showing what" || true; }
E fetch "$host" "$job" --checkpoints none | tail -1
E fetch "$host" "$run" --checkpoints none | tail -1
src="output/ec2/$host/$job/output/$run"
out="output/evaluation/da03/scores_$run.json"
mkdir -p output/evaluation/da03
"$PY" "$UTILS_DIR/merge_scores.py" "$src" "$out"
"$PY" - "$out" <<'PY'
import json, math, sys
p = sys.argv[1]; d = json.load(open(p))
bad = []
def walk(x, path):
    if isinstance(x, dict):
        for k, v in x.items(): walk(v, path + "." + k)
    elif isinstance(x, float) and not math.isfinite(x): bad.append(path)
for t, r in d.items(): walk(r, t)
print("non-finite:", bad[:10] if bad else "none")
e4 = d.get("ema_epoch004")
if e4: print("ema_epoch004 lip dE", round(e4["cross"]["mouth_appearance"]["lip_de"], 2), "teeth ratio", round(e4["cross"]["mouth_appearance"]["teeth_ratio"], 3))
d.pop("ema_epoch004", None)
q = p.replace(".json", "-no4.json"); json.dump(d, open(q, "w")); print(q, len(d), "tags")
PY
E exec "$host" -- "cd \$(ls -d {root}/runs/$run/output/*/ | head -1) && md5sum visual_editor_*.pt | sort | awk '{print \$1, \$2}' | uniq -w32 -D" | grep visual_editor || echo "no files with the same bytes"
