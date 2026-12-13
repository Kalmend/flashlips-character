#!/usr/bin/env bash
# Job body: builds one comparison video (the evaluation's compare command) and its frame browser
# (browse) on the host from 2 to 4 renders of one clip, which the stage1 or audio command wrote
# with --save-dir. docs/dev/tools/compare-videos.md explains the spec, the checks and the outputs.
# The spec is written beside the outputs as <name>_spec.json; the outputs go to {out}: <name>.mp4,
# <name>_disagreement.png and <name>_frames/. CPU only: chain it with CHAIN_GPU=none.
# Arguments: {out} {python} {data} <name> <title line 1> <title line 2> <driven: cross|self>
#   <clip dir> <clip's source video> <hole: a fixed-mask visual_editor_*.pt or the character dir>
#   <render|label line 1|label line 2> ... (2 to 4 renders; the first is A, compared with the others)
set -euo pipefail
OUT="$1"; PY="$2"; DATA="$3"; NAME="$4"; T1="$5"; T2="$6"; DRIVEN="$7"; CLIP="$8"; AUDIO="$9"; HOLE="${10}"; shift 10
mkdir -p "$OUT"; cd "$OUT"
"$PY" - "$NAME" "$T1" "$T2" "$DRIVEN" "$CLIP" "$AUDIO" "$HOLE" "$@" <<'PYEOF'
import json, sys
name, t1, t2, driven, clip, audio, hole, *panels = sys.argv[1:]
spec = {"title": [t1, t2], "clip": clip, "clip_audio": audio, "driven": driven, "hole": hole,
        "panels": [{"video": p.split("|")[0], "lines": [l for l in p.split("|")[1:] if l]} for p in panels]}
with open(f"{name}_spec.json", "w") as f:
    json.dump(spec, f, indent=2)
print(json.dumps(spec, indent=2))
PYEOF
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
"$PY" -m flash_lips.scripts.evaluation compare --spec "${NAME}_spec.json" --out "$NAME.mp4" --threads 6
"$PY" -m flash_lips.scripts.evaluation browse --spec "${NAME}_spec.json" --out "${NAME}_frames"
echo "ALL DONE $(date -u +%H:%M:%S)"
