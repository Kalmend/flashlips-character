"""Merges a scoring job's per-checkpoint stage1 reports (<tag>.json, as score_stage1_run.sh
writes them) into one {tag: report} JSON, the "scores" file a run's entry in
docs/tickets/leaderboard_runs.json names.

Usage: python scripts/deployment/utils/merge_scores.py <dir of <tag>.json> <out.json>
"""
import json
import sys
from pathlib import Path

if len(sys.argv) != 3:
    sys.exit(__doc__)
src, out = Path(sys.argv[1]), Path(sys.argv[2])
reports = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(src.glob("*.json"))}
if not reports:
    sys.exit(f"No <tag>.json reports in {src}")
out.write_text(json.dumps(reports), encoding="utf-8")
print(out, len(reports), "tags:", " ".join(reports))
