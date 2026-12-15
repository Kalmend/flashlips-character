"""MD5 of a checkpoint's tensors alone (sorted by key), to find files that hold the same weights
whatever else they record (best and best_sync, ema_best and an ema_epochNNN). The pairs go into
the run's "same" list in docs/tickets/leaderboard_runs.json.

Usage, on a host: {python} -I {code}/scripts/deployment/utils/weights_md5.py <checkpoint.pt> ...
Prints: <md5> <tensor count> <state key> <file name>
"""
import hashlib
import sys

import torch


def tensors(obj, prefix=""):
    if isinstance(obj, torch.Tensor):
        yield prefix, obj
    elif isinstance(obj, dict):
        for k in sorted(obj, key=str):
            yield from tensors(obj[k], f"{prefix}/{k}")


if len(sys.argv) < 2:
    sys.exit(__doc__)
for path in sys.argv[1:]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    keys = [k for k in ("model_state_dict", "state_dict", "model") if isinstance(ckpt, dict) and k in ckpt]
    root = ckpt[keys[0]] if keys else ckpt
    h = hashlib.md5()
    n = 0
    for name, t in tensors(root):
        h.update(name.encode())
        h.update(t.detach().contiguous().cpu().numpy().tobytes())
        n += 1
    print(h.hexdigest(), n, keys[0] if keys else "-", path.rsplit("/", 1)[-1], flush=True)
