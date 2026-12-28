"""At rest, how much of each start's sheets stands within reach of the push that keeps sheets apart (`Shell.gap`, in cells on every grid).

    python experiments/field/near_rest.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy.spatial import cKDTree
import design3 as d3, trial3 as t3, starts3d as s3d
GAP = 2.5
print("share of the free points of a start that stand, at rest, nearer than the gap to a point of the image across y of one of its sheets (the held ones at the roots among them:")
print("pushed off it, `flow3.h` since 2026-12-28; until then a mirror pushed what stood nearer than half the gap to its plane), and nearer than the gap to a point of another of its sheets")
print(f"{'start':11s} " + "   ".join(f"{c} cells: image, other sheet" for c in (12, 24, 48)))
for name in s3d.STARTS:
    D = t3.begin(name, best=True)
    row = []
    for cells in (12, 24, 48):
        S = d3.sheets(D, "air", cells, gap=GAP)
        free = [~np.asarray(s.fx, bool).reshape(s.n1, s.n2) if hasattr(s, "fx") else np.ones(s.X0.shape[:2], bool) for s in S]
        n = sum(int(f.sum()) for f in free)
        behind = [t.X0.reshape(-1, 3) * [1, -1, 1] for t in S if t.H.wall[1]]
        wall = sum(int((f & (cKDTree(np.concatenate(behind)).query(s.X0.reshape(-1, 3))[0].reshape(f.shape) < GAP)).sum()) for s, f in zip(S, free)) if behind else 0
        other = 0
        for i, (s, f) in enumerate(zip(S, free)):
            rest = [t.X0.reshape(-1, 3) for j, t in enumerate(S) if j != i]
            if rest:
                d = cKDTree(np.concatenate(rest)).query(s.X0.reshape(-1, 3))[0].reshape(f.shape)
                other += int((f & (d < GAP)).sum())
        row.append(f"{wall / n:14.2f}, {other / n:5.2f}       ")
    print(f"{name:11s} " + "".join(row), flush=True)
