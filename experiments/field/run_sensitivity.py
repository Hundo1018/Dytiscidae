"""How much a design's swim moves with where it starts, at the base grid and at one twice as fine.

    python experiments/field/run_sensitivity.py OUT.json R [--code SHA12]

Six of the pilot's designs (0, 21, 5, 14, 52, 44: the ones measured on the laptop on 2026-12-22), each from four starts
0, 0.1, 0.2 and 0.3 base cells to the side, afloat for 14 periods, actuated and still, as one batch of 24.  ``swim`` is
PREREG_CROSS2D.md's (actuated less still, body lengths a period).  R is the grid: 1 as searched, 2 twice as fine
(`cross2d.resolution`, sixteen times the work).  What it is read for is written in PREREG_CROSS2D.md before it runs.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
IDS, OFFSETS = (0, 21, 5, 14, 52, 44), (0.0, 0.1, 0.2, 0.3)


def main(out, r):
    import cross2d as c
    c.resolution(r)
    Z = np.random.default_rng(0).uniform(-1.0, 1.0, (96, c.NZ))[list(IDS)]
    D = c.decode(np.repeat(Z, len(OFFSETS), 0))                  # design by design, its four starts side by side
    shift = np.tile(np.array(OFFSETS) * r, len(IDS))
    t = time.time()
    A = c._run(D, "afloat", 14, lambda t: float(np.clip(t - 2.0, 0.0, 1.0)), shift=shift)
    T = c._run(D, "afloat", 14, lambda t: 0.0, shift=shift)
    BL = D["long"] * c.H0
    dx, swim, rise, w0, exit_, out_time = c.read_afloat(A, T, BL, 14)
    bad = A["failed"] | T["failed"]
    res = dict(r=r, code=hashlib.sha256(Path(c.__file__).read_bytes()).hexdigest()[:12], wall_s=round(time.time() - t, 1), ids=list(IDS), offsets=list(OFFSETS), designs=[])
    for k, i in enumerate(IDS):
        sl = slice(k * len(OFFSETS), (k + 1) * len(OFFSETS))
        sw = [None if b else round(float(v), 4) for v, b in zip(swim[sl], bad[sl])]
        ok = [v for v in sw if v is not None]
        tk = lambda R: [round(float(R["x"][-1, j] - R["x"][0, j]) / r, 2) for j in range(sl.start, sl.stop)]
        res["designs"].append(dict(i=i, density=round(float(D["density"][sl][0]), 3), swim=sw, exit=[round(float(v), 4) for v in exit_[sl]],
                                   median=round(float(np.median(ok)), 4) if ok else None, spread=round(float(max(ok) - min(ok)), 4) if len(ok) > 1 else None,
                                   still_drift_base_cells=tk(T), fastest=[round(float(v), 3) for v in A["fast"][sl]]))
        print(res["designs"][-1], flush=True)
    Path(out).write_text(json.dumps(res, indent=1))
    print(dict(r=r, wall_s=res["wall_s"], code=res["code"]), flush=True)


if __name__ == "__main__":
    a = sys.argv
    if "--code" in a:
        k = a.index("--code")
        got = hashlib.sha256((Path(__file__).resolve().parent / "cross2d.py").read_bytes()).hexdigest()[:12]
        if got != a[k + 1]:
            sys.exit(f"cross2d.py is {got}, not {a[k + 1]}: not run")
        del a[k:k + 2]
    main(a[1], int(a[2]))
