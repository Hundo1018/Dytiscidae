"""Does the air reading move with where the body starts, as the swim does?  Eight bodies aloft from four starts.

    python experiments/field/run_air_starts.py OUT.json [--gdiv 64] [--code SHA12]

Afloat, a start a tenth of a cell to the side changed a design's swim by more than its size, and since 修訂八 a stage score
is the lower quartile over four starts.  In the air that costs four times the air episodes, in the tank with four times the
cells: three quarters of what a design costs.  Nobody has measured whether the air reading needs it.  Here the five
hand-made sheets of run_open_air.py and three random designs of the second representation are let go aloft in the search's
air tank from the starts 0, 0.1, 0.2 and 0.3 cells to the side, actuated and still, for eight periods, all in one batch.

What is read from it is written in PREREG_CROSS2D.md before the run: ``hold`` at 4 and at 8 periods from each start, the
largest less the smallest over the starts, and the same for the still body's fall.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
OFFSETS = (0.0, 0.1, 0.2, 0.3)


def main(out, gdiv=64.0, periods=8):
    import cross2d as c
    c.regime(gdiv)
    c.representation(2)
    names = ["inverted V 0.07", "inverted V 0.04", "V 0.04", "flat 0.04", "seed arch", "random 0", "random 1", "random 2"]
    D = c.join(c.sheet_flapper(strain=0.07), c.sheet_flapper(strain=0.04), c.sheet_flapper(strain=0.04, apex_up=False), c.sheet_flapper(strain=0.04, drop_rows=0),
               c.decode2(c.seed_sheet()[None]), c.decode(np.random.default_rng(0).uniform(-1.0, 1.0, (3, c.NZ))))
    n = len(names)
    Dk, sh = c.join(*([D] * len(OFFSETS))), np.repeat(np.asarray(OFFSETS), n)
    t = time.time()
    A = c._run(Dk, "aloft", periods, lambda t: float(np.clip(t / 0.1, 0.0, 1.0)), shift=sh)
    S = c._run(Dk, "aloft", periods, lambda t: 0.0, shift=sh)
    res = dict(g_div=gdiv, tank=[int(c.AIR_NX), int(c.AIR_NY)], drop=int(c.DROP), periods=periods, offsets=list(OFFSETS),
               code=hashlib.sha256(Path(c.__file__).read_bytes()).hexdigest()[:12], wall_s=round(time.time() - t, 1), bodies=[])
    tt = np.asarray(A["t"])
    at = lambda T: int(np.argmin(np.abs(tt - T)))
    for i, name in enumerate(names):
        idx = [k * n + i for k in range(len(OFFSETS))]
        row = dict(name=name, failed_moving=[bool(A["failed"][j]) for j in idx], failed_still=[bool(S["failed"][j]) for j in idx])
        for T in (4, periods):
            k = at(T)
            fall = np.array([S["y"][0, j] - S["y"][k, j] for j in idx])
            hold = np.array([(A["y"][k, j] - S["y"][k, j]) / max(fall[m], 1e-9) for m, j in enumerate(idx)])
            twin0 = np.array([(A["y"][k, j] - S["y"][k, idx[0]]) / max(fall[0], 1e-9) for j in idx])     # against the first start's still body only
            row[f"at_{T}"] = dict(hold=[round(float(v), 5) for v in hold], hold_spread=float(hold.max() - hold.min()), hold_median=float(np.median(hold)),
                                  still_fell=[round(float(v), 4) for v in fall], fall_spread=float(fall.max() - fall.min()),
                                  hold_with_one_twin=[round(float(v), 5) for v in twin0])
        res["bodies"].append(row)
        print(dict(name=name, **{k: (v if not isinstance(v, dict) else {q: v[q] for q in ("hold", "hold_spread", "fall_spread")}) for k, v in row.items() if k != "name"}), flush=True)
    Path(out).write_text(json.dumps(res, indent=1))
    print(dict(g_div=gdiv, wall_s=res["wall_s"], tank=res["tank"], code=res["code"]), flush=True)


if __name__ == "__main__":
    a = sys.argv
    if "--code" in a:
        k = a.index("--code")
        got = hashlib.sha256((Path(__file__).resolve().parent / "cross2d.py").read_bytes()).hexdigest()[:12]
        if got != a[k + 1]:
            sys.exit(f"cross2d.py is {got}, not {a[k + 1]}: not run")
        del a[k:k + 2]
    gdiv = 64.0
    if "--gdiv" in a:
        k = a.index("--gdiv")
        gdiv = float(a[k + 1])
        del a[k:k + 2]
    main(a[1], gdiv)
