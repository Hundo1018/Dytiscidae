"""How much a design's swim moves with where it starts: at the base grid, at one twice as fine, and in a longer tank.

    python experiments/field/run_sensitivity.py OUT.json R [--wide K] [--extra 58,82] [--gdiv 16] [--code SHA12]

Six of the pilot's designs (0, 21, 5, 14, 52, 44: the ones measured on the laptop on 2026-12-22), each from four starts
0, 0.1, 0.2 and 0.3 base cells to the side, afloat for 14 periods, actuated and still, as one batch of 24.  ``swim`` is
PREREG_CROSS2D.md's (actuated less still; in the design domain's lengths a period from 修訂八, the body's own before).  R is the grid: 1 as searched, 2 twice as fine
(`cross2d.resolution`, sixteen times the work).  ``--wide K`` makes the tank K times as long with the body still in its
middle (K times the work): the tank searched is 3.8 design domains long, so a body that swims 0.2 of its length a period
can be at an end wall inside the 10 periods its swim is read over.  What each is read for is written in
PREREG_CROSS2D.md before it runs.  The output keeps every body's path (centre, two ends, wetness, pitch, 12 readings a
period), so that what a number came from can be looked at without running again.  ``--extra`` adds designs of the same
pilot to the batch (58 and 82: its fastest and fourth fastest, whose 10-period travel is about the room the tank leaves);
the sensitivity that is read against PREREG_CROSS2D.md is of the six alone, the extras are reported beside it.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
IDS, OFFSETS = (0, 21, 5, 14, 52, 44), (0.0, 0.1, 0.2, 0.3)


def main(out, r, wide=1, extra=(), gdiv=1.0):
    import cross2d as c
    c.resolution(r)
    c.regime(gdiv)                                              # ``--gdiv``: gravity that many times weaker (cross2d.gravity_number)
    c.NX = c.NX * wide                                          # `_run` reads the name when called and keeps the body in the middle
    ids = tuple(IDS) + tuple(extra)
    Z = np.random.default_rng(0).uniform(-1.0, 1.0, (96, c.NZ))[list(ids)]
    D = c.decode(np.repeat(Z, len(OFFSETS), 0))                  # design by design, its four starts side by side
    shift = np.tile(np.array(OFFSETS) * r, len(ids))
    t = time.time()
    A = c._run(D, "afloat", 14, lambda t: float(np.clip(t - 2.0, 0.0, 1.0)), shift=shift)
    T = c._run(D, "afloat", 14, lambda t: 0.0, shift=shift)
    BL = np.full(len(D["long"]), float(c.BX * c.H0))            # the design domain's length, as `cross2d._evaluate` reads (修訂八)
    dx, swim, rise, w0, exit_, out_time = c.read_afloat(A, T, BL, 14)
    bad = A["failed"] | T["failed"]
    tt = A["t"]
    k4 = int(np.argmin(np.abs(tt - 4.0)))
    # the nearest the actuated body's ends came to an end wall while its swim was read (periods 4 to 14), in its own lengths
    gap = np.minimum(A["lo"][k4:] - 1.0, (c.NX - 1.0) - A["hi"][k4:]).min(0) / BL
    res = dict(r=r, wide=wide, gdiv=gdiv, gravity_number=round(float(c.gravity_number()), 4), nx=int(c.NX), code=hashlib.sha256(Path(c.__file__).read_bytes()).hexdigest()[:12], wall_s=round(time.time() - t, 1), ids=list(ids), offsets=list(OFFSETS), designs=[])
    every = 10
    for k, i in enumerate(ids):
        sl = slice(k * len(OFFSETS), (k + 1) * len(OFFSETS))
        sw = [None if b else round(float(v), 4) for v, b in zip(swim[sl], bad[sl])]
        ok = [v for v in sw if v is not None]
        tk = lambda R: [round(float(R["x"][-1, j] - R["x"][0, j]) / r, 2) for j in range(sl.start, sl.stop)]
        path = lambda R, q: [[round(float(v) / (1.0 if q in ("wet", "pitch") else r), 3) for v in R[q][::every, j]] for j in range(sl.start, sl.stop)]
        res["designs"].append(dict(i=i, density=round(float(D["density"][sl][0]), 3), long=int(D["long"][sl][0]), swim=sw, exit=[round(float(v), 4) for v in exit_[sl]],
                                   median=round(float(np.median(ok)), 4) if ok else None, spread=round(float(max(ok) - min(ok)), 4) if len(ok) > 1 else None,
                                   dx_base_cells=[round(float(v) / r, 1) for v in dx[sl]], nearest_wall_body_lengths=[round(float(v), 2) for v in gap[sl]],
                                   still_drift_base_cells=tk(T), fastest=[round(float(v), 3) for v in A["fast"][sl]]))
        print(res["designs"][-1], flush=True)
        res["designs"][-1]["paths"] = dict(t=[round(float(v), 3) for v in tt[::every]], x=path(A, "x"), lo=path(A, "lo"), hi=path(A, "hi"), wet=path(A, "wet"),
                                           pitch=path(A, "pitch"), x_still=path(T, "x"), wet_still=path(T, "wet"))
    of = lambda ds: [d["spread"] / d["median"] for d in ds if d["median"] is not None and d["spread"] is not None and d["median"] >= 0.03]
    sens, sens_all = of(res["designs"][:len(IDS)]), of(res["designs"])
    res["sensitivity_median"] = round(float(np.median(sens)), 3) if sens else None
    res["sensitivities"] = [round(float(v), 3) for v in sens]
    res["sensitivity_median_with_extras"] = round(float(np.median(sens_all)), 3) if sens_all else None
    Path(out).write_text(json.dumps(res))
    print(dict(r=r, wide=wide, gdiv=gdiv, gravity_number=res["gravity_number"], nx=res["nx"], wall_s=res["wall_s"], code=res["code"], sensitivity_median=res["sensitivity_median"], sensitivities=res["sensitivities"]), flush=True)


if __name__ == "__main__":
    a = sys.argv
    if "--code" in a:
        k = a.index("--code")
        got = hashlib.sha256((Path(__file__).resolve().parent / "cross2d.py").read_bytes()).hexdigest()[:12]
        if got != a[k + 1]:
            sys.exit(f"cross2d.py is {got}, not {a[k + 1]}: not run")
        del a[k:k + 2]
    wide = 1
    if "--wide" in a:
        k = a.index("--wide")
        wide = int(a[k + 1])
        del a[k:k + 2]
    extra = ()
    if "--extra" in a:
        k = a.index("--extra")
        extra = tuple(int(v) for v in a[k + 1].split(","))
        del a[k:k + 2]
    gdiv = 1.0
    if "--gdiv" in a:
        k = a.index("--gdiv")
        gdiv = float(a[k + 1])
        del a[k:k + 2]
    main(a[1], int(a[2]), wide, extra, gdiv)
