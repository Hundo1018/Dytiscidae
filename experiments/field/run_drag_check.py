"""Flow check of the body-fluid coupling against a textbook case: a stiff disc sinking in water and falling in air.

    python experiments/field/run_drag_check.py OUT.json [--code SHA12]

A disc 8 body cells across (24 fluid cells), as stiff as a body can be, is let go in a tall closed tank of water (4 times
the water's density) and in a tank of air (0.03 and 0.1 of the water's).  For each Reynolds number aimed at, gravity is set
so that a cylinder in an unbounded stream would settle at that speed, and the disc starts at that speed.  From the speed
it then keeps:  Re = V D / nu  and  C_D = (weight less buoyancy) / (1/2 rho V^2 D), with D the diameter of a disc of the same
area.  Each case is run in a tank 400 and 800 cells wide (the disc is 6% and 3% of the width), because walls raise the
drag of a body in a closed tank and more so at low Re.

The first version of this file (run once, results/c2d_drag/drag_v1.json) varied the density at a gravity 4 times the
search's in a tank 700 cells deep.  The fluid is slightly compressible: at that gravity the water at the floor is 14%
denser than at the surface, so a disc 6% denser than the surface water stopped half way down, and every C_D read high.
That was the check's own error.  Here the density's rise over the tank is printed with each case and stays under 3% of the
disc's excess density.

What it is compared with (a circular cylinder in an unbounded stream): C_D about 2.85 at Re 10, 2.0-2.05 at 20, 1.52 at 40
(steady flow: Dennis & Chang, J. Fluid Mech. 42, 1970; Fornberg 1980 gives 2.000 at 20), 1.33-1.34 at 100 (mean, with
vortex shedding).  Below Re 5 the unbounded values are Tritton's experiments (J. Fluid Mech. 6, 1959), about 4.1 at 5,
6.9 at 2 and 10-11 at 1.  The Re 5, 10, 40 and Tritton values are quoted from memory and were not re-read for this file.
What counts as agreement is written in PREREG_CROSS2D.md before the run.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
REF_RE = np.array([1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 100.0])
REF_CD = np.array([10.5, 6.9, 4.1, 2.85, 2.03, 1.52, 1.335])


def reference(re):
    return float(np.exp(np.interp(np.log(re), np.log(REF_RE), np.log(REF_CD))))


def fall(c, medium, width, density, re_aim, ny=700):
    """One disc of ``density`` (in the water's) in a tank of ``medium``, with gravity set so that an unbounded cylinder would
    settle at ``re_aim``, and let go already moving at that speed (so that it has only the difference left to settle)."""
    by = bx = 8
    yy, xx = np.mgrid[0:by, 0:bx] + 0.5
    disc = (((yy - by / 2) ** 2 + (xx - bx / 2) ** 2) <= (by / 2) ** 2).astype(np.float32)
    area = float(disc.sum()) * c.H0 ** 2
    D = float(np.sqrt(4.0 * area / np.pi))
    rho_f, nu_f = (1.0, 0.01) if medium == "water" else (1.0 / 800.0, 0.15)
    v_aim = re_aim * nu_f / D
    g = 0.5 * rho_f * v_aim ** 2 * D * reference(re_aim) / ((density - rho_f) * area)
    depth = ny - 12 if medium == "water" else 3
    tank = c.still_tank(width, ny, depth, froude_speed=float(np.sqrt(g * 40.0)), nu=0.01, air_nu=15.0)
    zero = np.zeros((1, c.MODES, by, bx), np.float32)
    w = c.World([tank], disc[None], np.ones((1, by, bx)), zero, zero, origin=(width / 2 - bx * c.H0 / 2, ny - 60.0 - by * c.H0 / 2), density=np.array([float(density)]))
    v0 = np.zeros((1, by + 1, bx + 1, 2), np.float32)
    v0[..., 1] = -v_aim
    w.V.assign(v0)
    hi, lo = 0.72 * ny, 0.25 * ny                                # the stretch the speed is read over: its lower half is what counts
    ts, ys = [], []
    for k in range(int(1.15 * (ny - 60 - lo) / v_aim) + 2000):
        w.step()
        if k % 200 == 199:
            y = float(w.centre()[0][0, 1])
            ts.append(k + 1), ys.append(y)
            if not np.isfinite(y) or y < lo:
                break
    t, y = np.array(ts, float), np.array(ys)
    # the fluid is slightly compressible: its density at depth h is exp(3 g h) of the surface's, which changes the buoyancy
    row = dict(medium=medium, width=width, density=float(density), re_aim=float(re_aim), g=float(g), speed_aim=float(v_aim), diameter=round(D, 2), blockage=round(D / width, 4),
               sub=int(w.sub), density_rise_over_tank=float(np.expm1(3.0 * g * ny)) if medium == "water" else 0.0)
    m = (y <= hi) & (y >= lo)
    if m.sum() < 12 or not np.isfinite(y).all():
        row.update(reached=False, lowest=float(np.nanmin(y)) if len(y) else None)
        return row
    t, y = t[m], y[m]
    q = len(t) // 3
    v1, v2, v3 = (-np.polyfit(t[a:b], y[a:b], 1)[0] for a, b in ((0, q), (q, 2 * q), (2 * q, len(t))))
    v = 0.5 * (v2 + v3)
    re, cd = v * D / nu_f, (density - rho_f) * g * area / (0.5 * rho_f * v * v * D)
    row.update(reached=True, speed=float(v), speed_thirds=[float(v1), float(v2), float(v3)], steady=bool(abs(v3 - v2) <= 0.03 * v),
               re=float(re), cd=float(cd), cd_unbounded=reference(re), ratio=float(cd / reference(re)))
    return row


def main(out):
    import cross2d as c
    res = dict(code=hashlib.sha256(Path(c.__file__).read_bytes()).hexdigest()[:12], reference=dict(re=REF_RE.tolist(), cd=REF_CD.tolist()), rows=[])
    t = time.time()
    for width in (400, 800):
        for medium, density, aims in (("water", 4.0, (10.0, 20.0, 40.0, 80.0)), ("air", 0.03, (1.0, 2.0, 5.0, 10.0)), ("air", 0.1, (1.0, 2.0))):
            for re_aim in aims:
                r = fall(c, medium, width, density, re_aim)
                res["rows"].append(r)
                print({k: (float("%.4g" % v) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
                Path(out).write_text(json.dumps(res, indent=1))
    res["wall_s"] = round(time.time() - t, 1)
    Path(out).write_text(json.dumps(res, indent=1))
    print(dict(wall_s=res["wall_s"], code=res["code"]), flush=True)


if __name__ == "__main__":
    a = sys.argv
    if "--code" in a:
        k = a.index("--code")
        got = hashlib.sha256((Path(__file__).resolve().parent / "cross2d.py").read_bytes()).hexdigest()[:12]
        if got != a[k + 1]:
            sys.exit(f"cross2d.py is {got}, not {a[k + 1]}: not run")
        del a[k:k + 2]
    main(a[1])
