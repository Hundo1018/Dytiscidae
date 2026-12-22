"""Flow check of the body-fluid coupling against a textbook case: a stiff disc sinking in water and falling in air.

    python experiments/field/run_drag_check.py OUT.json [--code SHA12]

A disc 8 body cells across (24 fluid cells), as stiff as a body can be, is let go in a tall closed tank of water (four
densities, gravity 4 x the search's base) and in a tank of air (three densities, gravity 1/64 of the base, where the
air stage is searched).  From the speed it settles at:  Re = V D / nu  and  C_D = (weight less buoyancy) / (1/2 rho V^2 D),
with D the diameter of a disc of the same area.  Each case is run in a tank 400 and 800 cells wide (the disc is 6% and 3%
of the width), because walls raise the drag of a body in a closed tank and more so at low Re.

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


def fall(c, medium, width, densities, g, ny=700, steps=120000):
    by = bx = 8
    yy, xx = np.mgrid[0:by, 0:bx] + 0.5
    disc = (((yy - by / 2) ** 2 + (xx - bx / 2) ** 2) <= (by / 2) ** 2).astype(np.float32)
    n = len(densities)
    depth = ny - 12 if medium == "water" else 3
    tank = c.still_tank(width, ny, depth, froude_speed=float(np.sqrt(g * 40.0)), nu=0.01, air_nu=15.0)
    zero = np.zeros((n, c.MODES, by, bx), np.float32)
    y0 = ny - 60.0 - by * c.H0 / 2
    w = c.World([tank] * n, np.repeat(disc[None], n, 0), np.ones((n, by, bx)), zero, zero, origin=(width / 2 - bx * c.H0 / 2, y0), density=np.asarray(densities, float))
    area = float(disc.sum()) * c.H0 ** 2
    D = float(np.sqrt(4.0 * area / np.pi))
    rho_f, nu_f = (1.0, 0.01) if medium == "water" else (1.0 / 800.0, 0.15)
    ts, ys = [], []
    hi, lo = 0.60 * ny, 0.25 * ny                                # the stretch the speed is read over: far from the top, the surface and the floor
    for k in range(steps):
        w.step()
        if k % 200 == 199:
            y = w.centre()[0][:, 1]
            ts.append(k + 1), ys.append(y.copy())
            if not np.isfinite(y).all() or (y < lo - 5).all():
                break
    ts, ys = np.array(ts, float), np.array(ys)
    out = []
    for i, rho in enumerate(densities):
        y = ys[:, i]
        m = (y <= hi) & (y >= lo)
        row = dict(medium=medium, width=width, density=float(rho), g=float(g), disc_cells=int(disc.sum()), diameter=round(D, 2), blockage=round(D / width, 4), sub=int(w.sub))
        if m.sum() < 8 or not np.isfinite(y).all():
            row.update(reached=False, lowest=float(np.nanmin(y)))
            out.append(row)
            continue
        t, yv = ts[m], y[m]
        h = len(t) // 2
        v = -np.polyfit(t, yv, 1)[0]
        v1, v2 = -np.polyfit(t[:h], yv[:h], 1)[0], -np.polyfit(t[h:], yv[h:], 1)[0]
        force = (rho - rho_f) * g * area
        re, cd = v * D / nu_f, force / (0.5 * rho_f * v * v * D)
        row.update(reached=True, speed=float(v), speed_first_half=float(v1), speed_second_half=float(v2), steady=bool(abs(v2 - v1) <= 0.03 * v),
                   re=float(re), cd=float(cd), cd_unbounded=reference(re), ratio=float(cd / reference(re)))
        out.append(row)
    return out


def main(out):
    import cross2d as c
    base = c.gravity()
    res = dict(code=hashlib.sha256(Path(c.__file__).read_bytes()).hexdigest()[:12], reference=dict(re=REF_RE.tolist(), cd=REF_CD.tolist()), rows=[])
    t = time.time()
    for width in (400, 800):
        for medium, dens, g, steps in (("water", (1.02, 1.06, 1.2, 1.6), 4.0 * base, 130000), ("air", (0.1, 0.5, 2.0), base / 64.0, 60000)):
            rows = fall(c, medium, width, dens, g, steps=steps)
            res["rows"] += rows
            for r in rows:
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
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
