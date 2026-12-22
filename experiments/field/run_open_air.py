"""Hand-made and fitted bodies in the air: how much of a still twin's fall does each not fall, and is that the body's doing or
the tank's?

    python experiments/field/run_open_air.py run OUT.npz GDIV BODY,BODY,... [--tank NX NY DROP] [--periods 8] [--which both]
        [--shifts 0,0.1,0.2,0.3] [--slow 2] [--code SHA12]
    python experiments/field/run_open_air.py table OUT.json TRACES.npz [MORE.npz ...]

``run`` lets each body go aloft, moving and still (``--which moving`` or ``still``: one of the two, for a machine where one takes
long), all in one batch, and keeps the traces.  ``table`` pairs each body's two traces, from whichever files they are in, and
reads them.  A body is

* a hand-made sheet by its name (`cross2d.hand_body`): "V10" the inverted V, "U10" the V, "A6" an arch, "F0" flat, "V10@0.04"
  at another strain, "V10~0.25" with a quarter wavelength of phase from the apex to an end;
* ``seed``: what `cross2d.seed_sheet`'s vector decodes to;
* ``fit:FILE.json:NAME``: what a vector found by fit_shape.py decodes to;
* ``row:FILE.jsonl:N``: design N of a pilot or a search.

The tank is the search's own for the air (`cross2d.AIR_NX`, `AIR_NY`, a body let go `cross2d.DROP` cells above the water)
unless ``--tank`` names another: 644 602 250 has 280 cells of air to each side of the body and 230 above it, and says how
much of a reading is the walls'.  (Until 2026-12-22 ``--tank`` set the afloat tank's size, which the air episodes stopped
using that afternoon: the files in results/c2d_open were computed before that and are what they say.)

``--shifts``: each body let go from each of these starts, cells to the side.  ``--slow 2``: half the time step (the same motion
in twice the steps).  With ``--tank`` they are what a body that keeps its height is asked before it counts (修訂十五).

The table's readings: ``hold`` after each whole period (the share of the still twin's fall until then that the body has not
fallen) and ``hold_late`` (`cross2d.read_late`: over the second half only, so that the first strokes do not count).
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def body(spec, c):
    if spec == "seed":
        return c.decode2(c.seed_sheet()[None])
    if spec.startswith("fit:"):
        _, path, name = spec.split(":")
        got = json.loads(Path(path).read_text())[name]
        return c.decode2(np.array(got["z"], float)[None], to_the_edge=got.get("rep", 2) == 3)
    if spec.startswith("row:"):
        _, path, i = spec.split(":")
        rows = [json.loads(l) for l in open(path)]
        r = next(r for k, r in enumerate(rows) if r.get("i", k) == int(i))
        return c.decode2(np.array(r["z"], float)[None], to_the_edge=r.get("rep", 2) == 3)
    return c.hand_body(spec)


def run(out, gdiv, specs, tank=None, periods=8, which="both", shifts=(0.0,), slow=1.0):
    import cross2d as c
    c.representation(2)
    c.regime(gdiv, drop=None if tank is None else int(tank[2]))
    if tank is not None:
        c.AIR_NX, c.AIR_NY = int(tank[0]), int(tank[1])
    D = c.join(*[body(s, c) for s in specs])
    D, shift = c.join(*([D] * len(shifts))), np.repeat(np.asarray(shifts, float), len(specs))
    specs = [s if v == 0.0 else f"{s} +{v:g}" for v in shifts for s in specs]
    n, on = len(specs), dict(both=(1.0, 0.0), moving=(1.0,), still=(0.0,))[which]
    gain = np.repeat(np.asarray(on), n)
    t = time.time()
    R = c._run(c.join(*([D] * len(on))), "aloft", periods, lambda t: gain * float(np.clip(t / 0.1, 0.0, 1.0)), slow=float(slow), shift=np.tile(shift, len(on)))
    about = dict(g_div=float(gdiv), gravity_number=round(float(c.gravity_number()), 4), tank=[int(c.AIR_NX), int(c.AIR_NY)], drop=int(c.DROP), periods=float(periods), slow=float(slow),
                 code=hashlib.sha256(Path(c.__file__).read_bytes()).hexdigest()[:12], wall_s=round(time.time() - t, 1))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, about=json.dumps(about), name=np.array(list(specs) * len(on)), on=gain, t=R["t"], x=R["x"], y=R["y"], wet=R["wet"], pitch=R["pitch"], failed=R["failed"], fast=R["fast"],
                        cells=(np.tile(D["solid"].sum((1, 2)), len(on))), density=np.tile(D["density"], len(on)))
    print(about, dict(bodies=n, which=which, not_computed=int(R["failed"].sum())), flush=True)


def table(out, files):
    import cross2d as c
    moving, still, about = {}, {}, []
    for f in files:
        d = np.load(f)
        about.append(dict(json.loads(str(d["about"])), file=Path(f).name))
        for k, (name, on) in enumerate(zip(d["name"], d["on"])):
            (moving if on > 0 else still)[str(name)] = {q: (d[q] if q == "t" else d[q][..., k]) for q in ("t", "x", "y", "wet", "pitch", "failed", "fast", "cells", "density")}
    same = {(a["g_div"], tuple(a["tank"]), a["drop"], a.get("slow", 1.0)) for a in about}
    if len(same) > 1:
        raise ValueError(f"these files are of different tanks, gravities or time steps: {same}")
    rows = []
    for name in moving:
        if name not in still:
            print(name, "has no still twin yet")
            continue
        A, S = moving[name], still[name]
        m = min(len(A["t"]), len(S["t"]))
        t, ya, ys = A["t"][:m], A["y"][:m], S["y"][:m]
        wet = np.flatnonzero((A["wet"][:m] > 0.05) | (S["wet"][:m] > 0.05))
        k = int(wet[0]) if len(wet) else m - 1
        lost = bool(A["failed"]) or bool(S["failed"])
        hold = lambda T: float((ya[int(np.argmin(np.abs(t - T)))] - ys[int(np.argmin(np.abs(t - T)))]) / max(ys[0] - ys[int(np.argmin(np.abs(t - T)))], 1e-6))
        rows.append(dict(name=name, cells=int(A["cells"]), density=round(float(A["density"]), 3), failed=lost, read_until=round(float(t[k]), 2),
                         still_fell=round(float(ys[0] - ys[k]), 2), moving_rose=round(float(ya[k] - ya[0]), 2), hold=None if lost else round(hold(t[k]), 4),
                         hold_late=None if lost else round(float(c.read_late(ya[:, None], ys[:, None], [k])[0]), 4),
                         by_period=None if lost else {str(T): round(hold(T), 3) for T in range(1, int(round(t[k])) + 1)},
                         sideways=round(float(A["x"][k] - A["x"][0]), 2), turned_deg=round(float(np.degrees(A["pitch"][k] - A["pitch"][0])), 1), fastest=round(float(min(A["fast"], 9.0)), 3)))
        print({q: v for q, v in rows[-1].items()}, flush=True)
    Path(out).write_text(json.dumps(dict(runs=about, bodies=rows), indent=1))


if __name__ == "__main__":
    a, kw = sys.argv, {}
    if "--code" in a:
        k = a.index("--code")
        got = hashlib.sha256((Path(__file__).resolve().parent / "cross2d.py").read_bytes()).hexdigest()[:12]
        if got != a[k + 1]:
            sys.exit(f"cross2d.py is {got}, not {a[k + 1]}: not run")
        del a[k:k + 2]
    if "--tank" in a:
        k = a.index("--tank")
        kw["tank"] = tuple(int(v) for v in a[k + 1:k + 4])
        del a[k:k + 4]
    for name, key, cast in (("--periods", "periods", float), ("--which", "which", str), ("--slow", "slow", float), ("--shifts", "shifts", lambda v: tuple(float(x) for x in v.split(",")))):
        if name in a:
            k = a.index(name)
            kw[key] = cast(a[k + 1])
            del a[k:k + 2]
    if a[1] == "run":
        run(a[2], float(a[3]), a[4].split(","), **kw)
    elif a[1] == "table":
        table(a[2], a[3:])
    else:
        sys.exit(f"unknown command {a[1]}")
