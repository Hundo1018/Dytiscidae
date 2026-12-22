"""Whether a body that moves through the water and out of it leaves as much water as it found.

    python experiments/field/run_water_mass.py OUT.json GDIV BODY[,BODY] [under|afloat] [--periods 8] [--every 50]

BODY: run_open_air.py's names (``V10``, ``fit:FILE.json:NAME``, ``row:ROWS.jsonl:N``).  The bodies go through the episode a search
puts them through (`cross2d._run`), and the water of each tank is weighed every ``--every`` steps: what its fluid and interface
cells hold, and what is waiting to be given back to the surface (`fs2d_wp.TankW.mass`).  Nothing in an episode adds water or
takes any away, so whatever that weight changes by was made or lost where the body covers cells and uncovers them
(`fs2d_wp.k_place`).  Written with it: the cells the body covers, how wet it is and how high it is, so that a change can be laid
beside what the body was doing.  The weights are in cells full of water.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main(out, gdiv, specs, start="under", periods=8.0, every=50):
    import cross2d as c
    import cross2d_search as cs
    from run_open_air import body
    c.representation(2)
    c.regime(gdiv)
    D, t0, log = c.join(*[body(s, c) for s in specs]), time.time(), []
    ramp = (lambda t: float(np.clip(t, 0.0, 1.0))) if start == "under" else (lambda t: float(np.clip(t - 2.0, 0.0, 1.0)))

    def look(w, k):
        if k % every == 0:
            cells = (w.tank.typ.numpy() == c.fw.BODY).sum((1, 2))
            log.append((k, w.tank.mass().astype(float), cells.astype(float), w.wetness().astype(float)))
    R = c._run(D, start, periods, ramp, probe=look)
    k, m, cells, wet = np.array([v[0] for v in log]), *(np.array([v[q] for v in log]) for q in (1, 2, 3))
    made = m - m[0]
    y = np.array([np.interp((k + 1) / c.PERIOD, R["t"], R["y"][:, b]) for b in range(len(specs))]).T
    rows = []
    for b, s in enumerate(specs):
        T = np.arange(0, int(periods) + 1)
        at = [int(np.argmin(np.abs(k - q * c.PERIOD))) for q in T]
        rows.append(dict(body=s.split("/")[-1], cells=float(D["solid"][b].sum() * c.H0 ** 2), weighs=float(R["mass"][b]), failed=bool(R["failed"][b]),
                         water_at_first=round(float(m[0, b]), 1), made_by_period=[round(float(made[i, b]), 1) for i in at], wet_by_period=[round(float(wet[i, b]), 3) for i in at],
                         centre_over_surface=[round(float(y[i, b] - 1.0 - c.DEPTH), 1) for i in at], most_made=round(float(made[:, b].max()), 1), most_lost=round(float(made[:, b].min()), 1)))
        print(rows[-1], flush=True)
    res = dict(start=start, g_div=gdiv, every=every, code=cs.code_sha(), wall_s=round(time.time() - t0, 1), bodies=rows, steps=k[::4].tolist(), made=np.round(made[::4], 2).tolist(), covered=cells[::4].tolist(), wet=np.round(wet[::4], 4).tolist())
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res))


if __name__ == "__main__":
    a, kw = sys.argv, {}
    for name, key, cast in (("--periods", "periods", float), ("--every", "every", int)):
        if name in a:
            i = a.index(name)
            kw[key] = cast(a[i + 1])
            del a[i:i + 2]
    main(a[1], float(a[2]), a[3].split(","), *(a[4:5]), **kw)
