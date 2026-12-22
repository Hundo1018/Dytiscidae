"""Is the lift of the hand-made flapping sheets theirs, or the tank's?  The air episode again with the walls far away.

    python experiments/field/run_open_air.py OUT.json GDIV [--tank NX NY DROP] [--code SHA12]

In the search's tank the air is 120 cells high over the water and the body is 84 long: the ceiling, the water and the end
walls are all within one and a half body lengths, and a body flapping in a closed box pushes on them.  Here the tank is
644 x 602 cells (air 520 high), the body is let go 250 cells above the water with 230 cells of air above it and 280 to each
side, and the same five bodies are watched for 10 periods, actuated and still:

* the inverted V at strain 0.07 and at 0.04, the V at 0.04 (a control: mirrored up-down, it should go the other way),
  the flat sheet at 0.04 (a control: it should go nowhere), and the arch `cross2d.seed_sheet` decodes to.

``hold`` is `cross2d._evaluate`'s: at the end, how much of the still twin's fall the moving body has not fallen.
What is read from it is written in PREREG_CROSS2D.md before the run.  ``--tank NX NY DROP`` runs another tank (the body DROP
cells above the water): how small can the air be before its walls show in the reading?
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main(out, gdiv, periods=10, tank=(644, 602, 250)):
    import cross2d as c
    c._BASE["NX"], c._BASE["NY"] = int(tank[0]), int(tank[1])
    c.regime(gdiv, drop=int(tank[2]))
    names = ["inverted V 0.07", "inverted V 0.04", "V 0.04", "flat 0.04", "arch from the second representation's seed"]
    D = c.join(c.sheet_flapper(strain=0.07), c.sheet_flapper(strain=0.04), c.sheet_flapper(strain=0.04, apex_up=False), c.sheet_flapper(strain=0.04, drop_rows=0), c.decode2(c.seed_sheet()[None]))
    t = time.time()
    A = c._run(D, "aloft", periods, lambda t: float(np.clip(t / 0.1, 0.0, 1.0)))
    S = c._run(D, "aloft", periods, lambda t: 0.0)
    res = dict(g_div=gdiv, gravity_number=round(float(c.gravity_number()), 4), tank=[int(c.NX), int(c.NY)], drop=int(c.DROP), periods=periods,
               code=hashlib.sha256(Path(c.__file__).read_bytes()).hexdigest()[:12], wall_s=round(time.time() - t, 1), bodies=[])
    tt = A["t"]
    for i, name in enumerate(names):
        fall = float(S["y"][0, i] - S["y"][-1, i])
        row = dict(name=name, failed_moving=bool(A["failed"][i]), failed_still=bool(S["failed"][i]), still_fell=fall, moving_rose=float(A["y"][-1, i] - A["y"][0, i]),
                   hold=None if A["failed"][i] or S["failed"][i] or fall < 1.0 else float((A["y"][-1, i] - S["y"][-1, i]) / fall),
                   sideways=float(A["x"][-1, i] - A["x"][0, i]), turned_deg=float(np.degrees(A["pitch"][-1, i] - A["pitch"][0, i])), fastest=float(min(A["fast"][i], 9.0)),
                   y_moving=[round(float(v), 2) for v in A["y"][::60, i]], y_still=[round(float(v), 2) for v in S["y"][::60, i]], t=[round(float(v), 2) for v in tt[::60]])
        res["bodies"].append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k not in ("y_moving", "y_still", "t")}, flush=True)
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
    tank = (644, 602, 250)
    if "--tank" in a:
        k = a.index("--tank")
        tank = tuple(int(v) for v in a[k + 1:k + 4])
        del a[k:k + 4]
    main(a[1], float(a[2]), tank=tank)
