"""Does the force on a flapping body balance?  What the body gains the air must lose.

    python experiments/field/run_momentum.py OUT.json GDIV BODY [--steps 360] [--every 20] [--ramp 60] [--slow 1] [--tank NX NY DROP]

The force on a body is summed over lattice links (fs2d.py, GALILEI), and nothing in that sum looks at what became of the
fluid.  This does.  A body is let go in the middle of the air tank twice over, actuated and still.  Gravity gives both the
same (on the body, and on the air, which starts at one density and finds its own balance against the walls), so until sound
from the moving one has reached a wall (0.577 cells a step: ``quiet`` steps)

    (moving body's momentum + its air's) - (still body's momentum + its air's)  =  0

which holds the links' exchange, the air a moving cell covers and the air put where it has left, all at once.  Beside the
residue the table has what the force of before 2026-12-22 17:00 (修訂十一) would have left out of the body's momentum: the sum
over the links of the air's density x the wall's speed towards the fluid x the wall's velocity.  The bodies are
`run_open_air.py`'s.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main(out, gdiv, spec, steps=360, every=20, ramp=60, slow=1, tank=None):
    import cross2d as c
    import fs2d
    import fs2d_wp as fw
    from run_open_air import body
    c.representation(2)
    c.regime(gdiv, drop=None if tank is None else int(tank[2]))
    if tank is not None:
        c.AIR_NX, c.AIR_NY = int(tank[0]), int(tank[1])
    c.SLEEP = False                                             # the air's push on the water is the air's loss too: both fluids move
    D = body(spec, c)
    T_GAS, T_BODY = int(fw.GAS), int(fw.BODY)
    rows, left_out = [], np.zeros(2)

    def momentum(w, b):                                         # [across, up] of body b and of the air round it, in the water's units
        t = w.tank
        V, m = w.V.numpy()[b], w.node_mass[b]
        a, gas = t.a.numpy()[b], t.typ.numpy()[b] == T_GAS
        return (np.array([float((m * V[..., q]).sum(dtype=np.float64)) for q in (0, 1)]),
                t.r * np.array([float((a * v[:, None, None]).sum(0)[gas].sum(dtype=np.float64)) for v in (fs2d.CX, fs2d.CY)]))

    def look(w, k):
        t = w.tank
        typ, ra, ux, uy = (q.numpy()[0] for q in (t.typ, t.ra, t.wvx, t.wvy))      # what the older force left out of this step
        for q in range(1, 9):
            cx, cy = int(fs2d.CX[q]), int(fs2d.CY[q])
            to = np.roll(typ == T_GAS, (-cy, -cx), (0, 1)) & (typ == T_BODY)
            push = 6.0 * fs2d.WQ[q] * np.roll(ra, (-cy, -cx), (0, 1))[to] * (cx * ux[to] + cy * uy[to])
            left_out[:] += t.r * float((push * ux[to]).sum()), t.r * float((push * uy[to]).sum())
        if (k + 1) % every == 0:
            (B1, A1), (B0, A0) = momentum(w, 0), momentum(w, 1)
            rows.append(dict(step=k + 1, body_up=float(B1[1] - B0[1]), air_up=float(A1[1] - A0[1]), residue_up=float((B1 + A1 - B0 - A0)[1]), left_out_up=float(left_out[1]),
                             residue_side=float((B1 + A1 - B0 - A0)[0]), fastest=float(np.abs(w.V.numpy()[0]).max())))
    c._run(c.join(D, D), "aloft", steps / (c.PERIOD * slow), lambda t: np.array([float(np.clip(t * c.PERIOD * slow / ramp, 0.0, 1.0)), 0.0]), probe=look, slow=float(slow))
    top = c.start_height(D, "aloft")[0] + (D["low"][0] + D["tall"][0]) * c.H0
    quiet = int(min(c.AIR_NY - 1 - top, c.AIR_NX / 2 - c.BX * c.H0 / 2, c.DROP) * math.sqrt(3.0))      # to the ceiling, an end wall, the water
    weight = float(D["solid"].sum()) * c.H0 ** 2 * float(D["density"][0]) * c.gravity(float(slow))
    res = dict(body=spec, g_div=gdiv, tank=[int(c.AIR_NX), int(c.AIR_NY)], quiet=quiet, ramp=ramp, slow=slow, weight_x_time=weight * rows[-1]["step"], rows=rows)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    print(spec, "| sound reaches the nearest wall after", quiet, f"steps | the body's weight over all the steps: {res['weight_x_time']:.2e}")
    print(" step   body up     air up      residue     residue/body  what the older force left out   fastest node")
    for q in rows:
        print(f"{q['step']:5d}  {q['body_up']:+.3e}  {q['air_up']:+.3e}  {q['residue_up']:+.3e}  {q['residue_up'] / (abs(q['body_up']) + 1e-30):+.4f}     {q['left_out_up']:+.3e}                     {q['fastest']:.3f}")
    return res


if __name__ == "__main__":
    a, kw = sys.argv, {}
    for name in ("steps", "every", "ramp", "slow"):
        if f"--{name}" in a:
            k = a.index(f"--{name}")
            kw[name] = int(a[k + 1])
            del a[k:k + 2]
    if "--tank" in a:
        k = a.index("--tank")
        kw["tank"] = tuple(int(v) for v in a[k + 1:k + 4])
        del a[k:k + 4]
    main(a[1], float(a[2]), a[3], **kw)
