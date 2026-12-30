"""Balls of water let fall in a box: the acceleration of their centre of mass over g.  python3 fall.py REPO DEFINE..."""
import sys, json, numpy as np
sys.path.insert(0, sys.argv[1] + "/experiments/field"); sys.path.insert(0, sys.argv[1])
import surf3 as s3
defs = tuple(sys.argv[2:])
out = {}
for R in (2, 3, 5, 8):
    N, NZ = 2 * R + 8, 2 * R + 40
    N += -N % 8; NZ += -NZ % 4
    z, y, x = np.mgrid[:NZ, :N, :N] + 0.5
    c = (N / 2, N / 2, NZ - R - 4)
    d = R - np.sqrt((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2)
    g = 1e-4
    T = s3.Tank(np.clip(d + 0.5, 0, 1), g, 0.005, kind="open", defines=defs)
    zs, ts = [], []
    for n in range(12):
        m = T.field("m") if hasattr(T, "field") else None
        m = np.asarray(m, float)
        zs.append(float((m * z).sum() / m.sum())); ts.append(T.t)
        T.step(40)
    a = np.polyfit(np.array(ts, float), zs, 2)[0] * 2
    out[R] = round(-a / g, 3)
    print(R, out[R], "mass", round(float(m.sum()), 2), flush=True)
print(json.dumps(out))
