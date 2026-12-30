"""A tank at rest with its surface anywhere in a node.  python3 prof2.py REPO H DEFINE...: speed over sqrt(gH) every 1000 steps, the top fills, and how far each row's density says it stands from its true depth."""
import sys, numpy as np
sys.path.insert(0, sys.argv[1] + "/experiments/field"); sys.path.insert(0, sys.argv[1])
import surf3 as s3
H = float(sys.argv[2])
T = s3.rest_tank(H=H, defines=tuple(sys.argv[3:]))
g = T.g; sp = []
for n in range(8):
    T.step(1000); sp.append(T.speed() / (g * H) ** 0.5)
NX, NY, NZ = T.N
rho = 1.0 + T.state()[:, NY // 2, NX // 2, 0].astype(float); e = T.fill()[:, NY // 2, NX // 2]
says = np.log(rho[14:23]) / (3 * g); true = e.sum() - (np.arange(14, 23) + 0.5)
print(H, " ".join(sys.argv[3:]) or "now", "| speed", " ".join(f"{v:.4f}" for v in sp), "| fill", np.round(e[22:26], 3), "| says-true", np.round(says - true, 3)[[0, 4, 8]], flush=True)
