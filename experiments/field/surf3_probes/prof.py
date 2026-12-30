import sys, numpy as np
sys.path.insert(0, sys.argv[1] + "/experiments/field"); sys.path.insert(0, sys.argv[1])
import surf3 as s3
T = s3.rest_tank(defines=tuple(sys.argv[2:]))
g = T.g; sp = []
for n in range(16):
    T.step(500); sp.append(T.speed() / (g * 24) ** 0.5)
NX, NY, NZ = T.N
rho = 1.0 + T.state()[:, NY // 2, NX // 2, 0].astype(float); e = T.fill()[:, NY // 2, NX // 2]
print("speed", " ".join(f"{v:.4f}" for v in sp))
print("fill top", np.round(e[20:26], 4))
# depth each row says it stands at, from its density: ln(rho)/(3g), against its true depth under the surface sum(e)
says = np.log(rho[14:24]) / (3 * g); true = e.sum() - (np.arange(14, 24) + 0.5)
print("says-true", np.round(says - true, 3))
