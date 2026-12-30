import sys, numpy as np
sys.path.insert(0, sys.argv[1] + "/experiments/field"); sys.path.insert(0, sys.argv[1])
import surf3 as s3
T = s3.rest_tank(defines=tuple(sys.argv[2:]))
g = T.g; out = []
for n in range(40):
    T.step(50)
    v = T.state()[..., 1:4].astype(float); sp = np.sqrt((v ** 2).sum(-1)); k = np.unravel_index(sp.argmax(), sp.shape)[0]
    out.append((T.speed() / (g * 24) ** 0.5, int(k)))
print("speed", " ".join(f"{a:.4f}@{k}" for a, k in out))
