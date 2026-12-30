import sys, numpy as np
sys.path.insert(0, sys.argv[1] + "/experiments/field"); sys.path.insert(0, sys.argv[1])
import surf3 as s3
T = s3.rest_tank(H=24.0, defines=tuple(sys.argv[2:])); g = T.g; NX, NY, NZ = T.N
prev = T.field("kind").copy(); flips = 0
for n in range(600):
    T.step(1)
    k = T.field("kind"); ch = k != prev; flips += int(ch.sum())
    if ch.any() and flips <= 40 + int(ch.sum()):
        e = T.fill(); z = np.where(ch)[0]
        print("step", T.t, "changed", int(ch.sum()), "rows", sorted(set(z.tolist())), "fill23 min/max", round(float(e[23].min()), 5), round(float(e[23].max()), 5), "kinds row23", sorted(set(k[23].ravel().tolist())), "row24", sorted(set(k[24].ravel().tolist())), "speed", round(T.speed() / (g * 24) ** .5, 4))
    prev = k.copy()
print("flips in 600 steps", flips, "speed", round(T.speed() / (g * 24) ** .5, 4))
