import sys, os, math, numpy as np
os.environ["SURF3_DEFINES"] = " ".join(sys.argv[2:])
sys.path.insert(0, sys.argv[1] + "/experiments/field"); sys.path.insert(0, sys.argv[1])
import surf3 as s3
half, depth, N, ratio = (8.0, 8.0, 5.0), 16, 32, 0.8
g = 0.05 ** 2 / depth; k = np.arange(N)[:, None, None] + np.zeros((1, N, N))
T = s3.Tank(depth - k, g, 0.01, depth=depth - (k + 0.5))
T.add_body(s3.ELLIPSOID, ((N - 1) / 2, (N - 1) / 2, depth - 0.5), half, mass=ratio * 4.0 / 3.0 * math.pi * half[0] * half[1] * half[2])
for t in range(700):
    T.step()
    s = T.state(); r = s[..., 0]; kd = T.field("kind")
    wet = (kd & 3) > 0
    big = np.abs(np.where(wet, r, 0))
    if t % 50 == 49 or big.max() > 0.05 or not np.isfinite(big).all():
        i = np.unravel_index(np.nanargmax(big), big.shape)
        print(T.t, "max |rho-1|", round(float(big[i]), 4), "at", tuple(int(a) for a in i), "kind", int(kd[i]), "fill", round(float(T.fill()[i]), 3), "body z", round(float(T.place()[0][2]), 3), "w", round(float(T.place()[1][2]), 5), "neighbour kinds", sorted(set(kd[max(i[0]-1,0):i[0]+2, i[1]-1:i[1]+2, i[2]-1:i[2]+2].ravel().tolist())))
        if big.max() > 0.05 or not np.isfinite(big).all(): break
