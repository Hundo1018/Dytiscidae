"""The coarse standing wave's swing over time.  python3 wave.py REPO L DEFINE..."""
import sys, math, numpy as np
sys.path.insert(0, sys.argv[1] + "/experiments/field"); sys.path.insert(0, sys.argv[1])
import surf3 as s3
L = int(sys.argv[2]); defs = tuple(sys.argv[3:])
h = L // 2; g = 0.05 ** 2 / h; NX, NY, NZ = L, 8, h + L // 4; kx = math.pi / L
period = 2 * math.pi / math.sqrt(g * kx * math.tanh(kx * h))
zz, yy, xx = np.meshgrid(np.arange(NZ), np.arange(NY), np.arange(NX), indexing="ij")
shape = np.cos(kx * (xx + 0.5)); eta = h + 0.04 * h * shape
T = s3.Tank(eta - zz, g, 0.005, kind="periodic-y", depth=eta - (zz + 0.5), defines=defs)
c = shape[0] * (2.0 / (NX * NY)); q = []
for t in range(int(3 * period)):
    T.step(); q.append(float((T.fill().sum(0) * c).sum()))
q = np.array(q); r, n = s3._crossings(q, period)
print(" ".join(defs) or "now", "ratio", round(r, 4), "crossings", n)
w = int(period / 24) | 1; sm = np.convolve(q, np.ones(w) / w, "same"); res = (q - sm)[w:-w]
print("jitter: rms", round(float(res.std()), 5), "max", round(float(np.abs(res).max()), 5), "of a swing", round(float(np.abs(q).max()), 3))
i = int(np.argmin(np.abs(q[int(period / 8): int(period / 2)]))) + int(period / 8)
print("about the first crossing, every step:", np.round(q[i - 12: i + 12], 4))
