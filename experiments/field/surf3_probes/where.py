import sys, numpy as np
sys.path.insert(0, sys.argv[1] + "/experiments/field"); sys.path.insert(0, sys.argv[1])
import surf3 as s3
H = float(sys.argv[2]); T = s3.rest_tank(H=H, defines=tuple(sys.argv[3:])); g = T.g
T.step(4000)
s = T.state().astype(float); NX, NY, NZ = T.N
u = s[..., 1:4] / g
sp = np.sqrt((u ** 2).sum(-1)); k = np.unravel_index(sp.argmax(), sp.shape)
print("max at (z,y,x)", k, "u/g there", np.round(u[k], 3))
print("column u_z/g rows 20..25:", np.round(u[20:26, NY // 2, NX // 2, 2], 3), " at wall x=0:", np.round(u[20:26, NY // 2, 0, 2], 3))
print("u_x/g row 24 along x:", np.round(u[24, NY // 2, :, 0], 2))
print("rho-1 over 3g rows 20..25:", np.round(s[20:26, NY // 2, NX // 2, 0] / (3 * g), 3))
