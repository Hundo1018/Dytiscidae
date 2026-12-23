"""F3D on a rented GPU: the sphere at four diameters (is the excess drag the smear at the surface?), and the coupled loop's speed.

Run where `f3d.py` lies beside it; writes `f3d_modal.json` to the folder given as the first argument.
"""
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import f3d

out_dir = Path(sys.argv[1])
out_dir.mkdir(parents=True, exist_ok=True)
out = dict(gpu=torch.cuda.get_device_name(0), mem_gb=torch.cuda.get_device_properties(0).total_memory / 2 ** 30, t0=time.time())


def save():
    (out_dir / "f3d_modal.json").write_text(json.dumps(out, indent=1))


t = time.time()
f3d.bench(D=8, grid=(64, 40, 40), steps=20)                     # compiles the fluid kernel
out["compile_fluid_s"] = time.time() - t
for D, grid, steps in ((12, (120, 72, 72), 5000), (16, (160, 96, 96), 6000), (24, (240, 144, 144), 9000), (32, (320, 192, 192), 12000)):
    out[f"sphere_D{D}"] = f3d.bench(D=D, grid=grid, steps=steps)
    save()
t = time.time()
out["selftest"] = f3d.selftest()
out["compile_body_s"] = time.time() - t
save()
for b in (1, 4, 8, 16):
    try:
        s, a, p, fb = f3d.hand_made(1)
        rep = lambda x: x.repeat(b, 0)
        f3d.T0 = 300
        t = time.time()
        r = f3d.simulate(rep(s), rep(a), rep(p), rep(fb), periods=2, last=1)
        dt = time.time() - t
        f3d.T0 = 1200
        out[f"coupled_B{b}"] = dict(ms_per_step=dt / 600 * 1e3, mlups=r["cells_steps"] / dt / 1e6, s_per_body_20_periods=dt / 600 * 24000 / b,
                                    gpu_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
    except Exception as e:                                       # out of memory at the larger batches is a result
        out[f"coupled_B{b}"] = dict(error=repr(e)[:200])
    save()
out["wall_s"] = time.time() - out["t0"]
save()
print(json.dumps(out, indent=1))
