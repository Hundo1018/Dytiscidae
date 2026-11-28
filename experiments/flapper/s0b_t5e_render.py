"""Perspective views of T5e from the built MuJoCo model (figures/S0b_T5e_3d.png).

    cd experiments/flapper; MUJOCO_GL=osmesa PYTHONPATH=../.. python s0b_t5e_render.py
"""
import sys, math
import numpy as np
sys.path.insert(0, ".")
import mujoco as mj
import s0b_t5e_static as S
mc = S.build()
m, d = mc.m, mc.d
P = S.poses(mc)
print("offscreen", m.vis.global_.offwidth, m.vis.global_.offheight, "ngeom", m.ngeom, "poses", list(P))
m.vis.global_.offwidth, m.vis.global_.offheight = 1400, 1000
m.vis.map.znear = 0.0005
r = mj.Renderer(m, 1000, 1400)
opt = mj.MjvOption()
opt.geomgroup[:] = 1   # the fluid strips sit in group 2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
views = [("raised", 135, -22), ("raised", 90, -5), ("flat", 135, -30), ("flat", 180, -89)]
fig, axs = plt.subplots(2, 2, figsize=(16, 11.5))
for ax, (pose, az, el) in zip(axs.ravel(), views):
    d.qpos[:7] = (-30, 0, 1.0, 1, 0, 0, 0); d.qpos[mc.qad] = P[pose]; mj.mj_forward(m, d)
    cam = mj.MjvCamera(); cam.lookat[:] = d.xpos[mc.hull] + np.array([0.2, 0, 0]); cam.distance = 2.6; cam.azimuth = az; cam.elevation = el
    r.update_scene(d, cam, opt); ax.imshow(r.render()); ax.axis("off"); ax.set_title(f"wings {pose}, camera azimuth {az}, elevation {el}", fontsize=10)
fig.suptitle("S0b T5e (layout A), rendered from the built MuJoCo model (dry mass %.3f kg)" % mc.t5["m_dry"], x=0.01, ha="left")
fig.tight_layout(); fig.savefig("figures/S0b_T5e_3d.png", dpi=80); print("ok")
