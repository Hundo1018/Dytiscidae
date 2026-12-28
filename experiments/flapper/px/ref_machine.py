#!/usr/bin/env python3
"""PX: what the json does not carry, read from the machine px_export.py ran (no stepping): where the reference moment
is taken (d.xanchor[1]) and the fore-left wing's strips in its body frame (position, span, chord, camber, n = s x c).

    PYTHONPATH=. .venv/bin/python experiments/flapper/px/ref_machine.py
"""
import os, sys
from pathlib import Path
os.environ.setdefault("MUJOCO_GL", "disable")
import numpy as np
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import mujoco
import s0b_t5e_probe as PR

mc = PR._make("air", 0.0, "x4", 1e-4, z=30.0, x=-30.0, g=None, mod="s0b_t5e_machine")
m, d, s = mc.m, mc.d, mc.env.solver
mujoco.mj_forward(m, d)
hull = d.xpos[mc.hull]
print("body 2:", mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, 2), " xpos - hull", (d.xpos[2] - hull).round(5))
for j in range(m.njnt):
    if m.jnt_bodyid[j] in (1, 2) or j < 6:
        print(" joint", j, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j), "type", m.jnt_type[j], "body", m.jnt_bodyid[j],
              "anchor - hull", (d.xanchor[j] - hull).round(5), "axis", d.xaxis[j].round(4), "pos(local)", m.jnt_pos[j].round(5))
p = s.panels
sel = np.asarray(p.body_id) == 2
print("strips on body 2:", int(sel.sum()))
for name in ("pos_local", "span_local", "chord_local", "chord", "dr", "camber", "pitch_axis", "aspect_ratio"):
    v = np.asarray(getattr(p, name))[sel]
    print(f" {name}: first {np.round(v[0], 5)} last {np.round(v[-1], 5)}")
n = np.cross(np.asarray(p.span_local)[sel], np.asarray(p.chord_local)[sel])
print(" n = s x c (body frame):", n[0].round(4))
for a in ("stall_law", "inflow", "unsteady"):
    print(" solver", a, getattr(s, a, None))
