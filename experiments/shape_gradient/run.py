"""What does a shape earn in this project's fluid model?

    PYTHONPATH=. MUJOCO_GL=disable python experiments/shape_gradient/run.py

A search can only evolve a good outline if a better outline scores better.  Bodies of one volume and one length are
towed nose first through still air by the solver itself (`FluidSolver.apply`), as is one wing at several thicknesses
and cambers.  The reference column is Hoerner's: a faired body from his fineness formula, a blunt cylinder at 0.87 of
its frontal area (a textbook value, not a measurement of ours).
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from dytiscidae.core.sdf import body_panels, sample_body
from dytiscidae.physics.fluid import BLUFF, WING, FluidSolver, PanelSet, skin_friction_cd
from dytiscidae.physics.medium import MediumField

LENGTH, VOLUME, U, CD_HULL = 0.8, 0.012, 8.0, 0.20       # m, m3, m/s, `phenotype.build_panels`' figure for a hull
RHO, MU = 1.225, 1.81e-5


class Outline:
    """Stands in for a body CPPN: solid where the radius is inside ``r(x)``, x from -1 (tail) to 1 (nose)."""

    def __init__(self, r):
        self.r = r

    def query(self, x, y, z, r, d, bias):
        return dict(solid=self.r(x) - r + 1e-9, shell=np.zeros_like(r))


SHAPES = {
    "blunt cylinder": lambda x: np.ones_like(x),
    "ellipsoid": lambda x: np.sqrt(np.maximum(1 - x * x, 0)),
    "teardrop, blunt end first": lambda x: np.where(x > 0.3, np.sqrt(np.maximum(1 - ((x - 0.3) / 0.7) ** 2, 0)), np.cos((0.3 - x) / 1.3 * math.pi / 2) ** 0.75),
    "teardrop, fine end first": lambda x: SHAPES["teardrop, blunt end first"](-x),
    "cone, point first": lambda x: (1 - x) / 2,
}


def tow(panels, v=(-U, 0.0, 0.0)):
    """Force on a body held at 50 m height and moving at ``v``; returns (Fx, Fz)."""
    m = mujoco.MjModel.from_xml_string('<mujoco><option gravity="0 0 0"/><worldbody><body name="b" pos="0 0 50"><freejoint/>'
                                       '<geom type="sphere" size="0.05" mass="1"/></body></worldbody></mujoco>')
    d = mujoco.MjData(m)
    s = FluidSolver(m, panels, MediumField())
    d.qvel[:3] = v
    mujoco.mj_forward(m, d)
    for t in (0.0, 1.0, 2.0):                             # the added-mass difference needs a primed, steady past
        d.xfrc_applied[:] = 0.0
        s.apply(d, t)
    return d.xfrc_applied[1, 0], d.xfrc_applied[1, 2]


def body_set(field, n_max):
    c = body_panels(field, cd=CD_HULL, n_max=n_max)
    k, ext = len(c), np.array([q["ext"] for q in c])
    vol = np.array([q["volume"] for q in c])
    return PanelSet(body_id=np.ones(k, int), pos_local=np.array([q["pos"] for q in c]), span_local=np.tile([1.0, 0, 0], (k, 1)),
                    chord_local=np.tile([0, -1.0, 0], (k, 1)), chord=ext[:, 1], dr=ext[:, 0], volume=vol, half_height=np.array([q["half_height"] for q in c]),
                    kind=np.full(k, BLUFF), aspect_ratio=np.ones(k), cd_bluff=np.full(k, CD_HULL), pitch_axis=np.full(k, 0.5), ext_local=ext)


def reference(name, r_max, r):
    front = math.pi * r_max**2
    if name == "blunt cylinder":
        return 0.87 * front
    x = np.linspace(-1, 1, 2001)
    wet = np.trapezoid(2 * math.pi * r_max * r(x), x) * LENGTH / 2
    f = 2 * r_max / LENGTH                                # Hoerner, streamline bodies: friction, over-speed, pressure
    return float(skin_friction_cd(np.array([RHO * U * LENGTH / MU]))[0]) * wet * (1 + 1.5 * f**1.5 + 7 * f**3)


def bodies():
    q = 0.5 * RHO * U * U
    print(f"Bodies of {VOLUME * 1e3:.0f} L and {LENGTH} m towed nose first at {U} m/s; drag area in cm2\n")
    print("| shape | radius (m) | solver, 1 slice | 3 slices | 6 slices (used) | reference |\n|---|---|---|---|---|---|")
    for name, r in SHAPES.items():
        x = np.linspace(-1, 1, 4001)
        r_max = math.sqrt(VOLUME / (math.pi * np.trapezoid(r(x) ** 2, x) * LENGTH / 2))
        fld = sample_body(Outline(r), length=LENGTH, radius=r_max, resolution=41)
        got = [1e4 * abs(tow(body_set(fld, n), (U, 0, 0))[0]) / q for n in (1, 3, 6)]
        ref = f"{1e4 * reference(name, r_max, r):.0f}" if name != "teardrop, fine end first" and name != "cone, point first" else "-"
        print(f"| {name} | {r_max:.3f} | " + " | ".join(f"{g:.0f}" for g in got) + f" | {ref} |")


def wings():
    print("\nOne wing, 0.8 m x 0.2 m, 4 deg, 8 m/s\n\n| thickness | camber | lift (N) | drag (N) |\n|---|---|---|---|")
    k, c, b, a = 10, 0.2, 0.8, math.radians(4)
    for th, cam in ((0.04, 0.0), (0.09, 0.0), (0.14, 0.0), (0.04, 0.04), (0.14, 0.04), (0.04, 0.09)):
        dr = np.full(k, b / k)
        y = (np.arange(k) + 0.5) * b / k - b / 2
        p = PanelSet(body_id=np.ones(k, int), pos_local=np.stack([np.zeros(k), y, np.zeros(k)], 1), span_local=np.tile([0, 1.0, 0], (k, 1)),
                     chord_local=np.tile([-math.cos(a), 0, -math.sin(a)], (k, 1)), chord=np.full(k, c), dr=dr, volume=0.785 * th * c * c * dr,
                     half_height=np.maximum(0.5 * th * c, 2e-3) * np.ones(k), kind=np.full(k, WING), aspect_ratio=np.full(k, b / c),
                     cd_bluff=np.zeros(k), camber=np.full(k, cam))
        fx, fz = tow(p, (U, 0, 0))
        print(f"| {th:.2f} | {cam:.2f} | {fz:.4f} | {-fx:.4f} |")


if __name__ == "__main__":
    bodies()
    wings()
