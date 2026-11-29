#!/usr/bin/env python3
"""PX: the wing's rigid motion from PX_ref_hover.json as an OpenFOAM tabulated6DoFMotion table.

Convention of tabulated6DoFMotion (v2412 source, and checked by `toy.py` with moveDynamicMesh):
    x(t) = CofG + T(t) + Q(t) (x0 - CofG),   Q = Rx(a) Ry(b) Rz(c),  angles (a b c) in degrees, spline in time.

Frames.  The json is in the hull frame (x nose, y left, z up).  The CFD runs in a frame that is the hull frame with
its axes renamed cyclically,
    x_cfd = y_hull,  y_cfd = z_hull,  z_cfd = x_hull        (x_cfd = C x_hull),
because the middle Euler angle b is then asin of the lateral (hull y) component of the wing normal's image, which
stays away from +-90 deg through the stroke and the flip; in the hull frame itself the flip passes through the
singularity.  Everything read back from the solver is turned back to the hull frame with C^T.

The mesh is built in the wing-body frame and posed at t = 0:  x_cfd(0) = C (p0 + R0 x_body);
then  CofG = C p0,  T(t) = C (p(t) - p0),  Q(t) = C R(t) R0^T C^T.

The json starts at t = 0.5 ms; the row t = 0 is the rest pose (all hinge angles zero: the json's q at 0.5 ms is
1e-3 rad and the stroke is ramped from rest), R0 = columns (hull y, hull x, -hull z), p0 = (0.325, 0.04, 0).
The json ends at 0.8885 s (four beats are 0.88889 s); the CFD ends there too.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REF = Path(__file__).resolve().parents[1] / "results" / "PX_ref_hover.json"
C = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
R0 = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
P0 = np.array([0.325, 0.04, 0.0])
SHOULDER = P0                    # the fixed point the json's moment is taken about (d.xanchor of the sweep hinge)


def rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def euler_xyz(Q):
    """angles (a, b, c) with Q = Rx(a) Ry(b) Rz(c); arrays over the leading axis, unwrapped"""
    b = np.arcsin(np.clip(Q[:, 0, 2], -1, 1))
    a = np.arctan2(-Q[:, 1, 2], Q[:, 2, 2])
    c = np.arctan2(-Q[:, 0, 1], Q[:, 0, 0])
    return np.unwrap(a), b, np.unwrap(c)


def from_euler(a, b, c):
    return rx(a) @ ry(b) @ rz(c)


def reference(key="inflow_off"):
    d = json.loads(REF.read_text())
    s = {k: np.asarray(v, float) for k, v in d[key].items()}
    return s, d["meta"]


def series():
    """t, p, R in the hull frame with the rest row at t = 0 prepended"""
    s, meta = reference()
    t = np.concatenate([[0.0], s["t"]])
    p = np.concatenate([P0[None], s["p"]])
    R = np.concatenate([R0[None], s["R"]])
    return t, p, R, meta


def table():
    t, p, R, meta = series()
    Q = np.einsum("ij,njk,kl->nil", C, np.einsum("nij,kj->nik", R, R0), C.T)
    T = (p - P0) @ C.T
    a, b, c = euler_xyz(Q)
    ang = np.degrees(np.stack([a, b, c], 1))
    return t, T, ang, Q


def pose0(x_body):
    """mesh-frame (= wing-body frame) points -> CFD frame at t = 0"""
    return (P0 + x_body @ R0.T) @ C.T


def write(path: Path):
    t, T, ang, Q = table()
    rec = np.array([from_euler(*np.radians(r)) for r in ang])
    err = np.abs(rec - Q).max()
    lines = [f"({ti:.6f} (({Ti[0]:.9g} {Ti[1]:.9g} {Ti[2]:.9g}) ({ai[0]:.9g} {ai[1]:.9g} {ai[2]:.9g})))" for ti, Ti, ai in zip(t, T, ang)]
    Path(path).write_text(f"{len(t)}\n(\n" + "\n".join(lines) + "\n)\n")
    return dict(rows=len(t), t_end=float(t[-1]), cofg=(C @ P0).tolist(), euler_reconstruction_error=float(err),
                middle_angle_max_deg=float(np.abs(ang[:, 1]).max()))


def wing_pose(tq):
    """p(t), R(t) in the hull frame at times tq: linear in p, and R by interpolating the Euler angles of the table
    (for post-processing and drawing; the solver splines the same table)"""
    t, T, ang, Q = table()
    tt, p, R, _ = series()
    pq = np.stack([np.interp(tq, tt, p[:, i]) for i in range(3)], 1)
    aq = np.radians(np.stack([np.interp(tq, t, ang[:, i]) for i in range(3)], 1))
    Rq = np.array([C.T @ from_euler(*r) @ C @ R0 for r in aq])
    return pq, Rq


if __name__ == "__main__":
    import sys
    t, T, ang, Q = table()
    rec = np.array([from_euler(*np.radians(r)) for r in ang])
    print("rows", len(t), "t", t[0], t[-1], "| Euler reconstruction error", np.abs(rec - Q).max(),
          "| middle angle range", ang[:, 1].min().round(2), ang[:, 1].max().round(2),
          "| a range", ang[:, 0].min().round(1), ang[:, 0].max().round(1), "| c range", ang[:, 2].min().round(1), ang[:, 2].max().round(1),
          "| max step in angles (deg)", np.abs(np.diff(ang, axis=0)).max().round(3), "| T range (m)", np.ptp(T, axis=0).round(4))
    # in the hull frame the same decomposition would be singular:
    s, _ = reference()
    Qh = np.einsum("nij,kj->nik", s["R"], R0)
    print("middle angle if decomposed in the hull frame: max |b| =", np.degrees(np.abs(np.arcsin(np.clip(Qh[:, 0, 2], -1, 1))).max()).round(2))
    if len(sys.argv) > 1:
        print(write(Path(sys.argv[1])))
