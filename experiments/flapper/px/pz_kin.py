#!/usr/bin/env python3
"""PZ: PY's commanded kinematics (PREREG_PY amendment 3, base closure) exported for the OpenFOAM case writer.

    PYTHONPATH=. .venv/bin/python experiments/flapper/px/pz_kin.py <PY scratch dir>

The scratch dir holds the rasters PY's ``curve3`` reads for the unclipped end (``img/fig*.png``, ``hi/p-*.png``).
For each of G-hi, G-mid, G-eff this calls ``py_rig.curve3`` (reading A, PCHIP closure, 0.01 T slope windows, no
shift: the base variant of amendment 3) and writes ``px/pz_kin_<case>.json`` with the Hermite nodes (t/T, alpha deg,
d alpha / d(t/T) deg), so the case writer (pixi env, no scipy) evaluates the same interpolant with numpy.  The export
is checked here against scipy's own evaluation (value and slope) on a dense grid.

Stroke, as ``py_rig.run_g3``: phi(t) = -(Phi/2) cos(2 pi f t), Phi = pi; first half-stroke gamma = alpha - 90 deg,
second half gamma = 90 deg - alpha(t/T - 0.5); stroke about the vertical z, pitch about the span x through the
origin, pitch axis at the quarter chord (leading edge up at gamma = 0).  Geometry R0 0.033 m, R 0.107 m, c 0.034 m,
f 0.25 Hz; U = 2 Phi f R2 (amendment (a)); Re = U c / 1.00e-6 (the paper's nu).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import py_rig as PY  # noqa: E402


def hermite(X, Y, D, t, deriv=0):
    """the cubic Hermite through (X, Y) with slopes D, evaluated at t (numpy only; the case writer has a copy)"""
    X, Y, D = map(np.asarray, (X, Y, D))
    t = np.asarray(t, float)
    i = np.clip(np.searchsorted(X, t, side="right") - 1, 0, len(X) - 2)
    h = X[i + 1] - X[i]
    s = (t - X[i]) / h
    y0, y1, d0, d1 = Y[i], Y[i + 1], D[i] * h, D[i + 1] * h
    if deriv == 0:
        return ((2 * s ** 3 - 3 * s ** 2 + 1) * y0 + (s ** 3 - 2 * s ** 2 + s) * d0
                + (-2 * s ** 3 + 3 * s ** 2) * y1 + (s ** 3 - s ** 2) * d1)
    return ((6 * s ** 2 - 6 * s) * y0 + (3 * s ** 2 - 4 * s + 1) * d0 + (-6 * s ** 2 + 6 * s) * y1
            + (3 * s ** 2 - 2 * s) * d1) / h


def main(scratch):
    G = PY.G
    R0, R, c = PY.R0_A2, G["R"], G["c"]
    R2 = math.sqrt(((R0 + R) ** 3 - R0 ** 3) / (3 * R))
    U = 2 * G["stroke_pp"] * G["f"] * R2
    for case in ("G-hi", "G-mid", "G-eff"):
        f, info, vis = PY.curve3(case, scratch=scratch)
        # CubicHermiteSpline keeps breakpoints in f.x and the polynomial in f.c; rebuild nodes from them
        X = np.asarray(f.x, float)
        Y = f(X)
        D = f.derivative()(X)
        g = np.linspace(0.0, 0.5, 200001)
        ev = np.abs(hermite(X, Y, D, g) - f(g)).max()
        ed = np.abs(hermite(X, Y, D, g, 1) - f.derivative()(g)).max()
        out = dict(case=case, source="py_rig.curve3(case, rd='A', kind='pchip', win=0.01, snap_dev=0, shift=0) "
                                     "(PREREG_PY amendment 3, base closure)",
                   X=X.tolist(), Y=Y.tolist(), D=D.tolist(), info=info, export_err_deg=float(ev), export_err_rate=float(ed),
                   R0=R0, R=R, c=c, f=G["f"], stroke_pp=G["stroke_pp"], R2=R2, U=U, nu_paper=G["nu_paper"],
                   re=U * c / G["nu_paper"], cl_measured_stated=PY.CASES[case][3], pitch_axis_from_le=0.25)
        (HERE / f"pz_kin_{case}.json").write_text(json.dumps(out))
        print(case, "nodes", len(X), "t_c", info["t_c"], "alpha0", info["alpha0"], "end", info["end"],
              "export err", f"{ev:.1e} deg, {ed:.1e} deg/T", "Re", round(U * c / G["nu_paper"], 1))


if __name__ == "__main__":
    main(sys.argv[1])
