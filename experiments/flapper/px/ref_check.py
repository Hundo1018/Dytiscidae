#!/usr/bin/env python3
"""PX: the reference json read back (no CFD).  Reprints the PREREG's strip-solver figures with the
window used everywhere in px/ (the last two of four beats: T = 1/f, t in (2T, 4T]), and checks the
frame conventions: p fixed?, P == -(F.v_p + M.w)?, sign of the force along the strip normal.

    .venv/bin/python experiments/flapper/px/ref_check.py
"""
import json
from pathlib import Path
import numpy as np

REF = Path(__file__).resolve().parents[1] / "results" / "PX_ref_hover.json"


def load(key="inflow_off"):
    d = json.loads(REF.read_text())
    s = {k: np.asarray(v, float) for k, v in d[key].items()}
    return s, d["meta"]


def omega_from_R(t, R):
    """angular velocity (hull frame) from R(t) by central differences of R R^T"""
    Rd = np.gradient(R, t, axis=0)
    W = np.einsum("nij,nkj->nik", Rd, R)
    return np.stack([W[:, 2, 1], W[:, 0, 2], W[:, 1, 0]], 1)


def main():
    for key in ("inflow_off", "inflow_on"):
        s, meta = load(key)
        t = s["t"]; T = 1.0 / meta["f"]
        m = (t > 2 * T + 1e-9) & (t <= 4 * T + 1e-9)
        w = omega_from_R(t, s["R"])
        vp = np.gradient(s["p"], t, axis=0)
        Pid = -(np.einsum("ni,ni->n", s["F"], vp) + np.einsum("ni,ni->n", s["M"], w))
        print(f"{key}: window t {t[m][0]:.4f}..{t[m][-1]:.4f} ({m.sum()} samples), mean F {s['F'][m].mean(0).round(3)}, "
              f"mean P {s['P'][m].mean():.2f} W, peak |M| {np.linalg.norm(s['M'][m], axis=1).max():.2f} N m")
        print(f"   p moves by {np.ptp(s['p'], axis=0).max():.2e} m; mean -(F.v+M.w) {Pid[m].mean():.2f} W, "
              f"mean +(M.w) {-Pid[m].mean():.2f}; rms(P - Pid)/rms(P) {np.sqrt(np.mean((s['P'][m]-Pid[m])**2))/np.sqrt(np.mean(s['P'][m]**2)):.3f}")
    s, meta = load("inflow_off")
    t, R = s["t"], s["R"]
    T = 1 / meta["f"]
    Fb = np.einsum("nji,nj->ni", R, s["F"])          # force in wing-body axes
    w = omega_from_R(t, R)
    wb = np.einsum("nji,nj->ni", R, w)
    r = 0.385                                        # mid-span station along body x
    vb = np.cross(wb, np.array([r, meta["wing"]["midchord_body_y"], 0.0]))
    print("p(0) =", s["p"][0].round(4), " R(first) =", R[0].round(3).tolist(), " q(first) =", s["q"][0].round(4))
    print("phase  body-frame mid-span velocity (vy, vz)   force in body axes (Fy, Fz)    hull Fz")
    for ph in np.arange(3.0, 4.0, 0.125):
        i = np.argmin(abs(t - ph * T))
        print(f" {ph:5.3f}   vy {vb[i,1]:7.2f} vz {vb[i,2]:7.2f}      Fby {Fb[i,1]:7.2f} Fbz {Fb[i,2]:7.2f}     {s['F'][i,2]:7.2f}")
    m = (t > 2 * T + 1e-9)
    print("fraction of window with body Fz > 0:", float(np.mean(Fb[m, 2] > 0)).__round__(3),
          " mean body Fz", Fb[m, 2].mean().round(3), " q ranges", s["q"].min(0).round(3), s["q"].max(0).round(3))


if __name__ == "__main__":
    main()
