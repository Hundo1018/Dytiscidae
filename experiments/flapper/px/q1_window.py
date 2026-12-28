"""Q1 by sweep angle (PREREG_PX_cfd.md, amendment of 2026-11-29): mean CL, CD and resultant over a window of the first
sweep, against the robofly fits.  `python q1_window.py [lo hi] <hist.npz:alpha> ...`; default window 60-180 deg."""
import math
import sys

import numpy as np


def fit(a):
    return 0.225 + 1.58 * math.sin(math.radians(2.13 * a - 7.2)), 1.92 - 1.55 * math.cos(math.radians(2.04 * a - 9.82))


def row(path, a, lo, hi):
    d = np.load(path)
    th = np.degrees(d["theta"] - d["theta"][0])               # stored in radians
    k = (th >= lo) & (th < hi)
    cl, cd = float(d["C_vertical"][k].mean()), float(abs(d["C_horizontal"][k].mean()))
    fl, fd = fit(a)
    r, fr = math.hypot(cl, cd), math.hypot(fl, fd)
    return dict(path=path, alpha=a, theta_max=float(th.max()), n=int(k.sum()), CL=cl, CD=cd, R=r, dCL=cl / fl - 1, dCD=cd / fd - 1, dR=r / fr - 1,
                angle=math.degrees(math.atan2(cl, cd)), fit_angle=math.degrees(math.atan2(fl, fd)))


if __name__ == "__main__":
    a = sys.argv[1:]
    lo, hi = (float(a.pop(0)), float(a.pop(0))) if a and ":" not in a[0] else (60.0, 180.0)
    for s in a:
        p, al = s.rsplit(":", 1)
        r = row(p, float(al), lo, hi)
        print(f"{p:22s} {al:>3s} deg, {lo:.0f}-{hi:.0f} deg of sweep ({r['n']} samples, run reaches {r['theta_max']:.0f}): CL {r['CL']:.3f} ({100 * r['dCL']:+.1f} %)"
              f"  CD {r['CD']:.3f} ({100 * r['dCD']:+.1f} %)  resultant {r['R']:.3f} ({100 * r['dR']:+.1f} %)  lift/drag angle {r['angle']:.1f} (fit {r['fit_angle']:.1f}, plate normal {90 - float(al):.1f})")
