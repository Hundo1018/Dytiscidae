"""A film of a machine on the floor (`trial3.landed`), from what it kept (``looks``): its sheets' points, seen from the side and from
ahead, in panels side by side, one run each, with the floor.  The body is not drawn (only its sheets are kept at every look); its middle
is the cross.

    python experiments/field/draw_land.py OUT.mp4 LOOKS.npz [runs=still,beat@-0.75,beat@-0.25,left@-0.25]
"""
from __future__ import annotations

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                  # noqa: E402
from matplotlib.animation import FFMpegWriter                       # noqa: E402


def film(path, looks, runs, fps=12):
    K = np.load(looks)
    dx, dt, _ = K["units"]
    T = float(K["period"][0])
    runs = [r for r in runs if f"{r}_shape" in K.files]
    n = min(len(K[f"{r}_steps"]) for r in runs)
    fig, ax = plt.subplots(2, len(runs), figsize=(4.0 * len(runs), 6.4), squeeze=False)
    pts = {}
    for j, r in enumerate(runs):
        S, g = K[f"{r}_shape"], K[f"{r}_gone"]
        used = np.abs(S).sum(2, keepdims=True) > 0                  # (a sheet's points past its own count are kept as nought)
        world = np.where(used, S + g[:, None, 3:6, None] * np.array([1.0, 1.0, 0.0])[None, None, :, None], np.nan)      # (the box goes along the floor with the body)
        pts[r] = world
        lo, hi = np.nanmin(world[:n], (0, 1, 3)), np.nanmax(world[:n], (0, 1, 3))
        mid, half = 0.5 * (lo + hi), 0.55 * float((hi - lo).max())
        for i, (a, b, name) in enumerate(((0, 2, "from the side (x ahead, z up)"), (1, 2, "from ahead (y across, z up)"))):
            A = ax[i, j]
            A.axhspan(-half * 3, 0.0, color="0.85", zorder=0)
            A.set_xlim(mid[a] - half, mid[a] + half); A.set_ylim(-0.1 * half, 2 * half)
            A.set_aspect("equal"); A.set_xticks([]); A.set_yticks([])
            A.set_title(f"{r}: {name}" if i == 0 else name, fontsize=9, loc="left")
    dots = [[ax[i, j].plot([], [], ".", ms=2.5, color="#1f5fa8")[0] for j in range(len(runs))] for i in range(2)]
    mids = [[ax[i, j].plot([], [], "x", ms=6, color="#b03a2e")[0] for j in range(len(runs))] for i in range(2)]
    stamp = fig.text(0.01, 0.01, "", fontsize=9)
    W = FFMpegWriter(fps=fps)
    with W.saving(fig, path, dpi=110):
        for k in range(n):
            for j, r in enumerate(runs):
                P = pts[r][k]
                xyz = P.transpose(1, 0, 2).reshape(3, -1)
                keep = np.isfinite(xyz).all(0)
                for i, (a, b) in enumerate(((0, 2), (1, 2))):
                    dots[i][j].set_data(xyz[a, keep], xyz[b, keep])
                    mids[i][j].set_data([np.median(xyz[a, keep])], [np.median(xyz[b, keep])])
            t = (K[f"{runs[0]}_steps"][k] - K[f"{runs[0]}_steps"][0]) / T
            stamp.set_text(f"{t:.2f} beats after the drives woke · 12 cells a wing length · grey: the floor")
            W.grab_frame()
    plt.close(fig)


if __name__ == "__main__":
    kw = dict(a.split("=", 1) for a in sys.argv[3:])
    film(sys.argv[1], sys.argv[2], kw.get("runs", "still,beat@-0.75,beat@-0.25,left@-0.25").split(","))
