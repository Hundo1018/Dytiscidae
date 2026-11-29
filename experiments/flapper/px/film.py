#!/usr/bin/env python3
"""PX: the hover's cut planes -> an mp4 (matplotlib frames, imageio).

    .venv/bin/python experiments/flapper/px/film.py [case id = hover_L0] [out.mp4]

Left: the chordwise section at mid-span (a body-fixed layer of mesh faces, x_body = 0.385 m), seen along the span
(root -> tip, into the page), drawn in axes that travel with the section but keep "up" up: vertical = hull z projected into
the section plane.  Colour: vorticity along the span.  Right: the horizontal plane at hull z = 0.195 m seen from
above (nose up, the machine's left to the left), colour: vorticity magnitude.  Black: the wing where each plane
cuts it; grey on the right: the wing's planform projected onto the plane.  Both from the solver's `surfaces`
function object (raw format), sampled every 5 ms through the last beat.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
import imageio.v2 as imageio

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import motion as MO  # noqa: E402

ROOT = Path("/home/hundo/Projects/Dytiscidae/.cfd/cases/PX")
FIG = HERE.parent / "figures"
XMID = 0.385


def arc(plate, y):
    c = plate["y1"] - plate["y0"]
    h = plate["camber"] * c
    if h == 0:
        return np.zeros_like(y)
    Rc = (c * c / 4 + h * h) / (2 * h)
    yc = y - 0.5 * (plate["y0"] + plate["y1"])
    return plate["camber_dir"] * (np.sqrt(Rc * Rc - yc * yc) - (Rc - h))


def load(f):
    a = np.loadtxt(f, comments="#", ndmin=2)
    return a[:, :3] @ MO.C, a[:, 3:6] @ MO.C            # positions and vorticity in the hull frame


def tri(x, y, maxedge):
    T = Triangulation(x, y)
    t = T.triangles
    e = np.stack([np.hypot(x[t[:, i]] - x[t[:, j]], y[t[:, i]] - y[t[:, j]]) for i, j in ((0, 1), (1, 2), (2, 0))], 1).max(1)
    T.set_mask(e > maxedge)
    return T


def main(cid="hover_L0", out=None, zplane=None):
    case = ROOT / cid
    meta = json.loads((case / "px_meta.json").read_text())
    plate = meta["plate"]
    dirs = sorted((d for d in (case / "postProcessing" / "cuts").iterdir()), key=lambda d: float(d.name))
    times = np.array([float(d.name) for d in dirs])
    p, R = MO.wing_pose(times)
    T = 1 / 4.5
    yb = np.linspace(plate["y0"], plate["y1"], 60)
    zb = arc(plate, yb)
    half = plate["thick"] / 2
    frames = []
    for d, t, pi, Ri in zip(dirs, times, p, R):
        xs, ws = load(d / "vorticity_section.raw")
        xl, wl = load(d / "vorticity_level.raw")
        if zplane is None:
            zplane = float(np.median(xl[:, 2]))
        n = Ri[:, 0]
        up = np.array([0, 0, 1.0]) - n[2] * n
        up /= np.linalg.norm(up)
        eh = np.cross(up, n)                              # with the view along +n (root -> tip): right-handed (eh, up, -n)... see axes label
        c0 = pi + Ri @ np.array([XMID, 0.5 * (plate["y0"] + plate["y1"]), 0.0])
        dsec = xs - c0
        a, b = dsec @ eh, dsec @ up
        wn = ws @ n
        keep = (np.abs(a) < 0.62) & (np.abs(b) < 0.62)
        frames.append(dict(t=t, a=a[keep], b=b[keep], wn=wn[keep], xl=xl, wm=np.linalg.norm(wl, axis=1), eh=eh, up=up, c0=c0, p=pi, R=Ri))
    lim_s = float(np.percentile(np.concatenate([np.abs(f["wn"]) for f in frames]), 98.5))
    lim_l = float(np.percentile(np.concatenate([f["wm"] for f in frames]), 98.5))
    out = Path(out) if out else FIG / "PX_hover_vorticity.mp4"
    wr = imageio.get_writer(out, fps=10, codec="libx264", quality=7, macro_block_size=8)
    for f in frames:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 6.4), dpi=100)
        T1 = tri(f["a"], f["b"], 0.15)
        m1 = ax1.tripcolor(T1, f["wn"], cmap="RdBu_r", vmin=-lim_s, vmax=lim_s, shading="gouraud")
        Ri, pi = f["R"], f["p"]
        for sgn in (-1, 1):
            pts = pi + np.stack([np.full_like(yb, XMID), yb, zb + sgn * half], 1) @ Ri.T - f["c0"]
            ax1.plot(pts @ f["eh"], pts @ f["up"], "k-", lw=1.6)
        le = pi + Ri @ np.array([XMID, plate["y1"], 0.0]) - f["c0"]
        ax1.plot([le @ f["eh"]], [le @ f["up"]], "ko", ms=5)
        ax1.set_xlim(-0.6, 0.6); ax1.set_ylim(-0.6, 0.6); ax1.set_aspect("equal")
        ax1.set_xlabel("horizontal, in the section plane (m)"); ax1.set_ylabel("up (m)")
        ax1.set_title("chordwise section at mid-span (moves with the wing; dot = leading edge)\nvorticity along the span (1/s)", fontsize=10)
        fig.colorbar(m1, ax=ax1, fraction=0.046, pad=0.03)
        xl = f["xl"]
        T2 = tri(-xl[:, 1], xl[:, 0], 0.3)
        m2 = ax2.tripcolor(T2, f["wm"], cmap="magma", vmin=0, vmax=lim_l, shading="gouraud")
        cor = np.array([[plate["x0"], plate["y0"], 0], [plate["x1"], plate["y0"], 0], [plate["x1"], plate["y1"], 0], [plate["x0"], plate["y1"], 0], [plate["x0"], plate["y0"], 0]])
        ch = pi + cor @ Ri.T
        ax2.plot(-ch[:, 1], ch[:, 0], color="0.75", lw=1.0)
        # the cut: for each chord station the span position where the camber surface is at the plane's height
        z_of = lambda xb: pi[2] + Ri[2, 0] * xb + Ri[2, 1] * yb + Ri[2, 2] * zb
        if abs(Ri[2, 0]) > 1e-6:
            xb = (zplane - pi[2] - Ri[2, 1] * yb - Ri[2, 2] * zb) / Ri[2, 0]
            ok = (xb >= plate["x0"]) & (xb <= plate["x1"])
            cut = pi + np.stack([xb, yb, zb], 1) @ Ri.T
            cut[~ok] = np.nan
            ax2.plot(-cut[:, 1], cut[:, 0], "w-", lw=2.4)
            ax2.plot(-cut[:, 1], cut[:, 0], "k-", lw=1.2)
        ax2.plot([-MO.SHOULDER[1]], [MO.SHOULDER[0]], "w+", ms=8)
        ax2.set_xlim(-1.0, 0.3); ax2.set_ylim(-0.4, 1.1); ax2.set_aspect("equal")
        ax2.set_xlabel("hull -y (m): the machine's left is to the left"); ax2.set_ylabel("hull x, nose up (m)")
        ax2.set_title(f"horizontal plane at hull z = {zplane:.3f} m, from above (+ = shoulder)\nvorticity magnitude (1/s)", fontsize=10)
        fig.colorbar(m2, ax=ax2, fraction=0.046, pad=0.03)
        fig.suptitle(f"PX hover, fore-left wing alone, OpenFOAM ({meta['closure']}, {meta['mesh']['cells']} cells, dt {meta['dt'] * 1e3:g} ms)   "
                     f"t = {f['t']:.3f} s   beat {f['t'] / T:.2f}", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        wr.append_data(img)
        plt.close(fig)
    wr.close()
    print(f"{out}: {len(frames)} frames, t {times[0]:.3f}..{times[-1]:.3f} s, colour limits: span vorticity +-{lim_s:.0f} 1/s, magnitude {lim_l:.0f} 1/s")
    return out


if __name__ == "__main__":
    main(*(sys.argv[1:3]))
