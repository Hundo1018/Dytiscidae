"""Pictures of the starts of the 3D search: the machine, one wing from above, three sections at true scale.

    python experiments/field/draw_starts.py OUT.png

`scene` and `paint` (a lit surface drawn quad by quad, far ones first) are also what the films of these bodies use.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import starts3d as S                                                # noqa: E402

SHELL, SECOND, BODY = (0.25, 0.47, 0.75), (0.86, 0.50, 0.20), (0.62, 0.62, 0.62)
LIGHT = np.array([-0.35, -0.45, 0.82]) / np.linalg.norm([-0.35, -0.45, 0.82])


def flap(sh, P, deg):
    """The placed wing turned by ``deg`` about its root chord: the direction a sheet can be beaten in, across itself."""
    root = S.place(sh, S.surface(sh, 0.0, np.array([0.0, 1.0]))[:, :])
    a = root[1] - root[0]
    if np.linalg.norm(a) < 1e-6:
        a = S.place(sh, np.array([1.0, 0, 0])) - S.place(sh, np.zeros(3))
    a = a / np.linalg.norm(a)
    o, c, s = root.mean(0), np.cos(np.radians(deg)), np.sin(np.radians(deg))
    Q = P - o
    return o + Q * c + np.cross(np.broadcast_to(a, Q.shape), Q) * s + a * (Q @ a)[..., None] * (1 - c)


def copies(symmetry, around, P):
    """The placed wing and its images under the machine's symmetry."""
    if symmetry == "mirror":
        return [P, P * [1, -1, 1]]
    if symmetry == "half turn":
        return [P, P * [-1, -1, 1]]
    if around == 4:
        return [P, np.stack([-P[..., 1], P[..., 0], P[..., 2]], -1), P * [-1, -1, 1], np.stack([P[..., 1], -P[..., 0], P[..., 2]], -1)]
    return [P, P * [1, -1, 1], P * [1, 1, -1], P * [1, -1, -1]]


def ellipsoid(c, r, n=18):
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 2 * n + 1), np.linspace(0, np.pi, n + 1))
    return np.stack([c[0] + r[0] * np.cos(u) * np.sin(v), c[1] + r[1] * np.sin(u) * np.sin(v), c[2] + r[2] * np.cos(v)], -1)


def scene(d, ns=40, nx=14):
    """[(points [ns, nx, 3], colour)] of a start at rest, body included."""
    s, xi = np.meshgrid(np.linspace(0.0, 1, ns), np.linspace(0, 1, nx), indexing="ij")
    out = []
    for k, sh in enumerate(d["shells"]):
        for Q in copies(d["symmetry"], d.get("around", 2), S.place(sh, S.surface(sh, s, xi))):
            out.append((Q, (SHELL, SECOND)[k]))
    return out + [(ellipsoid((0.0, 0, 0), d["body"]), BODY)]


def camera(az, el):
    a, e = np.radians(az), np.radians(el)
    f = -np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])          # looking along
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    return r, np.cross(r, f), f


def paint(ax, surfaces, az=-118, el=26, edge=None):
    """Draw lit quads, far ones first; returns the projected bounds."""
    from matplotlib.collections import PolyCollection
    r, up, f = camera(az, el)
    V, C, Z = [], [], []
    for P, col in surfaces:
        q = np.stack([P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]], 2).reshape(-1, 4, 3)
        n = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        lit = 0.42 + 0.58 * np.abs(n @ LIGHT)
        V.append(np.stack([q @ r, q @ up], -1))
        C.append(np.clip(np.array(col)[None] * lit[:, None] + 0.10 * (lit[:, None] > 0.95), 0, 1))
        Z.append((q @ f).mean(1))
    V, C, Z = np.concatenate(V), np.concatenate(C), np.concatenate(Z)
    o = np.argsort(-Z)
    ax.add_collection(PolyCollection(V[o], facecolors=C[o], edgecolors=C[o] if edge is None else edge, linewidths=0.25))
    return V.reshape(-1, 2).min(0), V.reshape(-1, 2).max(0)


def draw(path, dpi=130, style=None):
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    if any("Noto Sans CJK TC" == f.name for f in fm.fontManager.ttflist):
        plt.rcParams["font.family"] = ["Noto Sans CJK TC"]
    else:
        plt.rcParams["font.family"] = [next(f.name for f in fm.fontManager.ttflist if "Noto Sans CJK" in f.name)]
    plt.rcParams["axes.unicode_minus"] = False
    fig = plt.figure(figsize=(14, 16.2))
    sub = fig.subfigures(4, 3, wspace=0.0, hspace=0.0)
    cmap = matplotlib.colormaps["cividis_r"]
    s, xi = np.meshgrid(np.linspace(0, 1, 90), np.linspace(0, 1, 40), indexing="ij")
    for k, (key, d) in enumerate(S.STARTS.items()):
        sf = sub[k // 3, k % 3]
        g = sf.add_gridspec(2, 2, left=0.03, right=0.98, bottom=0.06, top=0.86, wspace=0.06, hspace=0.10, width_ratios=[1.35, 1], height_ratios=[1, 1])
        flat = all(np.allclose(sh["camber"](s, xi), 0) for sh in d["shells"])
        sf.text(0.03, 0.915, f"{k + 1}  {d['zh']}", fontsize=14)
        sf.text(0.98, 0.918, "靜止時是平的，受力才彎" if flat else "", fontsize=10.5, color="#6B6B6B", ha="right")
        ax = sf.add_subplot(g[:, 0])
        lo, hi = paint(ax, scene(d))
        r, up, f = camera(-118, 26)
        for sh, dphase in zip(d["shells"], range(9)):                 # the arc of the wing tip
            amp = d["stroke"]["amplitude"] if not (key == "beetle" and dphase == 1) else d["stroke"]["flight"]["amplitude"]
            if key == "flyingfish" and dphase == 1:
                amp = d["stroke"]["water"]["tail"]
            tip = S.place(sh, S.surface(sh, 1.0, 0.5))
            T = np.stack([flap(sh, tip, a) for a in np.linspace(-amp / 2, amp / 2, 40)])
            t2 = np.stack([T @ r, T @ up], -1)
            ax.plot(*t2.T, color="black", lw=1.3)
            for e, b in ((0, 3), (-1, -4)):
                ax.annotate("", t2[e], t2[b], arrowprops=dict(arrowstyle="-|>", color="black", lw=1.3, shrinkA=0, shrinkB=0))
            lo, hi = np.minimum(lo, t2.min(0)), np.maximum(hi, t2.max(0))
        m = 0.04 * (hi - lo).max()
        ax.set(xlim=(lo[0] - m, hi[0] + m), ylim=(lo[1] - m, hi[1] + m), aspect="equal")
        ax.axis("off")
        ax = sf.add_subplot(g[0, 1])                                  # from above, shaded by mass per area
        y0 = 0.0
        for j, sh in enumerate(d["shells"]):
            sc = sh["mount"]["scale"]
            a, b, w = sh["le"](s), sh["te"](s), np.asarray(sh["mass"](s, xi), float) * np.ones_like(s)
            Y = -(a + xi * (b - a)) * sc + y0
            ax.pcolormesh(s * sc, Y, w / w.max(), cmap=cmap, vmin=0, vmax=1, shading="gouraud")
            edge = np.concatenate([np.stack([s[:, 0] * sc, Y[:, 0]], 1), np.stack([s[::-1, -1] * sc, Y[::-1, -1]], 1)])
            ax.plot(*np.concatenate([edge, edge[:1]]).T, color=(SHELL, SECOND)[j], lw=1.6)
            if j == 0:
                for q in (0.25, 0.5, 0.75):
                    ax.plot([q * sc] * 2, [float(-sh["le"](q)) * sc + 0.05, float(-sh["te"](q)) * sc - 0.05], color="black", lw=0.8, ls=(0, (3, 2)))
            y0 = Y.min() - 0.12 + min(0.0, 0.0)
            if j == 0 and len(d["shells"]) > 1:
                y0 = Y.min() - 0.10 + float(d["shells"][1]["le"](np.linspace(0, 1, 50)).min()) * d["shells"][1]["mount"]["scale"]
        ax.set_aspect("equal")
        ax.axis("off")
        ax = sf.add_subplot(g[1, 1])                                  # sections of the first shell at true scale
        sh, x = d["shells"][0], np.linspace(0, 1, 120)
        big = max(float(sh["te"](q) - sh["le"](q)) for q in (0.25, 0.5, 0.75))
        for i, q in enumerate((0.25, 0.5, 0.75)):
            P = S.surface(sh, q, x)
            y = -i * 0.36 * max(big, 0.25)
            Z = P[:, 2] - float(sh["lift"](q)) + y
            if sh["thick"] is None:
                ax.plot(P[:, 0], Z, color=SHELL, lw=2.6, solid_capstyle="round")
            else:                                                     # a section with a thickness of its own
                h = 0.5 * np.maximum(sh["thick"](q, x), 0.0) * float(sh["te"](q) - sh["le"](q))
                ax.fill_between(P[:, 0], Z - h, Z + h, color=SHELL, lw=1.0)
            ax.plot([P[0, 0], P[-1, 0]], [P[0, 2] + y, P[-1, 2] + y], color="#6B6B6B", lw=0.7, ls=(0, (2, 2)))
            ax.text(max(float(sh["te"](v)) for v in (0.25, 0.5, 0.75)) + 0.08 * big, y, f"{q:.0%}", fontsize=11, va="center", color="#444444")
        ax.set_aspect("equal")
        x0, x1 = min(float(sh["le"](v)) for v in (0.25, 0.5, 0.75)), max(float(sh["te"](v)) for v in (0.25, 0.5, 0.75))
        ax.set_xlim(x0 - 0.08 * big, x1 + 0.42 * big)
        ax.axis("off")
    sf = sub[3, 2]
    sf.text(0.06, 0.86, "怎麼看", fontsize=14)
    sf.text(0.06, 0.80, "左：整台機構靜止時的外形，黑線是翼尖拍動的路徑\n右上：一片翼的俯視，顏色是單位面積的重量\n右下：25%、50%、75% 翼展處的剖面，比例是真的，\n　　　虛線是前緣到後緣的直線\n藍：第一片殼；橘：第二片殼；灰：身體\n長度都以翼長為 1", fontsize=11.5, va="top", linespacing=1.6)
    cax = sf.add_axes([0.08, 0.30, 0.55, 0.045])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(cmap=cmap), cax=cax, orientation="horizontal", ticks=[0, 0.5, 1])
    cb.ax.tick_params(labelsize=10.5)
    cb.set_label("單位面積的重量（最重處為 1）", fontsize=11)
    fig.savefig(path, dpi=dpi)
    return fig


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    draw(sys.argv[1])
