"""Films of designs of the 3D search: every sheet as the solver has it, with its images, frame by frame over one beat.

    python experiments/field/draw_motion.py starts OUT.mp4      # the eleven starts, moved without a fluid
"""
from __future__ import annotations

import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import design3 as d3                                                # noqa: E402
import draw_starts as ds                                            # noqa: E402
import starts3d as S                                                # noqa: E402

COL = (ds.SHELL, ds.SECOND)


def quads(X, cov, q, fine=1):
    """[n, 4, 3] corners of the pieces of a sheet that are there: ``X`` its points, ``cov`` the cover of its markers, ``q`` markers a cell."""
    from scipy.interpolate import RectBivariateSpline
    n1, n2 = X.shape[:2]
    u, v = np.arange((n1 - 1) * q[0] + 1) / q[0], np.arange((n2 - 1) * q[1] + 1) / q[1]
    P = np.stack([RectBivariateSpline(np.arange(n1), np.arange(n2), X[..., k], kx=3, ky=3)(u, v) for k in range(3)], -1)
    Q = np.stack([P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]], 2)
    return Q[cov >= 0.5]


def images(kind, Q):
    """The pieces and what the box's images make of them."""
    out = [Q]
    for w in kind.split("+"):
        if w.startswith("mirror"):
            s = np.ones(3)
            s["xyz".index(w[-1])] = -1
            out = out + [q * s for q in out]
        elif w == "half-turn":
            out = out + [q * [-1, -1, 1] for q in out]
    return out


def pieces(D, sheets, X, cells, turn=True):
    """[(quads in wing lengths and the machine's own axes, colour)] of a design whose sheets stand at ``X`` (cells)."""
    out = []
    for k, (sh, x) in enumerate(zip(sheets, X)):
        c = COL[0 if D.name in ("jellyfish",) else k]
        for q in ([quads(x, sh.drawn, sh.q)] if sh.whole else images(D.kind, quads(x, sh.drawn, sh.q))):
            out.append((d3.turn_y(q / cells, -D.lean) if turn else q / cells, c))
    b = ds.ellipsoid((0.0, 0, 0), D.body, 12)
    b = np.stack([b[:-1, :-1], b[1:, :-1], b[1:, 1:], b[:-1, 1:]], 2).reshape(-1, 4, 3)
    return out + [(b if turn else d3.turn_y(b, D.lean), ds.BODY)]


def paint(ax, parts, az=-118, el=26):
    """Lit pieces, far ones first."""
    from matplotlib.collections import PolyCollection
    r, up, f = ds.camera(az, el)
    V, C, Z = [], [], []
    for q, col in parts:
        n = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        lit = 0.42 + 0.58 * np.abs(n @ ds.LIGHT)
        V.append(np.stack([q @ r, q @ up], -1))
        C.append(np.clip(np.array(col)[None] * lit[:, None] + 0.10 * (lit[:, None] > 0.95), 0, 1))
        Z.append((q @ f).mean(1))
    V, C, Z = np.concatenate(V), np.concatenate(C), np.concatenate(Z)
    o = np.argsort(-Z)
    return ax.add_collection(PolyCollection(V[o], facecolors=C[o], edgecolors=C[o], linewidths=0.25))


def bounds(parts, az=-118, el=26):
    r, up, _ = ds.camera(az, el)
    P = np.concatenate([q.reshape(-1, 3) for q, _ in parts])
    return np.array([[(P @ r).min(), (P @ up).min()], [(P @ r).max(), (P @ up).max()]])


def font():
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    names = [f.name for f in fm.fontManager.ttflist if "Noto Sans CJK" in f.name]
    plt.rcParams["font.family"] = ["Noto Sans CJK TC" if "Noto Sans CJK TC" in names else names[0]]
    plt.rcParams["axes.unicode_minus"] = False


def encode(folder, out, fps):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", f"{folder}/f%04d.png", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(out)], check=True)


def _frame(job):
    """One picture of a film of many panels: (path, [(title, note, parts, box)], legend, shape of the grid)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path, panels, legend, (rows, cols), size = job
    font()
    fig, axes = plt.subplots(rows, cols, figsize=size, dpi=100)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005, wspace=0.02, hspace=0.02)
    axes = np.ravel(axes)
    for ax in axes:
        ax.axis("off")
    for ax, (title, note, parts, box) in zip(axes, panels):
        paint(ax, parts)
        c, h = box.mean(0), 0.5 * (box[1] - box[0]).max() * 1.04
        ax.set(xlim=(c[0] - h, c[0] + h), ylim=(c[1] - h, c[1] + 1.5 * h), aspect="equal")
        ax.text(0.03, 0.97, title, transform=ax.transAxes, fontsize=15, va="top")
        ax.text(0.03, 0.885, note, transform=ax.transAxes, fontsize=11.5, va="top", color="#444444")
    if legend:
        axes[len(panels)].text(0.04, 0.95, legend, transform=axes[len(panels)].transAxes, fontsize=12.5, va="top", linespacing=1.6)
    fig.savefig(path)
    plt.close(fig)


def film(series, legend, out, grid, size=(19.2, 11.6), fps=24, loops=4, workers=2):
    """``series``: [(title, note, frames)], every one as many frames (each a list of parts) over one beat, shown ``loops`` times."""
    import shutil
    import tempfile
    boxes = []
    for _, _, F in series:
        b = np.array([bounds(p) for p in F])
        boxes.append(np.array([b[:, 0].min(0), b[:, 1].max(0)]))
    n = len(series[0][2])
    with tempfile.TemporaryDirectory() as d:
        jobs = [(f"{d}/f{i:04d}.png", [(t, note, F[i], b) for (t, note, F), b in zip(series, boxes)], legend, grid, size) for i in range(n)]
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(_frame, jobs, chunksize=2))
        for k in range(1, loops):
            for i in range(n):
                shutil.copy(f"{d}/f{i:04d}.png", f"{d}/f{k * n + i:04d}.png")
        encode(d, out, fps)
        still = Path(out).with_suffix(".png")
        shutil.copy(f"{d}/f{n // 6:04d}.png", still)
    return still


def starts(out, lib, cells=24.0, frames=48, keep=None):
    """The eleven starts moved with no fluid, each with the drives it now goes by (`design3.fitted`); returns what was reached."""
    series, table = [], []
    for name in S.STARTS:
        D = d3.fitted(name)
        how = d3.HOW[name]["strokes"]
        for medium in d3.MEDIA if how["air"] != how["water"] and name in ("beetle", "flyingfish") else ("air",):
            sh, X = d3.dry([D], medium, lib, cells, frames=frames)[0]
            got = []
            for j in range(len(sh)):                                # what each sheet reached: its sweep from end to end, nothing, and how far its chord led either way
                Y = X[j]
                if D.turn:                                          # of a machine that turns: as an eye that turns with it sees it (`design3.dry` begins three beats less its frames before the first)
                    T, n = sh[j].period, sh[j].period // frames
                    Y = np.array([d3.turn_z(x, -360.0 * D.turn * (int(T * 3.0) - n * frames + (i + 1) * n) / T) for i, x in enumerate(Y)])
                sweep, lead = d3.angles(Y, sh[j].X0)
                got.append((float(np.ptp(np.unwrap(sweep, period=360))), 0.0, float(np.ptp(lead)) / 2))
            k = int(np.argmax([q["flap"] for q in how[medium]]))
            want = how[medium][k]
            title = S.STARTS[name]["zh"] + ({"air": "（空中）", "water": "（水中）"}[medium] if name in ("beetle", "flyingfish") else "")
            note = f"拍幅 {got[k][0]:.0f} 度（表 {want['flap']}）" + (f"、羽轉 ±{got[k][2]:.0f} 度（表 {want['feather']}）" if want["feather"] else "")
            series.append((title, note, [pieces(D, sh, [x[i] for x in X], cells) for i in range(len(X[0]))]))
            for j, q in enumerate(how[medium]):
                if q["flap"]:
                    table.append(dict(start=name, zh=S.STARTS[name]["zh"], medium=medium, sheet=j, overlap=d3.overlap(D, j, sh[j]), natural=float(sh[j].modes(lib, 1)[0][0] * sh[j].period / 2 / np.pi),
                                      flap=got[j][0], flap_table=q["flap"], feather=got[j][2], feather_table=q["feather"]))
            print(title, note, flush=True)
    legend = ("沒有流體的試動：形狀與拍動是求解器裡的\n那一份。\n一拍放慢成 2 秒，每台各自的拍頻不同。\n\n"
              "藍：第一片殼　橘：第二片殼　灰：身體\n括號裡是來源表的數字")
    still = film(series, legend, out, (3, 5))
    return table, still


if __name__ == "__main__":
    import flow3 as f3
    if sys.argv[1] == "starts":
        T, still = starts(sys.argv[2], f3.Cpu())
        for r in T:
            print(r)
