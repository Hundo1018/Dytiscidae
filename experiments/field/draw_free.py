"""A film of the free flights of `free3.py`: every machine in air and in water, as it goes and close by, beside the flow at its wing.

    python experiments/field/draw_free.py OUT/ film.mp4 [labels.json]

For each machine one stretch of the film, all beats since it was held.  Left: how it goes in air from where it was let go, and the same machine
with its drives still.  Middle: close by, the lines behind it a tenth of a metre apart and at rest.  Right: a cut at 60 % of its wing with the
vorticity along the span over its last two beats, again and again.  Above in air, below in water.
"""
from __future__ import annotations

import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from draw_flow import INK, SIGNED, SOFT, font, image, section       # noqa: E402

W, H = 1920, 1080
LIGHT = np.array([0.35, -0.45, 0.82])
SHEETS = [(196, 122, 52), (214, 158, 84), (196, 122, 52), (214, 158, 84)]       # as OpenCV counts them here: red, green, blue of the picture
BODY, STILL = (128, 132, 140), (176, 178, 184)


def frame_of(up):
    """The machine's axes with ``up`` upright: rows are across (y), forward, up."""
    u = np.asarray(up, float) / np.linalg.norm(up)
    a = np.array([0.0, 1.0, 0.0])
    a = a - (a @ u) * u
    a /= np.linalg.norm(a)
    return np.stack([a, np.cross(u, a), u])


def camera(az, el):
    """Right, up and into the picture, in the frame of `frame_of`."""
    a, e = np.radians(az), np.radians(el)
    f = np.array([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), -np.sin(e)])
    r = np.array([np.cos(a), -np.sin(a), 0.0])
    return r, np.cross(r, f), f


def ball(body, lean, n=14):
    """Pieces of the body's skin, cells."""
    u, v = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, 2 * n), indexing="ij")
    P = np.stack([body[0] * np.cos(u), body[1] * np.sin(u) * np.cos(v), body[2] * np.sin(u) * np.sin(v)], -1)
    c, s = np.cos(np.radians(lean)), np.sin(np.radians(lean))
    P = np.stack([c * P[..., 0] + s * P[..., 2], P[..., 1], -s * P[..., 0] + c * P[..., 2]], -1)
    return np.stack([P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]], 2).reshape(-1, 4, 3)


def fine(X, near, k=5):
    """A sheet's pieces, each of its cells cut into k x k, those that are there: [n, 4, 3]."""
    n1, n2 = near.shape
    big = lambda a: cv2.remap(a.astype(np.float32), *np.meshgrid(np.linspace(0, n2 - 1, (n2 - 1) * k + 1, dtype=np.float32), np.linspace(0, n1 - 1, (n1 - 1) * k + 1, dtype=np.float32)), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    P, c = np.stack([big(X[..., q]) for q in range(3)], -1), big(near)
    Q = np.stack([P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]], 2)
    return Q[0.25 * (c[:-1, :-1] + c[1:, :-1] + c[1:, 1:] + c[:-1, 1:]) > 0.5]


def draw(img, parts, M, cam, centre, k):
    """Lit pieces, far ones first.  ``parts``: [(pieces in machine axes and cells, colour)]; ``M``: `frame_of`; ``k`` pixels a cell."""
    r, u, f = cam
    V, C, Z = [], [], []
    for q, col in parts:
        q = q @ M.T
        n = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        lit = 0.45 + 0.55 * np.abs(n @ (LIGHT / np.linalg.norm(LIGHT)))
        V.append(np.stack([centre[0] + k * (q @ r), centre[1] - k * (q @ u)], -1))
        C.append(np.array(col)[None] * lit[:, None])
        Z.append((q @ f).mean(1))
    V, C, Z = np.concatenate(V), np.concatenate(C), np.concatenate(Z)
    for i in np.argsort(-Z):
        p = np.int32(np.round(V[i] * 8))
        c = tuple(int(v) for v in C[i])
        cv2.fillConvexPoly(img, p, c, cv2.LINE_AA, 3)
        cv2.polylines(img, [p], True, c, 1, cv2.LINE_AA, 3)
    return img


class Machine:
    """One machine of the file in one medium."""

    def __init__(self, z, medium, d, info):
        g = lambda k: z[f"{medium}|{d}|{k}"]
        self.X = [g(f"X{k}") for k in range(4) if f"{medium}|{d}|X{k}" in z.files]
        self.near = [g(f"near{k}") for k in range(len(self.X))]
        self.t, self.way, self.at, self.body, self.lean, self.dx = g("t"), g("way"), g("at"), g("body"), float(g("lean")), float(g("dx"))
        self.up, self.info = info["up"], info
        self.side = g("side") if f"{medium}|{d}|side" in z.files else None
        self.y = float(g("y"))

    def parts(self, i, tone=None):
        out = [(fine(x[i], n) - self.at, tone or SHEETS[k % len(SHEETS)]) for k, (x, n) in enumerate(zip(self.X, self.near))]
        return out + [(ball(self.body, self.lean), tone or BODY)]


def text(img, items):
    p = Image.fromarray(img)
    d = ImageDraw.Draw(p)
    for (x, y), s, size, col in items:
        d.text((x, y), s, font=font(size), fill=col)
    return np.asarray(p).copy()


def turned(a, up, k, w, h, centre):
    """The cut [NZ, NX] coloured and turned so that ``up`` (in the x-z plane) stands upright, ``centre`` (cells) in the middle."""
    pic = image(a, SIGNED, -24.0, 24.0, 1)                          # z up, x to the right
    NZ = a.shape[0]
    x, y = centre[0] + 0.5, NZ - 0.5 - centre[2]
    t = np.arctan2(up[0], up[2])                                    # how far ``up`` leans to the right of the picture's upright
    c, s = np.cos(t) * k, np.sin(t) * k
    A = np.array([[c, s, w / 2 - c * x - s * y], [-s, c, h / 2 + s * x - c * y]])
    return cv2.warpAffine(pic, A, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(248, 248, 248)), A


def fit(q, M, cam, w, h, top=40):
    """(pixels a cell, where the machine's own place goes in the panel) so that its sheets and body stay whole in a panel w x h through all the film,
    below the line of words at the top."""
    P = np.concatenate([(x[::4] - q.at)[:, n > 0.05].reshape(-1, 3) for x, n in zip(q.X, q.near)] + [ball(q.body, q.lean).reshape(-1, 3)]) @ M.T
    a, b = P @ cam[0], P @ cam[1]
    k = min(0.92 * w / (a.max() - a.min()), 0.92 * (h - top) / (b.max() - b.min()))
    return k, w / 2 - k * (a.max() + a.min()) / 2, top + (h - top) / 2 + k * (b.max() + b.min()) / 2


def _segment(job):
    """The frames of one machine: written to ``folder`` from number ``first`` on."""
    path, d, count, label, folder, first, every = job
    z = np.load(Path(path) / "free.npz")
    R = json.loads((Path(path) / "free.json").read_text())
    pick = lambda medium, k: [q for q in R if q["medium"] == medium][k]
    n = count
    A, S = Machine(z, "air", d, pick("air", d)), Machine(z, "air", d + n, pick("air", d + n))
    B = Machine(z, "water", d, pick("water", d))
    cam = camera(-32, 16)
    frames = min(len(A.t), len(B.t)) // every
    M = {"air": frame_of(A.up)}
    ahead = np.array(B.info["gone"], float)
    ahead = ahead / max(np.linalg.norm(ahead), 1e-9)
    # in water it goes to the left of the picture: upright is across its way, in the machine's own plane
    upright = np.cross(ahead, [0.0, 1.0, 0.0])
    upright = upright / np.linalg.norm(upright)
    M["water"] = frame_of(upright)
    left = (40, 150, 420, 860)                                      # x, y, width, height
    mid = {"air": (500, 150, 760, 400), "water": (500, 610, 760, 400)}
    right = {"air": (1300, 150, 580, 400), "water": (1300, 610, 580, 400)}
    rise = {m: (q.way @ np.asarray(A.up)) for m, q in (("go", A), ("still", S))}
    lo, hi = min(rise["still"].min(), -0.15), max(rise["go"].max(), 0.25)
    lo = max(lo, hi - 3.0)
    span = hi - lo + 0.25
    px = (left[3] - 96) / span                                      # pixels a metre; the three lines of words above stay clear
    seen = {m: fit(q, M[m], cam, *mid[m][2:]) for m, q in (("air", A), ("water", B))}
    base = np.full((H, W, 3), 255, np.uint8)
    items = [((40, 26), label["title"], 34, INK), ((40, 80), label["note"], 22, SOFT), ((left[0], left[1] - 34), "空中：放開之後（同一台、驅動不動的在旁邊）", 20, INK),
             ((mid["air"][0], mid["air"][1] - 34), "空中，近看：背後的線相隔 10 公分，不動", 20, INK), ((mid["water"][0], mid["water"][1] - 34), "水中，近看：背後的線相隔 10 公分，不動", 20, INK),
             ((right["air"][0], right["air"][1] - 34), "空中，翼展 60 % 處的渦度（最後兩拍重複）", 20, INK), ((right["water"][0], right["water"][1] - 34), "水中，翼展 60 % 處的渦度（最後兩拍重複）", 20, INK)]
    base = text(base, items)
    for f in range(frames):
        i = f * every
        img = base.copy()
        # ---- left: up and down, metres
        x0, y0, w, h = left
        p = np.full((h, w, 3), 252, np.uint8)
        Y = lambda m: int(round(h - (m - lo + 0.12) * px))
        for m in np.arange(np.ceil(lo * 5) / 5, hi + 0.1, 0.2):
            cv2.line(p, (0, Y(m)), (w, Y(m)), (228, 228, 228), 1)
        cv2.line(p, (0, Y(0)), (w, Y(0)), (170, 170, 170), 1)
        for q, cx, r, tone, trail in ((A, 0.34, rise["go"], None, (52, 122, 196)), (S, 0.74, rise["still"], STILL, (170, 170, 176))):
            c = int(cx * w)
            pts = np.array([[c, Y(v)] for v in r[: i + 1]], np.int32)
            cv2.polylines(p, [pts], False, trail[::-1] if tone is None else trail, 2, cv2.LINE_AA)
            if r[i] > lo - 0.1:
                draw(p, q.parts(i, tone), M["air"], cam, (c, Y(r[i])), px * q.dx)
        img[y0:y0 + h, x0:x0 + w] = p
        # ---- middle: close by
        for m, q in (("air", A), ("water", B)):
            x0, y0, w, h = mid[m]
            p = np.full((h, w, 3), 252, np.uint8)
            k, cx, cy = seen[m]
            way = M[m] @ q.way[i]
            step = 0.1 / q.dx * k
            sx, sy = way @ cam[0] / q.dx * k, way @ cam[1] / q.dx * k
            for v in np.arange((w / 2 - sx) % step - step, w + step, step):
                cv2.line(p, (int(v), 0), (int(v), h), (226, 230, 236), 1, cv2.LINE_AA)
            for v in np.arange((h / 2 + sy) % step - step, h + step, step):
                cv2.line(p, (0, int(v)), (w, int(v)), (226, 230, 236), 1, cv2.LINE_AA)
            draw(p, q.parts(i), M[m], cam, (cx, cy), k)
            img[y0:y0 + h, x0:x0 + w] = p
        # ---- right: the flow at the wing
        for m, q in (("air", A), ("water", B)):
            x0, y0, w, h = right[m]
            j = i % len(q.side)
            last = len(q.t) - len(q.side) + j
            k = 1.15 * h / max(q.side.shape[1:])
            p, T = turned(q.side[j].astype(np.float32), A.up if m == "air" else upright, k, w, h, q.at)
            for X, near in zip(q.X, q.near):
                c = section(X[last], near, q.at[1] + q.y)
                if len(c) > 1:
                    v = np.stack([c[:, 0] + 0.5, q.side.shape[1] - 0.5 - c[:, 1], np.ones(len(c))])
                    cv2.polylines(p, [np.int32(np.round((T @ v).T * 8))], False, (20, 20, 20), 4, cv2.LINE_AA, 3)
            img[y0:y0 + h, x0:x0 + w] = p
        for box in (left, *mid.values(), *right.values()):
            cv2.rectangle(img, (box[0] - 1, box[1] - 1), (box[0] + box[2], box[1] + box[3]), (205, 205, 205), 1)
        ta, tw = A.t[i], B.t[i]
        word = lambda t: "還被固定著" if t < 0 else f"放開後 {t:.2f} 秒"
        items = [((left[0] + 10, left[1] + 8), f"{word(ta)}\n作動：{rise['go'][i]:+.2f} 公尺\n不作動：{rise['still'][i]:+.2f} 公尺", 20, INK), ((mid["air"][0] + 10, mid["air"][1] + 8), word(ta), 20, INK),
                 ((mid["water"][0] + 10, mid["water"][1] + 8), f"{word(tw)}，走了 {np.linalg.norm(B.way[i]):.2f} 公尺", 20, INK), ((left[0] + 10, left[1] + left[3] - 34), "橫線相隔 20 公分", 18, SOFT)]
        cv2.imwrite(f"{folder}/f{first + f:05d}.jpg", text(img, items)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 93])
    return frames


def film(path, out, labels, every=2, fps=24, workers=2):
    import tempfile
    n = len(labels)
    z = np.load(Path(path) / "free.npz")
    frames = [min(len(z[f"air|{d}|t"]), len(z[f"water|{d}|t"])) // every for d in range(n)]
    first = np.concatenate([[0], np.cumsum(frames)])
    with tempfile.TemporaryDirectory() as tmp:
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(_segment, [(str(path), d, n, labels[d], tmp, int(first[d]), every) for d in range(n)]))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", f"{tmp}/f%05d.jpg", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", "-movflags", "+faststart", str(out)], check=True)
        for d in range(n):
            img = cv2.imread(f"{tmp}/f{first[d] + int(0.6 * frames[d]):05d}.jpg")
            cv2.imwrite(str(Path(out).with_suffix("")) + f"_{d + 1}.jpg", img)
    return frames


if __name__ == "__main__":
    path, out, *arg = sys.argv[1:]
    z = np.load(Path(path) / "free.npz")
    labels = json.loads(Path(arg[0]).read_text()) if arg else [dict(title=str(n), note="") for n in z["names"]]
    print(film(path, out, labels))
