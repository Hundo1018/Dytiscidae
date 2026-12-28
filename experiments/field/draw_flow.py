"""Films of the flow round a machine, from what `look3.film` kept.

    panels(z, rows, out)     # z: the npz of look3; rows: [(row's title, [(key, title, note)])]; one beat over and over

Left of a panel: from the nose, the strongest vorticity along the machine's length, both sides (the one computed and its mirror image) and the wings as
they stand.  Right: a cut along the machine at 60 % of the wing, the vorticity along the span, and the wing's section.
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
INK, SOFT = (30, 30, 30), (110, 110, 110)


def font(size):
    return ImageFont.truetype(FONT, size, index=3)                  # the third face of the collection is Traditional Chinese


def ramp(stops, n=256):
    x = np.linspace(0, 1, len(stops))
    return np.stack([np.interp(np.linspace(0, 1, n), x, [s[c] for s in stops]) for c in range(3)], -1).astype(np.uint8)


STRONG = ramp([(255, 255, 255), (222, 226, 238), (158, 172, 212), (96, 112, 176), (52, 58, 120), (24, 24, 60)])
SIGNED = ramp([(20, 60, 140), (60, 120, 190), (150, 190, 225), (248, 248, 248), (240, 175, 140), (208, 84, 60), (140, 16, 30)])


def image(a, table, lo, hi, k):
    q = np.clip((a.astype(np.float32) - lo) / (hi - lo), 0, 1)
    q = cv2.resize(q, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    return table[(np.clip(q, 0, 1) * 255).astype(np.uint8)][::-1].copy()          # z up


def section(X, near, y):
    """Where the plane ``y`` cuts the sheet: [m, 2] x and z, from the leading edge back."""
    out = []
    for j in range(X.shape[1]):
        a = X[:, j, 1] - y
        i = np.where((a[:-1] < 0) & (a[1:] >= 0))[0]
        if len(i) and near[i[-1], j] > 0.4 and near[i[-1] + 1, j] > 0.4:
            i = i[-1]
            f = -a[i] / (a[i + 1] - a[i])
            out.append(((1 - f) * X[i, j] + f * X[i + 1, j])[[0, 2]])
    return np.array(out).reshape(-1, 2)


def wing(img, X, near, k, to, both, tone=(40, 40, 46)):
    """The sheet's cells, as seen, laid over the picture half transparent, its edge drawn."""
    over = img.copy()
    n1, n2 = near.shape
    for side in ((1, -1) if both else (1,)):
        P = to(X * np.array([1, side, 1])) * k
        for i in range(n1 - 1):
            for j in range(n2 - 1):
                if near[i:i + 2, j:j + 2].min() > 0.35:
                    q = np.array([P[i, j], P[i + 1, j], P[i + 1, j + 1], P[i, j + 1]])
                    cv2.fillConvexPoly(over, np.int32(np.round(q * 8)), tone, cv2.LINE_AA, 3)
    return cv2.addWeighted(over, 0.45, img, 0.55, 0)


def panel(z, key, f, k, height, top=40.0, cut=24.0):
    g = lambda n: z[f"{key}|{n}"]
    at, y = g("at"), float(g("y"))
    nose, side = g("nose")[f], g("cut")[f]
    NZ, NY = nose.shape
    left = image(np.concatenate([nose[:, :0:-1], nose], 1), STRONG, 0, top, k)
    right = image(side, SIGNED, -cut, cut, k)
    H = left.shape[0]
    s = 0
    while f"{key}|X{s}" in z.files:
        X, near = g(f"X{s}")[f], g(f"near{s}")
        left = wing(left, X, near, k, lambda P: np.stack([P[..., 1] + NY - 1 + 0.5, NZ - 0.5 - P[..., 2]], -1), True)
        c = section(X, near, y)
        if len(c) > 1:
            cv2.polylines(right, [np.int32(np.round(np.stack([c[:, 0] + 0.5, NZ - 0.5 - c[:, 1]], 1) * k * 8))], False, (15, 15, 15), 4, cv2.LINE_AA, 3)
        s += 1
    b, lean = g("body"), np.radians(float(g("lean")))
    t = np.linspace(0, 2 * np.pi, 60)
    # the body: from the nose its breadth and what its lean shows of its length; along it, its own outline
    ez = np.hypot(b[0] * np.sin(lean), b[2] * np.cos(lean))
    cv2.polylines(left, [np.int32(np.round(np.stack([NY - 0.5 + b[1] * np.cos(t), NZ - 0.5 - at[2] - ez * np.sin(t)], 1) * k * 8))], True, (90, 90, 90), 1, cv2.LINE_AA, 3)
    out = np.full((height, left.shape[1] + right.shape[1] + 6, 3), 255, np.uint8)
    o = (height - H) // 2
    lo, src = max(o, 0), max(-o, 0)
    n = min(H - src, height - lo)
    out[lo:lo + n, :left.shape[1]] = left[src:src + n]
    out[lo:lo + n, left.shape[1] + 6:] = right[src:src + n]
    return out


def panels(z, title, rows, out, k=3, height=400, fps=20, loops=5, foot=()):
    """``rows``: a list of rows of (key, title, note)."""
    n = z[rows[0][0][0] + "|cut"].shape[0]
    wide = [max(panel(z, r[c][0], 0, k, height).shape[1] for r in rows) for c in range(len(rows[0]))]
    W, gap, head = sum(wide) + 40 * (len(wide) + 1), 74, 78
    H = head + len(rows) * (height + gap) + 34 * len(foot) + 16
    W, H = W + W % 2, H + H % 2
    base = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(base)
    d.text((40, 20), title, font=font(30), fill=INK)
    y = head
    for r in rows:
        x = 40
        for c, (key, name, note) in enumerate(r):
            d.text((x, y), name, font=font(23), fill=INK)
            d.text((x, y + 33), note, font=font(19), fill=SOFT)
            x += wide[c] + 40
        y += height + gap
    for i, line in enumerate(foot):
        d.text((40, y + 2 + 32 * i), line, font=font(19), fill=SOFT)
    base = np.asarray(base)
    with tempfile.TemporaryDirectory() as tmp:
        for f in range(n):
            img = base.copy()
            y = head + 66
            for r in rows:
                x = 40
                for c, (key, _, _) in enumerate(r):
                    p = panel(z, key, f, k, height)
                    img[y:y + height, x:x + p.shape[1]] = p
                    cv2.rectangle(img, (x - 1, y - 1), (x + p.shape[1], y + height), (200, 200, 200), 1)
                    x += wide[c] + 40
                y += height + gap
            Image.fromarray(img).save(f"{tmp}/f{f:04d}.png")
        still = Path(out).with_suffix(".png")
        Image.open(f"{tmp}/f{n // 4:04d}.png").save(still)
        (Path(tmp) / "list.txt").write_text("".join(f"file 'f{f:04d}.png'\nduration {1 / fps}\n" for _ in range(loops) for f in range(n)))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-i", f"{tmp}/list.txt", "-r", str(fps), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(out)], check=True)
    return still
