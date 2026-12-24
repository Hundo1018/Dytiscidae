"""A film of machines on their way out of the water, from what `cross3.keep` kept of a run (`trial3.ashore(..., film=DIR)`).

    python experiments/field/draw_cross.py DIR OUT.mp4 [NAME ...] [every=1] [fps=24]

For every machine of every file NAME.json/NAME.npz under DIR (all of them, or those named) one stretch of the film, from its first look to
the one it stopped at.  Left: from the side, the water in the upright plane through the machine's middle as the run had it (the water is
drawn over the machine, so what is under looks blue).  Middle: from the front; no water was kept across that view, so only the level of
the water at rest is drawn.  Right: over time, how high its lowest point and its body stand (wing lengths over the water at rest; the line
at 0.25 is where it counts as out), how wet its sheets are and where its drives stand between their water set (1) and their air set (0),
and what its muscles spend.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from draw_flow import INK, SOFT                                     # noqa: E402
from draw_free import BODY, SHEETS, ball, draw, fine, text          # noqa: E402

W, H = 1600, 900
AIR, WATER, LINE = np.array([250.0, 250.0, 247.0]), np.array([96.0, 150.0, 205.0]), (150, 150, 150)
SIDE, FRONT, PLOTS = (20, 70, 520, 810), (560, 70, 440, 810), (1030, 70, 550, 810)       # left, top, width, height
CLEAR, TINT = 0.25, 0.34                                            # the height that counts as out, wing lengths; how strongly the water colours what is under it
WHY = {"its drives never got half way to their air set": "放開後半秒內作動沒有換過半（翼還泡在水裡）", "its beats in air were run": "作動換到空中那組之後跑完 8 拍", "under the box's top": "快到盒頂，停",
       "not finite": "數值壞掉", "the time was up": "時間到", "its muscles would have to do more than they can": "再下去肌肉一拍要做的功超過上限（算到前一刻）"}
WAYS = {"mirror-y": [np.diag([1.0, -1.0, 1.0])], "half-turn": [np.diag([-1.0, -1.0, 1.0])], "mirror-x": [np.diag([-1.0, 1.0, 1.0])], "mirror-z": [np.diag([1.0, 1.0, -1.0])]}


def shown(J, d):
    """(the last step of machine ``d`` that is drawn, the step at which its numbers stopped being finite or None).  A run whose numbers
    broke is drawn up to its last look before that: what comes after is not a machine any more."""
    last, broke = J["rows"][d]["steps"], None
    for a, look in enumerate(J["log"]):
        if look[d]["step"] <= last and not look[d]["fine"]:
            broke = look[d]["step"]
            last = J["log"][a - 1][d]["step"] if a else 0
            break
    return last, broke


class Run:
    """One machine of one file."""

    def __init__(self, folder, name, d):
        J = json.loads((Path(folder) / f"{name}.json").read_text())
        F = np.load(Path(folder) / f"{name}.npz")
        self.row, self.u = J["rows"][d], J["units"][d]
        self.R, self.N, self.top, self.at = float(J["cells"]), J["N"], float(J["top"][d]), np.array(J["at"][d], float)
        self.body, self.lean, self.kind = np.array(J["body"][d], float), float(J["lean"][d]), J["kind"][d]
        K = len(J["points"][0])                                     # sheets a machine (every machine of a file has as many)
        last, self.broke = shown(J, d)
        on = F["steps"] <= last
        self.steps, self.water, self.B = F["steps"][on], F["water"][on][:, d], F["B"][on][:, d]
        self.X = [F["X"][on][:, K * d + k, :, :n1 * n2].transpose(0, 2, 1).reshape(-1, n1, n2, 3).astype(np.float64) for k, (n1, n2) in enumerate(J["points"][d])]
        self.near = [np.array(v, float) for v in J["near"][d]]
        L = [look[d] for look in J["log"] if look[d]["step"] <= last]
        s = np.array([q["step"] for q in L], float)
        n = 2 if self.kind in WAYS else 1
        self.t, self.looks = s * self.u["dt"], s
        self.low, self.z, self.wet, self.s = (np.array([q[k] for q in L]) for k in ("lowest", "z", "wet", "s"))
        self.low, self.z = self.low / self.R, self.z / self.R
        self.watt = np.concatenate([[0.0], np.array([q["muscle"] for q in L[1:]]) / np.maximum(np.diff(s), 1.0) * n * 1000.0 * self.u["dx"] ** 5 / self.u["dt"] ** 3])
        self.over = None
        if self.row.get("hard_work"):                               # what the gate looks at: the muscles' work over the last beat of their clock since the machine was let go, over its hardest steady work a beat
            import cross3 as c3
            _, spent, _, clock = c3._spent(L, self.u, n)
            self.over = (spent - np.interp(clock - 1.0, clock, spent)) / self.row["hard_work"]
        self.let = self.row.get("let_go")                           # when it was let go, s (None for a run that held nothing)
        self.centre = np.array([self.at[0], self.at[1], self.top])   # where the pictures are centred: over its start (a machine with no mirror stands in the middle of its box, not on its wall), at the water's level

    def parts(self, i):
        """Its sheets and body at frame ``i``, with their images by its symmetry: [(pieces [n, 4, 3] in cells from `centre`, colour)]."""
        out = [(fine(x[i], n) - self.centre, SHEETS[k % len(SHEETS)]) for k, (x, n) in enumerate(zip(self.X, self.near))]
        out.append((ball(self.body, self.lean) + self.B[i] - self.centre, BODY))
        for S in WAYS.get(self.kind, []):
            out += [((q + self.centre * [1, 0, 1] - [self.at[0], 0, 0]) @ S + [self.at[0], 0, 0] - self.centre * [1, 0, 1], c) for q, c in out[:-1]]       # (the images of the sheets about the machine's own middle line)
        return out


def frame(r, i, title):
    img = np.empty((H, W, 3), np.uint8)
    img[:] = AIR.astype(np.uint8)
    k = min(SIDE[2] / r.N[0], SIDE[3] / r.N[2])                      # pixels a cell: the whole box fits the side panel
    for box, cam, wet in ((SIDE, (np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0])), True), (FRONT, (np.array([0, 1.0, 0]), np.array([0, 0, 1.0]), np.array([-1.0, 0, 0])), False)):
        left, top, w, h = box
        p = np.empty((h, w, 3), np.uint8)
        p[:] = AIR.astype(np.uint8)
        mid = (w / 2.0, h * (1.0 - r.top / r.N[2]))                  # the panel's point for `centre`: the water's level where it is in the box
        draw(p, r.parts(i), np.eye(3), cam, mid, k)
        if wet:                                                     # the plane through the machine's middle, as the run had it
            a = cv2.resize(r.water[i, 0].astype(np.float32) / 255.0, (int(round(r.N[0] * k)), int(round(r.N[2] * k))), interpolation=cv2.INTER_LINEAR)[::-1]
            full = np.zeros((h, w), np.float32)
            x0, y0 = int(round(mid[0] - r.centre[0] * k)), int(round(mid[1] - (r.N[2] - r.top) * k))
            xs, ys = max(x0, 0), max(y0, 0)
            xe, ye = min(x0 + a.shape[1], w), min(y0 + a.shape[0], h)
            full[ys:ye, xs:xe] = a[ys - y0:ye - y0, xs - x0:xe - x0]
        else:                                                       # no water was kept across this view: its level at rest
            full = np.zeros((h, w), np.float32)
            full[int(round(mid[1])):] = 1.0
        q = (TINT * full)[..., None]
        p = (p * (1.0 - q) + WATER * q).astype(np.uint8)
        if wet:                                                     # the box's walls
            cv2.rectangle(p, (x0, y0), (x0 + a.shape[1] - 1, y0 + a.shape[0] - 1), (185, 185, 185), 1)
        y = int(round(mid[1] - CLEAR * r.R * k))
        for x in range(0, w, 14):                                   # the height at which the machine counts as out
            cv2.line(p, (x, y), (min(x + 7, w - 1), y), LINE, 1, cv2.LINE_AA)
        img[top:top + h, left:left + w] = p
        cv2.rectangle(img, (left - 1, top - 1), (left + w, top + h), (205, 205, 205), 1)
    # the three curves
    left, top, w, h = PLOTS
    rows = [("最低點（實線）與身體（虛線）離靜水面，翼長", [(r.low, INK, False), (r.z, SOFT, True)], [(0.0, "水面"), (CLEAR, "算離水")]),
            ("翼泡在水裡的比例（實線）；作動：1 是水中那組，0 是空中那組（虛線）", [(r.wet, (60, 110, 180), False), (r.s, (190, 90, 50), True)], []),
            ("肌肉功率，瓦", [(r.watt, INK, False)], [(v, w_) for v, w_ in ((r.row.get("hover_watt"), "固定在空中的穩定功率"), (r.row.get("water_watt") or r.row.get("hard_watt"), "水裡的穩定功率")) if v])]
    if r.over is not None:                                          # the gate's own measure, beside the power
        rows.append(("放開後，作動時鐘最近一拍裡肌肉做的功 ÷ 最吃力穩定拍的功（2 是門檻）", [(r.over, INK, False)], [(2.0, "門檻")]))
    now = r.t[min(np.searchsorted(r.looks, r.steps[i]), len(r.t) - 1)]
    why = WHY.get(r.row.get("why"), r.row.get("why")) if r.broke is None else f"第 {r.broke * r.u['dt'] * 1e3:.0f} 毫秒起數值壞掉（之後不畫，這台沒有量到）"
    state = "" if not r.let else ("　固定著，作動正在開" if now <= r.let + 1e-12 else f"　{r.let * 1e3:.0f} 毫秒放開")
    items = [((20, 14), title, 24, INK), ((20, 44), f"{now * 1e3:4.0f} 毫秒（畫到 {r.t[-1] * 1e3:.0f} 毫秒）{state}　停下的原因：{why}", 17, SOFT),
             ((SIDE[0] + 8, SIDE[1] + 6), "側面（水是機器正中那個直立面上的；灰框是盒子）", 17, SOFT), ((FRONT[0] + 8, FRONT[1] + 6), "正面（這個方向沒有留水的資料，只畫靜水面的高度）", 17, SOFT),
             ((SIDE[0] + 8, SIDE[1] + SIDE[3] - 28), f"虛線：靜水面上 {CLEAR} 個翼長", 16, SOFT)]
    ph = (h - len(rows) * 34) // len(rows)
    for j, (name, curves, marks) in enumerate(rows):
        y0 = top + j * (ph + 34) + 28
        lo = min(min(float(np.nanmin(c)) for c, _, _ in curves), min([m for m, _ in marks] or [0.0]), 0.0)
        hi = max(max(float(np.nanmax(c)) for c, _, _ in curves), max([m for m, _ in marks] or [0.0]), 1e-9)
        lo, hi = lo - 0.06 * (hi - lo), hi + 0.06 * (hi - lo)
        px = lambda t: left + 46 + (w - 56) * t / max(r.t[-1], 1e-9)
        py = lambda v: y0 + ph - 6 - (ph - 12) * (v - lo) / (hi - lo)
        cv2.rectangle(img, (left + 46, y0), (left + w - 10, y0 + ph - 6), (205, 205, 205), 1)
        for m, word in marks:
            cv2.line(img, (int(px(0)), int(py(m))), (int(px(r.t[-1])), int(py(m))), (200, 200, 200), 1, cv2.LINE_AA)
            items.append(((left + 52, int(py(m)) - 20), word, 15, SOFT))
        for c, col, dashed in curves:
            pts = np.stack([px(r.t), py(c)], 1)
            seen = pts[r.t <= now + 1e-12]
            for a in range(0, len(pts) - 1):
                if not dashed or a % 2 == 0:
                    cv2.line(img, tuple(np.int32(np.round(pts[a] * 8))), tuple(np.int32(np.round(pts[a + 1] * 8))), col if a < len(seen) - 1 else (222, 222, 222), 2 if a < len(seen) - 1 else 1, cv2.LINE_AA, 3)
        if r.let:                                                   # where it was let go
            for y in range(y0, y0 + ph - 6, 8):
                cv2.line(img, (int(px(r.let)), y), (int(px(r.let)), min(y + 4, y0 + ph - 6)), (170, 120, 60), 1, cv2.LINE_AA)
            if j == 0:
                items.append(((int(px(r.let)) + 4, y0 + ph - 26), "放開", 14, (170, 120, 60)))
        cv2.line(img, (int(px(now)), y0), (int(px(now)), y0 + ph - 6), (120, 120, 120), 1, cv2.LINE_AA)
        items += [((left + 46, y0 - 24), name, 16, INK), ((left, y0 - 2), f"{hi:.2f}", 13, SOFT), ((left, y0 + ph - 22), f"{lo:.2f}", 13, SOFT)]
    return text(img, items)


def _segment(a):
    folder, name, d, title, tmp, first, every = a
    r = Run(folder, name, d)
    n = 0
    for i in range(0, len(r.steps), every):
        cv2.imwrite(f"{tmp}/f{first + n:05d}.jpg", frame(r, i, title)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
        n += 1
    return n


def count(folder, name, d, every):
    J = json.loads((Path(folder) / f"{name}.json").read_text())
    steps = np.load(Path(folder) / f"{name}.npz")["steps"]
    return len(range(0, int((steps <= shown(J, d)[0]).sum()), every))


def title_of(row, cells):
    leave = "沒有量到" if row.get("leave") is None else f"{row['leave']:+.2f}"
    return f"{row['name']}　{cells:.0f} 格　出水的數字 {leave}（0 沒動，1 整台離水 {CLEAR} 個翼長）"


def film(folder, out, names=None, every=1, fps=24, workers=2, titles=None):
    """Every machine of the files ``names`` (all under ``folder`` if None) one after another; (file, machine, frames) of each."""
    names = names or sorted(p.stem for p in Path(folder).glob("*.json") if (Path(folder) / f"{p.stem}.npz").exists())
    jobs = []
    for name in names:
        J = json.loads((Path(folder) / f"{name}.json").read_text())
        for d, row in enumerate(J["rows"]):
            jobs.append((name, d, (titles or {}).get((name, d)) or title_of(row, J["cells"])))
    frames = [count(folder, name, d, every) for name, d, _ in jobs]
    first = np.concatenate([[0], np.cumsum(frames)])
    with tempfile.TemporaryDirectory() as tmp:
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(_segment, [(str(folder), name, d, title, tmp, int(first[j]), every) for j, (name, d, title) in enumerate(jobs)]))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", f"{tmp}/f%05d.jpg", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", "-movflags", "+faststart", str(out)], check=True)
        for j in range(len(jobs)):                                  # a still of each, where its lowest point stood highest
            cv2.imwrite(str(Path(out).with_suffix("")) + f"_{j + 1}.jpg", cv2.imread(f"{tmp}/f{first[j] + max(frames[j] - 1, 0) * 3 // 4:05d}.jpg"))
    return [(name, d, n) for (name, d, _), n in zip(jobs, frames)]


if __name__ == "__main__":
    a = [v for v in sys.argv[1:] if "=" not in v]
    k = dict(v.split("=") for v in sys.argv[1:] if "=" in v)
    print(film(a[0], a[1], a[2:] or None, every=int(k.get("every", 1)), fps=int(k.get("fps", 24))))
