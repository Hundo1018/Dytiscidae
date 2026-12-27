"""A film of flights that a search has already made, drawn from what the run kept (`looks/round_NNN.npz`): nothing is run again.

    python experiments/field/draw_run.py DIR FILM.mp4 [NAME:start | NAME:best | NAME:ROUND:ROW ..] [fps=24]

Up to six machines, a panel each, from the side: where the body has gone since it was let go, in wing lengths (up is up; to the right is
the way it was first sent, for one that is steered by its pitch: `trial3.flown`'s ``to``), the bar is the body as it stands (its pitch), the trail is grey while it holds itself, blue
while it is sent one way and orange while it is sent the opposite way.  Above each: lift over weight, the share of the flight it stayed
aloft and how fast it gained speed where it was sent, in g, as the row has them.  The wings are not drawn: their points are not kept.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

def rows(folder):
    return [json.loads(v) for v in (Path(folder) / "designs.jsonl").read_text().splitlines() if v.strip()]


def pick(R, what):
    """(row, its place among its round's rows) of NAME:start, NAME:best (the greatest worth) or NAME:ROUND:ROW."""
    name, *rest = what.split(":")
    mine = [q for q in R if q["name"] == name]
    if rest == ["start"]:
        q = next(q for q in mine if q["how"] == "start")
    elif rest == ["best"]:
        q = max((q for q in mine if q["worth"] is not None), key=lambda q: q["worth"])
    else:
        q = [q for q in R if q["round"] == int(rest[0])][int(rest[1])]
    return q, [id(v) for v in R if v["round"] == q["round"]].index(id(q))


def flight(folder, q, i, hold, send):
    """Of one row: beats since it was let go [n], how far ahead and how far up it has gone in wing lengths [n], its pitch in radians [n]."""
    Z = np.load(Path(folder) / "looks" / f"round_{q['round']:03d}.npz")
    beats, gone, stood = Z[f"{i}_air_beats"].astype(float), Z[f"{i}_air_gone"].astype(float), Z[f"{i}_air_stood"].astype(float)
    cells = float(q["read"]["cells"])
    up = np.asarray(q["air"]["force"], float)
    up /= np.linalg.norm(up)
    ahead = np.array([up[2], 0.0, -up[0]])
    free = np.flatnonzero(np.abs(gone[:, 3:6]).sum(1) > 0)
    j = max(int(free[0]) - 1, 0) if len(free) else len(beats) - 1
    s = (gone[j:, 3:6] - gone[j, 3:6]) / cells
    t = beats[j:] - beats[j]
    keep = t <= hold + 2 * send + 1e-6                               # its own flight: a batch runs on until its slowest machine is done
    return t[keep], (s @ ahead)[keep], (s @ up)[keep], (2 * np.arctan2(stood[j:, 2], stood[j:, 0]))[keep]


def film(folder, path, whats, fps=24, W=1600, H=900, each=20):
    from draw_flow import INK, SOFT, font
    from PIL import Image, ImageDraw
    import trial3 as t3
    hold, send = t3.FLOWN["hold"], t3.FLOWN["send"]
    GREY, BLUE, ORANGE = (120, 120, 120), (40, 100, 190), (215, 120, 20)
    R = rows(folder)
    P = []
    for w in whats[:6]:
        q, i = pick(R, w)
        P.append((w, q, flight(folder, q, i, hold, send)))
    cols = 3 if len(P) > 2 else len(P)
    rws = int(np.ceil(len(P) / cols))
    pw, ph = W // cols, (H - 50) // rws
    big, small = font(24), font(19)
    proc = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-pix_fmt", "yuv420p", "-crf", "20", str(path)], stdin=subprocess.PIPE)
    total = hold + 2 * send
    frames = [min(k / each, total) for k in range(int(total * each) + 1)] + [total] * fps
    for now in frames:
        im = Image.new("RGB", (W, H), (255, 255, 255))
        dr = ImageDraw.Draw(im)
        stage = "放開後自己穩住" if now < hold else "被叫往一邊去" if now < hold + send else "被叫往反方向去"
        dr.text((30, 10), f"放開後第 {now:4.1f} 拍　{stage}　（灰：自己穩住　藍：被叫往一邊　橘：被叫往反方向；橫條是身體的俯仰，沒有畫翼）", font=small, fill=INK)
        for n, (w, q, (t, a, h, th)) in enumerate(P):
            x0, y0 = (n % cols) * pw, 50 + (n // cols) * ph
            span = max(1.0, float(np.abs(a).max()), float(np.abs(h).max())) * 1.15
            step = 0.25 if span < 1.5 else 1.0 if span < 6 else 5.0
            cx, cy, half = x0 + pw // 2, y0 + 70 + (ph - 80) // 2, min(pw, ph - 80) // 2 - 12
            to = lambda u, v: (cx + u / span * half, cy - v / span * half)
            for g in np.arange(-np.floor(span / step) * step, span + 1e-9, step):
                dr.line([to(g, -span), to(g, span)], fill=(232, 232, 232) if abs(g) > 1e-9 else (190, 190, 190), width=1)
                dr.line([to(-span, g), to(span, g)], fill=(232, 232, 232) if abs(g) > 1e-9 else (190, 190, 190), width=1)
            m = t <= now + 1e-9
            for lo, hi, c in ((0, hold, GREY), (hold, hold + send, BLUE), (hold + send, total, ORANGE)):
                k = m & (t >= lo - 1e-9) & (t <= hi + 1e-9)
                if k.sum() > 1:
                    dr.line([to(u, v) for u, v in zip(a[k], h[k])], fill=c, width=3)
            u, v, p = (float(np.interp(min(now, t[-1]), t, z)) for z in (a, h, th))
            if len(t) > 1:
                r = 0.12 * span
                dr.line([to(u - r * np.cos(p), v + r * np.sin(p)), to(u + r * np.cos(p), v - r * np.sin(p))], fill=INK, width=6)
                dr.ellipse([to(u, v)[0] - 5, to(u, v)[1] - 5, to(u, v)[0] + 5, to(u, v)[1] + 5], fill=(200, 30, 30))
            num = lambda z, k=2: "－" if z is None else f"{z:.{k}f}"
            tag = "起點" if q["how"] == "start" else "第 %d 輪 %s" % (q["round"], q["how"])
            dr.text((x0 + 14, y0 + 6), f"{q['name']}　{tag}", font=big, fill=INK)
            dr.text((x0 + 14, y0 + 38), f"升力／重量 {num(q.get('lift_weight'))}　飛得住 {num(min(q['aloft'], 1.0) if q.get('aloft') is not None else None)}　聽指令 {num(q.get('steer'))} g　{'可俯仰' if (q.get('flown') or {}).get('pitches') else '只能升降'}", font=small, fill=SOFT)
            dr.text((x0 + 14, y0 + ph - 30), f"一格 {step:g} 個翼長　高度 {v:+.2f}　往前 {u:+.2f}　俯仰 {np.degrees(p):+.0f}°", font=small, fill=SOFT)
            dr.rectangle([x0 + 4, y0 + 2, x0 + pw - 4, y0 + ph - 2], outline=(210, 210, 210))
        proc.stdin.write(np.asarray(im).tobytes())
    proc.stdin.close()
    proc.wait()


if __name__ == "__main__":
    arg = [a for a in sys.argv[1:] if "=" not in a]
    k = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    film(arg[0], arg[1], arg[2:] or ["delfly:start", "butterfly:start", "beetle:start", "delfly:best", "butterfly:best", "hawkmoth:best"], fps=int(k.get("fps", 24)))
