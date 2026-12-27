"""A film of flights that a search has already made, drawn from what the run kept (`looks/round_NNN.npz`): nothing is run again.

    python experiments/field/draw_run.py DIR FILM.mp4 [NAME:start | NAME:best | NAME:ROUND:ROW ..] [fps=24]

Up to six machines, a panel each, from the side: where the body has gone since it was let go, in wing lengths (up is up; to the right is
the way it was first sent, for one that is steered by its pitch: `trial3.flown`'s ``to``), the bar is the body as it stands (its pitch).
The trail is grey while it holds itself, blue where it is sent one way and orange where it is sent the opposite way.  A run made since
2026-12-27 flew each machine twice from one state, and both flights are drawn from where they part; an older one sent it one way and then
the other in a single flight.  Above each: lift over weight, the share of the flight it stayed aloft and how it went where it was sent,
in g, as the row has them.  The wings are not drawn: their points are not kept.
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
    """Of one row, its flights as [(beats since it was let go [n], how far ahead [n] and up [n] in wing lengths, its pitch in radians [n])]:
    one flight of ``hold`` + 2 ``send`` beats from an older run, or the two of ``hold`` + ``send`` beats that part where it is sent."""
    Z = np.load(Path(folder) / "looks" / f"round_{q['round']:03d}.npz")
    beats, gone, stood = Z[f"{i}_air_beats"].astype(float), Z[f"{i}_air_gone"].astype(float), Z[f"{i}_air_stood"].astype(float)
    cells = float(q["read"]["cells"])
    up = np.asarray(q["air"]["force"], float)
    up /= np.linalg.norm(up)
    ahead = np.array([up[2], 0.0, -up[0]])
    free = np.flatnonzero(np.abs(gone[:, 3:6]).sum(1) > 0)
    j = max(int(free[0]) - 1, 0) if len(free) else len(beats) - 1
    pair = f"{i}_air_one_steps" in Z

    def told(t, g, s):
        keep = (t >= -1e-9) & (t <= hold + (1 if pair else 2) * send + 1e-6)         # its own flight: a batch runs on until its slowest machine is done
        w = (g[:, 3:6] - gone[j, 3:6]) / cells
        return t[keep], (w @ ahead)[keep], (w @ up)[keep], (2 * np.arctan2(s[:, 2], s[:, 0]))[keep]
    two = told(beats[j:] - beats[j], gone[j:], stood[j:])
    if not pair:
        return [two]
    T = float(np.cumsum(Z[f"{i}_air_steps"].astype(float))[-1] / beats[-1])                     # steps in one of its beats
    return [told(Z[f"{i}_air_one_steps"].astype(float) / T - beats[j], Z[f"{i}_air_one_gone"].astype(float), Z[f"{i}_air_one_stood"].astype(float)), two]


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
    pair = all(len(f) == 2 for _, _, f in P)
    cols = 3 if len(P) > 2 else len(P)
    rws = int(np.ceil(len(P) / cols))
    pw, ph = W // cols, (H - 50) // rws
    big, small = font(24), font(19)
    proc = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-pix_fmt", "yuv420p", "-crf", "20", str(path)], stdin=subprocess.PIPE)
    total = hold + (1 if pair else 2) * send
    frames = [min(k / each, total) for k in range(int(total * each) + 1)] + [total] * fps
    for now in frames:
        im = Image.new("RGB", (W, H), (255, 255, 255))
        dr = ImageDraw.Draw(im)
        if pair:
            stage = "放開後自己穩住" if now < hold else "從同一個狀態飛兩趟：藍色被叫往一邊，橘色被叫往反方向"
            head = f"放開後第 {now:4.1f} 拍　{stage}　（橫條是身體的俯仰，沒有畫翼）"
        else:
            stage = "放開後自己穩住" if now < hold else "被叫往一邊去" if now < hold + send else "被叫往反方向去"
            head = f"放開後第 {now:4.1f} 拍　{stage}　（灰：自己穩住　藍：被叫往一邊　橘：被叫往反方向；橫條是身體的俯仰，沒有畫翼）"
        dr.text((30, 10), head, font=small, fill=INK)
        for n, (w, q, F) in enumerate(P):
            x0, y0 = (n % cols) * pw, 50 + (n // cols) * ph
            span = max(1.0, *(float(np.abs(z).max()) for f in F for z in f[1:3] if len(z))) * 1.15
            step = 0.25 if span < 1.5 else 1.0 if span < 6 else 5.0
            cx, cy, half = x0 + pw // 2, y0 + 70 + (ph - 80) // 2, min(pw, ph - 80) // 2 - 12
            to = lambda u, v: (cx + u / span * half, cy - v / span * half)
            for g in np.arange(-np.floor(span / step) * step, span + 1e-9, step):
                dr.line([to(g, -span), to(g, span)], fill=(232, 232, 232) if abs(g) > 1e-9 else (190, 190, 190), width=1)
                dr.line([to(-span, g), to(span, g)], fill=(232, 232, 232) if abs(g) > 1e-9 else (190, 190, 190), width=1)
            # (which stretch of which flight is drawn in which colour)
            parts = [(F[-1], 0, hold, GREY), (F[0], hold, hold + send, BLUE), (F[-1], hold + (0 if len(F) == 2 else send), total, ORANGE)]
            tell = []
            for (t, a, h, th), lo, hi, c in parts:
                k = (t <= now + 1e-9) & (t >= lo - 1e-9) & (t <= hi + 1e-9)
                if k.sum() > 1:
                    dr.line([to(u, v) for u, v in zip(a[k], h[k])], fill=c, width=3)
            for (t, a, h, th), c in ((F[0], BLUE), (F[-1], ORANGE)) if len(F) == 2 and now > hold else ((F[-1], (200, 30, 30)),):
                if len(t) > 1:
                    u, v, p = (float(np.interp(min(now, t[-1]), t, z)) for z in (a, h, th))
                    r = 0.12 * span
                    dr.line([to(u - r * np.cos(p), v + r * np.sin(p)), to(u + r * np.cos(p), v - r * np.sin(p))], fill=INK, width=6)
                    dr.ellipse([to(u, v)[0] - 5, to(u, v)[1] - 5, to(u, v)[0] + 5, to(u, v)[1] + 5], fill=c)
                    tell.append(("" if len(F) == 1 or now <= hold else "藍　" if c == BLUE else "橘　") + f"高度 {v:+.2f}　往前 {u:+.2f}　俯仰 {np.degrees(p):+.0f}°")
            num = lambda z, k=2: "－" if z is None else f"{z:.{k}f}"
            tag = "起點" if q["how"] == "start" else "第 %d 輪 %s" % (q["round"], q["how"])
            dr.text((x0 + 14, y0 + 6), f"{q['name']}　{tag}", font=big, fill=INK)
            dr.text((x0 + 14, y0 + 38), f"升力／重量 {num(q.get('lift_weight'))}　飛得住 {num(min(q['aloft'], 1.0) if q.get('aloft') is not None else None)}　聽指令 {num(q.get('steer'))} g　{'可俯仰' if (q.get('flown') or {}).get('pitches') else '只能升降'}", font=small, fill=SOFT)
            for k, line in enumerate([f"一格 {step:g} 個翼長"] + tell):
                dr.text((x0 + 14 + (0 if k == 0 else 150), y0 + ph - 30 - (24 * (len(tell) - k) if k else 24 * (len(tell) - 1))), line, font=small, fill=SOFT)
            dr.rectangle([x0 + 4, y0 + 2, x0 + pw - 4, y0 + ph - 2], outline=(210, 210, 210))
        proc.stdin.write(np.asarray(im).tobytes())
    proc.stdin.close()
    proc.wait()


if __name__ == "__main__":
    arg = [a for a in sys.argv[1:] if "=" not in a]
    k = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    film(arg[0], arg[1], arg[2:] or ["delfly:start", "butterfly:start", "beetle:start", "delfly:best", "butterfly:best", "hawkmoth:best"], fps=int(k.get("fps", 24)))
