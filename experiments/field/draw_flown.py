"""A film of machines flown free in air and told where to go (`trial3.flown`): each from the side, as it hovers held, is let go, holds
itself, and is sent back or downward: the second of the two flights that `trial3.flown` makes from one state (the first, sent the
other way, is drawn by `draw_run.py` from what a search keeps).

    python experiments/field/draw_flown.py fly OUT.npz NAME[,NAME ..] [cells=12] [heed=0]   # fly the starts' best on this machine and keep what the film needs
    python experiments/field/draw_flown.py film OUT.npz FILM.mp4 [fps=24]

Left: the machine close by, its sheets' rows and its body, turned so that its own up is up; the arrow is where its drives' middle has been
shifted to.  Right: where it has gone since it was let go, in wing lengths, with the stretches it was sent ahead and back marked.  Below:
its pitch and what it was asked for.  ``NAME`` may be ``still_NAME``: that start with its drives still; or ``NAME@K:V``: that start with
number K of the machine's own genes set to V (0: its speed in air).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def fly(names, cells=12.0):
    """{name|what: array} of each machine: its sheets' points at every look, how far it had gone, how it stood, the steps, and what was told of it."""
    import flow3 as f3
    import free3 as fr3
    import evolve3 as ev
    import trial3 as t3
    import genome3 as g3

    def one(n):
        if n.startswith("still_"):
            return fr3.stilled(t3.begin(n[6:], best=True))
        if "@" in n:                                                # NAME@K:V[@K:V ..]: that start with number K of the machine's own (0: its speed in air, ..) set to V
            name, *sets = n.split("@")
            G = g3.Genome(name)
            x = np.zeros(G.n)
            for w in sets:
                x[G.at["machine"].start + int(w.split(":")[0])] = float(w.split(":")[1])
            return G.make(x)
        return t3.begin(n, best=True)
    D = [one(n) for n in names]
    T, runs = t3.trial(D, f3.Cpu(1, sheets=4), cells=cells, parts=("air",), beats=ev.BEATS, settle=ev.SETTLE, steer=True, say=True, keep=True)
    out = {}
    for at, R in runs["air"]:
        for d, i in enumerate(at):
            n, K = names[i], R.B.K
            sheets = R.M[d]["sheets"]
            for k, s in enumerate(sheets):
                out[f"{n}|X{k}"] = np.array([S[K * d + k, :, :s.n1 * s.n2].T.reshape(s.n1, s.n2, 3) for S in R.shape]).astype(np.float32)
                out[f"{n}|held{k}"] = np.asarray(s.fx == 1)
            out[f"{n}|gone"], out[f"{n}|stood"] = np.array([g[d] for g in R.gone], np.float32), np.array([g[d] for g in R.stood], np.float32)
            out[f"{n}|steps"], out[f"{n}|beat"] = np.array(R.at, np.float32), np.float32(R.T[d])
            q = T[i]
            out[f"{n}|told"] = np.array(json.dumps(dict(cells=cells, lift_weight=q.get("lift_weight"), kind=R.jobs[d][0].kind, body=list(map(float, np.array(R.jobs[d][0].body) * cells)), lean=float(R.jobs[d][0].lean),
                                                         beats=len(q["air"]["each"]["watt"]), flown=q.get("flown")), default=float))
    return out


def film(A, path, fps=24, W=1600, H=900):
    import cv2
    from draw_flow import INK, SOFT, font
    from PIL import Image, ImageDraw
    import trial3 as t3
    names = sorted({k.split("|")[0] for k in A})
    F = t3.FLOWN
    proc = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-pix_fmt", "yuv420p", "-crf", "20", str(path)], stdin=subprocess.PIPE)
    big, small = font(30), font(22)
    for n in names:
        told = json.loads(str(A[f"{n}|told"]))
        f, cells, T = told["flown"] or {}, told["cells"], float(A[f"{n}|beat"])
        steps, gone, stood = A[f"{n}|steps"], A[f"{n}|gone"], A[f"{n}|stood"]
        X = [A[k] for k in sorted(A) if k.startswith(f"{n}|X")]
        held = [A[k] for k in sorted(A) if k.startswith(f"{n}|held")]
        t0 = told["beats"] * T
        beat = (steps - t0) / T                                      # beats since the hover's end
        free = beat >= F["go"] - 1e-6
        k0 = int(np.argmax(free)) if free.any() else len(steps) - 1
        # its own up, and ahead: the way it went is read against them
        root = np.array([np.concatenate([x[j][h] for x, h in zip(X, held)]).mean(0) for j in range(len(steps))])
        up = np.array([0.0, 0.0, 1.0])
        if free.any():
            v = gone[min(k0 + 2, len(gone) - 1), 3:6] - gone[k0, 3:6]
        way = (gone[:, 3:6] - gone[k0, 3:6]) / cells
        pitch = 2 * np.arcsin(np.clip(stood[:, 2], -1, 1))
        span = max(0.5, float(np.abs(way[free][:, [0, 2]]).max()) * 1.15) if free.any() else 0.5
        phases = [("hovering, held", -1e9, 0.0), ("held: its flaps narrowed or widened to where it would carry itself, to see how that lifts it", 0.0, F["told"][0][2]), ("held: their middle shifted as well, to see how that turns it", F["told"][0][2], F["told"][1][2]), ("held: brought to where it is in trim", F["told"][1][2], F["go"]),
                  ("let go: it holds itself", F["go"], F["go"] + F["hold"]),
                  # (the run was brought back to here after the first flight, which was sent the other way: what it still holds is the second)
                  ("sent " + ("back" if f.get("pitches") else "downward") + " (the second of the two flights from this state)", F["go"] + F["hold"], 1e9)]
        first = int(np.argmax(beat >= -2.0))
        for j in range(first, len(steps)):
            im = Image.new("RGB", (W, H), (250, 250, 248))
            dr = ImageDraw.Draw(im)
            a = np.array(im)
            # ---- close by: x to the right, z up, about the held rows' middle
            s, cx, cy = 300.0 / cells, 400, 380
            to = lambda p: (int(round(cx + (p[0] - root[j][0]) * s)), int(round(cy - (p[2] - root[j][2]) * s)))
            for x, col in zip(X, ((196, 122, 52), (84, 140, 196), (196, 122, 52), (84, 140, 196))):
                P = x[j]
                for i in range(P.shape[0]):
                    cv2.polylines(a, [np.array([to(p) for p in P[i]], np.int32)], False, col, 2, cv2.LINE_AA)
                for i in range(P.shape[1]):
                    cv2.polylines(a, [np.array([to(p) for p in P[:, i]], np.int32)], False, col, 1, cv2.LINE_AA)
            cv2.line(a, (cx - 260, cy), (cx + 260, cy), (225, 225, 222), 1, cv2.LINE_AA)
            # ---- where it has gone
            ox, oy, sc = 1180, 370, 300.0 / span
            cv2.rectangle(a, (ox - 320, oy - 320), (ox + 320, oy + 320), (228, 228, 224), 1)
            for g in np.arange(-np.floor(span * 4) / 4, np.floor(span * 4) / 4 + 0.01, 0.25 if span < 1.5 else 1.0):
                cv2.line(a, (int(ox + g * sc), oy - 320), (int(ox + g * sc), oy + 320), (238, 238, 234), 1)
                cv2.line(a, (ox - 320, int(oy - g * sc)), (ox + 320, int(oy - g * sc)), (238, 238, 234), 1)
            if j >= k0 and free.any():
                for (name, b0, b1), col in zip(phases[3:], ((120, 120, 120), (40, 140, 90), (190, 70, 60))):
                    sel = (beat >= b0) & (beat <= b1 + 1e-6) & (np.arange(len(beat)) <= j) & free
                    if sel.sum() > 1:
                        cv2.polylines(a, [np.array([(ox + way[q, 0] * sc, oy - way[q, 2] * sc) for q in np.where(sel)[0]], np.int32)], False, col, 3, cv2.LINE_AA)
                cv2.circle(a, (int(ox + way[j, 0] * sc), int(oy - way[j, 2] * sc)), 7, (30, 30, 30), -1, cv2.LINE_AA)
            # ---- its pitch and what was asked
            gx, gy, gw, gh = 120, 826, 1360, 56
            cv2.line(a, (gx, gy), (gx + gw, gy), (200, 200, 196), 1)
            tb = lambda b: int(gx + (b + 2.0) / (beat[-1] + 2.0) * gw)
            for series, col, scale in ((pitch, (30, 30, 30), 1.0), (stood[:, 7], (196, 122, 52), 1.0), (stood[:, 8], (84, 140, 196), 1.0)):
                pts = np.array([(tb(beat[q]), gy - series[q] / 1.0 * gh) for q in range(first, j + 1)], np.int32)
                if len(pts) > 1:
                    cv2.polylines(a, [pts], False, col, 2, cv2.LINE_AA)
            for _, b0, _ in phases[1:]:
                cv2.line(a, (tb(b0), gy - gh), (tb(b0), gy + gh), (215, 215, 210), 1)
            im = Image.fromarray(a)
            dr = ImageDraw.Draw(im)
            now = next(name for name, b0, b1 in phases if b0 <= beat[j] < b1 + 1e-9) if beat[j] < phases[-1][1] else phases[-1][0]
            dr.text((60, 30), f"{n}   lift {'not settled' if told['lift_weight'] is None else round(told['lift_weight'], 2)} of its weight, {cells:.0f} cells", font=big, fill=INK)
            dr.text((60, 72), f"beat {beat[j]:+5.1f}   {now}", font=big, fill=INK)
            dr.text((860, 14), f"where it has gone since it was let go (a square: {'a quarter of a' if span < 1.5 else 'one'} wing length)", font=small, fill=SOFT)
            dr.text((860, 696), f"grey: holding itself   green: sent {'ahead' if f.get('pitches') else 'upward'}   red: sent back", font=small, fill=SOFT)
            dr.text((gx, gy - gh - 30), "black: its pitch (the band is one radian up and down)   orange: the shift asked of its flaps' middle   blue: how much wider it is asked to flap", font=small, fill=SOFT)
            tail = f"aloft {f.get('aloft', 0):.2f} of its free flight;  steered by {f['steer']:+.3f} g" if f.get("steer") is not None else f"aloft {f.get('aloft', 0):.2f} of its free flight; no steering to tell"
            dr.text((60, 114), ("it has a hold on its pitch" if f.get("pitches") else "no hold on its pitch (or may not pitch in its box)") + f";  {tail}", font=small, fill=SOFT)
            proc.stdin.write(np.asarray(im).tobytes())
    proc.stdin.close()
    proc.wait()


if __name__ == "__main__":
    what, *arg = sys.argv[1:]
    k = dict(a.split("=") for a in arg if "=" in a)
    if what == "fly":
        if "lean" in k:                                             # try another greatest lean than `trial3.FLOWN` has
            import trial3 as t3
            t3.FLOWN["most"] = (*t3.FLOWN["most"][:2], float(k["lean"]))
        if "heed" in k:                                             # 0: flown deaf, told nothing (what a steering must read as nothing)
            import trial3 as t3
            t3.FLOWN["heed"] = float(k["heed"])
        np.savez_compressed(arg[0], **fly(arg[1].split(","), float(k.get("cells", 12))))
    else:
        film(dict(np.load(arg[0], allow_pickle=False)), arg[1], int(k.get("fps", 24)))
