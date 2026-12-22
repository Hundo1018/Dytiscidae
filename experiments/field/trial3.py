"""What a design of the 3D search is put through, and what it is worth.

    python experiments/field/trial3.py strokes OUT.json        # the starts' muscles, set so that in the flow they make the strokes of their table
    python experiments/field/trial3.py steady OUT.json         # beats, boxes and grids: when does a reading stay

Every machine carries the same body, `VOLUME` of it and as heavy as the water it pushes aside, in the proportions of its start; so what
is compared is the wings.  One trial (`trial`):

  air      it hovers, held: lift (the whole mean force, as the body may be held at any angle) and what the muscles spend
  water    it pulls, held fast in still water: with that it has to leave the water
  swim     it is let go, its attitude held, and swims where its strokes take it: speed, and what a metre costs

The five numbers a design is judged by (`FIVE`) are the lift over the weight, the lift a watt, the speed in water, the energy a metre and
the pull in water over the weight in air.  `worth` makes one number of them.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import design3 as d3                                                # noqa: E402
import evaluate3 as e3                                              # noqa: E402
import flow3 as f3                                                  # noqa: E402
import machine3 as m3                                               # noqa: E402

VOLUME, G = 1.0e-5, 9.81                                            # m3 of body (10 g in water's density), m/s2
CELLS, TIP = 48.0, 0.1                                              # cells a wing length; the tip's mean speed, cells a step
BEATS = dict(air=(4.0, 2.0), held=(2.0, 1.0), swim=(4.0, 2.0))      # beats of each part, and how many at its end are read
FIVE = ("lift_weight", "lift_watt", "speed", "metre", "pull_weight")
# each number counts half where it reaches this: the weight carried; what hovering animals of 0.3 to 1.5 g lift a watt (Zheng et al. 2013,
# 0.28 N/W; Nakata & Liu 2012, 0.3); half a metre a second and 0.05 J a metre, one body weight carried as far; the weight pulled out
HALF = dict(lift_weight=1.0, lift_watt=0.3, speed=0.5, metre=0.05, pull_weight=1.0)


def carry(D, volume=VOLUME):
    """The same design with the body every machine carries."""
    D = D.copy()
    D.body = tuple(np.array(D.body) * (volume / (4 / 3 * np.pi * np.prod(D.body) * D.size ** 3)) ** (1 / 3))
    return D


def wings(D):
    """Mass of all its sheets, kg."""
    a = 0.0
    for q in D.skins:
        X = q.X
        cell = 0.5 * np.linalg.norm(np.cross(X[1:, 1:] - X[:-1, :-1], X[1:, :-1] - X[:-1, 1:]), axis=-1)
        a += (cell * (0.25 * (q.inside[1:, 1:] + q.inside[:-1, 1:] + q.inside[1:, :-1] + q.inside[:-1, :-1]) > 0)).sum() * (0.5 if q.whole else 1.0)
    return a * D.size ** 2 * D.areal * f3.copies(D.kind)


def weight(D):
    """In air, N."""
    return (4 / 3 * np.pi * np.prod(D.body) * D.size ** 3 * d3.RHO["water"] + wings(D)) * G


# ---------------------------------------------------------------- boxes
def reach(designs, medium, b, cells=CELLS, frames=20, beats=2.0, damp=1.5):
    """[design, 2, 3]: the box each design's sheets and body sweep over a beat with no flow (drag in its place, as in `design3.dry`), in finest
    cells about its origin.  All of them at once, each at its own beat."""
    M = []
    for D in designs:
        E = D.copy()
        E.act["air"], E.root["air"], E.beat["air"] = D.act[medium], D.root[medium], D.beat["air"]
        M.append(d3.machine(E, "air", cells, (0, 0, 0), damp=damp))
    B = m3.Batch([dict(tiles=(1, 1, 1))], [dict(sheets=m["sheets"]) for m in M], nu=0.01, backend=b, sponge=0)
    T = np.array([m["period"] for m in M])
    for i, D in enumerate(designs):
        if D.turn:
            B.bodies[i, 6] = 2 * np.pi * D.turn / float(T[i])
    n = int(T.max() // frames)
    B.dry(int(T.max() * beats) - n * frames)
    out = np.zeros((len(designs), 2, 3))
    for i, D in enumerate(designs):
        c, s, r = abs(np.cos(np.radians(D.lean))), abs(np.sin(np.radians(D.lean))), np.array(D.body) * cells
        out[i, 1] = [np.hypot(c * r[0], s * r[2]), r[1], np.hypot(s * r[0], c * r[2])]
        out[i, 0] = -out[i, 1]
    for _ in range(frames):
        B.dry(n)
        S = b.get(B.S[B.cur][:, :3])
        for i, D in enumerate(designs):
            for k, q in enumerate(M[i]["sheets"]):
                P = S[2 * i + k, :, :q.n1 * q.n2].T[q.near.reshape(-1) > 0.05]
                if D.turn:                                          # it goes all the way round
                    w = np.hypot(P[:, 0], P[:, 1])
                    P = np.stack([np.concatenate([w, -w]), np.concatenate([w, 0 * w]), np.concatenate([P[:, 2]] * 2)], -1)
                out[i, 0], out[i, 1] = np.minimum(out[i, 0], P.min(0)), np.maximum(out[i, 1], P.max(0))
    return out


def groups(designs, boxes, most=48):
    """The designs in batches of one symmetry and like boxes: [(indices, lo, hi)]."""
    out = []
    for kind in dict.fromkeys(D.kind for D in designs):
        at = [i for i, D in enumerate(designs) if D.kind == kind]
        at.sort(key=lambda i: float(np.prod(boxes[i, 1] - boxes[i, 0] + 16)))
        n = max(1, -(-len(at) // most))
        for part in np.array_split(at, n):
            out.append(([int(i) for i in part], boxes[part, 0].min(0), boxes[part, 1].max(0)))
    return out


# ---------------------------------------------------------------- the starts' strokes, in the flow
def first(y, t):
    """The first harmonic of a series over whole beats, y = Re(c exp(2 pi i t)); and the mean."""
    return 2 * np.mean(y * np.exp(-2j * np.pi * t)), float(np.mean(y))


def stroke(R, d, k):
    """(time in beats, sweep, lead) of sheet ``k`` of job ``d`` over its last beat, in degrees; of a machine that turns, in the turning frame."""
    D, sh = R.jobs[d][0], R.M[d]["sheets"][k]
    X = R.places(d, k)
    t = np.array(R.at)[-len(X):]
    if D.turn:
        at = R.M[d]["at"]
        X = np.array([d3.turn_z(x - at, -360.0 * D.turn * n / R.T[d]) + at for x, n in zip(X, t)])
    sweep, lead = d3.angles(X, sh.X0)
    return t / R.T[d], np.unwrap(sweep, period=360), lead


def strokes(b, names=None, cells=CELLS, rounds=5, beats=2.6, gain=0.7, say=True):
    """Set the starts' drives so that in air each makes the stroke of its table: how far the tip sweeps, about which middle, and how far the
    chord leads, a quarter of a beat ahead.  In water they stay at the table's own values: the load is twenty times that in air, a wing that
    is right for air gives way, and to drive its root until the tip has its stroke again only makes it whip.
    Returns {name: dict(root, act, got)}, ``got`` for both."""
    names = list(names or d3.HOW)
    D = {n: carry(d3.fitted(n)) for n in names}
    got = {n: {} for n in names}
    for kind in dict.fromkeys(D[n].kind for n in names):
        mine = [n for n in names if D[n].kind == kind]
        for r in range(rounds):
            jobs = [(n, m) for n in mine for m in (d3.MEDIA if r == rounds - 1 else ("air",))]
            if r in (0, 2):
                box = np.concatenate([reach([D[n] for n in mine], m, b, cells) for m in d3.MEDIA])     # both, for the last round
                L, o, ax = e3.nest(box[:, 0].min(0) - 0.08 * cells, box[:, 1].max(0) + 0.08 * cells, kind)
            R = e3.Run([(D[n], m) for n, m in jobs], cells, L, o, ax, backend=b, tip=TIP)
            R.go(beats)
            for d, (n, m) in enumerate(jobs):
                got[n][m] = []
                for k, q in enumerate(d3.HOW[n]["strokes"][m]):
                    if not q["flap"]:
                        got[n][m].append(None)
                        continue
                    t, sweep, lead = stroke(R, d, k)
                    s, mid = first(sweep, t)
                    l, _ = first(lead, t)
                    p = 2 * np.pi * q.get("phase", 0.0)
                    want_s, want_l = q["flap"] / 2 * np.exp(-1j * p), q["feather"] * np.exp(1j * (np.pi / 2 - p))
                    got[n][m].append(dict(flap=float(np.ptp(sweep)), first=float(2 * abs(s)), late=float(np.degrees(np.angle(want_s / s))), mid=mid, lead=float(abs(l)), ahead=float(np.degrees(np.angle(l / s))), want=dict(q)))
                    if r == rounds - 1 or m == "water":
                        continue
                    more = gain * np.pi / 180 * np.array([want_s - s, want_l - l if q["feather"] else 0.0])
                    five = np.stack([np.array([gain * np.radians(q.get("mid", 0.0) - mid), 0.0]), more.real, -more.imag, 0 * more.real, 0 * more.real], 1)
                    if "along" in q:                                # muscles that turn the trailing edge up make the chord lead less
                        D[n].act[m][k, 0] += np.outer(q["along"], five[0])
                        D[n].act[m][k, 1] -= np.outer(q["along"], five[1])
                    else:
                        D[n].root[m][k] += five
            if say:
                off = [g["first"] / g["want"]["flap"] - 1 for n in mine for g in got[n]["air"] if g]
                print(kind, "round", r, "sweep off by", " ".join(f"{v:+.0%}" for v in off), flush=True)
    return {n: dict(root={m: np.round(D[n].root[m], 5).tolist() for m in d3.MEDIA}, act={m: np.round(D[n].act[m], 5).tolist() for m in d3.MEDIA}, got=got[n]) for n in names}


def begin(name):
    """A start as the search takes it up: its table's stroke in the flow, the body every machine carries."""
    return carry(d3.fitted(name))


# ---------------------------------------------------------------- the trial
def spent(r):
    """The power of a reading: what each drive puts in; none takes back what it has spent."""
    return r["muscle"]


def read(R, d, beats, end=None):
    r = R.reading(d, beats, end)
    r["watt"] = spent(r)
    s = R.log[-1][d, :, 2]
    r["outside"] = float(sum(q[d, :, 2].sum() for q in R.log))
    r["fine"] = bool(np.isfinite(r["force"]).all() and np.isfinite(r["watt"]) and np.isfinite(s).all())
    return r


def trial(designs, b, cells=CELLS, tip=TIP, most=48, parts=("air", "water"), beats=None, room=0.08, grow=((16, 16), (72, 72)), keep=False, say=False):
    """A list of dicts, a design each: the five numbers and what they come from.  A number that could not be had is None."""
    T, beats = [dict(weight=weight(D), wings=wings(D)) for D in designs], dict(BEATS, **(beats or {}))
    runs = {}
    for medium in parts:
        boxes = reach(designs, medium, b, cells)
        for at, lo, hi in groups(designs, boxes, most):
            t0 = time.time()
            L, o, ax = e3.nest(lo - room * cells, hi + room * cells, designs[at[0]].kind, grow=[tuple(np.asarray(v) * cells / 48.0 for v in g) for g in grow])
            R = e3.Run([(designs[i], medium) for i in at], cells, L, o, ax, backend=b, tip=tip)
            if medium == "air":
                R.go(beats["air"][0], shapes=keep)
                for d, i in enumerate(at):
                    T[i]["air"] = read(R, d, beats["air"][1])
            else:
                R.go(beats["held"][0], shapes=keep)
                for d, i in enumerate(at):
                    T[i]["held"] = read(R, d, beats["held"][1])
                if beats["swim"][0]:
                    R.free([T[i]["wings"] for i in at])
                    R.go(beats["swim"][0], shapes=keep)
                    for d, i in enumerate(at):
                        T[i]["swim"] = dict(read(R, d, beats["swim"][1]), pace=R.pace(d, beats["swim"][1]).tolist(), before=R.pace(d, 1.0).tolist())
            if keep:
                runs[medium] = runs.get(medium, []) + [(at, R)]
            if say:
                n = R.B.fl.cells() * R.B.fl.steps
                print(f"{medium}: {len(at)} {designs[at[0]].kind}, {R.B.fl.cells() / len(at) / 1e3:.0f} k nodes a step each, {time.time() - t0:.1f} s, {n / (time.time() - t0) / 1e9:.1f} G/s", flush=True)
    for q in T:
        five(q)
    return (T, runs) if keep else T


def five(q):
    """The five numbers of one trial, from its parts."""
    q.update({k: None for k in FIVE})
    if q.get("air", {}).get("fine"):
        lift = float(np.linalg.norm(q["air"]["force"]))
        q["lift_weight"], q["lift_watt"] = lift / q["weight"], lift / max(q["air"]["watt"], 1e-9)
    if q.get("held", {}).get("fine"):
        q["pull_weight"] = float(np.linalg.norm(q["held"]["force"])) / q["weight"]
    if q.get("swim", {}).get("fine") and np.isfinite(q["swim"]["pace"]).all():
        q["speed"] = float(np.linalg.norm(q["swim"]["pace"]))
        q["metre"] = q["swim"]["watt"] / max(q["speed"], 1e-3)
    q["worth"] = worth(q)
    return q


def worth(q):
    """One number, 0 .. 1: the geometric mean of x / (1 + x), x each number over the value at which it counts half (for the energy a metre the
    other way round).  No number makes up for another that is missing; one more of what is there always counts, but less and less."""
    x = [q.get(k) for k in FIVE]
    if any(v is None for v in x):
        return None
    x = [HALF[k] / max(v, 1e-9) if k == "metre" else v / HALF[k] for k, v in zip(FIVE, x)]
    return float(np.exp(np.mean([np.log(max(v, 1e-6) / (1 + v)) for v in x])))


def line(name, q):
    v = lambda k, f: "   -  " if q[k] is None else format(q[k], f)
    return (f"{name:22s} lift/weight {v('lift_weight', '6.2f')}  lift a watt {v('lift_watt', '6.3f')} N/W  swims {v('speed', '6.2f')} m/s  {v('metre', '6.3f')} J/m  pull/weight {v('pull_weight', '6.2f')}  worth {v('worth', '6.3f')}")


if __name__ == "__main__":
    what, out, *arg = sys.argv[1:]
    b = f3.backend(1)
    if what == "strokes":
        r = strokes(b, arg or None)
        Path(out).write_text(json.dumps(r))
        for n, q in r.items():
            for m in d3.MEDIA:
                for k, g in enumerate(q["got"][m]):
                    if g:
                        w = g["want"]
                        print(f"{n:10s} {m:5s} sheet {k}: sweep {g['first']:6.1f} of {w['flap']}, from end to end {g['flap']:6.1f}, middle {g['mid']:+5.1f} of {w.get('mid', 0):+}, lead {g['lead']:5.1f} of {w['feather']}, ahead by {g['ahead']:+.0f} deg", flush=True)
    elif what == "starts":
        names = arg or list(d3.HOW)
        T = trial([begin(n) for n in names], b, say=True)
        Path(out).write_text(json.dumps(dict(zip(names, T)), default=lambda v: v.tolist() if isinstance(v, np.ndarray) else float(v)))
        for n, q in zip(names, T):
            print(line(n, q), flush=True)
