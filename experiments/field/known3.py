"""FLOW3 against answers that are known from elsewhere, and the gate that paid work has to pass.

    python experiments/field/known3.py run OUT.json [still closure plate cup camber moth ring speed]
    python experiments/field/known3.py read OUT.json          # the bars, one by one
    python experiments/field/known3.py keep OUT.json          # write what `cleared` looks for (known3.json)

`cleared()` says why a paid run may not start, or nothing: the bars must have been passed by the very `flow3.h` and
`machine3.py` that would run.  The bars were written down on 2026-12-23, before the first of these runs:

  still    a machine that holds still in still fluid: no force (1e-6 of 1/2 rho U^2 S)
  closure  in a closed box the fluid's momentum is what the machine gave it, within 1 %
  plate    reciprocating flat plate, Re 4,905 (Gehrke & Mulleners 2021, cases G-hi and G-mid of PREREG_PZ): lift 0.85 .. 1.15 of the measured
  cup      hollow half sphere, open side to the stream: drag coefficient 1.42 +- 15 %, and at least 3 times that of the closed side
  camber   thin plate of 5 % camber lifts more than the flat one at 4 and 8 degrees
  moth     hovering hawkmoth: lift within 15 % of its weight, 14.7 mN; a wing that bends lifts 10 .. 30 % more than a stiff one
  speed    at least 15 G node updates a second, wings and bodies included (RTX PRO 6000)

What was settled after the first runs, and so is no blind test:

  moth     The bar did not say whose lift it means.  The computation it leans on, Nakata & Liu 2012 (Proc. R. Soc. B 279:722, table 1), has
           15.4 mN with stiff wings and 18.4 mN with wings that bend, both moved alike at the root: 1.05 and 1.25 of the weight.  Both
           halves of the bar can only be meant of that if the first is about the stiff wings, and so it is read.
           How the wing turns about its span in time is drawn in their figure 1 and not given in numbers.  Here it turns quickly at the ends
           of the stroke (`square` = 2).  Turned like a sine it lifts less, 12.6 and 16.7 mN, and the wing that bends gains 33 %.
           Its natural frequency was first taken as 65 a second in a vacuum; that is its value in air (86 in a vacuum), and its mass was
           spread evenly where the measured radius of the second moment is 0.383 R.  With both wrong the gain was 42 to 52 %.
  ring     no bar, a comparison: the clamped wing rings slower in air than in a vacuum by 26.5 % (Sims, Palazotto & Norris 2010, Int. J.
           Micro Air Vehicles 2:119).  Here it is 19.5 %, where strip theory gives 18.1 % for a wing of this mass and mode: the flow's part
           is right to a tenth, and what is missing is a lighter tip, which no source gives.
"""
from __future__ import annotations

import hashlib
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

KEPT = HERE / "known3.json"


def stamp():
    """What the bars were passed by."""
    return {n: hashlib.sha256((HERE / n).read_bytes()).hexdigest()[:16] for n in ("flow3.h", "machine3.py")}


# ---------------------------------------------------------------- plate that goes to and fro
def hermite(X, Y, D, t):
    X, Y, D, t = (np.asarray(v, float) for v in (X, Y, D, t))
    i = np.clip(np.searchsorted(X, t, side="right") - 1, 0, len(X) - 2)
    h = X[i + 1] - X[i]
    s = (t - X[i]) / h
    return (2 * s ** 3 - 3 * s ** 2 + 1) * Y[i] + (s ** 3 - 2 * s ** 2 + s) * D[i] * h + (3 * s ** 2 - 2 * s ** 3) * Y[i + 1] + (s ** 3 - s ** 2) * D[i + 1] * h


def plate_course(case, c, T, n=(25, 9)):
    """[T, n1, n2, 3] of the plate, chord ``c`` cells, over one cycle of ``T`` steps; the rig's own frame (stroke axis z, lift along +z)."""
    k = json.loads((HERE.parent / "flapper" / "px" / f"pz_kin_{case}.json").read_text()) if not (HERE / f"pz_kin_{case}.json").exists() else json.loads((HERE / f"pz_kin_{case}.json").read_text())
    tau = np.arange(T) / T
    half = tau >= 0.5
    A = np.radians(hermite(k["X"], k["Y"], k["D"], np.where(half, tau - 0.5, tau)))
    g = np.where(half, np.pi / 2 - A, A - np.pi / 2)
    phi = -(k["stroke_pp"] / 2) * np.cos(2 * np.pi * tau)
    r, y = np.meshgrid(np.linspace(k["R0"], k["R0"] + k["R"], n[0]) / k["c"] * c, (np.linspace(0.5, -0.5, n[1]) - k["pitch_axis_from_le"]) * c, indexing="ij")
    P = np.stack([np.broadcast_to(r, (T, *n)), -np.sin(g)[:, None, None] * y, np.cos(g)[:, None, None] * y], -1)      # Rx(gamma) (r, 0, y)
    co, si = np.cos(phi)[:, None, None], np.sin(phi)[:, None, None]
    return np.stack([co * P[..., 0] - si * P[..., 1], si * P[..., 0] + co * P[..., 1], P[..., 2]], -1), k


def plate(b, c=16.0, tip=0.1, cycles=6, keep=3, cases=("G-hi", "G-mid", "G-eff"), re=None, grow=None, smag=0.02):
    full = plate_course(cases[0], c, 8)[1]
    R = (full["R0"] + full["R"]) / full["c"] * c
    T = int(round(2 * np.pi * R / tip / 8)) * 8                      # 180 degrees each way
    tables = [plate_course(q, c, T) for q in cases]
    lo, hi = np.min([t.min((0, 1, 2)) for t, _ in tables], 0), np.max([t.max((0, 1, 2)) for t, _ in tables], 0)
    g = grow or ((0.8, 0.8), ((2.2, 2.2, 3.0), 2.2), ((5.0, 5.0, 7.0), 5.0))
    L, o, _ = e3.nest(lo, hi, "open", grow=[tuple(np.asarray(v) * c for v in q) for q in g])
    U = 2 * np.pi * full["R2"] / full["c"] * c / T                   # mean speed at the second moment's radius
    n = tables[0][0].shape[1:3]
    machines = [dict(sheets=[m3.Sheet.plain(t[0] + o, 1.0, 1.0, (100.0, 100.0, 50.0), fixed=np.full(n, 2), closed=(False,) * 4)], kind="open") for t, _ in tables]
    B = m3.Batch(L, machines, nu=U * c / (re or full["re"]), smag=smag, backend=b)
    for i, (t, _) in enumerate(tables):
        B.drive(2 * i, t + o)
    every, looks = 2 ** (len(L) - 1), 48
    step = T // looks // every * every
    t0, trace = time.time(), []
    for k in range(int(np.ceil(cycles * T / step))):
        B.advance(step // every)
        trace.append(-B.read()[:, 0, 5] / step / (0.5 * full["R"] / full["c"] * c * c * U * U))
    t0 = time.time() - t0
    trace = np.array(trace)
    t = (np.arange(len(trace)) + 1) * step / T
    mean = lambda a, e: trace[(t > a + 1e-9) & (t <= e + 1e-9)].mean(0)
    out = {}
    for i, (_, k) in enumerate(tables):
        cl = float(mean(cycles - keep, cycles)[i])
        out[cases[i]] = dict(lift=cl, measured=k["cl_measured_stated"], ratio=cl / k["cl_measured_stated"], by_cycle=[float(mean(q, q + 1)[i]) for q in range(cycles)], trace=[round(float(v), 4) for v in trace[-2 * looks:, i]])
    return dict(cases=out, chord=c, period=T, speed=U, updates=B.fl.cells() / len(cases), seconds=t0)


# ---------------------------------------------------------------- half sphere
def cup_points(a, n=(17, 15)):
    """A grid over a half sphere of radius ``a``: the square's points on the disc, then up on to the sphere at even arcs; the pole at -x."""
    u, v = np.meshgrid(np.linspace(-1, 1, n[0]), np.linspace(-1, 1, n[1]), indexing="ij")
    x, y = u * np.sqrt(1 - v ** 2 / 2), v * np.sqrt(1 - u ** 2 / 2)
    r = np.hypot(x, y)
    th = r * np.pi / 2
    k = np.where(r > 1e-9, np.sin(th) / np.maximum(r, 1e-9), np.pi / 2)
    return a * np.stack([-np.cos(th), x * k, y * k], -1)


def cup(b, a=20.0, U=0.08, re=2.0e4, time_=60.0, skip=20.0, smag=0.02):
    P = cup_points(a)
    far = [(U, 0, 0), (-U, 0, 0)]                                     # the pole is at -x: a stream along +x meets the closed side, one along -x the open
    L, o, _ = e3.nest(P.min((0, 1)) - [0.3 * a, 0, 0], P.max((0, 1)) + [0.6 * a, 0, 0], "open", grow=[(1.0 * a, 1.0 * a), (2.5 * a, 2.5 * a), (6.0 * a, 6.0 * a)])
    nu = U * 2 * a / re
    B = m3.Batch(L, [dict(sheets=[m3.Sheet.plain(P + o, 1.0, 1.0, (100.0, 100.0, 50.0), fixed=np.ones(P.shape[:2], int), closed=(False,) * 4)], kind="open", far=q) for q in far], nu=nu, smag=smag, backend=b)
    every, D = 2 ** (len(L) - 1), 2 * a
    step, got = int(D / U / 4 / every), []
    t0 = time.time()
    for _ in range(int(time_ * 4)):
        B.advance(step)
        got.append(-B.read()[:, 0, 3] / (step * every) / (0.5 * U * U * np.pi * a * a))
    got = np.array(got)
    cut = got[int(skip * 4):]
    cd = dict(closed=float(cut[:, 0].mean()), open=float(-cut[:, 1].mean()))
    return dict(cd, ratio=cd["open"] / cd["closed"], swing=[float(v) for v in cut.std(0)], reynolds=re, radius=a, updates=B.fl.cells() / 2, seconds=time.time() - t0)


# ---------------------------------------------------------------- flat and cambered plate in a stream
def camber(b, c=32.0, U=0.08, re=1.0e4, aspect=4.0, angles=(4.0, 8.0), camber_=0.05, time_=16.0, skip=8.0, smag=0.02):
    n = (17, 13)
    s, xi = np.meshgrid(np.linspace(0, aspect / 2 * c, n[0]), np.linspace(0, 1, n[1]), indexing="ij")
    M, lo, hi = [], np.full(3, 1e9), np.full(3, -1e9)
    shapes = []
    for h in (0.0, camber_):
        for al in np.radians(angles):
            z = 4 * h * xi * (1 - xi) * c
            x = (xi - 0.25) * c
            P = np.stack([x * np.cos(al) + z * np.sin(al), s, -x * np.sin(al) + z * np.cos(al)], -1)
            shapes.append(P)
            lo, hi = np.minimum(lo, P.min((0, 1))), np.maximum(hi, P.max((0, 1)))
    L, o, _ = e3.nest(lo, hi, "mirror-y", grow=[((0.4 * c, 0, 0.4 * c), (0.8 * c, 0.4 * c, 0.4 * c)), (1.5 * c, (3 * c, 1.5 * c, 1.5 * c)), (4 * c, 4 * c)])
    for P in shapes:
        M.append(dict(sheets=[m3.Sheet.plain(P + o, 1.0, 1.0, (100.0, 100.0, 50.0), fixed=np.ones(n, int))], kind="mirror-y", far=(U, 0, 0)))
    B = m3.Batch(L, M, nu=U * c / re, smag=smag, backend=b)
    every, q = 2 ** (len(L) - 1), 0.5 * U * U * c * c * aspect / 2
    step, got = int(c / U / 4 / every), []
    t0 = time.time()
    for _ in range(int(time_ * 4)):
        B.advance(step)
        got.append(-B.read()[:, 0, 3:6] / (step * every) / q)
    f = np.array(got)[int(skip * 4):].mean(0)
    k = len(angles)
    return dict(angles=list(angles), flat=dict(lift=f[:k, 2].tolist(), drag=f[:k, 0].tolist()), cambered=dict(lift=f[k:, 2].tolist(), drag=f[k:, 0].tolist()), reynolds=re, aspect=aspect, seconds=time.time() - t0)


# ---------------------------------------------------------------- hovering hawkmoth
MOTH_HARD = 1.9832e-3                                               # the scale of its stiffness that `design3.tune` finds for 86 a second (tests/test_flow3.py); 1.8284e-3 until 2026-12-23, when the elastic force was made the slope of an energy (with that the wing now rings at 82.6)


def moth_design():
    """The table's hawkmoth at its own size: wing 49.6 mm, 26.1 beats a second, 115 degrees; both wings 0.092 g; first natural
    frequency 86 a second in a vacuum (Sims et al. 2010; the 65 of O'Hara 2012 is what remains of it in air)."""
    D = d3.start("hawkmoth")
    D.size, D.areal, D.stiff = 0.0496, 0.046e-3 / 8.7e-4, 86.0 / 26.1
    D.speed["air"] = 26.1 * 2 * np.radians(D.beat["air"]) * D.size
    D.hard = MOTH_HARD
    for q in (D.root, D.act):                                       # each case moves it in its own way
        q["air"][:] = 0
    return D


def moth_course(X0, T, flap, feather, hinge, square=0.0):
    """[T, n1, n2, 3]: the wing as one piece, beaten about its root and turned about its span, the leading edge ahead.  ``square``: 0 for a
    turn like a sine, larger for one that is quick at the ends of the stroke and rests in between (the C of Eldredge's law)."""
    w = 2 * np.pi * np.arange(T) / T
    phi, th = np.radians(flap) / 2 * np.cos(w), -np.radians(feather) * (np.tanh(square * np.sin(w)) / np.tanh(square) if square else np.sin(w))
    x, y, z = np.moveaxis(X0 - hinge, -1, 0)
    c, s = np.cos(th)[:, None, None], np.sin(th)[:, None, None]
    x, z = c * x + s * z, -s * x + c * z
    y = np.broadcast_to(y, x.shape)
    c, s = np.cos(phi)[:, None, None], np.sin(phi)[:, None, None]
    return np.stack([x, c * y - s * z, s * y + c * z], -1) + hinge


def moth(b, cells=48.0, beats=6, tip=0.1, feathers=(40.0, 48.0), held=0.12, smag=0.02, grow=((16, 16), (72, 72)), square=2.0, flap=1.0):
    """Wings as stiff as can be and wings that bend, moved alike at the root."""
    D = moth_design()
    T = d3.period(D, "air", cells, tip)
    sh = d3.sheets(D, "air", cells, T, tip)[0]
    s = np.interp(np.linspace(0, 1, sh.n1), d3.U, D.skins[0].s)
    hinge = np.array([0.0, D.skins[0].X[0, 0, 1] * cells, 0.0])
    course = [moth_course(sh.X0, T, D.beat["air"] * flap, q, hinge, square) for q in feathers]
    lo, hi = np.min([c.min((0, 1, 2)) for c in course], 0), np.max([c.max((0, 1, 2)) for c in course], 0)
    body = np.array(D.body) * cells
    lo, hi = np.minimum(lo, [-0.45 * cells, 0, -0.45 * cells]) - 0.05 * cells, np.maximum(hi, [0.45 * cells, 0, 0.45 * cells]) + 0.05 * cells
    L, o, _ = e3.nest(lo, hi, D.kind, grow=[tuple(np.asarray(v) * cells / 48.0 for v in g) for g in grow])
    jobs = [(D, "air")] * (2 * len(feathers))
    R = e3.Run(jobs, cells, L, o, backend=b, tip=tip, smag=smag)
    out = {}
    for i, m in enumerate(R.M):                                     # the machines' sheets are driven at the root, or all over
        q = m["sheets"][0]
        rows = sh.n1 if i < len(feathers) else max(2, int((s < held).sum()))
        q.fx[:] = 0
        q.fx[:rows] = 2
        fx = np.zeros(m3.SN, np.float32)
        fx[:rows * sh.n2] = 2
        R.b.put(R.B.P[2 * i, m3.FIX], fx)
        R.B.drive(2 * i, course[i % len(feathers)] + o)
    t0 = time.time()
    R.go(beats)
    for i in range(len(jobs)):
        r, r1 = R.reading(i, 1.0), R.reading(i, 1.0, end=beats - 1.0)
        sweep, lead = d3.angles(R.places(i) - 0.0, sh.X0 + o)
        up = float(np.hypot(r["force"][0], r["force"][2]))
        out[("stiff" if i < len(feathers) else "bends") + f" {feathers[i % len(feathers)]:.0f}"] = dict(lift_mN=1e3 * up, along=[float(v) * 1e3 for v in r["force"]], beat_before=1e3 * float(np.hypot(r1["force"][0], r1["force"][2])),
            flow_mW=1e3 * r["flow"], sweep=float(np.ptp(sweep)), lead=float(np.ptp(lead) / 2), lead_out=float(np.ptp(d3.angles(R.places(i), sh.X0 + o, out=0.88)[1]) / 2))
    return dict(cases=out, weight_mN=14.7, cells=cells, period=T, updates=R.B.fl.cells() / len(jobs), rows_held=int((s < held).sum()), seconds=time.time() - t0)


def ring(b, cells=48.0, tip=0.1, push=0.004, rounds=6):
    """The clamped wing given a push and left to ring, in a vacuum and in air: the two frequencies, from the times the tip passes its rest."""
    D = moth_design()
    sh = d3.sheets(D, "air", cells, d3.period(D, "air", cells, tip), tip)[0]
    g = 0.35 * cells
    L, o, _ = e3.nest(sh.X0.min((0, 1)) - g, sh.X0.max((0, 1)) + g, "open", grow=((16, 16), (48, 48)))
    out = {}
    for wet in (0, 1):
        R = e3.Run([(D, "air")], cells, L, o, backend=b, tip=tip, smag=0.0)
        q = R.M[0]["sheets"][0]
        n = np.cross(q.X0[-1, 0] - q.X0[0, 0], q.X0[0, -1] - q.X0[0, 0])
        n /= np.linalg.norm(n)
        r = (q.X0[..., 1] - q.X0[0, 0, 1]) / np.ptp(q.X0[..., 1])
        v = np.zeros((3, m3.SN), np.float32)
        v[:, :q.n1 * q.n2] = ((push * r ** 2 * (q.fx == 0))[..., None] * n).reshape(-1, 3).T
        R.b.put(R.B.S[R.B.cur][0, 3:6], v)
        want = d3.period(D, "air", cells, tip) / D.stiff              # steps a round, dry
        j, k, at, y = q.n2 // 3, 2 * R.every, [], []
        while not at or at[-1] < rounds * want:
            (R.B.advance if wet else R.B.dry)(k // R.every if wet else k)
            at.append((at[-1] if at else 0) + k)
            y.append(float((R.B.places(0)[0][-1, j] - q.X0[-1, j]) @ n))
        at, y = np.array(at, float), np.array(y)
        c = np.where(np.sign(y[1:]) != np.sign(y[:-1]))[0]
        z = at[c] - y[c] * (at[c + 1] - at[c]) / (y[c + 1] - y[c])
        rate = (len(z) - 1) / 2 / (z[-1] - z[0])
        out["air" if wet else "vacuum"] = float(rate * d3.period(D, "air", cells, tip) * 26.1)
    return dict(hertz=out, slower=1 - out["air"] / out["vacuum"], cells=cells)


# ---------------------------------------------------------------- nothing from nothing, and what is given is there
def still(b, cells=48.0):
    """The starts with a mirror, their muscles off, in fluid at rest: the largest force on any part, over 1/2 rho U^2 S of its own beat."""
    jobs = [(d3.fitted(n), m) for n in d3.HOW for m in d3.MEDIA if d3.fitted(n).kind == "mirror-y"]
    for D, _ in jobs:
        for q in (D.root, D.act):
            for m in q:
                q[m][:] = 0
    L, o, ax = e3.nest(np.full(3, -1.1 * cells), np.full(3, 1.3 * cells), "mirror-y")
    R = e3.Run(jobs, cells, L, o, ax, backend=b)
    R.go(0.1)
    S = np.array([sum(q.area for q in m["sheets"]) for m in R.M])
    f = np.array([R.series(d)[2][:, :, 3:6].sum(0) / R.at[-1] for d in range(len(jobs))])
    return dict(force=float((np.abs(f).max((1, 2)) / (0.5 * 0.1 ** 2 * S)).max()), machines=len(jobs), steps=R.at[-1])


def closure(b, steps=1200, look=75):
    """A heavy sheet that flies free and a light one that beats about its clamped root beside a body, in a closed box: the fluid's momentum
    against what the readings say it was given, the worst difference at any look over the most that was given at any."""
    import flow3_bench as fb
    body = m3.ellipsoid_marks((7, 3, 3), at=(8, 0, 6), nu=0.005)
    M = [dict(sheets=[fb.sheet(mass=q, D=d, fixed=c)], kind="periodic", body=body, at=(24.0, 24.0, 24.0)) for q, d, c in ((25.0, (1200.0, 240.0, 200.0), 0), (0.2, (56.0, 11.0, 9.0), 2))]
    B = m3.Batch([dict(tiles=(6, 6, 12))], M, nu=0.005, sponge=0, backend=b)
    off, most = np.zeros(2), np.zeros(2)
    for _ in range(steps // look):
        B.advance(look)
        r = B.read(False)
        for d in range(2):
            q = B.fl.state(0, d)
            has, given = ((1 + q[..., 0])[..., None] * q[..., 1:4]).sum((0, 1, 2), dtype=np.float64), r[d, :, 3:6].sum(0)
            off[d], most[d] = max(off[d], np.abs(has - given).max()), max(most[d], np.abs(given).max())
    return dict(off=float((off / most).max()), heavy=float(off[0] / most[0]), light=float(off[1] / most[1]), given=most.tolist(), steps=steps)


def speed(b, machines=96):
    import flow3_bench as fb
    r = fb.coupled(b, int(machines))
    return dict(rate=r["rate"], machines=int(machines), solver=r["solver"])


# ---------------------------------------------------------------- run, read, keep
CASES = ("still", "closure", "plate", "cup", "camber", "moth", "ring", "speed")


def bars(r):
    """[(what, its reading, passed)] of a run's results; a case that was not run counts as not passed."""
    out = []
    add = lambda n, what, f, ok: out.append((what, None, False) if n not in r else (what, f(r[n]), bool(ok(r[n]))))
    add("still", "a machine that holds still: force over 1/2 rho U^2 S at most 1e-6", lambda q: q["force"], lambda q: q["force"] <= 1e-6)
    add("closure", "the fluid's momentum is what it was given, within 1 %", lambda q: q["off"], lambda q: q["off"] <= 0.01)
    for c in ("G-hi", "G-mid"):
        add("plate", f"plate that goes to and fro, {c}: lift 0.85 .. 1.15 of the measured", lambda q: q["cases"][c]["ratio"], lambda q: 0.85 <= q["cases"][c]["ratio"] <= 1.15)
    add("cup", "hollow half sphere, open side: drag coefficient 1.42 +- 15 %", lambda q: q["open"], lambda q: abs(q["open"] / 1.42 - 1) <= 0.15)
    add("cup", "  and at least 3 times that of the closed side", lambda q: q["ratio"], lambda q: q["ratio"] >= 3)
    add("camber", "5 % camber lifts more than flat, at 4 and at 8 degrees", lambda q: [a - f for a, f in zip(q["cambered"]["lift"], q["flat"]["lift"])], lambda q: all(a > f for a, f in zip(q["cambered"]["lift"], q["flat"]["lift"])))
    pick = lambda q, w: q["cases"][w + " 48"]["lift_mN"]
    add("moth", "hawkmoth, stiff wings: lift 14.7 mN +- 15 %", lambda q: pick(q, "stiff"), lambda q: abs(pick(q, "stiff") / 14.7 - 1) <= 0.15)
    add("moth", "  and wings that bend 10 .. 30 % more", lambda q: pick(q, "bends") / pick(q, "stiff") - 1, lambda q: 0.10 <= pick(q, "bends") / pick(q, "stiff") - 1 <= 0.30)
    add("speed", "at least 15 G node updates a second, wings and bodies included", lambda q: q["rate"] / 1e9, lambda q: q["rate"] >= 15e9)
    return out


def run(out, names, b, **k):
    r = json.loads(Path(out).read_text()) if Path(out).exists() else {}
    if r.get("stamp") != stamp():
        r = dict(stamp=stamp())
    for n in names or CASES:
        t = time.time()
        r[n] = globals()[n](b, **k)
        r[n]["wall"] = time.time() - t
        Path(out).write_text(json.dumps(r, default=float))
    return r


def tell(r):
    for what, got, ok in bars(r):
        show = "not run" if got is None else ", ".join(f"{v:.3g}" for v in got) if isinstance(got, list) else f"{got:.3g}"
        print(f"  [{'ok' if ok else 'FAIL'}] {what}: {show}", flush=True)


def cleared():
    """Why a paid run may not start, as a sentence; nothing when it may."""
    if not KEPT.exists():
        return "FLOW3 has not been held against its known answers (known3.py run, then keep)"
    r = json.loads(KEPT.read_text())
    if r.get("stamp") != stamp():
        return "flow3.h or machine3.py is not the one that passed its known answers: run them again"
    bad = [w for w, _, ok in bars(r) if not ok]
    return "these known answers are missed: " + "; ".join(bad) if bad else ""


if __name__ == "__main__":
    what, out, *arg = sys.argv[1:]
    if what == "run":
        k = {a.split("=")[0]: float(a.split("=")[1]) for a in arg if "=" in a}
        tell(run(out, [a for a in arg if "=" not in a], f3.backend(1), **k))
    elif what == "read":
        tell(json.loads(Path(out).read_text()))
    elif what == "keep":
        r = json.loads(Path(out).read_text())
        for c in r.get("plate", {}).get("cases", {}).values():
            c.pop("trace", None)
        KEPT.write_text(json.dumps(r, indent=0))
        tell(r)
