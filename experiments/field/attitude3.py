"""ATTITUDE3: what a design's attitude would do in air if it were let go, read with its body held.

    python experiments/field/attitude3.py FOLDER OUT.json [cells=16] [names=alcid,butterfly]     # designs of a saved search, each start's best

Every flight the search has scored was flown with the attitude held by the box, so nothing said whether a design can be flown.  A real
flapping flyer need not be stable to fly: hovering insects are not (their pitch runs away through the moment that going forward makes),
and a butterfly's body pitches with every beat.  What is asked here is what the literature on insects asks (the averaged, linear model
of hover: Taylor and Thomas 2003, Sun and Xiong 2005): about the hover it would have to hold,

  arm      how far the line of its lift passes from its centre of mass, in wing lengths (0: it is in trim);
  shift    how far the middle of its stroke has to be moved to bring that to 0, radians (`TRIM` at most counts as in reach);
  double   how many beats a small upset takes to double, with nothing done about it (``dies_away`` if it does; None also where the
           pitching moment was not a straight line in the wind, `BENT`: not read is not stable);
  gust     the moment a gust of a tenth of its tip's speed makes, over the moment `TRIM` of shift can make: under 1, the drives can hold it.

They come from seven held runs of each design: as it hovers; with a little wind from ahead and from astern, from above and from
below (what going forward and up does to it, read between the two sides); with the middle of its stroke shifted; and with a larger stroke.  The machine is taken at the stroke the search gave
it, and its numbers are brought to the hover by the square of the beat (forces go with it squared, and a force's change with a wind
with it): a design that lifts 2.3 times its weight would hover at 0.66 of that beat.

What is not in it, and is said with every number: the moments that turning itself makes (pitch damping: left out, the upset grows
faster without it); the wings' own weight moving within a beat (a butterfly's body is thrown about by it: the averaged model is at
its worst there); roll and yaw (the box holds a mirror between the two sides)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import design3 as d3                                                # noqa: E402
import evaluate3 as e3                                              # noqa: E402
import flow3 as f3                                                  # noqa: E402
import trial3 as t3                                                 # noqa: E402

G = 9.81
WIND = 0.05                                                         # of the tip's mean speed: the wind a design is held in (at 0.1 the pitching moment was bent, at 0.05 and 0.025 its slope agreed within 3 %: alcid, 12 cells, 2026-12-24)
GUST = 0.1                                                          # of the tip's mean speed: the gust the drives' reach is held against (typed)
SHIFT = 0.1                                                         # radians the middle of its stroke is shifted by (typed)
MORE = 0.1                                                          # the share its stroke is made larger by (typed)
BENT = 0.2                                                          # how far from a straight line through the hover the moments in the two winds may be, for their slope to count (typed; alcid at 12 cells read 0.04 and 0.01, at 16 cells 1.05)
TRIM = 0.3                                                          # radians of shift that count as within a design's reach (typed: a sixth of a stroke of 100 degrees)
BEATS = (8.0, 2.0)                                                  # as `trial3.BEATS` has for air


def mass(D):
    """(kg, where its centre of mass stands from its body's centre [3] m, its moment of inertia in pitch about that centre kg m2): the body
    every machine carries, an even ellipsoid, and its sheets as they are built (not as they stand in mid stroke)."""
    half = np.array(D.body) * D.size
    mb = 4 / 3 * np.pi * np.prod(half) * d3.RHO["water"]
    m, X = [mb], [np.zeros(3)]
    for q in d3.unfold(D).skins:
        P = q.X * D.size
        cell = 0.5 * np.linalg.norm(np.cross(P[1:, 1:] - P[:-1, :-1], P[1:, :-1] - P[:-1, 1:]), axis=-1)
        there = 0.25 * (q.inside[1:, 1:] + q.inside[:-1, 1:] + q.inside[1:, :-1] + q.inside[:-1, :-1]) > 0
        m += list((cell * there * D.areal).reshape(-1))
        X += list((0.25 * (P[1:, 1:] + P[:-1, 1:] + P[1:, :-1] + P[:-1, :-1])).reshape(-1, 3))
    m, X = np.array(m), np.array(X)
    c = (m[:, None] * X).sum(0) / m.sum()
    r = X - c
    return float(m.sum()), c, float(mb * (half[0] ** 2 + half[2] ** 2) / 5 + (m * (r[:, 0] ** 2 + r[:, 2] ** 2)).sum())


def about(M, F, c):
    """A moment about the body's centre, about the point ``c`` instead."""
    return np.asarray(M, float) - np.cross(c, F)


def modes(m, I, Xu, Xw, Zu, Zw, Mu, Mw, g=G):
    """The four ways a hover's upset goes on, for a body of mass ``m`` and pitch inertia ``I``: u forward, w up, q its rate of pitch, and
    its pitch, which leans its lift forward.  Returns (rates 1/s, complex, the fastest growing first)."""
    A = np.array([[Xu / m, Xw / m, 0.0, g], [Zu / m, Zw / m, 0.0, 0.0], [Mu / I, Mw / I, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    v = np.linalg.eigvals(A)
    return v[np.argsort(-v.real)]


def doubles(rates, beat):
    """Beats in which the fastest growing of ``rates`` doubles, at ``beat`` beats a second; None if none grows."""
    r = float(np.max(np.real(rates)))
    return None if r <= 1e-9 else float(np.log(2.0) / r * beat)


def variants(D, up):
    """The seven machines that are held, each with the wind it is held in as a share of its tip's speed [3]: (name, design, wind).  Each is
    the design with its mirror across y, if it has one, and every other image a sheet of its own; the middle of every sheet's stroke is
    shifted the same way round (images in a mirror across z or by half a turn would else be shifted against each other, and pitch nothing)."""
    fwd = np.array([up[2], 0.0, -up[0]])                            # y x up: what a pitch about +y leans the lift towards
    E = d3.unfold(D, keep=("mirror-y",))
    shifted, more = E.copy(), E.copy()
    for m in d3.MEDIA:
        shifted.root[m] = np.array(shifted.root[m], float)
        shifted.root[m][:, 0, 0] += SHIFT
        more.root[m], more.act[m] = np.array(more.root[m], float), np.array(more.act[m], float)
        more.root[m][:, 0, 1:] *= 1.0 + MORE
        more.act[m][:, 0, ..., 1:] *= 1.0 + MORE
    return [("hover", E, np.zeros(3)), ("ahead", E, -WIND * fwd), ("astern", E, WIND * fwd), ("down", E, WIND * up), ("up", E, -WIND * up), ("shift", shifted, np.zeros(3)), ("more", more, np.zeros(3))]


def held(designs, ups, b, cells=16.0, tip=t3.TIP, beats=BEATS, room=0.08, say=False):
    """For each design {variant: dict(force N [3], moment N m [3] about its body's centre, wind m/s [3])}, over the last beats of its own.
    A design is run with its mirror across y if it has one (pitch needs no more), every other image a sheet of its own."""
    out = []
    for D, up in zip(designs, ups):
        V = variants(D, np.asarray(up, float))
        E = [q for _, q, _ in V]
        box = t3.reach(E, "air", b, cells)
        lo, hi = box[:, 0].min(0), box[:, 1].max(0)
        L, o, ax = e3.nest(lo - room * cells, hi + room * cells, E[0].kind, grow=[tuple(np.asarray(v) * cells / 48.0 for v in g) for g in ((16, 16), (72, 72))])
        R = e3.Run([(q, "air") for q in E], cells, L, o, ax, backend=b, tip=tip, far=np.array([w * tip for _, _, w in V]))
        total, last = beats
        ends = [total, total - last] if total - last >= last else [total]      # the beats before the last ones too: does the reading repeat?
        R.to(max(R.own(d, total) for d in range(len(V))), [m for d in range(len(V)) for e in ends for m in R.span(d, last, e)], shapes=False)
        got = {}
        for d, (name, _, w) in enumerate(V):
            dx, dt, rho = d3.units(E[d], "air", cells, R.T[d])
            n = f3.copies(E[d].kind)                                # with a mirror across y the two sides pitch alike, and roll and yaw against each other

            def over(end):
                r = R.reading(d, last, end)
                M = -R.sums(d, last, end)[:, 6:9].sum(0) * rho * dx ** 5 / dt ** 2 * ((0.0, n, 0.0) if n > 1 else (1.0, 1.0, 1.0))
                return r, np.asarray(r["force"], float), M
            r, F, M = over(total)
            got[name] = dict(force=F, moment=M, wind=w * tip * dx / dt, watt=r["muscle"], beat=r["beat"], fine=bool(np.isfinite(F).all() and np.isfinite(M).all()))
            if len(ends) > 1:
                _, got[name]["force_before"], got[name]["moment_before"] = over(ends[1])
        out.append(got)
        if say:
            print(f"  {D.name}: held five ways at {cells:.0f} cells, {R.B.fl.steps} steps", flush=True)
    return out


def read(D, up, got):
    """A design's numbers from its seven held runs (`held`).  A number that could not be had is None, which is not 0."""
    if not all(q["fine"] for q in got.values()):
        return dict(name=D.name, fine=False)
    up = np.asarray(up, float)
    fwd, y = np.array([up[2], 0.0, -up[0]]), np.array([0.0, 1.0, 0.0])
    m, c, I = mass(D)
    W, R = m * G, D.size
    F0, M0 = got["hover"]["force"], about(got["hover"]["moment"], got["hover"]["force"], c)
    lift = float(F0 @ up)
    if lift <= 0.0:
        return dict(name=D.name, fine=False, lift_weight=lift / W)
    k = W / lift                                                    # forces at the hover over forces at the stroke it was given: the beat's square
    beat = got["hover"]["beat"] * np.sqrt(k)

    def slope(one, other, speed):                                   # what a speed of the machine does, at the hover's beat: between the wind from one side and from the other,
        dF = got[one]["force"] - got[other]["force"]                # so that what goes with the wind's square, and what the two runs have not yet settled alike, falls out
        dM = about(got[one]["moment"], got[one]["force"], c) - about(got[other]["moment"], got[other]["force"], c)
        return np.sqrt(k) * np.array([dF @ fwd, dF @ up, dM @ y]) / (2.0 * speed)

    def bent(one, other):                                           # how far the two sides' moments are from being each other's mirror about the hover's, over their difference: 0 for a straight line
        a, b = (float(about(got[n]["moment"], got[n]["force"], c) @ y) for n in (one, other))
        return None if abs(a - b) < 1e-30 else abs(a + b - 2.0 * float(M0 @ y)) / abs(a - b)

    v = float(np.linalg.norm(got["ahead"]["wind"]))
    Xu, Zu, Mu = slope("ahead", "astern", v)                        # a wind from ahead is the machine going forward
    Xw, Zw, Mw = slope("up", "down", v)                             # and one from below, the machine going down: so "up" (a wind from above, going up) less "down"
    arm = float(M0 @ y) / (lift * R)
    turn = (float(about(got["shift"]["moment"], got["shift"]["force"], c) @ y) / (float(got["shift"]["force"] @ up) * R) - arm) / SHIFT
    rates = modes(m, I, Xu, Xw, Zu, Zw, Mu, Mw)
    b = bent("ahead", "astern")                                     # the slope the upset turns on: read only where the moment is a straight line in the wind
    straight = bool(b is not None and b <= BENT)
    gust = abs(Mu) * (GUST / WIND) * v * np.sqrt(k)                 # N m: a gust of a tenth of its tip's speed at the hover, by the slope (at that speed the moment is no longer a straight line: alcid, 12 cells)
    reach = abs(turn) * TRIM * W * R
    return dict(name=D.name, fine=True, lift_weight=lift / W, hover_beat=float(beat), mass=m, inertia=I, centre=c.tolist(), arm=arm, arm_a_radian=float(turn),
                shift=None if abs(turn) < 1e-9 else float(-arm / turn), in_trim_reach=bool(abs(turn) > 1e-9 and abs(arm / turn) <= TRIM),
                slopes=dict(Xu=float(Xu), Xw=float(Xw), Zu=float(Zu), Zw=float(Zw), Mu=float(Mu), Mw=float(Mw)),
                rates=[[float(x.real), float(x.imag)] for x in rates], straight=straight, double=doubles(rates, beat) if straight else None, dies_away=bool(straight and doubles(rates, beat) is None),
                gust=None if reach <= 0 or not straight else float(gust / reach),
                more_lift=float(got["more"]["force"] @ up / lift - 1.0), side=float(F0 @ fwd) / lift, bent=dict(u=bent("ahead", "astern"), w=bent("up", "down")))


def tell(rows):
    for r in rows:
        if not r["fine"]:
            print(f"  {r['name']:11s} not measured")
            continue
        d = "dies away" if r["dies_away"] else "is not read (its moment is no straight line in the wind)" if r["double"] is None else f"doubles in {r['double']:5.1f} beats"
        s = "  -  " if r["shift"] is None else f"{r['shift']:+.2f}"
        print(f"  {r['name']:11s} lift/weight {r['lift_weight']:5.2f}  hovers at {r['hover_beat']:5.1f} Hz  lift passes {r['arm']:+.3f} wing lengths from its centre of mass, {r['arm_a_radian']:+.3f} a radian of shift"
              f" (to trim: {s} rad, {'in' if r['in_trim_reach'] else 'out of'} reach)  an upset {d}  gust over what {TRIM} rad can hold {r['gust'] if r['gust'] is None else round(r['gust'], 2)}")


if __name__ == "__main__":
    import evolve3 as v3
    folder, out, *arg = sys.argv[1:]
    k = dict(a.split("=") for a in arg)
    S = v3.Search(folder)
    names = k.get("names", "alcid,butterfly").split(",")
    picked = []
    for n in names:
        K = S.kinds[n]
        i = max((j for j in range(len(K.Q)) if K.Q[j] and K.Q[j].get("worth") is not None), key=lambda j: K.Q[j]["worth"]) if "index" not in k else int(k["index"])
        picked.append((K.G.make(K.X[i]), np.asarray(K.Q[i]["air"]["force"], float), i))
    b = f3.backend(1, sheets=max(len(d3.unfold(D, keep=("mirror-y",)).skins) for D, _, _ in picked))
    ups = [f * (1.0, 0.0, 1.0) / np.linalg.norm(f * (1.0, 0.0, 1.0)) for _, f, _ in picked]
    got = held([D for D, _, _ in picked], ups, b, float(k.get("cells", 16)), say=True)
    rows = [dict(read(D, up, g), index=i, cells=float(k.get("cells", 16))) for (D, _, i), up, g in zip(picked, ups, got)]
    tell(rows)
    Path(out).write_text(json.dumps(dict(rows=rows, held=[{n: {a: (v.tolist() if isinstance(v, np.ndarray) else v) for a, v in q.items()} for n, q in g.items()} for g in got]), indent=1))
