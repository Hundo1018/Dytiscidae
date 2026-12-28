"""Hand-made and fitted bodies in the air: how much of a still twin's fall does each not fall, and is that the body's doing or
the tank's?

    python experiments/field/run_open_air.py run OUT.npz GDIV BODY,BODY,... [--tank NX NY DROP] [--periods 8] [--which both]
        [--shifts 0,0.1,0.2,0.3] [--slow 2] [--tether] [--code SHA12]
    python experiments/field/run_open_air.py table OUT.json TRACES.npz [MORE.npz ...]
    python experiments/field/run_open_air.py check OUT.json GDIV BODY
    python experiments/field/run_open_air.py accept OUT.json GDIV BODY
    python experiments/field/run_open_air.py grid OUT.json GDIV BODY,BODY,... [--fine 6]

``run`` lets each body go aloft, moving and still (``--which moving`` or ``still``: one of the two, for a machine where one takes
long), all in one batch, and keeps the traces.  ``table`` pairs each body's two traces, from whichever files they are in, and
reads them.  A body is

* a hand-made sheet by its name (`cross2d.hand_body`): "V10" the inverted V, "U10" the V, "A6" an arch, "F0" flat, "V10@0.04"
  at another strain, "V10~0.25" with a quarter wavelength of phase from the apex to an end;
* ``seed``: what `cross2d.seed_sheet`'s vector decodes to;
* ``fit:FILE.json:NAME``: what a vector found by fit_shape.py decodes to;
* ``row:FILE.jsonl:N``: design N of a pilot or a search.

The tank is the search's own for the air (`cross2d.AIR_NX`, `AIR_NY`, a body let go `cross2d.DROP` cells above the water)
unless ``--tank`` names another: 644 602 250 has 280 cells of air to each side of the body and 230 above it, and says how
much of a reading is the walls'.  (Until 2026-12-22 ``--tank`` set the afloat tank's size, which the air episodes stopped
using that afternoon: the files in results/c2d_open were computed before that and are what they say.)

``--shifts``: each body let go from each of these starts, cells to the side.  ``--slow 2``: half the time step (the same motion
in twice the steps).  With ``--tank`` they are what a body that keeps its height is asked before it counts (修訂十五).
``--tether``: every body's height is held and its lift weighed (`cross2d.read_lift`, 修訂十七); ``table`` then needs no twin.

``check`` asks one body all that a body is asked before it counts as one that flies (`BARS`, 修訂十七): its lift from four
starts, at half the time step, on a grid twice as fine and in the open tank; sixteen periods of free flight in the open tank;
and whether it is a body that could exist (`cross2d_verify.read`, over the held flight).

``accept`` asks whether the lift of a held body is to be believed at all (修訂十七之二), of a body whose flight is worth a look:
held up, actuated and still, let go for sixteen periods, and held up on a grid twice as fine.  It ends with status 1 when a
still body carries more than the air it displaces, when the lift says one thing and the free flight another, or when the
finer grid gives another lift (by more than 0.2): a search that ranks by it does not follow then.

``grid`` asks whether a search on this grid ranks bodies as a grid twice as fine does (修訂十八): the lift of every body named, and
again on the finer grid of ``--fine`` of them, the three best, the worst and some between.  It ends with status 1 when the
two do not put them in one order.

The table's readings: ``hold`` after each whole period (the share of the still twin's fall until then that the body has not
fallen), ``hold_late`` (`cross2d.read_late`: over the second half only) and ``carried`` (`carried`: the lift over the weight
that the body's own rise says it had over the second half, whatever speed it came in with).  Of held bodies: ``lift``, and
the lift between the middles of each two periods.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def body(spec, c):
    if spec == "seed":
        return c.decode2(c.seed_sheet()[None])
    if spec.startswith("fit:"):
        _, path, name = spec.split(":")
        got = json.loads(Path(path).read_text())[name]
        return c.decode2(np.array(got["z"], float)[None], to_the_edge=got.get("rep", 2) >= 3)
    if spec.startswith("row:"):
        _, path, i = spec.split(":")
        rows = [json.loads(l) for l in open(path)]
        r = next(r for k, r in enumerate(rows) if r.get("i", k) == int(i))
        return c.decode2(np.array(r["z"], float)[None], to_the_edge=r.get("rep", 2) >= 3)
    return c.hand_body(spec)


def glide(out, gdiv, specs, told=(0.0, 1.0), res=1, slow=1.0):
    """Bodies let go at the speed a wing needs and told to glide (`cross2d._evaluate`'s episode ``S``), each holding the shape it
    was made in (told 0) and the one it holds for this (told 1; the same for a body that has none): lift over drag, both
    over the weight, how far each went and how far it fell.  ``O6``, a disc, is the null: nothing lifts it."""
    import cross2d as c
    c.regime(gdiv)
    D, t0 = c.join(*[dict(b, pose=b.get("pose", np.zeros_like(b["solid"]))) for b in (body(s, c) for s in specs)]), time.time()
    n = len(specs)
    on = np.repeat(np.asarray(told, float), n)
    try:
        c.resolution(res)
        S = c._run(c.join(*([D] * len(told))), "launch", c.GLIDE_PERIODS, lambda t: 0.0, hold=lambda t: on * float(np.clip(t / 0.1, 0.0, 1.0)), speed=c.V_GLIDE, slow=slow)
        ratio, lift, drag, read = c.read_path(S, c.PERIOD * slow, slow)
    finally:
        c.resolution(1)
    near = lambda v: None if not np.isfinite(v) else round(float(v), 4)
    rows = [dict(body=s.split("/")[-1], told=float(t), failed=bool(S["failed"][k]), ratio=near(ratio[k]), lift=near(lift[k]), drag=near(drag[k]), periods_read=near(read[k]), went=round(float(S["x"][-1, k] - S["x"][0, k]) / res, 1),
                 fell=round(float(S["y"][0, k] - S["y"][-1, k]) / res, 1), turned_deg=round(float(np.degrees(S["pitch"][-1, k] - S["pitch"][0, k])), 1), fastest=round(float(min(S["fast"][k], 9.0)), 3))
            for k, (t, s) in enumerate((t, s) for t in told for s in specs)]
    for r in rows:
        print(r, flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(dict(g_div=float(gdiv), speed=float(c.V_GLIDE), res=res, slow=slow, bodies=rows, code=hashlib.sha256(Path(c.__file__).read_bytes()).hexdigest()[:12], wall_s=round(time.time() - t0, 1)), indent=1))
    return rows


def carried(t, y, gain_a_period):
    """Lift over weight of a free body over the second half of its flight, from its mean heights over whole periods (120
    readings each): one more than what its speed gained a period over what a free fall gains.  It takes in the drag of a
    fall, which a body that sinks lives on, and it is short by the air the body has to speed up with it (some 14% of the
    difference from 1, for a sheet as long as the design domain)."""
    n = len(y) // 120
    m = np.asarray(y[:120 * n], float).reshape(n, 120).mean(1)
    v = np.diff(m)                                              # cells a period, from the middle of one period to the next
    k = n // 2
    return 1.0 + float(v[-1] - v[k - 1]) / (len(v) - k) / gain_a_period


def run(out, gdiv, specs, tank=None, periods=8, which="both", shifts=(0.0,), slow=1.0, tether=False):
    import cross2d as c
    c.representation(2)
    c.regime(gdiv, drop=None if tank is None else int(tank[2]))
    if tank is not None:
        c.AIR_NX, c.AIR_NY = int(tank[0]), int(tank[1])
    D = c.join(*[body(s, c) for s in specs])
    D, shift = c.join(*([D] * len(shifts))), np.repeat(np.asarray(shifts, float), len(specs))
    specs = [s if v == 0.0 else f"{s} +{v:g}" for v in shifts for s in specs]
    n, on = len(specs), dict(both=(1.0, 0.0), moving=(1.0,), still=(0.0,))[which]
    gain = np.repeat(np.asarray(on), n)
    t = time.time()
    R = c._run(c.join(*([D] * len(on))), "aloft", periods, lambda t: gain * float(np.clip(t / 0.1, 0.0, 1.0)), slow=float(slow), shift=np.tile(shift, len(on)), tether=bool(tether))
    about = dict(g_div=float(gdiv), gravity_number=round(float(c.gravity_number()), 4), tank=[int(c.AIR_NX), int(c.AIR_NY)], drop=int(c.DROP), periods=float(periods), slow=float(slow), tether=bool(tether),
                 fall_a_period=float(c.gravity() * c.PERIOD ** 2), steps_a_period=int(round(c.PERIOD * slow)), code=hashlib.sha256(Path(c.__file__).read_bytes()).hexdigest()[:12], wall_s=round(time.time() - t, 1))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, about=json.dumps(about), name=np.array(list(specs) * len(on)), on=gain, t=R["t"], x=R["x"], y=R["y"], wet=R["wet"], pitch=R["pitch"], gained=R["gained"], failed=R["failed"], fast=R["fast"],
                        cells=(np.tile(D["solid"].sum((1, 2)), len(on))), density=np.tile(D["density"], len(on)))
    print(about, dict(bodies=n, which=which, not_computed=int(R["failed"].sum())), flush=True)


# What a body is asked before it counts as one that flies (PREREG_CROSS2D.md 修訂十七, written before the first was asked).
BARS = dict(lift=(">=", 1.0), lift_slow2=(">=", 0.9), lift_fine=(">=", 0.9), lift_spread=("<=", 0.05), lift_open=(">=", 0.9), carried_16=(">=", 0.95), turned_deg=("<=", 45.0),
            elastic_strain=("<=", 0.2), smallest_area=(">=", 0.5), nodes_inside=("<=", 0))
OPEN = (644, 602, 250)                                          # the open tank: its size, and how far over the water a body is let go


def lift_of(c, D, periods=8, on=1.0, slow=1.0, res=1, tank=None, **kw):
    """The lift of each body of ``D``, held up (None where it could not be computed), and its traces; ``on``: 0 for a body whose
    actuation is off; ``res``: on a grid so many times as fine (`cross2d.resolution`: sixteen times the work at 2); ``tank``:
    in one of that size, let go so far over the water, and not in the search's own."""
    g = c.G_DIV
    try:
        c.regime(g, drop=None if tank is None else tank[2])
        c.resolution(res)
        if tank is not None:
            c.AIR_NX, c.AIR_NY = tank[0] * res, tank[1] * res
        R = c._run(D, "aloft", periods, lambda t: on * float(np.clip(t / 0.1, 0.0, 1.0)), slow=slow, tether=True, **kw)
        return [None if bad else float(v) for v, bad in zip(c.read_lift(R, periods / 2.0, c.PERIOD * slow, slow), R["failed"])], R
    finally:
        c.resolution(1)
        c.regime(g)


def check(out, gdiv, spec, D=None, periods=8, free_periods=16):
    """All of `BARS` for one body, by its name or as ``decode`` returns it (``D``).  A reading of an episode that could not be
    computed is missing, and a bar with a missing reading is not passed."""
    import cross2d as c
    import cross2d_verify as cv
    D = body(spec, c) if D is None else D
    shifts, X, t0 = np.array([0.0, 0.1, 0.2, 0.3]), [], time.time()

    def look(w, k):
        if k % 75 == 0:
            X.append(w.X.numpy()[0].copy())
    c.regime(gdiv)
    four, R = lift_of(c, c.join(*([D] * len(shifts))), periods, shift=shifts, probe=look, book=(0.0, float(periods)))
    _, area, inside = cv.read(np.array(X), D["solid"][0], float(c.H0))
    twice, _ = lift_of(c, D, periods, slow=2.0)
    fine, _ = lift_of(c, D, periods, res=2)
    wide, _ = lift_of(c, D, periods, tank=OPEN)
    c.regime(gdiv, drop=OPEN[2])
    c.AIR_NX, c.AIR_NY = OPEN[0], OPEN[1]
    F = c._run(D, "aloft", free_periods, lambda t: float(np.clip(t / 0.1, 0.0, 1.0)))
    fall = float(c.gravity() * c.PERIOD ** 2)
    c.regime(gdiv)
    lost, all_four = bool(F["failed"][0]), None not in four
    got = dict(lift=four[0], lift_slow2=twice[0], lift_fine=fine[0], lift_spread=max(four) - min(four) if all_four else None, lift_open=wide[0], carried_16=None if lost else carried(F["t"], F["y"][:, 0], fall),
               turned_deg=None if lost else float(np.degrees(np.abs(F["pitch"][:, 0] - F["pitch"][0, 0]).max())), elastic_strain=float(R["strain"][0]), smallest_area=area, nodes_inside=inside)
    ok = {q: got[q] is not None and bool(got[q] >= at if how == ">=" else got[q] <= at) for q, (how, at) in BARS.items()}
    free = None if lost else dict(rose=[round(float(F["y"][min(120 * T, len(F["y"])) - 1, 0] - F["y"][0, 0]), 2) for T in range(1, free_periods + 1)], sideways=round(float(F["x"][-1, 0] - F["x"][0, 0]), 2))
    res = dict(body=spec, g_div=float(gdiv), open_tank=list(OPEN), read={q: None if v is None else round(float(v), 4) for q, v in got.items()}, lift_from_each_start=four, bars={q: list(v) for q, v in BARS.items()}, ok=ok, flies=all(ok.values()),
               free=free, code=hashlib.sha256(Path(c.__file__).read_bytes()).hexdigest()[:12], wall_s=round(time.time() - t0, 1))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    print({k: res[k] for k in ("body", "read", "flies", "wall_s")}, "not passed:", [q for q, v in ok.items() if not v], flush=True)
    return res


def accept(out, gdiv, spec, periods=8, free_periods=16):
    """Whether `cross2d.read_lift` may be used: (1) the body held up with its actuation off reads the air it displaces over its
    weight, to 0.01; (2) a body said to carry its weight is not sinking at the end of a free flight, and one said to carry less
    than 0.9 of it is (sinking: its mean speed over the last two periods is downwards); (3) on a grid twice as fine the lift is
    the same to 0.2.  The mean lift of a body that beats is a small part of the force's swing in a stroke, a fiftieth for the
    hand-made V, so that what a grid gets wrong in the one it need not get wrong by as little in the other."""
    import cross2d as c
    D, t0 = body(spec, c), time.time()
    c.regime(gdiv)
    lift, H = lift_of(c, c.join(D, D), periods, on=np.array([1.0, 0.0]))
    F = c._run(D, "aloft", free_periods, lambda t: float(np.clip(t / 0.1, 0.0, 1.0)))
    (fine,), _ = lift_of(c, D, periods, res=2)
    fall = float(c.gravity() * c.PERIOD ** 2)
    m = F["y"][:120 * free_periods, 0].reshape(free_periods, 120).mean(1)
    air, lost = (1.0 / 800.0) / float(D["density"][0]), None in lift or fine is None or bool(F["failed"][0])
    speed = float(m[-1] - m[-3]) / 2.0
    ok = dict(computed=not lost, still=not lost and abs(lift[1] - air) <= 0.01, same=not lost and not (lift[0] >= 1.0 and speed < 0.0) and not (lift[0] < 0.9 and speed >= 0.0),
              grid=not lost and abs(fine - lift[0]) <= 0.2)
    near = lambda v: None if v is None else round(v, 4)
    res = dict(body=spec, g_div=float(gdiv), lift=near(lift[0]), lift_still=near(lift[1]), lift_fine=near(fine), air_displaced=round(air, 4), free_last_speed=round(speed, 3), free_carried=round(carried(F["t"], F["y"][:, 0], fall), 4),
               free_heights=[round(float(v - m[0]), 2) for v in m], held_drift=[round(float(H["y"][-120:, k].mean() - H["y"][:120, k].mean()), 2) for k in (0, 1)], ok=ok, accepted=all(ok.values()),
               code=hashlib.sha256(Path(c.__file__).read_bytes()).hexdigest()[:12], wall_s=round(time.time() - t0, 1))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    print(res, flush=True)
    return res


def spread_picks(values, n):
    """Which ``n`` of ``values`` to weigh again: the three highest, the lowest, and the rest evenly from between (all of them when
    there are no more than ``n``).  Highest first; one that is None is never picked."""
    order = [i for i in np.argsort([-np.inf if v is None else v for v in values])[::-1] if values[i] is not None]
    if len(order) <= n:
        return [int(i) for i in order]
    at = [0, 1, 2] + [int(round(v)) for v in np.linspace(2, len(order) - 1, n - 2)[1:]]
    return [int(order[k]) for k in at]


def grid(out, gdiv, specs, fine=6, periods=8, bodies=None):
    """Whether the order this grid puts bodies in is the order a grid twice as fine puts them in.  Written before it was run
    (PREREG_CROSS2D.md 修訂十八): over the bodies weighed on both, the rank correlation is at least 0.8, the best here is one of the
    best two there, and the lifts differ by 0.2 or less at the median."""
    import cross2d as c
    from scipy.stats import spearmanr
    Ds, t0 = [body(s, c) if bodies is None else bodies[k] for k, s in enumerate(specs)], time.time()
    c.regime(gdiv)
    coarse, _ = lift_of(c, c.join(*Ds), periods)
    t1 = time.time()
    pick = spread_picks(coarse, fine)
    again, _ = lift_of(c, c.join(*[Ds[i] for i in pick]), periods, res=2)
    both = [(coarse[i], v) for i, v in zip(pick, again) if v is not None]
    a, b = np.array(both).T if len(both) > 2 else (np.zeros(0), np.zeros(0))
    rho = float(spearmanr(a, b)[0]) if len(a) else None
    ok = dict(computed=len(both) == len(pick) > 2, order=rho is not None and rho >= 0.8, best=bool(len(a)) and int(np.argmax(a)) in np.argsort(b)[::-1][:2].tolist(), size=bool(len(a)) and float(np.median(np.abs(a - b))) <= 0.2)
    near = lambda v: None if v is None else round(float(v), 4)
    res = dict(g_div=float(gdiv), lift={s: near(v) for s, v in zip(specs, coarse)}, finer={specs[i]: [near(coarse[i]), near(v)] for i, v in zip(pick, again)}, rank_correlation=near(rho),
               median_difference=near(np.median(np.abs(a - b))) if len(a) else None, ok=ok, passed=all(ok.values()), code=hashlib.sha256(Path(c.__file__).read_bytes()).hexdigest()[:12], wall_s=[round(t1 - t0, 1), round(time.time() - t1, 1)])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    print(res, flush=True)
    return res


def table(out, files):
    import cross2d as c
    moving, still, about = {}, {}, []
    for f in files:
        d = np.load(f)
        about.append(dict(json.loads(str(d["about"])), file=Path(f).name))
        for k, (name, on) in enumerate(zip(d["name"], d["on"])):
            (moving if on > 0 else still)[str(name)] = {q: (d[q] if q == "t" else d[q][..., k]) for q in ("t", "x", "y", "wet", "pitch", "gained", "failed", "fast", "cells", "density") if q in d}
    same = {(a["g_div"], tuple(a["tank"]), a["drop"], a.get("slow", 1.0), a.get("tether", False)) for a in about}
    if len(same) > 1:
        raise ValueError(f"these files are of different tanks, gravities or time steps: {same}")
    rows = []
    fall = about[0].get("fall_a_period") or 0.025 ** 2 / 40.0 / about[0]["g_div"] * 3000.0 ** 2      # cells a period, gained a period (files from before it was kept)
    if about[0].get("tether"):
        for name, A in list(moving.items()) + [(f"{q}, still", S) for q, S in still.items()]:
            end = int(round(float(A["t"][-1])))
            v = A["gained"][:120 * end].reshape(end, 120).mean(1) * about[0]["steps_a_period"]      # speed gained, cells a period, on average over each
            rows.append(dict(name=name, cells=int(A["cells"]), density=round(float(A["density"]), 3), failed=bool(A["failed"]),
                             lift=None if A["failed"] else round(1.0 + float(v[-1] - v[end // 2 - 1]) / (end - end // 2) / fall, 4),
                             by_period=None if A["failed"] else {f"{T}-{T + 1}": round(1.0 + float(v[T] - v[T - 1]) / fall, 3) for T in range(1, end)},
                             sideways=round(float(A["x"][-1] - A["x"][0]), 2), turned_deg=round(float(np.degrees(A["pitch"][-1] - A["pitch"][0])), 1), fastest=round(float(min(A["fast"], 9.0)), 3)))
            print(rows[-1], flush=True)
        Path(out).write_text(json.dumps(dict(runs=about, bodies=rows), indent=1))
        return
    for name in moving:
        if name not in still:
            print(name, "has no still twin yet")
            continue
        A, S = moving[name], still[name]
        m = min(len(A["t"]), len(S["t"]))
        t, ya, ys = A["t"][:m], A["y"][:m], S["y"][:m]
        wet = np.flatnonzero((A["wet"][:m] > 0.05) | (S["wet"][:m] > 0.05))
        k = int(wet[0]) if len(wet) else m - 1
        lost = bool(A["failed"]) or bool(S["failed"])
        hold = lambda T: float((ya[int(np.argmin(np.abs(t - T)))] - ys[int(np.argmin(np.abs(t - T)))]) / max(ys[0] - ys[int(np.argmin(np.abs(t - T)))], 1e-6))
        rows.append(dict(name=name, cells=int(A["cells"]), density=round(float(A["density"]), 3), failed=lost, read_until=round(float(t[k]), 2),
                         still_fell=round(float(ys[0] - ys[k]), 2), moving_rose=round(float(ya[k] - ya[0]), 2), hold=None if lost else round(hold(t[k]), 4),
                         hold_late=None if lost else round(float(c.read_late(ya[:, None], ys[:, None], [k])[0]), 4),
                         carried=None if lost or k < 479 else round(carried(t[:k + 1], ya[:k + 1], fall), 4),
                         by_period=None if lost else {str(T): round(hold(T), 3) for T in range(1, int(round(t[k])) + 1)},
                         sideways=round(float(A["x"][k] - A["x"][0]), 2), turned_deg=round(float(np.degrees(A["pitch"][k] - A["pitch"][0])), 1), fastest=round(float(min(A["fast"], 9.0)), 3)))
        print({q: v for q, v in rows[-1].items()}, flush=True)
    Path(out).write_text(json.dumps(dict(runs=about, bodies=rows), indent=1))


if __name__ == "__main__":
    a, kw = sys.argv, {}
    if "--code" in a:
        k = a.index("--code")
        got = hashlib.sha256((Path(__file__).resolve().parent / "cross2d.py").read_bytes()).hexdigest()[:12]
        if got != a[k + 1]:
            sys.exit(f"cross2d.py is {got}, not {a[k + 1]}: not run")
        del a[k:k + 2]
    if "--tether" in a:
        kw["tether"] = True
        a.remove("--tether")
    if "--tank" in a:
        k = a.index("--tank")
        kw["tank"] = tuple(int(v) for v in a[k + 1:k + 4])
        del a[k:k + 4]
    for name, key, cast in (("--periods", "periods", float), ("--which", "which", str), ("--slow", "slow", float), ("--shifts", "shifts", lambda v: tuple(float(x) for x in v.split(",")))):
        if name in a:
            k = a.index(name)
            kw[key] = cast(a[k + 1])
            del a[k:k + 2]
    if a[1] == "run":
        run(a[2], float(a[3]), a[4].split(","), **kw)
    elif a[1] == "table":
        table(a[2], a[3:])
    elif a[1] == "check":
        check(a[2], float(a[3]), a[4])
    elif a[1] == "glide":                                        # [--res 2]: on a grid twice as fine too
        res = 1
        if "--res" in a:
            k = a.index("--res")
            res = int(a[k + 1])
            del a[k:k + 2]
        glide(a[2], float(a[3]), a[4].split(","), res=res, **{k: v for k, v in kw.items() if k == "slow"})
    elif a[1] == "accept":
        sys.exit(0 if accept(a[2], float(a[3]), a[4])["accepted"] else 1)
    elif a[1] == "grid":                                         # the bodies by run_stage_ceiling.py's names for a start (``fit:FILE:NAME@STRAIN``), or "starts": run_blocks.py's own
        import cross2d as c
        import run_blocks as rb
        import run_stage_ceiling as rc
        fine = 6
        if "--fine" in a:
            k = a.index("--fine")
            fine = int(a[k + 1])
            del a[k:k + 2]
        c.representation(3)
        names = (rb.SEEDS if a[4] == "starts" else a[4]).split(",")
        D = [c.decode(rc.start_vector(q, c)[None]) for q in names]
        sys.exit(0 if grid(a[2], float(a[3]), [q.split(":")[-1] for q in names], fine, bodies=D)["passed"] else 1)
    else:
        sys.exit(f"unknown command {a[1]}")
