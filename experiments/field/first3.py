"""Step 5 of the search in 3D: the eleven starts through the whole trial.

    python experiments/field/first3.py scan OUT.json          # each at 2 speeds and 4 stiffnesses, as it is and pressed flat
    python experiments/field/first3.py press OUT.json         # each as it is and pressed flat, at the speeds and stiffness that did best
    python experiments/field/first3.py ranks OUT.json         # 40 designs near the starts on three grids: is the coarse one enough to rank them
    python experiments/field/first3.py tune OUT.json          # each at 3 speeds in air, 4 in water and 4 stiffnesses: where the search takes it up
    python experiments/field/first3.py keep OUT.json          # write that to starts3d_fit.json
    python experiments/field/first3.py tell OUT.json          # tables of any of them

Where a design belongs (`cell`), in three questions: along which way it beats, seen from the force it makes; whether the same sheets work in
air and in water; and how many pieces beat, a wing that is cut in two counting as two.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import design3 as d3                                                # noqa: E402
import worth3                                                       # noqa: E402
import genome3 as g3                                                # noqa: E402
import trial3 as t3                                                 # noqa: E402

SPEEDS, STIFF = (1.0, 1.6), (1.0, 4.0, 16.0, 64.0)


def plain(v):
    return v.tolist() if isinstance(v, np.ndarray) else float(v) if isinstance(v, np.floating) else int(v) if isinstance(v, np.integer) else bool(v) if isinstance(v, np.bool_) else str(v)


def cell(q, D):
    """(way, same, pieces) of a trial ``q`` of design ``D``.  way: 0 the force lies across the beat (it is lift), 1 between, 2 along it (it is
    pushed off); same: 1 if at least half of the work is done by the same sheets in both media; pieces: of the whole machine, at most 6."""
    if not (q.get("air", {}).get("fine") and q.get("held", {}).get("fine")):
        return None
    f = np.asarray(q["air"]["force"], float)
    c = np.degrees(np.arccos(np.clip(abs(f @ np.asarray(q["air"]["way"])) / max(np.linalg.norm(f), 1e-12), 0, 1)))
    a, w = (np.maximum(np.asarray(q[m]["sheets"], float), 0) for m in ("air", "held"))
    same = np.minimum(a / max(a.sum(), 1e-12), w / max(w.sum(), 1e-12)).sum() >= 0.5
    return int(c < 60) + int(c < 30), int(same), min(g3.count(D)[1], 6)


def scan(b, names=None):
    jobs = [(n, pressed, u, s) for n in names or d3.HOW for pressed in (0, 1) for u in SPEEDS for s in STIFF]
    D = []
    for n, pressed, u, s in jobs:
        d = g3.flat(n) if pressed else t3.begin(n)
        d.speed, d.hard = {m: v * u for m, v in d.speed.items()}, d.hard * s
        D.append(d)
    T = t3.trial(D, b, say=True)
    return [dict(name=n, flat=p, speed_times=u, stiff_times=s, cell=cell(q, d), **q) for (n, p, u, s), d, q in zip(jobs, D, T)]


SHORT = dict(air=(3.0, 1.5), held=(2.0, 1.0), swim=(3.0, 1.5))
PLACES = dict(air=(1.3, 1.8, 2.5), water=(0.5, 0.8, 1.2, 1.7))


def tune(b, names=None):
    """Every start at other speeds and stiffnesses, in air and in water apart, because a machine has two speeds but one stiffness."""
    out = []
    for m, speeds in PLACES.items():
        jobs = [(n, u, s) for n in names or d3.HOW for u in speeds for s in STIFF]
        D = []
        for n, u, s in jobs:
            d = t3.begin(n)
            d.speed[m], d.hard = d.speed[m] * u, d.hard * s
            D.append(d)
        out += [dict(name=n, medium=m, speed_times=u, stiff_times=s, **q) for (n, u, s), q in zip(jobs, t3.trial(D, b, parts=(m,), beats=SHORT, say=True))]
    return dict(tune=out)


def together(rows, name):
    """[(worth, speed in air, in water, stiffness, trial)] of a start, best first: each reading in air with each in water of the same stiffness."""
    mine = [q for q in rows if q["name"] == name]
    out = []
    for a in (q for q in mine if q["medium"] == "air"):
        for w in (q for q in mine if q["medium"] == "water" and q["stiff_times"] == a["stiff_times"]):
            q = worth3.five({k: v for k, v in dict(a, held=w.get("held", {}), swim=w.get("swim", {})).items() if k not in worth3.FIVE})
            if w["speed"] is None:                                  # (too fast to tell how fast)
                q.update(speed=None, metre=None, worth=None)
            if q["worth"] is not None:
                out.append((q["worth"], a["speed_times"], w["speed_times"], a["stiff_times"], q))
    return sorted(out, key=lambda v: -v[0])


def ranks(b, count=40, seed=5, ways=((32.0, SHORT), (48.0, SHORT), (48.0, t3.BEATS), (72.0, SHORT))):
    rng = np.random.default_rng(seed)
    names = [n for n in d3.HOW if d3.HOW[n]["kind"] == "mirror-y"]
    G = {n: g3.Genome(n) for n in names}
    D = []
    for i in range(count):
        n = names[i % len(names)]
        g = rng.normal(size=G[n].n)
        g[G[n].at["machine"]] *= 2.0
        D.append(G[n].make(g))
    out = dict(names=[d.name for d in D], ways=[], seconds=[], trials=[])
    for c, beats in ways:
        t = time.time()
        out["trials"].append(t3.trial(D, b, cells=c, most=40 if c < 60 else 20, beats=beats, say=True))
        out["ways"].append(f"{c:.0f} cells, {sum(v[0] for v in beats.values()):.0f} beats")
        out["seconds"].append(time.time() - t)
        print(out["ways"][-1], f"{time.time() - t:.0f} s", flush=True)
    return out


def enters(best, names):
    """The rule of the plan: a start goes into the search if it is alone in its cell or among the first three in one of the five numbers.
    ``best``: {name: (trial, design)}."""
    cells = {n: tuple(cell(*best[n])) for n in names}
    out = {}
    for n in names:
        why = ["alone in its cell"] if sum(c == cells[n] for c in cells.values()) == 1 else []
        for k in worth3.FIVE:
            order = sorted(names, key=lambda m: (1 if k == "metre" else -1) * best[m][0][k])
            if n in order[:3]:
                why.append(f"{k} no. {order.index(n) + 1}")
        out[n] = (cells[n], why)
    return out


def tell(r):
    if isinstance(r, dict) and "tune" in r:
        best = {}
        for n in dict.fromkeys(q["name"] for q in r["tune"]):
            for w, a, u, s, q in together(r["tune"], n)[:3]:
                print(t3.line(n, q), f" at speed x{a} in air and x{u} in water, stiffness x{s:.0f}")
            best[n] = (together(r["tune"], n)[0][-1], t3.begin(n))
        for n, (c, why) in enters(best, list(best)).items():
            print(f"{n:10s} cell {c}: {'in, ' + '; '.join(why) if why else 'out'}")
        return
    if isinstance(r, dict):
        from scipy.stats import spearmanr
        g = r["ways"]
        print("seconds", dict(zip(g, np.round(r["seconds"], 1))))
        for k in worth3.FIVE + ("worth",):
            v = np.array([[np.nan if q[k] is None else q[k] for q in T] for T in r["trials"]], float)
            ok = np.isfinite(v).all(0)
            print(f"{k:12s} on {ok.sum()} designs, against {g[-1]}: " + "; ".join(f"{g[i]}: rank correlation {spearmanr(v[i, ok], v[-1, ok]).statistic:.3f}, median ratio {np.median(v[i, ok] / v[-1, ok]):.2f}" for i in range(len(g) - 1)))
        return
    for n in dict.fromkeys(q["name"] for q in r):
        for p in (0, 1):
            mine = [q for q in r if q["name"] == n and q["flat"] == p]
            good = [q for q in mine if q["worth"] is not None]
            best = max(good, key=lambda q: q["worth"]) if good else mine[0]
            print(t3.line(f"{n}{' flat' if p else ''}", best), f" at speed x{best['speed_times']}, stiffness x{best['stiff_times']:.0f}; cell {best['cell']}; most lift/weight {max((q['lift_weight'] or 0) for q in mine):.2f}, fine {len(good)} of {len(mine)}")


def press(b, names=None):
    """Each start as it is and pressed flat, both at the speeds and the stiffness that did best together (`tune`), through the whole trial.
    (The first such table, of `scan`, was read before the starts were tuned, and its swimming with a free body that answered late.)"""
    best, jobs, D = json.loads(d3.FITTED.read_text()), [], []
    for n in names or d3.HOW:
        for p in (False, True):
            d = g3.flat(n) if p else t3.begin(n, best=True)
            if p:
                d.speed, d.hard = {m: v * best[n]["best"][m] for m, v in d.speed.items()}, d.hard * best[n]["best"]["stiff"]
            jobs.append((n, p))
            D.append(d)
    return dict(press=[dict(name=n, flat=p, cell=cell(q, d), **q) for (n, p), d, q in zip(jobs, D, t3.trial(D, b, say=True))])


def tell_press(r):
    for q in r["press"]:
        print(t3.line(f"{q['name']}{' flat' if q['flat'] else ''}", q), flush=True)


if __name__ == "__main__":
    what, out, *arg = sys.argv[1:]
    if what == "press":
        r = press(t3.ready(), arg or None)
        Path(out).write_text(json.dumps(r, default=plain))
        sys.exit(tell_press(r))
    if what == "tell":
        sys.exit(tell(json.loads(Path(out).read_text())))
    if what == "keep":
        rows, F = json.loads(Path(out).read_text())["tune"], json.loads(d3.FITTED.read_text())
        for n in F:
            _, a, w, s, _ = together(rows, n)[0]
            F[n]["best"] = dict(air=a, water=w, stiff=s)
        d3.FITTED.write_text(json.dumps(F))
        sys.exit()
    b = t3.ready()
    r = {"scan": scan, "tune": tune}[what](b, arg or None) if what != "ranks" else ranks(b)
    Path(out).write_text(json.dumps(r, default=plain))
    tell(r)
