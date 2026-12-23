"""Step 7 of the search in 3D: the best machines without their mirror, let go in air and in water, beside the same machines with their drives still.

    python experiments/field/free3.py fly DIR AGAIN.json OUT [cells=48] [beats=20] [still=1] [flow=2] [media=air,water] [cap=1] [thick=3] [picks=name:index,...]    # on the card
    python experiments/field/free3.py tell OUT
    python experiments/field/free3.py tails DIR OUT picks=name:index,... [cells=48] [beats=20]    # a fin across the mirror, flat and upright
    python experiments/field/free3.py calm DIR OUT.json picks=name:index,... [cells=24] [beats=16] [holds=1,0.5,...]    # how to let a light body go

DIR is the search's folder and AGAIN.json what `evolve3.py again` made of its archive.  Each machine stands in a box without images, every sheet of its
own (`design3.unfold`), so its left side need not do what its right side does.  It beats held for three beats, is let go with its attitude held, and
goes where its strokes take it: in air under its weight, against the way it was found to push while it was held; in water with none, as its
body is as heavy as the water it pushes aside.  How hard the flow would turn it is written down (``turns``: the mean moment about its body over weight
times wing length), but not acted on.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import design3 as d3                                                # noqa: E402
import evaluate3 as e3                                              # noqa: E402
import trial3 as t3                                                 # noqa: E402

HELD, READ, LAST = 3.0, 2.0, 5.0                                    # beats before it is let go, and how many of them are read; the beats at the end that are read
# (whole beats: read over one and a half, as until 2026-12-23, a fin that beats from side to side seemed to push 0.87 of the weight sideways)


def choose(R, count=5):
    """The best design of each of the ``count`` starts whose best is worth most, by the finer grid: [(name, index)]."""
    best = {}
    for q in R:
        if q["worth"] is not None and (q["name"] not in best or q["worth"] > best[q["name"]]["worth"]):
            best[q["name"]] = q
    return [(q["name"], q["index"]) for q in sorted(best.values(), key=lambda q: -q["worth"])[:count]]


def stilled(D):
    """The same machine with every drive where its mean is, and a root that went round standing (until 2026-12-23 it went on turning: the rotor's
    still twin swam at 0.47 m/s)."""
    E = D.copy()
    for q in (*E.root.values(), *E.act.values()):
        q[..., 1:] = 0.0
    E.turn = 0.0
    E.name = D.name + " still"
    return E


def upright(D):
    """The machine without its mirror, and its fin that lay flat across the mirror (`design3._tail`) turned a quarter round its own middle line: it
    then stands upright and beats from side to side, as a fish's does, where in the mirror's box it could only beat up and down."""
    E = d3.unfold(D)
    for q in E.skins:
        if q.whole:
            mid = q.X[:, q.X.shape[1] // 2]
            o, a = mid[0], (mid[-1] - mid[0]) / np.linalg.norm(mid[-1] - mid[0])
            r = q.X - o
            q.X = o + np.cross(a, r) + (r @ a)[..., None] * a          # a quarter turn about a
    E.name = D.name + " upright"
    return E


def fly(designs, b, medium, cells=48.0, tip=0.1, beats=20.0, still=True, flow=2.0, looks=24, room=0.10, cut=0.6, **k):
    """(what each did [dict], arrays for the films {key: array}).  ``k``: for the sheets as they are built (`design3.sheets`: ``cap``, ``thick``)."""
    E = [d3.unfold(D) for D in designs]
    jobs = E + ([stilled(D) for D in E] if still else [])
    box = t3.reach(jobs, medium, b, cells)
    L, o, ax = e3.nest(box[:, 0].min(0) - room * cells, box[:, 1].max(0) + room * cells, "open", grow=[tuple(np.asarray(v) * cells / 48.0 for v in g) for g in ((16, 16), (72, 72))])
    R = e3.Run([(D, medium) for D in jobs], cells, L, o, ax, backend=b, tip=tip, looks=looks, **k)
    # Every machine is held for its own beats, read over its own, let go after them and read again over the last of its own in flight: what one
    # does is then the same whatever flies beside it.  (Until 2026-12-23 all were read and let go at the slowest's beats; the dragonfly's held
    # lift read 1.63 of its weight beside four others and 1.77 beside one.)
    n, W, last = len(jobs), np.array([t3.weight(D) for D in jobs]), min(LAST, 0.8 * beats)
    let = [R.own(d, HELD) for d in range(n)]
    held, up, then = [None] * n, np.zeros((n, 3)), {}

    def release(d):
        F = R.reading(d % len(E), READ, HELD)["force"]              # (a still one falls the way the beating one does)
        up[d], held[d] = F / np.linalg.norm(F), R.reading(d, READ, HELD)
        mass, pull = np.zeros(n), np.zeros((n, 3))
        if medium == "air":
            mass[d], pull[d] = W[d] / t3.G - d3.RHO["air"] * 4 / 3 * np.pi * np.prod(jobs[d].body) * jobs[d].size ** 3, -up[d] * W[d]
        else:
            mass[d] = t3.wings(jobs[d])
        R.free(mass, axes=(1, 1, 1), pull=pull if medium == "air" else None, only=(d,))
    for d in range(n):
        then.setdefault(let[d], []).append(lambda d=d: release(d))
    marks = [m for d in range(n) for m in (*R.span(d, READ, HELD), *R.span(d, last, beats, let[d]))]
    until = max(let[d] + R.own(d, beats) for d in range(n))
    arrays, pic = {}, {d: ([], []) for d in range(len(E))} if flow else {}

    def snap():
        if R.at[-1] > until - flow * R.T.max():
            for d in pic:
                side, nose = look3.slices(R.B, d, int(round(o[1] + cut * cells)), cells / tip)
                pic[d][0].append(side); pic[d][1].append(nose)
    if flow:
        import look3
    R.to(until, marks, then, each=snap if flow else None)
    for d in pic:
        arrays[f"{medium}|{d}|side"], arrays[f"{medium}|{d}|nose"] = np.array(pic[d][0]), np.array(pic[d][1])
    out = []
    at = np.array(R.at)
    for d, D in enumerate(jobs):
        dx, dt, rho = d3.units(D, medium, cells, R.T[d])
        T = R.T[d]
        s0, s1 = R.span(d, last, beats, let[d])
        r = R.reading(d, last, beats, let[d])
        way = np.array([q[d, 3:6] for q in R.gone]) * dx
        end = int(np.searchsorted(at, s1))                          # the look at which it has flown its own beats
        turn = sum(R.log[k][d, :, 6:9].sum(0) for k in range(len(at)) if s0 < at[k] <= s1) / (s1 - s0) * rho * dx ** 5 / dt ** 2
        v = R.pace(d, last, beats, let[d])
        q = dict(name=D.name, medium=medium, cells=cells, beat=1 / (T * dt), weight=float(W[d]), held=float(np.linalg.norm(held[d]["force"]) / W[d]), side=float(abs(held[d]["force"][1]) / W[d]), up=up[d].tolist(), watt=r["muscle"], held_watt=held[d]["muscle"],
                 beats=float((s1 - let[d]) / T), pace=v.tolist(), climbs=float(v @ up[d]), speed=float(np.linalg.norm(v)), gone=(way[end]).tolist(), rises=float(way[end] @ up[d]), aside=float(way[end][1]), turns=(turn / (W[d] * D.size)).tolist(),
                 metre=float(r["muscle"] / max(np.linalg.norm(v), 1e-3)), outside=float(sum(R.log[k][d, :, 2].sum() for k in range(end + 1))) / (s1 * sum(len(s.mk) for s in R.M[d]["sheets"])), fine=bool(np.isfinite(v).all() and np.isfinite(r["muscle"])), wing=D.size,
                 cells_a_step=float(np.linalg.norm(v) * dt / dx))
        out.append(q)
        for k, s in enumerate(R.M[d]["sheets"]):
            arrays[f"{medium}|{d}|X{k}"] = np.array([S[R.B.K * d + k, :, :s.n1 * s.n2].T.reshape(s.n1, s.n2, 3) for S in R.shape]).astype(np.float32)
            arrays[f"{medium}|{d}|near{k}"] = s.near.astype(np.float32)
        arrays.update({f"{medium}|{d}|t": (at - let[d]) * dt, f"{medium}|{d}|way": way, f"{medium}|{d}|at": np.asarray(o), f"{medium}|{d}|body": np.array(D.body) * cells, f"{medium}|{d}|lean": D.lean, f"{medium}|{d}|dx": dx, f"{medium}|{d}|up": up[d], f"{medium}|{d}|y": cut * cells})
    return out, arrays


def calm(designs, b, holds=(e3.HOLD,), cells=24.0, tip=0.1, beats=16.0, last=4.0, medium="water", room=0.10):
    """How a light body is let go: each machine, beating and with its drives still, set free in still water with its body held back by each of ``holds``
    (`evaluate3.HOLD`).  [dict(name, hold, still, pace, swing, fine)]: how fast it goes at the end, m/s, and how far its first sheet still
    swings, cells.  What a still machine does here is made by the solver alone."""
    E = [d3.unfold(D) for D in designs]
    pair = [q for D in E for q in (D, stilled(D))]
    jobs, hold = [(q, medium) for _ in holds for q in pair], np.repeat(np.array(holds, float), len(pair))
    box = t3.reach(pair, medium, b, cells)
    L, o, ax = e3.nest(box[:, 0].min(0) - room * cells, box[:, 1].max(0) + room * cells, "open", grow=[tuple(np.asarray(v) * cells / 48.0 for v in g) for g in ((16, 16), (72, 72))])
    R = e3.Run(jobs, cells, L, o, ax, backend=b, tip=tip)
    R.go(1.5)
    R.free([t3.wings(q) if medium == "water" else t3.weight(q) / t3.G for q, _ in jobs], held=hold, axes=(1, 1, 1))
    R.go(beats)
    out = []
    for d, (q, _) in enumerate(jobs):
        X = np.array([R.shape[k][R.B.K * d, :, :R.M[d]["sheets"][0].n1 * R.M[d]["sheets"][0].n2] for k in range(len(R.at)) if R.at[k] > R.at[-1] - last * R.T[d]])
        v, r = R.pace(d, last), R.reading(d, last)
        out.append(dict(name=q.name, hold=hold[d], still=bool(d % 2), pace=float(np.linalg.norm(v)), way=v.tolist(), swing=float(np.abs(X - X.mean(0)).max()), watt=float(r["muscle"]), fine=bool(np.isfinite(v).all() and np.isfinite(X).all())))
    return out


def tell_calm(Q):
    names, holds = list(dict.fromkeys(q["name"] for q in Q)), list(dict.fromkeys(q["hold"] for q in Q))
    at = {(q["name"], q["hold"]): q for q in Q}
    for what, word, some in (("pace", "speed at the end, m/s", names), ("swing", "swing of the first sheet, cells", [n for n in names if n.endswith("still")]), ("watt", "watts", [n for n in names if not n.endswith("still")])):
        print(f"{word:32s}" + "".join(f"{h:10g}" for h in holds) + "      (held back)")
        for n in some:
            print(f"{n:32s}" + "".join(f"{at[(n, h)][what] if at[(n, h)]['fine'] else float('nan'):10.4f}" for h in holds))


def tell(out):
    R = json.loads((Path(out) / "free.json").read_text())
    for q in R:
        s = f"{q['name']:18s} {q['medium']:5s} {q['cells']:.0f} cells, {q['beat']:5.1f} beats/s: "
        s += f"held it pushes {q['held']:.2f} of its weight ({q['side']:.3f} to the side); let go for {q['beats']:.0f} beats it "
        s += (f"rises {q['rises']:+.2f} m, at the end {q['climbs']:+.2f} m/s, {q['aside']:+.3f} m to the side" if q["medium"] == "air" else f"goes {np.linalg.norm(q['gone']):.2f} m, at the end {q['speed']:.2f} m/s, {q['metre']:.3f} J/m, {q['aside']:+.3f} m to the side")
        print(s + f"; {q['watt']:.2f} W; would turn by {np.linalg.norm(q['turns']):.2f} weight x wing" + ("" if q["fine"] and q["outside"] < 0.002 else f"; NOT FINE (outside {q['outside']:.1%})"), flush=True)


if __name__ == "__main__":
    what, *arg = sys.argv[1:]
    k = dict(a.split("=", 1) for a in arg if "=" in a)
    arg = [a for a in arg if "=" not in a]
    if what == "tell":
        sys.exit(tell(arg[0]))
    import evolve3 as v3
    if what == "tails":                                             # the fin as the mirror made it beside the fin as the animal has it, in water
        b, S = t3.ready(sheets=4), v3.Search(arg[0])
        D = []
        for n, i in (p.split(":") for p in k["picks"].split(",")):
            for q, w in ((S.kinds[n].G.make(S.kinds[n].X[int(i)]), "found"), (t3.begin(n, best=True), "start")):
                flat = d3.unfold(q)
                flat.name, up = f"{n} {w} flat", upright(q)
                up.name = f"{n} {w} upright"
                D += [flat, up]
        Path(arg[1]).mkdir(parents=True, exist_ok=True)
        rows, arrays = fly(D, b, "water", cells=float(k.get("cells", 48)), beats=float(k.get("beats", 20)), flow=0.0)
        (Path(arg[1]) / "free.json").write_text(json.dumps(rows))
        np.savez_compressed(Path(arg[1]) / "free.npz", names=np.array([q.name for q in D]), **arrays)
        sys.exit(tell(arg[1]))
    if what == "calm":
        import flow3 as f3
        b, S = f3.backend(1, sheets=4), v3.Search(arg[0])           # (it is itself a check of the solver, so it does not ask whether that has passed its own)
        D = [S.kinds[n].G.make(S.kinds[n].X[int(i)]) for n, i in (p.split(":") for p in k["picks"].split(","))]
        Q = calm(D, b, [float(h) for h in k.get("holds", f"{e3.HOLD}").split(",")], cells=float(k.get("cells", 24)), beats=float(k.get("beats", 16)))
        Path(arg[1]).write_text(json.dumps(Q))
        tell_calm(Q)
        sys.exit()
    folder, again, out = arg
    b = t3.ready(sheets=4)
    S = v3.Search(folder)
    picks = [(p.split(":")[0], int(p.split(":")[1])) for p in k["picks"].split(",")] if "picks" in k else choose(json.loads(Path(again).read_text()))
    D = [S.kinds[n].G.make(S.kinds[n].X[i]) for n, i in picks]
    print("machines:", picks, flush=True)
    Path(out).mkdir(parents=True, exist_ok=True)
    rows, arrays = [], {}
    how = {}                                                        # the sheets built otherwise than the search builds them: to see what a setting of the solver does
    if "cap" in k:
        how["cap"] = (500.0 * float(k["cap"]), 800.0 * float(k["cap"]))
    if "thick" in k:
        how["thick"] = float(k["thick"])
    for medium in k.get("media", ",".join(d3.MEDIA)).split(","):
        t = time.time()
        r, a = fly(D, b, medium, cells=float(k.get("cells", 48)), beats=float(k.get("beats", 20)), still=k.get("still", "1") == "1", flow=float(k.get("flow", 2)), **how)
        rows += r
        arrays.update(a)
        print(medium, round(time.time() - t), "s", flush=True)
        (Path(out) / "free.json").write_text(json.dumps(rows))
    np.savez_compressed(Path(out) / "free.npz", names=np.array([n for n, _ in picks]), index=np.array([i for _, i in picks]), **arrays)
    tell(out)
