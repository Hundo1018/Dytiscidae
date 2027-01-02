"""The second loop's first step on the card: what the repaired measurements read (`PREREG_MEASURE3.md`, written before these were run).

    python experiments/field/measure3.py bests DIR AGAIN.json OUT.json [cells=72] [alone=dragonfly]       # of each start the best, through the whole trial; one of them once more alone
    python experiments/field/measure3.py settle DIR BESTS.json OUT.json [cells=96] [names=alcid,hawkmoth]  # the gate of two grids on some of them (`evolve3.settle`)
    python experiments/field/measure3.py cap OUT.json [names=jellyfish,delfly] [cells=48,96] [which=capped,free]   # stiff starts with the cap of 500 on a point's bending stiffness, and held only where single precision asks
    python experiments/field/measure3.py room DIR AGAIN.json OUT.json [cells=72] [below=0.4]                 # of each start the best, held in air, with more of the finest box below it
    python experiments/field/measure3.py clock DIR AGAIN.json OUT.json [cells=72] [names=alcid,jellyfish] [beats=2] [parts=air,held,swim] [solvers=chosen,inverse,own,old]   # where a step's time goes on the card, and what each way of solving the sheets' step reads
    python experiments/field/measure3.py tell [bests=BESTS.json] [settle=SETTLE.json] [cap=CAP.json+MORE.json] [clock=CLOCK.json]   # the bars, from what was written

Three things were repaired on 2026-12-23: the sheets' elastic force is the slope of an energy (`flow3.h`, `carry`), every machine is read on
its own beats (`evaluate3.Run.span`), and a design counts as confirmed only if two grids agree (`worth3.settled`).  Later that day the
sheets' solver was given the inverse of its matrix at rest (`machine3.Sheet.inverse`), so that it ends its step however stiff a point is.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evolve3 as v3                                                # noqa: E402
import worth3                                                       # noqa: E402
import first3 as s3                                                 # noqa: E402
import machine3 as m3                                               # noqa: E402
import trial3 as t3                                                 # noqa: E402

BALANCE = (0.90, 1.15)                                              # what the drives spend, net, over what the fluid gets: below, energy comes from nowhere; above, the step loses much
ALONE = 0.01                                                        # by how much a machine may read otherwise in a box of its own than in its batch's
HELD = (2.0e5, 2.0e5, 2.0e5, 800.0)                                 # a point's bending stiffness held only where single precision would show in the booked work (`machine3.Sheet`); along the sheet as ever
SOLVED = m3.ENDS * 150                                              # steps a step, a sheet, within which the sheets' solver is to end: two thirds of the 150 it may take, done or not (a sheet takes the inverse of its matrix where its points' own parts would not surely end within them, `machine3.Sheet.choose`; 6 while every sheet had the inverse, 2026-12-23)


def balance(q):
    """{part: what the drives spend, less what they take back, over what the fluid gets} of one trial; None where that part was not read."""
    return {p: (q[p]["net"] / q[p]["flow"] if q.get(p) and q[p].get("flow") else None) for p in ("air", "held", "swim")}


def short(q):
    """What of a trial the tables need."""
    return dict({k: q.get(k) for k in (*worth3.FIVE, "worth", "weight", "cells_a_step", "too_fast")}, balance=balance(q),
                booked={p: (q[p]["watt"] / q[p]["flow"] if q.get(p) and q[p].get("flow") else None) for p in ("air", "held", "swim")},
                solver={p: (q[p].get("solver") if q.get(p) else None) for p in ("air", "held", "swim")}, fine={p: bool(q.get(p, {}).get("fine")) for p in ("air", "held", "swim")})


def bests(S, b, old, cells=72.0, alone="dragonfly"):
    """Of each start the design that was worth most in ``old`` (what `evolve3.again` returned before the repairs), through the whole trial as
    it now is, its lift read after eight beats (`trial3.SURE`); and the one of ``alone`` once more with nothing beside it, in a box of its own."""
    R = v3.bests(old)
    D = [S.kinds[q["name"]].G.make(S.kinds[q["name"]].X[q["index"]]) for q in R]
    T = t3.trial(D, b, cells=cells, most=24, say=True, beats=t3.SURE)
    out = [dict(name=q["name"], index=q["index"], start=bool(q.get("start")), cells=cells, was={k: q.get(k) for k in (*worth3.FIVE, "worth")}, **f) for q, f in zip(R, T)]
    k = next((i for i, q in enumerate(R) if q["name"] == alone), None)
    if k is not None:
        out.append(dict(name=alone, index=R[k]["index"], start=bool(R[k].get("start")), cells=cells, alone=True, **t3.trial([D[k]], b, cells=cells, say=True, beats=t3.SURE)[0]))
    return out


def room(S, b, old, cells=72.0, below=0.4):
    """Of each start the best design of ``old``, held in air, in its finest box as the trial lays it and with ``below`` of a wing length more of
    it under the machine, where what it throws down goes: [dict(name, index, lift_weight, lift_watt, more=dict(the same))].  The jellyfish's lift
    changed by a quarter with the company it was computed in (2026-12-23), and by an eighth with this room at 24 cells."""
    R = v3.bests(old)
    D = [S.kinds[q["name"]].G.make(S.kinds[q["name"]].X[q["index"]]) for q in R]
    short = lambda q: {k: q.get(k) for k in ("lift_weight", "lift_watt", "repeats")}
    a = t3.trial(D, b, cells=cells, most=24, say=True, beats=t3.SURE, parts=("air",))
    c = t3.trial(D, b, cells=cells, most=24, say=True, beats=t3.SURE, parts=("air",), room=((0.08, 0.08, 0.08 + below), (0.08, 0.08, 0.08)))
    return [dict(name=q["name"], index=q["index"], cells=cells, below=below, **short(worth3.five(dict(x))), more=short(worth3.five(dict(y)))) for q, x, y in zip(R, a, c)]


CLOCKED = dict(chosen=("as it is", {}), inverse=("the inverse for every sheet", dict(pre=True)), own=("each point's own part, to 1e-4", dict(pre=False)),
               old=("each point's own part, to 1e-2", dict(pre=False, tol=1e-2)))
CLOCK_PARTS = dict(air=("air", ("air",), lambda n: dict(air=(n, 1.0))), held=("held", ("water",), lambda n: dict(held=(n, 1.0), swim=(0.0, 0.0))),
                   swim=("held a beat, then swimming", ("water",), lambda n: dict(held=(1.0, 1.0), swim=(n, 1.0))))
SAME = 0.003                                                        # by how much a design's force and power may differ between the preconditioners its sheets choose and the inverse for every sheet, in the same batch over the same beats


def clock(S, b, old, cells=72.0, names=("alcid", "hawkmoth", "butterfly", "manta", "bat", "jellyfish", "delfly", "dragonfly"), beats=2.0, parts=("air", "held", "swim"), solvers=("chosen", "inverse", "own", "old")):
    """Where a step's time goes on the card, and what each way of solving the sheets' step reads: the best of these starts, held in air
    (``air``), held in water (``held``) and let swim (``swim``), ``beats`` beats each, one batch after the other so that a kernel's time is
    its own.  ``solvers``: ``chosen``, as it is (each sheet its own choice, `machine3.Sheet.choose`); ``inverse``, the inverse of the matrix
    at rest for every sheet (all of them from 2026-12-23 evening until that night); ``own``, each point's own 3 x 3 part to 1e-4; ``old``,
    that part to 1e-2 (until 2026-12-23).
    [dict(part, solver, wall, kernels={name: dict(launches, ms)}, designs=[dict(name, index, air | held | swim: force, watt, net, flow, solver, fine)])].
    On the processor there is no clock: the kernels stay empty."""
    R = [q for q in v3.bests(old) if q["name"] in names]
    D = [S.kinds[q["name"]].G.make(S.kinds[q["name"]].X[q["index"]]) for q in R]
    lanes, t3.LANES = t3.LANES, 1
    out = []
    try:
        for part in parts:
            label, media, bt = CLOCK_PARTS[part]
            for how in solvers:
                if hasattr(b, "timed"):
                    b.clock, b.clock_every = [], 7                  # (a prime: the kernels of a step come in a fixed order)
                t = time.time()
                T = t3.trial(D, b, cells=cells, most=24, parts=media, beats=bt(beats), sheet=CLOCKED[how][1] or None, slow=False)
                wall = time.time() - t
                by = b.timed() if hasattr(b, "timed") else {}
                if hasattr(b, "timed"):
                    b.clock, b.clock_every = None, 1
                keep = lambda f: {p: {k: f[p].get(k) for k in ("force", "watt", "net", "flow", "solver", "fine")} for p in ("air", "held", "swim") if f.get(p)}
                out.append(dict(part=label, solver=CLOCKED[how][0], cells=cells, beats=beats, wall=wall, kernels={k: dict(launches=n, ms=ms) for k, (n, ms) in by.items()},
                                designs=[dict(name=q["name"], index=q["index"], **keep(f)) for q, f in zip(R, T)]))
                tell_clock(out[-1:])
    finally:
        t3.LANES = lanes
    return out


def tell_clock(r):
    """What `clock` found, a line each: the wall, the card's time by kernel (ms a launch of the sheets' kernel, which is a step of the finest
    level), and the solver's steps a step, the least and the most of the designs."""
    for q in r:
        k = q["kernels"]
        steps = k.get("g_shells", {}).get("launches", 0)
        all_ms = sum(v["ms"] for v in k.values())
        s = [f[p]["solver"] for f in q["designs"] for p in ("air", "held", "swim") if f.get(p) and f[p].get("solver") is not None]
        print(f"{q['part']:27s} | {q['solver']:30s} | wall {q['wall']:6.1f} s | card {all_ms / 1e3:6.1f} s" + (f", {steps} steps, ms a step: " + ", ".join(f"{n[2:]} {v['ms'] / steps:.3f}" for n, v in sorted(k.items(), key=lambda x: -x[1]["ms"])) if steps else "")
              + (f" | solver {min(s):.1f} .. {max(s):.1f}" if s else ""), flush=True)
    return 0


def tell_chosen(r):
    """Bar 17: what a design reads with the preconditioners its sheets choose is what it reads with the inverse for every sheet, within `SAME`,
    held in air and held in water.  The jellyfish's force in air is told and not judged: its flow does not come back to itself from beat to
    beat, and each point's own part to 1e-4 read 1.1 % otherwise than the inverse there (2026-12-23).  Returns how many parts miss."""
    missed, key = 0, {CLOCK_PARTS[p][0]: p for p in CLOCK_PARTS}
    for label in dict.fromkeys(q["part"] for q in r):
        a, c = (next((q for q in r if q["part"] == label and q["solver"] == CLOCKED[how][0]), None) for how in ("chosen", "inverse"))
        if a is None or c is None:
            continue
        p = key[label]
        off = [(x["name"], float(np.linalg.norm(x[p]["force"]) / np.linalg.norm(y[p]["force"]) - 1), x[p]["watt"] / y[p]["watt"] - 1) for x, y in zip(a["designs"], c["designs"]) if x.get(p) and y.get(p)]
        bad = [f"{n} force {f:+.2%}" for n, f, _ in off if abs(f) > SAME and not (n == "jellyfish" and p == "air")] + [f"{n} power {w:+.2%}" for n, _, w in off if abs(w) > SAME]
        told = ", ".join(f"{n} {f:+.2%} {w:+.2%}" for n, f, w in off)
        if p == "swim":
            print(f"       {label} (no bar; force and power, what the sheets choose against the inverse for all): {told}")
            continue
        missed += bool(bad)
        print(f"bar 17, {label}: force and power as the sheets choose, against the inverse for every sheet, within {SAME:.1%}: {'MISSED by ' + ', '.join(bad) if bad else 'met'} ({told})")
    return missed


ROOMY = 0.03                                                        # by how much the lift of a design whose flow repeats may change with the room its finest box has


def tell_room(r):
    """Bar 12: a design whose lift repeats from one pair of beats to the next (`worth3.five`) reads the same in a larger finest box."""
    yes = lambda q: {True: "repeats", False: "does NOT repeat", None: "?"}[q.get("repeats")]
    bad, n = [], 0
    for q in r:
        off = None if not q["lift_weight"] or not q["more"]["lift_weight"] else q["more"]["lift_weight"] / q["lift_weight"] - 1
        both = q.get("repeats") is True and q["more"].get("repeats") is True
        n += both
        if both and (off is None or abs(off) > ROOMY):
            bad.append(q["name"])
        print(f"  {q['name']:11s} #{q['index']:<4d} lift over weight {q['lift_weight']:.4g} ({yes(q)}) -> {q['more']['lift_weight']:.4g} ({yes(q['more'])}) with {q['below']} of a wing more box below" + ("" if off is None else f" ({off:+.1%})"), flush=True)
    v = [abs(q["more"]["lift_weight"] / q["lift_weight"] - 1) for q in r if q["lift_weight"] and q["more"]["lift_weight"]]
    print(f"bar 12, a lift that repeats does not turn on the finest box's room (within {ROOMY:.0%}): {'MISSED by ' + ', '.join(bad) if bad else 'met'} ({n} of {len(r)} designs repeat in both boxes; of all, lift changes by {np.median(v):.1%} at the median, {max(v):.1%} at most)")
    return len(bad)


def cap(b, names=("jellyfish", "delfly"), cells=(48.0, 96.0), which=("capped", "free")):
    """Each start as the search takes it up, with the cap of 500 on a point's bending stiffness (``capped``) and held at `HELD` alone (``free``),
    on each grid: [dict(name, cells, cap, ...)]."""
    D = [t3.begin(n, best=True) for n in names]
    out = []
    for c in cells:
        for label, sheet in (("capped", None), ("free", dict(cap=HELD))):
            if label not in which:
                continue
            for n, q in zip(names, t3.trial(D, b, cells=c, sheet=sheet, say=True, beats=t3.SURE)):
                out.append(dict(name=n, cells=c, cap=label, **q))
    return out


def told(R, pc, nu):
    """The bars on the best of each start."""
    missed = 0
    batch = [q for q in R if not q.get("alone")]
    print(f"{len(batch)} designs at {batch[0]['cells']:.0f} cells, the five numbers now and (as they were read before the repairs), then what the drives spend net and booked over what the fluid gets, in air, held, swimming; solver steps")
    for q in sorted(batch, key=lambda q: -(q.get("worth") or 0)):
        s = short(q)
        print(f"  {q['name']:11s} #{q['index']:<4d} " + " ".join(f"{k} {nu(q.get(k), '.4g')} ({nu(q['was'].get(k), '.4g')})" for k in (*worth3.FIVE, "worth"))
              + " | net " + " ".join(nu(s["balance"][p], "5.2f") for p in s["balance"]) + " | booked " + " ".join(nu(s["booked"][p], "5.2f") for p in s["booked"]) + " | solver " + " ".join(nu(s["solver"][p], "4.0f") for p in s["solver"]), flush=True)
    for part in ("air", "held"):
        v = [(q["name"], balance(q)[part]) for q in batch if q.get(part, {}).get("fine") and balance(q)[part] is not None]
        bad = [f"{n} {x:.2f}" for n, x in v if not BALANCE[0] <= x <= BALANCE[1]]
        missed += bool(bad)
        print(f"bar 2, {part}: net work of the drives over the fluid's within {BALANCE[0]} .. {BALANCE[1]} for every design: {'MISSED by ' + ', '.join(bad) if bad else 'met'} ({len(v)} designs, {min(x for _, x in v):.2f} .. {max(x for _, x in v):.2f}, median {np.median([x for _, x in v]):.2f})")
    v = [balance(q)["swim"] for q in batch if q.get("swim", {}).get("fine") and balance(q)["swim"] is not None]
    if v:
        print(f"       swimming (no bar): {min(v):.2f} .. {max(v):.2f}, median {np.median(v):.2f}")
    v = [(q["name"], p, q[p]["solver"]) for q in batch for p in ("air", "held", "swim") if q.get(p) and q[p].get("solver") is not None]
    bad = [f"{n} {p} {x:.0f}" for n, p, x in v if x > SOLVED]
    missed += bool(bad)
    print(f"bar 6, the sheets' solver ends within {SOLVED:.0f} steps a step: {'MISSED by ' + ', '.join(bad) if bad else 'met'} ({len(v)} readings, {min(x for *_, x in v):.1f} .. {max(x for *_, x in v):.1f}, median {np.median([x for *_, x in v]):.1f})")
    for a in (q for q in R if q.get("alone")):
        m = next(q for q in batch if q["name"] == a["name"])
        off = {k: (None if a.get(k) is None or m.get(k) is None else a[k] / m[k] - 1) for k in ("lift_weight", "pull_weight", "speed")}
        ok = all(v is not None and abs(v) <= ALONE for v in off.values())
        missed += not ok
        print(f"bar 3, {a['name']} in a box of its own against its batch's, within {ALONE:.0%}: {'met' if ok else 'MISSED'} (" + ", ".join(f"{k} {pc(v)}" for k, v in off.items()) + ")")
    return missed


def tell(R=None, G=None, C=None):
    """The bars of `PREREG_MEASURE3.md` against what was read.  Returns how many are missed."""
    pc = lambda v: "   none" if v is None else f"{v:+7.1%}"
    nu = lambda v, f="6.3f": "  none" if v is None else format(v, f)
    missed = 0
    if R:
        missed += told(R, pc, nu)
    if G:
        v3.tell_settle(G)
        print(f"bar 4 (a first measurement, no number of designs asked for): {sum(q['ok'] for q in G)} of {len(G)} confirmed")
    if C:
        print(f"bar 5, the cap on a point's bending stiffness: each start capped at 500 and held at {HELD[0]:.0f} alone (free), on each grid")
        for q in C:
            s = short(q)
            print(f"  {q['name']:10s} {q['cells']:3.0f} cells {q['cap']:6s} " + " ".join(f"{k} {nu(q.get(k), '.4g')}" for k in (*worth3.FIVE, "worth")) + " | net " + " ".join(nu(s["balance"][p], "5.2f") for p in s["balance"])
                  + " | booked " + " ".join(nu(s["booked"][p], "5.2f") for p in s["booked"]) + " | solver " + " ".join(nu(s["solver"][p], "4.0f") for p in s["solver"]), flush=True)
        for n in dict.fromkeys(q["name"] for q in C):
            free = sorted((q for q in C if q["name"] == n and q["cap"] == "free"), key=lambda q: q["cells"])
            if not free:                                            # (capped alone, as when the two are run one after the other: nothing to say yet)
                continue
            a = all(balance(q)[p] is not None and BALANCE[0] <= balance(q)[p] <= BALANCE[1] for q in free for p in ("air", "held"))
            g = worth3.settled({k: free[0].get(k) for k in ("lift_weight", "pull_weight")}, {k: free[-1].get(k) for k in ("lift_weight", "pull_weight")})
            c = all(q[p].get("solver") is not None and q[p]["solver"] <= SOLVED for q in free for p in ("air", "held") if q.get(p))
            both = len(free) > 1
            capped = {q["cells"]: q for q in C if q["name"] == n and q["cap"] == "capped"}
            moved = ", ".join(f"{k} {pc(None if q.get(k) is None or capped[q['cells']].get(k) is None else q[k] / capped[q['cells']][k] - 1)}" for q in free[:1] if q["cells"] in capped for k in worth3.FIVE)
            print(f"  {n} without the cap of 500: (a) energy {'kept' if a else 'NOT kept'}; (b) " + (f"{free[0]['cells']:.0f} against {free[-1]['cells']:.0f} cells {'agree' if g['ok'] else 'DIFFER'} (lift {pc(g['off']['lift_weight'])}, pull {pc(g['off']['pull_weight'])})" if both else "one grid only")
                  + f"; (c) the solver {'ends by itself' if c else 'DOES NOT END'} -> the cap {'can go' if a and (g['ok'] or not both) and c else 'stays'}; against capped at {free[0]['cells']:.0f} cells: {moved}")
            missed += not (a and (g["ok"] or not both) and c)
    return missed


if __name__ == "__main__":
    what, *arg = sys.argv[1:]
    k = dict(a.split("=") for a in arg if "=" in a)
    arg = [a for a in arg if "=" not in a]
    load = lambda p: sum((json.loads(Path(f).read_text()) for f in p.split("+")), [])
    if what == "tell":
        sys.exit(tell(*[load(k[w]) if w in k else None for w in ("bests", "settle", "cap")]) + (tell_clock(load(k["clock"])) + tell_chosen(load(k["clock"])) if "clock" in k else 0))
    b = t3.ready()
    if what == "cap":
        r = cap(b, tuple(k.get("names", "jellyfish,delfly").split(",")), tuple(float(c) for c in k.get("cells", "48,96").split(",")), tuple(k.get("which", "capped,free").split(",")))
        Path(arg[0]).write_text(json.dumps(r, default=s3.plain))
        sys.exit(tell(C=r))
    S = v3.Search(arg[0])
    if what == "bests":
        r = bests(S, b, load(arg[1]), float(k.get("cells", 72)), k.get("alone", "dragonfly"))
        Path(arg[2]).write_text(json.dumps(r, default=s3.plain))
        sys.exit(tell(r))
    if what == "room":
        r = room(S, b, load(arg[1]), float(k.get("cells", 72)), float(k.get("below", 0.4)))
        Path(arg[2]).write_text(json.dumps(r, default=s3.plain))
        sys.exit(tell_room(r))
    if what == "clock":
        d = clock.__defaults__
        r = clock(S, b, load(arg[1]), float(k.get("cells", 72)), tuple(k["names"].split(",")) if "names" in k else d[1], float(k.get("beats", 2)),
                  tuple(k["parts"].split(",")) if "parts" in k else d[3], tuple(k["solvers"].split(",")) if "solvers" in k else d[4])
        Path(arg[2]).write_text(json.dumps(r, default=s3.plain))
        sys.exit(tell_chosen(r))
    if what == "settle":
        R = [q for q in load(arg[1]) if not q.get("alone") and q["name"] in k.get("names", "alcid,hawkmoth,dragonfly,butterfly,delfly").split(",")]
        r = v3.settle(S, b, R, float(k.get("cells", 96)))
        Path(arg[2]).write_text(json.dumps(r, default=s3.plain))
        sys.exit(v3.tell_settle(r))
