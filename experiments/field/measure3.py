"""The second loop's first step on the card: what the repaired measurements read (`PREREG_MEASURE3.md`, written before these were run).

    python experiments/field/measure3.py bests DIR AGAIN.json OUT.json [cells=72] [alone=dragonfly]       # of each start the best, through the whole trial; one of them once more alone
    python experiments/field/measure3.py settle DIR BESTS.json OUT.json [cells=96] [names=alcid,hawkmoth]  # the gate of two grids on some of them (`evolve3.settle`)
    python experiments/field/measure3.py cap OUT.json [names=jellyfish,delfly] [cells=48,96]              # two stiff starts with the cap on a point's bending stiffness and without
    python experiments/field/measure3.py tell [bests=BESTS.json] [settle=SETTLE.json] [cap=CAP.json]      # the bars, from what was written

Three things were repaired on 2026-12-23: the sheets' elastic force is the slope of an energy (`flow3.h`, `carry`), every machine is read on
its own beats (`evaluate3.Run.span`), and a design counts as confirmed only if two grids agree (`trial3.settled`).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evolve3 as v3                                                # noqa: E402
import first3 as s3                                                 # noqa: E402
import trial3 as t3                                                 # noqa: E402

BALANCE = (0.90, 1.15)                                              # what the drives spend, net, over what the fluid gets: below, energy comes from nowhere; above, the step loses much
ALONE = 0.01                                                        # by how much a machine may read otherwise in a box of its own than in its batch's
FREE = (1e30, 1e30, 1e30, 800.0)                                    # no cap on a point's bending stiffness; along the sheet as ever
LIMIT = 150                                                         # steps of the sheets' solver at which it stops, done or not (`machine3.Sheet`)


def balance(q):
    """{part: what the drives spend, less what they take back, over what the fluid gets} of one trial; None where that part was not read."""
    return {p: (q[p]["net"] / q[p]["flow"] if q.get(p) and q[p].get("flow") else None) for p in ("air", "held", "swim")}


def short(q):
    """What of a trial the tables need."""
    return dict({k: q.get(k) for k in (*t3.FIVE, "worth", "weight", "cells_a_step", "too_fast")}, balance=balance(q),
                booked={p: (q[p]["watt"] / q[p]["flow"] if q.get(p) and q[p].get("flow") else None) for p in ("air", "held", "swim")},
                solver={p: (q[p].get("solver") if q.get(p) else None) for p in ("air", "held", "swim")}, fine={p: bool(q.get(p, {}).get("fine")) for p in ("air", "held", "swim")})


def bests(S, b, old, cells=72.0, alone="dragonfly"):
    """Of each start the design that was worth most in ``old`` (what `evolve3.again` returned before the repairs), through the whole trial as
    it now is, its lift read after eight beats (`trial3.SURE`); and the one of ``alone`` once more with nothing beside it, in a box of its own."""
    R = v3.bests(old)
    D = [S.kinds[q["name"]].G.make(S.kinds[q["name"]].X[q["index"]]) for q in R]
    T = t3.trial(D, b, cells=cells, most=24, say=True, beats=t3.SURE)
    out = [dict(name=q["name"], index=q["index"], start=bool(q.get("start")), cells=cells, was={k: q.get(k) for k in (*t3.FIVE, "worth")}, **f) for q, f in zip(R, T)]
    k = next((i for i, q in enumerate(R) if q["name"] == alone), None)
    if k is not None:
        out.append(dict(name=alone, index=R[k]["index"], start=bool(R[k].get("start")), cells=cells, alone=True, **t3.trial([D[k]], b, cells=cells, say=True, beats=t3.SURE)[0]))
    return out


def cap(b, names=("jellyfish", "delfly"), cells=(48.0, 96.0)):
    """Each start as the search takes it up, with the cap on a point's bending stiffness and without, on each grid: [dict(name, cells, cap, ...)]."""
    D = [t3.begin(n, best=True) for n in names]
    out = []
    for c in cells:
        for label, sheet in (("capped", None), ("free", dict(cap=FREE))):
            for n, q in zip(names, t3.trial(D, b, cells=c, sheet=sheet, say=True)):
                out.append(dict(name=n, cells=c, cap=label, **q))
    return out


def told(R, pc, nu):
    """The bars on the best of each start."""
    missed = 0
    batch = [q for q in R if not q.get("alone")]
    print(f"{len(batch)} designs at {batch[0]['cells']:.0f} cells, the five numbers now and (as they were read before the repairs), then what the drives spend net and booked over what the fluid gets, in air, held, swimming; solver steps")
    for q in sorted(batch, key=lambda q: -(q.get("worth") or 0)):
        s = short(q)
        print(f"  {q['name']:11s} #{q['index']:<4d} " + " ".join(f"{k} {nu(q.get(k), '.4g')} ({nu(q['was'].get(k), '.4g')})" for k in (*t3.FIVE, "worth"))
              + " | net " + " ".join(nu(s["balance"][p], "5.2f") for p in s["balance"]) + " | booked " + " ".join(nu(s["booked"][p], "5.2f") for p in s["booked"]) + " | solver " + " ".join(nu(s["solver"][p], "4.0f") for p in s["solver"]), flush=True)
    for part in ("air", "held"):
        v = [(q["name"], balance(q)[part]) for q in batch if q.get(part, {}).get("fine") and balance(q)[part] is not None]
        bad = [f"{n} {x:.2f}" for n, x in v if not BALANCE[0] <= x <= BALANCE[1]]
        missed += bool(bad)
        print(f"bar 2, {part}: net work of the drives over the fluid's within {BALANCE[0]} .. {BALANCE[1]} for every design: {'MISSED by ' + ', '.join(bad) if bad else 'met'} ({len(v)} designs, {min(x for _, x in v):.2f} .. {max(x for _, x in v):.2f}, median {np.median([x for _, x in v]):.2f})")
    v = [balance(q)["swim"] for q in batch if q.get("swim", {}).get("fine") and balance(q)["swim"] is not None]
    if v:
        print(f"       swimming (no bar): {min(v):.2f} .. {max(v):.2f}, median {np.median(v):.2f}")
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
        print("bar 5, the cap on a point's bending stiffness: each start capped and free on each grid")
        for q in C:
            s = short(q)
            print(f"  {q['name']:10s} {q['cells']:3.0f} cells {q['cap']:6s} " + " ".join(f"{k} {nu(q.get(k), '.4g')}" for k in (*t3.FIVE, "worth")) + " | net " + " ".join(nu(s["balance"][p], "5.2f") for p in s["balance"])
                  + " | booked " + " ".join(nu(s["booked"][p], "5.2f") for p in s["booked"]) + " | solver " + " ".join(nu(s["solver"][p], "4.0f") for p in s["solver"]), flush=True)
        for n in dict.fromkeys(q["name"] for q in C):
            free = sorted((q for q in C if q["name"] == n and q["cap"] == "free"), key=lambda q: q["cells"])
            a = all(balance(q)[p] is not None and BALANCE[0] <= balance(q)[p] <= BALANCE[1] for q in free for p in ("air", "held"))
            g = t3.settled({k: free[0].get(k) for k in ("lift_weight", "pull_weight")}, {k: free[-1].get(k) for k in ("lift_weight", "pull_weight")})
            c = all((q[p].get("solver") or LIMIT) < 0.9 * LIMIT for q in free for p in ("air", "held") if q.get(p))
            print(f"  {n} without the cap: (a) energy {'kept' if a else 'NOT kept'}; (b) {free[0]['cells']:.0f} against {free[-1]['cells']:.0f} cells {'agree' if g['ok'] else 'DIFFER'} (lift {pc(g['off']['lift_weight'])}, pull {pc(g['off']['pull_weight'])}); "
                  f"(c) the solver {'ends by itself' if c else 'STOPS AT ITS LIMIT'} -> the cap {'can go' if a and g['ok'] and c else 'stays'}")
    return missed


if __name__ == "__main__":
    what, *arg = sys.argv[1:]
    k = dict(a.split("=") for a in arg if "=" in a)
    arg = [a for a in arg if "=" not in a]
    load = lambda p: json.loads(Path(p).read_text())
    if what == "tell":
        sys.exit(tell(*[load(k[w]) if w in k else None for w in ("bests", "settle", "cap")]))
    b = t3.ready()
    if what == "cap":
        r = cap(b, tuple(k.get("names", "jellyfish,delfly").split(",")), tuple(float(c) for c in k.get("cells", "48,96").split(",")))
        Path(arg[0]).write_text(json.dumps(r, default=s3.plain))
        sys.exit(tell(C=r))
    S = v3.Search(arg[0])
    if what == "bests":
        r = bests(S, b, load(arg[1]), float(k.get("cells", 72)), k.get("alone", "dragonfly"))
        Path(arg[2]).write_text(json.dumps(r, default=s3.plain))
        sys.exit(tell(r))
    if what == "settle":
        R = [q for q in load(arg[1]) if not q.get("alone") and q["name"] in k.get("names", "alcid,hawkmoth,dragonfly,butterfly,delfly").split(",")]
        r = v3.settle(S, b, R, float(k.get("cells", 96)))
        Path(arg[2]).write_text(json.dumps(r, default=s3.plain))
        sys.exit(v3.tell_settle(r))
