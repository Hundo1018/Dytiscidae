"""The rotor start held in place and let turn about its own axis by what its flapping does: does it turn, and how fast?

    python experiments/field/spin3.py OUT.json [cells=12] [beats=16] [from=0,0.428,1.10] [looks=LOOKS.npz] [dry=1]

The machine it is taken from (Li & Guo 2018, R. Soc. Open Sci. 5:171307) flaps its two wings up and down and is turned by the air: its
turning is not driven.  Until 2026-12-30 the start was turned at a rate written in (`design3.HOW`, ``turn``), and that rate was the paper's
1.10 read as turns a beat; it is the paper's eta, the rate of turning over 2 Phi f (Phi the flap from end to end, 70 degrees), which is
0.428 of a turn a beat.  Here the rate written in is taken away, the body is held where it is and let turn about z alone, and it is started
at each rate of ``from`` (turns a beat).  Told every beat: its turns that beat, and that as eta.  Where runs from different starts come
to the same rate, that is the rate its flapping gives it; the paper's own (found there as the rate at which the mean moment about the
axis is nothing, in a calculation in two dimensions at Reynolds 1,600) is 1.10.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import design3 as d3      # noqa: E402
import record3            # noqa: E402
import evaluate3 as e3    # noqa: E402
import machine3 as m3                                               # noqa: E402
import trial3 as t3       # noqa: E402


def turned(rate, cells=12.0, beats=16, b=None, name="rotor", say=False, looks=None, dry=False):
    """The turns a beat of the start held in place and free about z, started at ``rate`` turns a beat: a list, a beat each, and what it cost.
    ``looks``: a file that is given its sheets' points at every look (`draw_spin.py`)."""
    b = b or t3.ready(sheets=2)
    D = t3.begin(name, best=True)
    D.turn = 0.0                                                    # nothing turns its root: what turns is the whole machine, by the air
    box = t3.reach([D], "air", b, cells)
    L, o, ax = e3.nest(box[:, 0].min(0) - 0.08 * cells, box[:, 1].max(0) + 0.08 * cells, D.kind)
    R, t0 = e3.Run([(D, "air")], cells, L, o, ax, backend=b, tip=t3.TIP), time.time()
    W = t3.weight(D)
    R.free([W / t3.G - d3.RHO["air"] * 4 / 3 * np.pi * np.prod(D.body) * D.size ** 3], axes=(0, 0, 0), turn=(0, 0, 1))
    R.B.bodies[0, m3.B_RATE + 2] = 2 * np.pi * rate / float(R.T[0])           # its rate of turn about z, radians a step
    out, last = [], 0.0
    if dry:                                                         # with no fluid at all: nothing turns it but what its own wings ask of it, and about its axis that sums to nothing
        for n in range(1, beats + 1):
            rates = []
            for _ in range(24):
                R.B.dry(R.own(0, 1) // 24)
                rates.append(float(R.B.stands()[0][6]))
            out.append(float(np.mean(rates) * R.T[0] / (2 * np.pi)))
            if say:
                print(f"dry, from {rate:.3f}: beat {n}: {out[-1]:+.4f} turns a beat", flush=True)
        return dict(start=rate, turns=out, dry=True, read=record3.read_as(cells, None, b, beats=beats))
    for n in range(1, beats + 1):
        R.to(R.own(0, n))
        t, w = np.array(R.at, float), np.array([s[0][6] for s in R.stood], float)
        own = (t > R.own(0, n - 1)) & (t <= R.own(0, n))
        out.append(float(w[own].mean() * R.T[0] / (2 * np.pi)))
        if say:
            print(f"from {rate:.3f}: beat {n}: {out[-1]:+.4f} turns a beat, eta {out[-1] * 2 * np.pi / (2 * np.radians(D.beat['air'])):+.3f}", flush=True)
    if looks:
        np.savez_compressed(looks, steps=np.array(R.at, np.float32), shape=np.array([q[:len(R.M[0]["sheets"])] for q in R.shape], np.float32), axis=np.asarray(ax, np.float32).ravel(), origin=np.asarray(o, np.float32).ravel(),
                            period=np.array([R.T[0]], np.float32), turns=np.array(out, np.float32), stood=np.array([q[0] for q in R.stood], np.float32))
    return dict(start=rate, turns=out, flap=float(D.beat["air"]), cost=dict(nodes=float(R.B.fl.cells()), steps=int(R.B.fl.steps), seconds=time.time() - t0), read=record3.read_as(cells, t3.TIP, b, beats=beats))


if __name__ == "__main__":
    k = dict(a.split("=", 1) for a in sys.argv[2:])
    out = Path(sys.argv[1])
    got = json.loads(out.read_text()) if out.exists() else {}
    for rate in [float(v) for v in k.get("from", "0,0.428,1.10").split(",")]:
        got[f"{rate:g}"] = turned(rate, float(k.get("cells", 12.0)), int(k.get("beats", 16)), say=True, looks=k.get("looks"), dry=k.get("dry") == "1")
        out.write_text(json.dumps(got))
