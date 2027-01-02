"""What a start's wing is told to do, worked out from its drive alone (no solver, no fluid, a stiff wing): at the middle of its downstroke and of its
upstroke, how its chord stands to the way it is going; and how its stroke plane stands in the box, beside what its source gives.  For holding the motion
that is made against the motion its source tells.

    python experiments/field/seen3.py [names=rotor,dragonfly,...] [medium=air] [at=0.6]

A held point goes as the kernel's `held` moves it: turned about the span by the lead, then about the chord's line at rest by the flap
(`machine3.Sheet.hinge`), each a mean and a first harmonic (`design3.Design.root`).  A source that gives a wing 52 degrees to its path going down
and 8 going up is not matched by a wing that makes 48 both ways.  (Until 2027-01-02 this read a soft wing run dry, whose whipping gave one wing
25 degrees at a third of its span and 50 at its root.)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import design3 as d3      # noqa: E402
import starts3d as S      # noqa: E402


def _about(x, axis, a):
    axis = axis / np.linalg.norm(axis)
    return x * np.cos(a) + np.cross(axis, x) * np.sin(a) + axis * (x @ axis) * (1 - np.cos(a))


def seen(D, medium="air", sheet=0, at=0.6, cells=12.0, looks=720):
    """dict(down, up, plane): the angle between the chord at ``at`` of the span of sheet ``sheet`` and the way it goes, at the fastest moment of
    each stroke (degrees, 0 to 90); and how far the stroke plane stands from the level in the box (90: it beats straight up and down)."""
    sh = d3.sheets(D, medium, cells)[sheet]
    o, e1, e2 = sh.hinge()
    X, i = np.asarray(sh.X0, float), int(round(at * (sh.n1 - 1)))
    ends = X[i, 0] - o, X[i, -1] - o
    F, L = D.root[medium][sheet]
    ph = np.linspace(0, 2 * np.pi, looks, endpoint=False)
    f, l = F[0] + F[1] * np.cos(ph) + F[2] * np.sin(ph), L[0] + L[1] * np.cos(ph) + L[2] * np.sin(ph)
    P = np.array([[_about(_about(x, e1, b), e2, a) for x in ends] for a, b in zip(f, l)])
    v = np.gradient(P.mean(1), axis=0)
    out = dict(plane=float(np.degrees(np.arccos(abs(e2[2])))))      # the plane is across the line the flap turns about
    for name, j in (("down", int(np.argmin(v[:, 2]))), ("up", int(np.argmax(v[:, 2])))):
        c, w = P[j, 0] - P[j, 1], v[j]
        out[name] = float(np.degrees(np.arccos(min(1.0, abs(c @ w) / max(np.linalg.norm(c) * np.linalg.norm(w), 1e-30))))) if np.linalg.norm(w) > 0 else None
    return out


if __name__ == "__main__":
    k = dict(a.split("=", 1) for a in sys.argv[1:])
    medium = k.get("medium", "air")
    for n in k.get("names", ",".join(d3.HOW)).split(","):
        m = S.STARTS[n]["measured"]
        m = dict(m, **m.get("flight" if medium == "air" else "water", {}))
        for j, q in enumerate(d3.HOW[n]["strokes"][medium]):
            if q["flap"] and "along" not in q:                      # (a fin that bends along its span is not a stiff wing on a hinge)
                r = seen(d3.start(n), medium, j, float(k.get("at", 0.6)))
                print(f"{n:11s} sheet {j}: chord to its path going down {r['down']:5.1f}, going up {r['up']:5.1f}" + (f" (its source: {m['attack']['down']} and {m['attack']['up']})" if "attack" in m else "")
                      + f"; stroke plane {r['plane']:5.1f} from the level in the box" + (f" (its source: {m['plane']})" if "plane" in m else ""), flush=True)
