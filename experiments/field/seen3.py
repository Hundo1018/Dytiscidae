"""What a start's wing does as the solver moves it, read off its points with no fluid: at the middle of its downstroke and of its upstroke,
how its chord stands to the level and to the way it is going.  For holding the motion that is made against the motion its source tells.

    python experiments/field/seen3.py [names=rotor,dragonfly,...] [medium=air]

Told of each start's first sheet at 60 % of its span: ``pitch`` the chord's turn about the span from where it rests (degrees; its sign is
the solver's, the same in both strokes), and ``attack`` the angle between the chord and the way that part of the wing is moving (0 to 90).
A source that gives a wing 52 degrees to its path going down and 8 going up is not matched by a wing that makes 48 both ways.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import design3 as d3      # noqa: E402
import trial3 as t3       # noqa: E402


def seen(D, medium="air", b=None, cells=12.0, frames=48, at=0.6, sheet=0):
    """dict(down=dict(pitch, attack), up=...): the chord at ``at`` of the span of sheet ``sheet`` at the fastest moment of each stroke."""
    E = D.copy()
    E.turn = 0.0                                                    # looked at by an eye that turns with it
    sh, X = d3.dry([E], medium, b or t3.ready(sheets=max(2, len(D.skins))), cells, frames=frames)[0]
    q = sh[sheet]
    P = np.asarray(X[sheet], float)                                 # [frames, along the span, along the chord, 3]
    i = int(round(at * (q.n1 - 1)))
    lead, trail = P[:, i, 0], P[:, i, -1]
    mid = 0.5 * (lead + trail)
    v = np.gradient(mid, axis=0)
    chord = lead - trail
    chord /= np.linalg.norm(chord, axis=1, keepdims=True)
    span = P[:, -1].mean(1) - P[:, 0].mean(1)
    span /= np.linalg.norm(span, axis=1, keepdims=True)
    rest = chord[np.argmin(np.linalg.norm(v, axis=1))]              # (as it stands where it turns round: nearest to rest)
    out = {}
    for name, f in (("down", int(np.argmin(v[:, 2]))), ("up", int(np.argmax(v[:, 2])))):
        way = v[f] / max(np.linalg.norm(v[f]), 1e-12)
        level = np.cross(span[f], [0.0, 0.0, 1.0])                  # the level line across the span
        level /= max(np.linalg.norm(level), 1e-12)
        pitch = np.degrees(np.arctan2(chord[f] @ np.cross(level, span[f]), chord[f] @ level))
        pitch = (pitch + 90.0) % 180.0 - 90.0                       # (a chord has no head: to within half a turn)
        out[name] = dict(pitch=float(pitch), attack=float(np.degrees(np.arccos(min(1.0, abs(chord[f] @ way))))))
    return out


if __name__ == "__main__":
    k = dict(a.split("=", 1) for a in sys.argv[1:])
    b = t3.ready(sheets=2)
    for n in k.get("names", ",".join(d3.HOW)).split(","):
        try:
            r = seen(d3.start(n), k.get("medium", "air"), b)
            print(f"{n:11s} down: pitch {r['down']['pitch']:+6.1f}, to its path {r['down']['attack']:5.1f}   up: pitch {r['up']['pitch']:+6.1f}, to its path {r['up']['attack']:5.1f}", flush=True)
        except Exception as e:                                      # (a start whose first sheet does not beat in this medium)
            print(f"{n:11s} {type(e).__name__}: {e}", flush=True)
