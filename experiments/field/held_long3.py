"""HELD_LONG3: does what a machine does whatever it is told (`trial3.sent`'s drift) repeat when it is let go after another number of beats,
and does a longer hold before it is sent make it repeat?

    python experiments/field/held_long3.py OUT.json NAME [cells=12] [hovers=10,14] [holds=3,7]

One start in air, for each (beats held in the hover, beats left to hold itself): what `trial3.flown` read (steer, the three speeds, what the
telling did and the drift).  Asked after round 0 of 2026-12-28 (RESULT_ROUND0.md): the same starts read twice at 48 cells, held 10 and 14
beats before they were let go, had the same answer to what they were told and another drift, so that ``steer`` differed by up to twice.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evolve3 as ev                                                # noqa: E402
import trial3 as t3                                                 # noqa: E402


def main(out, name, cells=12.0, hovers=(10, 14), holds=(3.0, 7.0)):
    b, rows = t3.ready(), []
    D = t3.begin(name, best=True)
    was = t3.FLOWN["hold"]
    try:
        for hold in holds:
            t3.FLOWN["hold"] = float(hold)
            for hover in hovers:
                q = t3.trial([D], b, cells=cells, parts=("air",), beats=ev.BEATS, settle=dict(ev.SETTLE, air=(int(hover), int(hover))), steer=True)[0]
                f = q.get("flown") or {}
                p = f.get("paces")
                rows.append(dict(name=name, cells=cells, hover=int(hover), hold=float(hold), steer=f.get("steer"), aloft=f.get("aloft"), paces=p, trim=f.get("trim"), gains=f.get("gains"),
                                 answer=None if not p else 0.5 * (p[1] - p[2]), drift=None if not p else 0.5 * (p[1] + p[2]) - p[0], lift=q.get("lift_weight"), told=(q.get("air") or {}).get("told"), made=t3.made()))
                Path(out).write_text(json.dumps(rows))
                r = rows[-1]
                num = lambda v: "none" if v is None else f"{v:+.4f}"
                print(f"{name} hover {hover} hold {hold:g}: steer {num(r['steer'])}  answer {num(r['answer'])}  drift {num(r['drift'])}  aloft {r['aloft']}", flush=True)
    finally:
        t3.FLOWN["hold"] = was
    return rows


if __name__ == "__main__":
    k = dict(a.split("=") for a in sys.argv[3:])
    main(sys.argv[1], sys.argv[2], float(k.get("cells", 12)), tuple(int(v) for v in k.get("hovers", "10,14").split(",")), tuple(float(v) for v in k.get("holds", "3,7").split(",")))
