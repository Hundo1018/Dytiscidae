"""HELD_LONG3: does what a machine let go in air is read by turn on the numbers of the flight that somebody typed?

    python experiments/field/held_long3.py OUT.json NAME [cells=12] [hovers=10,14] [holds=3,7] [leans=0.2] [bands=0.1] [sends=5] [heed=1]

One start in air, for each (beats held in the hover, beats left to hold itself, the furthest it may lean, how fast it is meant to answer,
beats it is sent for): what `trial3.flown` read (steer, the three speeds, what the telling did and the drift, where it was in trim).
``heed=0``: told nothing, so that a long ``sends`` is the machine holding itself for so many beats; the looks of every flight are kept
beside OUT.json (OUT_<n>.npz: `machine3.Batch.going`, `stands` at every look).

Asked after round 0 of 2026-12-28 (RESULT_ROUND0.md): the same starts read twice at 48 cells, held 10 and 14 beats before they were let
go, had the same answer to what they were told and another drift, so that ``steer`` differed by up to twice.  RESULT_STEER3.md.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evolve3 as ev                                                # noqa: E402
import trial3 as t3                                                 # noqa: E402


def main(out, name, cells=12.0, hovers=(10, 14), holds=(3.0, 7.0), leans=(None,), bands=(None,), sends=(None,), heed=1.0):
    b, rows = t3.ready(), []
    D = t3.begin(name, best=True)
    was = dict(t3.FLOWN)
    try:
        for n, (hold, lean, band, send, hover) in enumerate(itertools.product(holds, leans, bands, sends, hovers)):
            t3.FLOWN.update(was)
            t3.FLOWN.update(hold=float(hold), heed=float(heed), **({} if lean is None else dict(most=(*was["most"][:2], float(lean)))), **({} if band is None else dict(band=float(band))),
                            **({} if send is None else dict(send=float(send))))
            kept = {}
            q = t3.trial([D], b, cells=cells, parts=("air",), beats=ev.BEATS, settle=dict(ev.SETTLE, air=(int(hover), int(hover))), steer=True,
                         looks=lambda i, part, d: kept.update({k: v for k, v in d.items() if k in ("beats", "steps", "units", "gone", "stood", "one_steps", "one_gone", "one_stood")}))[0]
            np.savez(str(out)[:-5] + f"_{n}.npz", **{k: np.asarray(v) for k, v in kept.items()})
            f = q.get("flown") or {}
            p = f.get("paces")
            rows.append(dict(name=name, cells=cells, hover=int(hover), hold=float(hold), lean=t3.FLOWN["most"][2], band=t3.FLOWN["band"], send=t3.FLOWN["send"], heed=float(heed), looks=n,
                             steer=f.get("steer"), drifts=f.get("drifts"), aloft=f.get("aloft"), paces=p, trim=f.get("trim"), tried=f.get("tried"), lifted=f.get("lifted"), gains=f.get("gains"), pitches=f.get("pitches"),
                             answer=None if not p else 0.5 * (p[1] - p[2]), drift=None if not p else 0.5 * (p[1] + p[2]) - p[0], lift=q.get("lift_weight"), weight=q.get("weight"),
                             force=(q.get("air") or {}).get("force"), told=(q.get("air") or {}).get("told"), made=t3.made()))
            Path(out).write_text(json.dumps(rows, default=lambda v: np.asarray(v).tolist()))
            r = rows[-1]
            num = lambda v: "none" if v is None else f"{v:+.4f}"
            print(f"{name} hover {hover} hold {hold:g} lean {r['lean']:g} band {r['band']:g} send {r['send']:g}: steer {num(r['steer'])}  answer {num(r['answer'])}  drift {num(r['drift'])}  aloft {r['aloft']}  trim {r['trim']}", flush=True)
    finally:
        t3.FLOWN.clear()
        t3.FLOWN.update(was)
    return rows


if __name__ == "__main__":
    k = dict(a.split("=") for a in sys.argv[3:])
    some = lambda key, kind: tuple(kind(v) for v in k[key].split(",")) if key in k else (None,)
    main(sys.argv[1], sys.argv[2], float(k.get("cells", 12)), tuple(int(v) for v in k.get("hovers", "10,14").split(",")), tuple(float(v) for v in k.get("holds", "3,7").split(",")),
         some("leans", float), some("bands", float), some("sends", float), float(k.get("heed", 1)))
