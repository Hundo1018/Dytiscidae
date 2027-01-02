"""SWUM_STARTS: the starts as they stand, through the water part of the trial with the telling (`trial3.swum`), on the processor.

    python experiments/field/swum_starts.py OUT.json [cells=12] [names=alcid,hawkmoth] [heed=1]

Writes, a start each: its swimming speed, what it was told and how it went (``swum``), and how it was read.  ``heed=0`` is the same swim with
the telling left out, which must read nothing.  For setting what the two numbers count by from how they spread (CLAUDE.md, measurement rule 5).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import design3 as d3                                                # noqa: E402
import record3                                                      # noqa: E402
import evolve3 as v3                                                # noqa: E402
import flow3 as f3                                                  # noqa: E402
import genome3 as g3                                                # noqa: E402
import trial3 as t3                                                 # noqa: E402


def main(out, cells=12.0, names=None, heed=1.0):
    names = list(names or d3.HOW)
    t3.SWUM["heed"] = float(heed)
    D = []
    for n in names:
        G = g3.Genome(n)
        D.append(G.make(np.zeros(G.n)))
    t0 = time.time()
    b = f3.Cpu()
    T = t3.trial(D, b, cells=cells, parts=("water",), beats=v3.BEATS, settle={k: v for k, v in v3.SETTLE.items() if k != "air"}, steer=True, say=True)
    rows = [dict(name=n, speed=q.get("speed"), pull_weight=q.get("pull_weight"), swum=q.get("swum")) for n, q in zip(names, T)]
    Path(out).write_text(json.dumps(dict(rows=rows, read=record3.read_as(cells, None, b, heed=float(heed), swum=dict(t3.SWUM), settle=v3.SETTLE, made=record3.made()), seconds=time.time() - t0), default=float))
    for r in rows:
        w = r["swum"] or {}
        print(f"{r['name']:11s} speed {r['speed'] if r['speed'] is None else round(r['speed'], 4)}  faster {w.get('faster')}  veer {w.get('veer')}", flush=True)


if __name__ == "__main__":
    k = dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a)
    main(sys.argv[1], float(k.get("cells", 12.0)), k["names"].split(",") if "names" in k else None, float(k.get("heed", 1.0)))
