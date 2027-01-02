"""DEAF3: machines flown and swum taking no notice of what they are told must read nothing, to the last bit, on the backend at hand.

    python experiments/field/deaf3.py OUT.json [cells=12] [names=hawkmoth@0:-1.5,bat@0:1.5,manta]

The trial tells a machine opposite things from one stored state (`evaluate3.Kept`) and reads the difference (`trial3.flown`, `trial3.swum`).
With the telling left out (`FLOWN["heed"] = SWUM["heed"] = 0`) the runs of a pair are the same run, so their difference is 0.0 and not
merely small: anything else means the state that was put back is not the state that was stored.  This is the check to make on a card
before a paid search (MODAL.md, 11), where storing a state has its own code.  ``NAME@K:V``: that start with number K of the machine's own
genes set to V, as `draw_flown.py` takes it (0: its speed in air; a start that does not hold itself aloft has no reading in air).

Exit status 0 only if no reading is other than 0.0 or None, at least one machine was aloft and read 0.0 for its steering, and at least one
swam and read 0.0 for both of what it was told in water.  Where the search runs its sided designs built whole as well (`evolve3.WHOLE`), so
does this, and at least one machine built whole has to have flown and read 0.0 for its side, and one swum and read 0.0 for its turn.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evolve3 as v3                                                # noqa: E402
import record3                                                      # noqa: E402
import genome3 as g3                                                # noqa: E402
import trial3 as t3                                                 # noqa: E402


def one(n):
    name, *sets = n.split("@")
    G = g3.Genome(name)
    x = np.zeros(G.n)
    for w in sets:
        x[G.at["machine"].start + int(w.split(":")[0])] = float(w.split(":")[1])
    return G.make(x)


def verdict(rows):
    """(passed, why): by the rule in this file's head."""
    read = [(r["name"], k, r.get(k)) for r in rows for k in ("steer", "faster", "veer", "side", "turn")]
    off = [f"{n} {k} {v!r}" for n, k, v in read if v is not None and v != 0.0]
    flown = sum(r["steer"] == 0.0 and (r["aloft"] or 0.0) >= 1.0 for r in rows)
    swum = sum(r["faster"] == 0.0 and r["veer"] in (0.0, None) for r in rows)
    whole = sum(r.get("side") == 0.0 for r in rows), sum(r.get("turn") == 0.0 for r in rows)
    if off:
        return False, "read something with the telling left out: " + ", ".join(off)
    if not flown or not swum:
        return False, f"nothing to judge by: {flown} aloft and read, {swum} swimming and read"
    if any("side" in r for r in rows) and not all(whole):          # machines were to be run built whole as well (`trial` with ``whole``): one at least has to have flown so, and one swum
        return False, f"nothing to judge the machines built whole by: {whole[0]} flown and read, {whole[1]} swum and read"
    return True, f"{flown} flown and {swum} swum read exactly nothing" + (f"; built whole, {whole[0]} flown and {whole[1]} swum" if any("side" in r for r in rows) else "")


def main(out, cells=12.0, names="hawkmoth@0:-1.5,bat@0:1.5,manta"):
    t3.FLOWN["heed"], t3.SWUM["heed"] = 0.0, 0.0
    whole = bool(v3.WHOLE)                                          # as the search runs its trial
    b = t3.ready(sheets=4 if whole else 2)
    names = names.split(",")
    t0 = time.time()
    T = t3.trial([one(n) for n in names], b, cells=float(cells), parts=("air", "water"), beats=v3.BEATS, settle=v3.SETTLE, steer=True, say=True, whole=whole)
    rows = [dict(name=n, aloft=q.get("aloft"), steer=q.get("steer"), speed=q.get("speed"), faster=(q.get("swum") or {}).get("faster"), veer=(q.get("swum") or {}).get("veer"),
                 **(dict(side=(q.get("whole") or {}).get("veer"), turn=(q.get("swum_whole") or {}).get("turn")) if whole else {})) for n, q in zip(names, T)]
    ok, why = verdict(rows)
    Path(out).write_text(json.dumps(dict(rows=rows, passed=ok, why=why, read=record3.read_as(cells, None, b, backend=getattr(b, "name", "cpu"), made=record3.made()), seconds=time.time() - t0), default=float))
    for r in rows:
        print(f"{r['name']:18s} aloft {r['aloft']}  steer {r['steer']!r}  speed {r['speed']}  faster {r['faster']!r}  veer {r['veer']!r}" + (f"  side {r['side']!r}  turn {r['turn']!r}" if whole else ""), flush=True)
    print(("passed: " if ok else "NOT passed: ") + why, flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    k = dict(a.split("=", 1) for a in sys.argv[2:])
    sys.exit(main(sys.argv[1], **k))
